"""Main 24/7 recorder process for ORB V1.

Run with:
    python -m orb.recorder.runner
"""

from __future__ import annotations

import asyncio
import logging
import signal
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal

import aiohttp

from orb.core.assets import Venue
from orb.core.config import get_settings
from orb.core.schemas import RecorderHealth
from orb.data.exchanges.binance_sol_l2 import BinanceSolL2Collector
from orb.data.exchanges.binance_ws import BinanceCollector
from orb.data.exchanges.hyperliquid_ws import HyperliquidCollector
from orb.monitoring.alerts import TelegramAlerter
from orb.storage.db import Database
from orb.storage.parquet_l2 import ParquetL2Writer

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class _StreamState:
    venue: Venue
    stream_name: str
    last_event_utc: datetime | None = None
    last_lag_ms: float | None = None
    dropped_events: int = 0
    reconnect_count: int = 0


class StreamHealthTracker:
    """Tracks live feed heartbeats, latency, and reconnect counts."""

    def __init__(self, stale_after_seconds: int = 180) -> None:
        self._stale_after = stale_after_seconds
        self._started_at_utc = _utc_now()
        self._streams: dict[tuple[Venue, str], _StreamState] = {}

    def register(self, venue: Venue, stream_name: str) -> None:
        self._streams.setdefault((venue, stream_name), _StreamState(venue, stream_name))

    def record_event(self, venue: Venue, stream_name: str, event_time_utc: datetime) -> None:
        state = self._streams.setdefault((venue, stream_name), _StreamState(venue, stream_name))
        now = _utc_now()
        state.last_event_utc = now
        lag_ms = max(0.0, (now - event_time_utc).total_seconds() * 1000.0)
        state.last_lag_ms = lag_ms

    def record_reconnect(self, venue: Venue, stream_name: str) -> None:
        state = self._streams.setdefault((venue, stream_name), _StreamState(venue, stream_name))
        state.reconnect_count += 1

    def record_drop(self, venue: Venue, stream_name: str, count: int = 1) -> None:
        state = self._streams.setdefault((venue, stream_name), _StreamState(venue, stream_name))
        state.dropped_events += count

    def snapshot(self, now_utc: datetime | None = None) -> list[RecorderHealth]:
        """Evaluate every registered stream as ok, degraded, or stale."""
        now = now_utc or _utc_now()
        results: list[RecorderHealth] = []
        uptime_sec = (now - self._started_at_utc).total_seconds()

        for state in self._streams.values():
            status: Literal["ok", "degraded", "stale"] = "ok"
            if state.last_event_utc is None:
                if uptime_sec > self._stale_after:
                    status = "stale"
                else:
                    status = "degraded"
            else:
                age_sec = (now - state.last_event_utc).total_seconds()
                if age_sec > self._stale_after:
                    status = "stale"
                elif age_sec > self._stale_after * 0.5:
                    status = "degraded"

            results.append(
                RecorderHealth(
                    venue=state.venue,
                    stream_name=state.stream_name,
                    checked_at_utc=now,
                    last_event_utc=state.last_event_utc,
                    ingestion_lag_ms=state.last_lag_ms,
                    dropped_events=state.dropped_events,
                    reconnect_count=state.reconnect_count,
                    status=status,
                )
            )
        return results


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)sZ | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    logging.Formatter.converter = lambda *args: datetime.now(timezone.utc).timetuple()


async def _watchdog_loop(
    health: StreamHealthTracker,
    db: Database,
    alerter: TelegramAlerter,
    stop_event: asyncio.Event,
) -> None:
    """Persist feed health every 30s and send Telegram stale/recovery alerts."""
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=30.0)
            return
        except asyncio.TimeoutError:
            pass

        records = health.snapshot()
        try:
            await db.insert_recorder_health(records)
        except Exception as exc:
            logger.error("Failed to persist recorder_health: %s", exc)

        for rec in records:
            alert_key = f"stale:{rec.venue.value}:{rec.stream_name}"
            if rec.status == "stale":
                last_txt = rec.last_event_utc.isoformat() if rec.last_event_utc else "never"
                await alerter.send_alert(
                    alert_key,
                    f"Feed STALE: {rec.venue.value}/{rec.stream_name} "
                    f"(last event: {last_txt}, reconnects: {rec.reconnect_count})",
                )
            elif rec.status == "ok":
                await alerter.send_recovery(
                    alert_key,
                    f"Feed RECOVERED: {rec.venue.value}/{rec.stream_name} is receiving data again.",
                )


async def run_recorder() -> None:
    """Entrypoint coordinating PostgreSQL, Binance, Hyperliquid, and health alerts."""
    settings = get_settings()
    _configure_logging(settings.orb_log_level)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows event loops do not support add_signal_handler
            pass

    db = Database(settings.database_url)
    await db.connect()

    health = StreamHealthTracker(stale_after_seconds=settings.stale_feed_alert_seconds)
        health.register(Venue.BINANCE, "ws_public")
    health.register(Venue.BINANCE, "ws_market")
    health.register(Venue.BINANCE, "rest_context_1m")
    health.register(Venue.HYPERLIQUID, "ws_public")
    health.register(Venue.HYPERLIQUID, "rest_context_1m")

    def _on_l2_drop(venue_str: str, count: int) -> None:
        v = Venue(venue_str)
        health.record_drop(v, "l2_parquet_buffer", count)

    l2_writer = ParquetL2Writer(
        base_dir=settings.orb_data_dir / "l2",
        on_drop=_on_l2_drop,
    )
    binance_sol_l2 = BinanceSolL2Collector(
        settings=settings, writer=l2_writer, health=health
    )
    health.register(Venue.BINANCE, binance_sol_l2.stream_name)

    binance = BinanceCollector(settings=settings, db=db, health=health)
    hyperliquid = HyperliquidCollector(
        settings=settings, db=db, health=health, l2_writer=l2_writer
    )

    async with aiohttp.ClientSession() as session:
        alerter = TelegramAlerter(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
            session=session,
        )
        logger.info(
            "Starting ORB V1 Recorder (env=%s, telegram_alerts=%s)",
            settings.orb_env,
            "enabled" if alerter.enabled else "disabled",
        )

        try:
            await binance.sync_instruments(session)
        except Exception as exc:
            logger.error("Initial Binance instrument sync failed: %s", exc)

        tasks = [
            asyncio.create_task(binance.run_ws(stop_event), name="binance_ws"),
            asyncio.create_task(binance.run_rest_poller(session, stop_event), name="binance_rest"),
            asyncio.create_task(
                binance_sol_l2.run(session, stop_event), name="binance_sol_l2"
            ),
            asyncio.create_task(hyperliquid.run_ws(stop_event), name="hyperliquid_ws"),
            asyncio.create_task(
                hyperliquid.run_rest_poller(session, stop_event), name="hyperliquid_rest"
            ),
            asyncio.create_task(
                hyperliquid.backfill_1h_candles(session, stop_event), name="hyperliquid_1h_backfill"
            ),
            asyncio.create_task(
                l2_writer.run_flush_loop(stop_event), name="l2_parquet_flush"
            ),
            asyncio.create_task(
                _watchdog_loop(health, db, alerter, stop_event), name="health_watchdog"
            ),
        ]

        try:
            await stop_event.wait()
        finally:
            logger.info("Shutdown signal received — stopping tasks and flushing buckets...")
            stop_event.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

            try:
                await binance.shutdown_flush()
                await hyperliquid.shutdown_flush()
                flushed_l2 = await asyncio.to_thread(l2_writer.flush)
                logger.info("Flushed %d remaining L2 records to Parquet", flushed_l2)
            except Exception as exc:
                logger.error("Error flushing buckets during shutdown: %s", exc)
            await db.close()
            logger.info("ORB V1 Recorder stopped cleanly.")


if __name__ == "__main__":
    asyncio.run(run_recorder())