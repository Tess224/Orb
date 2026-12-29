"""Binance Futures full L2 depth recorder for SOL (250ms diffs + checkpoints)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import aiohttp
import websockets

from orb.core.assets import Venue, get_full_l2_assets
from orb.core.config import Settings
from orb.storage.parquet_l2 import L2EventRecord, L2EventType, ParquetL2Writer

if TYPE_CHECKING:
    from orb.recorder.runner import StreamHealthTracker

logger = logging.getLogger(__name__)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _ms_to_utc(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


def has_sequence_gap(prev_final_u: int | None, incoming_pu: int) -> bool:
    """Return True if Binance Futures diff sequence chain broke (pu != prev u)."""
    if prev_final_u is None:
        return False
    return incoming_pu != prev_final_u


def parse_binance_depth_diff(symbol: str, data: dict[str, Any]) -> L2EventRecord | None:
    """Parse one Binance Futures @depth@250ms incremental update."""
    if "u" not in data or "U" not in data:
        return None
    now_ms = _now_ms()
    event_ms = int(data.get("E") or data.get("T") or now_ms)
    return L2EventRecord(
        venue=Venue.BINANCE.value,
        symbol=symbol,
        event_type="diff",
        event_time_ms=event_ms,
        ingested_time_ms=now_ms,
        first_update_id=int(data["U"]),
        final_update_id=int(data["u"]),
        prev_final_update_id=int(data.get("pu", 0)),
        bids_json=json.dumps(data.get("b", []), separators=(",", ":")),
        asks_json=json.dumps(data.get("a", []), separators=(",", ":")),
    )


def parse_binance_depth_snapshot(
    symbol: str,
    data: dict[str, Any],
    event_type: L2EventType = "snapshot",
) -> L2EventRecord:
    """Parse a Binance Futures REST /fapi/v1/depth full-book snapshot."""
    now_ms = _now_ms()
    event_ms = int(data.get("E") or data.get("T") or now_ms)
    last_id = int(data["lastUpdateId"])
    return L2EventRecord(
        venue=Venue.BINANCE.value,
        symbol=symbol,
        event_type=event_type,
        event_time_ms=event_ms,
        ingested_time_ms=now_ms,
        first_update_id=last_id,
        final_update_id=last_id,
        prev_final_update_id=0,
        bids_json=json.dumps(data.get("bids", []), separators=(",", ":")),
        asks_json=json.dumps(data.get("asks", []), separators=(",", ":")),
    )


class BinanceSolL2Collector:
    """Records full 250ms Binance depth diffs and periodic checkpoints for SOL."""

    def __init__(
        self,
        settings: Settings,
        writer: ParquetL2Writer,
        health: StreamHealthTracker,
    ) -> None:
        self._settings = settings
        self._writer = writer
        self._health = health
        self._rest_base = settings.binance_futures_rest_url.rstrip("/")
        self._ws_base = settings.binance_futures_ws_url.rstrip("/")
        self._speed_ms = settings.sol_l2_binance_speed_ms
        self._checkpoint_interval = settings.sol_l2_checkpoint_interval_sec

        l2_assets = get_full_l2_assets()
        if not l2_assets:
            raise ValueError("No asset configured with capture_full_l2=True.")
        self._asset = l2_assets[0]  # SOL in V1
        self._stream_name = f"{self._asset.symbol.lower()}_l2_{self._speed_ms}ms"

    @property
    def stream_name(self) -> str:
        return self._stream_name

    async def _fetch_checkpoint(
        self,
        session: aiohttp.ClientSession,
        event_type: L2EventType,
    ) -> int | None:
        """Fetch a 1000-level full book snapshot and append it to Parquet."""
        try:
            async with session.get(
                f"{self._rest_base}/fapi/v1/depth",
                params={"symbol": self._asset.binance_symbol, "limit": 1000},
                timeout=15,
            ) as resp:
                resp.raise_for_status()
                payload = await resp.json()
            rec = parse_binance_depth_snapshot(self._asset.symbol, payload, event_type=event_type)
            self._writer.append(rec)
            return rec.final_update_id
        except Exception as exc:
            logger.error("Binance %s %s snapshot failed: %s", self._asset.symbol, event_type, exc)
            return None

    async def run(
        self,
        session: aiohttp.ClientSession,
        stop_event: asyncio.Event,
    ) -> None:
        """Stream Binance SOL depth diffs with sequence checks & 5-minute checkpoints."""
               # Post-April 2026 Binance split: depth streams live under /public/ws; 250ms is default
        suffix = "" if self._speed_ms == 250 else f"@{self._speed_ms}ms"
        ws_url = f"{self._ws_base}/public/ws/{self._asset.binance_symbol.lower()}@depth{suffix}"
        backoff = 2.0

        while not stop_event.is_set():
            prev_final_u: int | None = None
            last_checkpoint = time.monotonic()
            try:
                async with websockets.connect(
                    ws_url,
                    ping_interval=20,
                    ping_timeout=20,
                    open_timeout=20,
                    close_timeout=10,
                    max_queue=4096,
                ) as ws:
                    logger.info(
                        "Connected to Binance full L2 stream (%s @ %dms)",
                        self._asset.binance_symbol,
                        self._speed_ms,
                    )
                    backoff = 2.0
                    await self._fetch_checkpoint(session, event_type="snapshot")
                    last_checkpoint = time.monotonic()
                    last_data_mono = time.monotonic()

                    while not stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except asyncio.TimeoutError:
                            if (time.monotonic() - last_data_mono) > 45.0:
                                raise TimeoutError(
                                    f"Binance {self._stream_name} silent for >45s — forcing reconnect"
                                )
                            continue
                        last_data_mono = time.monotonic()
                        data = json.loads(raw)
                        rec = parse_binance_depth_diff(self._asset.symbol, data)
                        if rec is None:
                            continue

                        if has_sequence_gap(prev_final_u, rec.prev_final_update_id):
                            self._health.record_drop(Venue.BINANCE, self._stream_name, 1)
                            logger.warning(
                                "Binance %s L2 sequence gap (prev_u=%s, pu=%s) — refreshing checkpoint",
                                self._asset.symbol,
                                prev_final_u,
                                rec.prev_final_update_id,
                            )
                            await self._fetch_checkpoint(session, event_type="checkpoint")
                            last_checkpoint = time.monotonic()

                        prev_final_u = rec.final_update_id
                        self._writer.append(rec)
                        self._health.record_event(
                            Venue.BINANCE,
                            self._stream_name,
                            _ms_to_utc(rec.event_time_ms),
                        )

                        # Periodic checkpoint for fast book reconstruction
                        if (time.monotonic() - last_checkpoint) >= self._checkpoint_interval:
                            await self._fetch_checkpoint(session, event_type="checkpoint")
                            last_checkpoint = time.monotonic()

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._health.record_reconnect(Venue.BINANCE, self._stream_name)
                logger.warning(
                    "Binance %s L2 disconnected (%s). Reconnecting in %.0fs...",
                    self._asset.symbol,
                    exc,
                    backoff,
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 60.0)