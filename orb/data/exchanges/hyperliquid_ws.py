"""Native Hyperliquid live WebSocket, 1m context poller, and 1h backfill collector."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Literal

import aiohttp
import websockets

from orb.core.assets import ALL_ASSETS, Venue, from_venue_symbol, get_full_l2_assets
from orb.storage.parquet_l2 import L2EventRecord, ParquetL2Writer
from orb.core.config import Settings
from orb.core.schemas import Candle1m, FundingRate, MarketContext1m
from orb.data.aggregators import (
    OrderbookMinuteAggregator,
    TradeFlowMinuteAggregator,
    floor_minute_utc,
)

if TYPE_CHECKING:
    from orb.recorder.runner import StreamHealthTracker
    from orb.storage.db import Database

logger = logging.getLogger(__name__)


def _ms_to_utc(ms: int | float) -> datetime:
    return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ----------------------------------------------------------------------
# Pure Message Parsers (Unit-Tested Without Network Access)
# ----------------------------------------------------------------------


def parse_hl_candle(item: dict[str, Any]) -> Candle1m | None:
    """Parse one Hyperliquid 1m candle payload."""
    coin = item.get("s")
    if not coin:
        return None
    try:
        asset = from_venue_symbol(Venue.HYPERLIQUID, str(coin))
    except KeyError:
        return None

    open_px = float(item["o"])
    high_px = float(item["h"])
    low_px = float(item["l"])
    close_px = float(item["c"])
    vol_base = float(item["v"])
    # Hyperliquid candles report base volume; estimate USD quote volume via close price
    vol_quote = vol_base * close_px

    return Candle1m(
        venue=Venue.HYPERLIQUID,
        symbol=asset.symbol,
        open_time_utc=_ms_to_utc(item["t"]),
        open=open_px,
        high=high_px,
        low=low_px,
        close=close_px,
        volume_base=vol_base,
        volume_quote=vol_quote,
        taker_buy_base=None,
        taker_buy_quote=None,
        trade_count=int(item["n"]) if item.get("n") is not None else None,
        is_complete=True,
    )


def parse_hl_l2book(
    data: dict[str, Any],
) -> tuple[str, datetime, list[tuple[float, float]], list[tuple[float, float]]] | None:
    """Parse a Hyperliquid 20-level l2Book WebSocket snapshot."""
    coin = data.get("coin")
    levels = data.get("levels")
    if not coin or not isinstance(levels, list) or len(levels) < 2:
        return None
    try:
        asset = from_venue_symbol(Venue.HYPERLIQUID, str(coin))
    except KeyError:
        return None

    bids = [
        (float(lv["px"]), float(lv["sz"]))
        for lv in levels[0]
        if float(lv.get("sz", 0)) > 0
    ]
    asks = [
        (float(lv["px"]), float(lv["sz"]))
        for lv in levels[1]
        if float(lv.get("sz", 0)) > 0
    ]
    if not bids or not asks:
        return None

    ts_ms = data.get("time")
    event_time = _ms_to_utc(ts_ms) if ts_ms is not None else _utc_now()
    return asset.symbol, event_time, bids, asks


def parse_hl_trades(
    items: list[dict[str, Any]],
    min_time_ms: int = 0,
) -> list[tuple[str, datetime, Literal["buy", "sell"], float, float]]:
    """Parse Hyperliquid trades channel messages (B=buy, A=sell).

    Filters out historical snapshot trades older than min_time_ms so reconnects
    never double-count or pollute earlier minutes.
    """
    parsed: list[tuple[str, datetime, Literal["buy", "sell"], float, float]] = []
    for item in items:
        ts_ms = int(item.get("time", 0))
        if ts_ms < min_time_ms:
            continue
        coin = item.get("coin")
        if not coin:
            continue
        try:
            asset = from_venue_symbol(Venue.HYPERLIQUID, str(coin))
        except KeyError:
            continue

        raw_side = str(item.get("side", "")).upper()
        if raw_side == "B":
            side: Literal["buy", "sell"] = "buy"
        elif raw_side == "A":
            side = "sell"
        else:
            continue

        px = float(item["px"])
        sz = float(item["sz"])
        if px > 0 and sz > 0:
            parsed.append((asset.symbol, _ms_to_utc(ts_ms), side, px, sz))
    return parsed


def parse_hl_asset_ctxs(
    payload: list[Any],
    minute_utc: datetime,
) -> tuple[list[tuple[Any, ...]], list[MarketContext1m], list[FundingRate]]:
    """Parse Hyperliquid POST /info metaAndAssetCtxs response for all 13 assets."""
    universe = payload[0].get("universe", [])
    ctxs = payload[1]
    next_hour = minute_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)

    instrument_rows: list[tuple[Any, ...]] = []
    contexts: list[MarketContext1m] = []
    fundings: list[FundingRate] = []

    for meta, ctx in zip(universe, ctxs):
        name = str(meta.get("name", ""))
        try:
            asset = from_venue_symbol(Venue.HYPERLIQUID, name)
        except KeyError:
            continue

        sz_decimals = meta.get("szDecimals")
        lot_size = 10.0 ** (-int(sz_decimals)) if sz_decimals is not None else None
        instrument_rows.append(
            (
                Venue.HYPERLIQUID.value,
                asset.symbol,
                name,
                asset.tier.value,
                "USDC",
                None,
                lot_size,
                1.0,
                not bool(meta.get("isDelisted", False)),
            )
        )

        mark_px = float(ctx["markPx"]) if ctx.get("markPx") is not None else None
        oracle_px = float(ctx["oraclePx"]) if ctx.get("oraclePx") is not None else None
        oi_base = float(ctx["openInterest"]) if ctx.get("openInterest") is not None else None
        oi_usd = oi_base * mark_px if (oi_base is not None and mark_px is not None) else None
        pred_fund = float(ctx["funding"]) if ctx.get("funding") is not None else None
        basis_bps = (
            ((mark_px - oracle_px) / oracle_px) * 10_000.0
            if mark_px and oracle_px and oracle_px > 0
            else None
        )

        contexts.append(
            MarketContext1m(
                venue=Venue.HYPERLIQUID,
                symbol=asset.symbol,
                minute_utc=minute_utc,
                mark_price=mark_px,
                index_price=None,
                oracle_price=oracle_px,
                open_interest_base=oi_base,
                open_interest_usd=oi_usd,
                predicted_funding_rate=pred_fund,
                basis_bps=basis_bps,
                is_complete=True,
            )
        )
        if pred_fund is not None:
            fundings.append(
                FundingRate(
                    venue=Venue.HYPERLIQUID,
                    symbol=asset.symbol,
                    funding_time_utc=next_hour,
                    is_settled=False,
                    rate=pred_fund,
                    funding_interval_hours=1,
                )
            )

    return instrument_rows, contexts, fundings


# ----------------------------------------------------------------------
# Live Collector
# ----------------------------------------------------------------------


class HyperliquidCollector:
    """Streams live Hyperliquid feeds, polls 1m context, and backfills 1h history."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        health: StreamHealthTracker,
        l2_writer: ParquetL2Writer | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._health = health
        self._l2_writer = l2_writer
        self._full_l2_symbols = {a.symbol for a in get_full_l2_assets()}
        self._info_url = settings.hyperliquid_info_url
        self._ws_url = settings.hyperliquid_ws_url
        self._book_agg = OrderbookMinuteAggregator()
        self._trade_agg = TradeFlowMinuteAggregator()
        self._open_candles: dict[str, Candle1m] = {}

    async def backfill_1h_candles(
        self,
        session: aiohttp.ClientSession,
        stop_event: asyncio.Event,
    ) -> None:
        """One-time startup download of Hyperliquid's recent 5,000 hourly candles.

        Paced at 1 coin every 6 seconds to stay well below Hyperliquid's
        1,200 weight/minute IP limit (~103 weight per 5,000-candle call).
        """
        logger.info("Starting Hyperliquid 1h candle backfill for %d assets...", len(ALL_ASSETS))
        end_ms = int(time.time() * 1000)
        start_ms = end_ms - (5000 * 3600 * 1000)
        total_saved = 0

        for idx, asset in enumerate(ALL_ASSETS):
            if stop_event.is_set():
                return
            body = {
                "type": "candleSnapshot",
                "req": {
                    "coin": asset.hyperliquid_symbol,
                    "interval": "1h",
                    "startTime": start_ms,
                    "endTime": end_ms,
                },
            }
            try:
                async with session.post(self._info_url, json=body, timeout=20) as resp:
                    if resp.status == 200:
                        items = await resp.json()
                        rows = [
                            (
                                Venue.HYPERLIQUID.value,
                                asset.symbol,
                                _ms_to_utc(c["t"]),
                                float(c["o"]),
                                float(c["h"]),
                                float(c["l"]),
                                float(c["c"]),
                                float(c["v"]),
                                float(c["v"]) * float(c["c"]),
                            )
                            for c in items
                        ]
                        await self._db.upsert_candles_1h_backfill(rows)
                        total_saved += len(rows)
                        logger.info(
                            "Hyperliquid 1h backfill [%d/%d] %s: %d candles saved",
                            idx + 1,
                            len(ALL_ASSETS),
                            asset.symbol,
                            len(rows),
                        )
                    else:
                        logger.warning(
                            "Hyperliquid candleSnapshot HTTP %d for %s",
                            resp.status,
                            asset.symbol,
                        )
            except Exception as exc:
                logger.warning("Hyperliquid 1h backfill error for %s: %s", asset.symbol, exc)

            if idx < len(ALL_ASSETS) - 1:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=6.0)
                except asyncio.TimeoutError:
                    pass

        logger.info("Hyperliquid 1h candle backfill finished (%d total rows)", total_saved)

    async def run_ws(self, stop_event: asyncio.Event) -> None:
        """Maintain Hyperliquid live WebSocket with 25s JSON ping heartbeat."""
        backoff = 3.0

        while not stop_event.is_set():
            ping_task: asyncio.Task[None] | None = None
            try:
                async with websockets.connect(
                    self._ws_url,
                    ping_interval=None,  # Hyperliquid expects JSON {"method": "ping"}
                    open_timeout=20,
                    close_timeout=10,
                    max_queue=2048,
                ) as ws:
                    subscribe_time_ms = int(time.time() * 1000)
                    for asset in ALL_ASSETS:
                        coin = asset.hyperliquid_symbol
                        await ws.send(
                            json.dumps(
                                {
                                    "method": "subscribe",
                                    "subscription": {
                                        "type": "candle",
                                        "coin": coin,
                                        "interval": "1m",
                                    },
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "method": "subscribe",
                                    "subscription": {"type": "trades", "coin": coin},
                                }
                            )
                        )
                        await ws.send(
                            json.dumps(
                                {
                                    "method": "subscribe",
                                    "subscription": {"type": "l2Book", "coin": coin},
                                }
                            )
                        )

                    logger.info(
                        "Connected to Hyperliquid WebSocket (%d subscriptions)",
                        len(ALL_ASSETS) * 3,
                    )
                    backoff = 3.0
                    last_data_mono = time.monotonic()
                    ping_task = asyncio.create_task(self._heartbeat_loop(ws, stop_event))

                    while not stop_event.is_set():
                        if ping_task.done():
                            raise RuntimeError("Hyperliquid heartbeat stopped — reconnecting")
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except asyncio.TimeoutError:
                            if (time.monotonic() - last_data_mono) > 45.0:
                                raise TimeoutError(
                                    "Hyperliquid WS silent for >45s — forcing reconnect"
                                )
                            continue

                        msg = json.loads(raw)
                        if msg.get("channel") not in ("subscriptionResponse", "pong", None):
                            last_data_mono = time.monotonic()
                        elif (time.monotonic() - last_data_mono) > 45.0:
                            raise TimeoutError(
                                "Hyperliquid WS received only pongs for >45s — forcing reconnect"
                            )
                        await self._handle_ws_message(msg, subscribe_time_ms)

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._book_agg.mark_disconnected(Venue.HYPERLIQUID)
                self._trade_agg.mark_disconnected(Venue.HYPERLIQUID)
                for candle in self._open_candles.values():
                    candle.is_complete = False
                self._health.record_reconnect(Venue.HYPERLIQUID, "ws_public")
                logger.warning(
                    "Hyperliquid WS disconnected (%s). Reconnecting in %.0fs...", exc, backoff
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 60.0)
            finally:
                if ping_task is not None:
                    ping_task.cancel()
                    try:
                        await ping_task
                    except asyncio.CancelledError:
                        pass

    async def _heartbeat_loop(
        self,
        ws: Any,
        stop_event: asyncio.Event,
    ) -> None:
        """Send JSON ping every 25s (Hyperliquid closes idle sockets at 60s)."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=25.0)
                return
            except asyncio.TimeoutError:
                await ws.send(json.dumps({"method": "ping"}))

    async def _handle_ws_message(
        self,
        msg: dict[str, Any],
        subscribe_time_ms: int,
    ) -> None:
        channel = msg.get("channel")
        data = msg.get("data")
        if channel in ("subscriptionResponse", "pong") or data is None:
            return

        if channel == "candle":
            items = data if isinstance(data, list) else [data]
            sealed: list[Candle1m] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                candle = parse_hl_candle(item)
                if candle is None:
                    continue
                self._health.record_event(Venue.HYPERLIQUID, "ws_public", _utc_now())
                prev = self._open_candles.get(candle.symbol)
                if prev is not None and candle.open_time_utc > prev.open_time_utc:
                    sealed.append(prev)
                    self._open_candles[candle.symbol] = candle
                elif prev is not None and candle.open_time_utc == prev.open_time_utc:
                    candle.is_complete = prev.is_complete and candle.is_complete
                    self._open_candles[candle.symbol] = candle
                elif prev is None:
                    self._open_candles[candle.symbol] = candle
            if sealed:
                await self._db.upsert_candles_1m(sealed)

        elif channel == "l2Book" and isinstance(data, dict):
            parsed = parse_hl_l2book(data)
            if parsed is not None:
                symbol, ev_time, bids, asks = parsed
                self._health.record_event(Venue.HYPERLIQUID, "ws_public", ev_time)
                if self._l2_writer is not None and symbol in self._full_l2_symbols:
                    ts_ms = int(data.get("time") or int(ev_time.timestamp() * 1000))
                    self._l2_writer.append(
                        L2EventRecord(
                            venue=Venue.HYPERLIQUID.value,
                            symbol=symbol,
                            event_type="snapshot",
                            event_time_ms=ts_ms,
                            ingested_time_ms=int(time.time() * 1000),
                            first_update_id=ts_ms,
                            final_update_id=ts_ms,
                            prev_final_update_id=0,
                            bids_json=json.dumps(bids, separators=(",", ":")),
                            asks_json=json.dumps(asks, separators=(",", ":")),
                        )
                    )
                done = self._book_agg.on_book_update(
                    Venue.HYPERLIQUID, symbol, ev_time, bids, asks, has_depth=True
                )
                if done:
                    await self._db.upsert_orderbook_summaries_1m(done)

        elif channel == "trades" and isinstance(data, list):
            trades = parse_hl_trades(data, min_time_ms=subscribe_time_ms)
            completed_flows = []
            for symbol, ev_time, side, px, sz in trades:
                self._health.record_event(Venue.HYPERLIQUID, "ws_public", ev_time)
                completed_flows.extend(
                    self._trade_agg.on_trade(Venue.HYPERLIQUID, symbol, ev_time, side, px, sz)
                )
            if completed_flows:
                await self._db.upsert_trade_flows_1m(completed_flows)

    async def run_rest_poller(
        self,
        session: aiohttp.ClientSession,
        stop_event: asyncio.Event,
    ) -> None:
        """Poll metaAndAssetCtxs every 1m and settled fundingHistory every 15m."""
        minute_counter = 0
        while not stop_event.is_set():
            try:
                await self._poll_once(
                    session,
                    sync_instruments=(minute_counter == 0),
                    fetch_settled_funding=(minute_counter % 15 == 0),
                )
                minute_counter += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("Hyperliquid REST poll error: %s", exc)

            now = _utc_now()
            sleep_sec = max(5.0, (62.0 - now.second - now.microsecond / 1_000_000.0))
            if sleep_sec > 62.0:
                sleep_sec -= 60.0
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=sleep_sec)
            except asyncio.TimeoutError:
                pass

    async def _poll_once(
        self,
        session: aiohttp.ClientSession,
        sync_instruments: bool,
        fetch_settled_funding: bool,
    ) -> None:
        now = _utc_now()
        current_minute = floor_minute_utc(now)

        async with session.post(
            self._info_url,
            json={"type": "metaAndAssetCtxs"},
            timeout=15,
        ) as resp:
            resp.raise_for_status()
            payload = await resp.json()

        inst_rows, contexts, fundings = parse_hl_asset_ctxs(payload, current_minute)
        if sync_instruments:
            await self._db.upsert_instruments(inst_rows)
            logger.info("Synced %d Hyperliquid instruments", len(inst_rows))

        await self._db.upsert_market_context_1m(contexts)

        if fetch_settled_funding:
            start_ms = int((now - timedelta(hours=4)).timestamp() * 1000)
            for asset in ALL_ASSETS:
                try:
                    async with session.post(
                        self._info_url,
                        json={
                            "type": "fundingHistory",
                            "coin": asset.hyperliquid_symbol,
                            "startTime": start_ms,
                        },
                        timeout=15,
                    ) as resp:
                        if resp.status == 200:
                            for item in await resp.json():
                                fundings.append(
                                    FundingRate(
                                        venue=Venue.HYPERLIQUID,
                                        symbol=asset.symbol,
                                        funding_time_utc=_ms_to_utc(item["time"]),
                                        is_settled=True,
                                        rate=float(item["fundingRate"]),
                                        funding_interval_hours=1,
                                    )
                                )
                except Exception as exc:
                    logger.warning("Hyperliquid fundingHistory failed for %s: %s", asset.symbol, exc)
                await asyncio.sleep(0.5)

        await self._db.upsert_funding_rates(fundings)

        # Flush any quiet coins whose 1m buckets have closed
        flushed_books = self._book_agg.flush_closed(now)
        if flushed_books:
            await self._db.upsert_orderbook_summaries_1m(flushed_books)

        flushed_flows = self._trade_agg.flush_closed(now)
        if flushed_flows:
            await self._db.upsert_trade_flows_1m(flushed_flows)

        sealed_candles = [
            c for sym, c in list(self._open_candles.items()) if c.open_time_utc < current_minute
        ]
        if sealed_candles:
            await self._db.upsert_candles_1m(sealed_candles)
            for c in sealed_candles:
                self._open_candles.pop(c.symbol, None)

        self._health.record_event(Venue.HYPERLIQUID, "rest_context_1m", _utc_now())

    async def shutdown_flush(self) -> None:
        """Flush all open in-memory buckets cleanly on process stop."""
        flushed_books = self._book_agg.flush_all()
        if flushed_books:
            await self._db.upsert_orderbook_summaries_1m(flushed_books)

        flushed_flows = self._trade_agg.flush_all()
        if flushed_flows:
            await self._db.upsert_trade_flows_1m(flushed_flows)

        if self._open_candles:
            partial = list(self._open_candles.values())
            for c in partial:
                c.is_complete = False
            await self._db.upsert_candles_1m(partial)
            self._open_candles.clear()