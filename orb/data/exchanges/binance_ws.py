"""Native Binance USD-M Futures live WebSocket and REST collector."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

import aiohttp
import websockets

from orb.core.assets import ALL_ASSETS, Venue, from_venue_symbol
from orb.core.config import Settings
from orb.core.schemas import (
    Candle1m,
    FundingRate,
    LiquidationEvent,
    MarkCandle1m,
    MarketContext1m,
    TradeFlow1m,
)
from orb.data.aggregators import OrderbookMinuteAggregator, floor_minute_utc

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


def parse_binance_kline(data: dict[str, Any]) -> tuple[Candle1m, TradeFlow1m] | None:
    """Parse a Binance Futures kline_1m message when the candle is closed."""
    k = data.get("k")
    if not isinstance(k, dict) or not k.get("x", False):
        return None

    raw_symbol = data.get("s") or k.get("s")
    if not raw_symbol:
        return None
    try:
        asset = from_venue_symbol(Venue.BINANCE, str(raw_symbol))
    except KeyError:
        return None

    open_time = _ms_to_utc(k["t"])
    vol_base = float(k["v"])
    vol_quote = float(k["q"])
    taker_buy_base = float(k["V"])
    taker_buy_quote = float(k["Q"])
    sell_quote = max(0.0, vol_quote - taker_buy_quote)
    trade_count = int(k["n"])

    candle = Candle1m(
        venue=Venue.BINANCE,
        symbol=asset.symbol,
        open_time_utc=open_time,
        open=float(k["o"]),
        high=float(k["h"]),
        low=float(k["l"]),
        close=float(k["c"]),
        volume_base=vol_base,
        volume_quote=vol_quote,
        taker_buy_base=taker_buy_base,
        taker_buy_quote=taker_buy_quote,
        trade_count=trade_count,
        is_complete=True,
    )
    flow = TradeFlow1m(
        venue=Venue.BINANCE,
        symbol=asset.symbol,
        minute_utc=open_time,
        buy_volume_usd=taker_buy_quote,
        sell_volume_usd=sell_quote,
        cvd_delta_usd=taker_buy_quote - sell_quote,
        trade_count=trade_count,
        largest_trade_usd=None,
        is_complete=True,
    )
    return candle, flow


def parse_binance_depth(
    data: dict[str, Any],
) -> tuple[str, datetime, list[tuple[float, float]], list[tuple[float, float]]] | None:
    """Parse a Binance Futures depth5 message into sorted (price, size) levels."""
    raw_symbol = data.get("s")
    if not raw_symbol:
        return None
    try:
        asset = from_venue_symbol(Venue.BINANCE, str(raw_symbol))
    except KeyError:
        return None

    raw_bids = data.get("b") or data.get("bids") or []
    raw_asks = data.get("a") or data.get("asks") or []
    bids = sorted(
        ((float(px), float(sz)) for px, sz in raw_bids if float(sz) > 0),
        key=lambda x: x[0],
        reverse=True,
    )
    asks = sorted(
        ((float(px), float(sz)) for px, sz in raw_asks if float(sz) > 0),
        key=lambda x: x[0],
    )
    if not bids or not asks:
        return None

    ts_ms = data.get("E") or data.get("T")
    event_time = _ms_to_utc(ts_ms) if ts_ms is not None else _utc_now()
    return asset.symbol, event_time, bids, asks


def parse_binance_liquidation(data: dict[str, Any]) -> LiquidationEvent | None:
    """Parse a Binance Futures !forceOrder@arr liquidation event for tracked coins."""
    order = data.get("o")
    if not isinstance(order, dict):
        return None

    raw_symbol = order.get("s")
    if not raw_symbol:
        return None
    try:
        asset = from_venue_symbol(Venue.BINANCE, str(raw_symbol))
    except KeyError:
        return None

    raw_side = str(order.get("S", "")).upper()
    if raw_side not in ("BUY", "SELL"):
        return None
    side: Literal["buy", "sell"] = "buy" if raw_side == "BUY" else "sell"

    price = float(order.get("ap") or order.get("p") or 0.0)
    qty = float(order.get("z") or order.get("l") or order.get("q") or 0.0)
    if price <= 0 or qty <= 0:
        return None

    ts_ms = order.get("T") or data.get("E")
    event_time = _ms_to_utc(ts_ms) if ts_ms is not None else _utc_now()

    return LiquidationEvent(
        venue=Venue.BINANCE,
        symbol=asset.symbol,
        event_time_utc=event_time,
        side=side,
        price=price,
        qty_base=qty,
        notional_usd=price * qty,
        is_throttled=True,
    )


def parse_binance_mark_kline(symbol: str, row: list[Any]) -> MarkCandle1m:
    """Parse one row from GET /fapi/v1/markPriceKlines."""
    return MarkCandle1m(
        venue=Venue.BINANCE,
        symbol=symbol,
        open_time_utc=_ms_to_utc(row[0]),
        open=float(row[1]),
        high=float(row[2]),
        low=float(row[3]),
        close=float(row[4]),
        is_complete=True,
    )


# ----------------------------------------------------------------------
# Live Collector
# ----------------------------------------------------------------------


class BinanceCollector:
    """Streams live Binance Futures data and polls 1-minute derivatives context."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        health: StreamHealthTracker,
    ) -> None:
        self._settings = settings
        self._db = db
        self._health = health
        self._book_agg = OrderbookMinuteAggregator()
        self._funding_intervals: dict[str, int] = {a.symbol: 8 for a in ALL_ASSETS}
        self._rest_base = settings.binance_futures_rest_url.rstrip("/")
        self._ws_base = settings.binance_futures_ws_url.rstrip("/")

    def _build_public_ws_url(self) -> str:
        # Post-April 2026 Binance split: depth streams live under /public/stream
        streams = [f"{a.binance_symbol.lower()}@depth5@500ms" for a in ALL_ASSETS]
        return f"{self._ws_base}/public/stream?streams={'/'.join(streams)}"

    def _build_market_ws_url(self) -> str:
        # Post-April 2026 Binance split: klines and liquidations live under /market/stream
        streams = ["!forceOrder@arr"] + [
            f"{a.binance_symbol.lower()}@kline_1m" for a in ALL_ASSETS
        ]
        return f"{self._ws_base}/market/stream?streams={'/'.join(streams)}"

    async def sync_instruments(self, session: aiohttp.ClientSession) -> None:
        """Load contract specs and funding intervals from Binance REST."""
        async with session.get(f"{self._rest_base}/fapi/v1/exchangeInfo", timeout=15) as resp:
            resp.raise_for_status()
            info = await resp.json()

        # Optional per-symbol custom funding intervals (symbols absent default to 8h)
        try:
            async with session.get(f"{self._rest_base}/fapi/v1/fundingInfo", timeout=15) as resp:
                if resp.status == 200:
                    for item in await resp.json():
                        try:
                            asset = from_venue_symbol(Venue.BINANCE, item["symbol"])
                            hours = int(item.get("fundingIntervalHours", 8))
                            if hours > 0:
                                self._funding_intervals[asset.symbol] = hours
                        except (KeyError, ValueError):
                            continue
        except Exception as exc:
            logger.warning("Binance /fapi/v1/fundingInfo check failed (using 8h default): %s", exc)

        by_sym = {s["symbol"]: s for s in info.get("symbols", [])}
        rows: list[tuple[Any, ...]] = []
        for asset in ALL_ASSETS:
            spec = by_sym.get(asset.binance_symbol)
            if not spec:
                continue
            tick_size = None
            lot_size = None
            for flt in spec.get("filters", []):
                if flt.get("filterType") == "PRICE_FILTER":
                    tick_size = float(flt["tickSize"])
                elif flt.get("filterType") == "LOT_SIZE":
                    lot_size = float(flt["stepSize"])
            rows.append(
                (
                    Venue.BINANCE.value,
                    asset.symbol,
                    asset.binance_symbol,
                    asset.tier.value,
                    spec.get("quoteAsset", "USDT"),
                    tick_size,
                    lot_size,
                    1.0,
                    spec.get("status") == "TRADING",
                )
            )
        await self._db.upsert_instruments(rows)
        logger.info("Synced %d Binance Futures instruments", len(rows))

    async def run_ws(self, stop_event: asyncio.Event) -> None:
        """Run Binance /public (depth5) and /market (kline_1m + forceOrder) streams."""
        await asyncio.gather(
            self._run_stream_loop(
                self._build_public_ws_url(),
                stream_label="ws_public",
                stop_event=stop_event,
                mark_book_on_drop=True,
            ),
            self._run_stream_loop(
                self._build_market_ws_url(),
                stream_label="ws_market",
                stop_event=stop_event,
                mark_book_on_drop=False,
            ),
        )

    async def _run_stream_loop(
        self,
        url: str,
        stream_label: str,
        stop_event: asyncio.Event,
        mark_book_on_drop: bool,
    ) -> None:
        backoff = 2.0
        while not stop_event.is_set():
            try:
                async with websockets.connect(
                    url,
                    ping_interval=20,
                    ping_timeout=20,
                    open_timeout=20,
                    close_timeout=10,
                    max_queue=2048,
                ) as ws:
                    logger.info("Connected to Binance Futures WebSocket (%s)", stream_label)
                    backoff = 2.0
                    last_data_mono = time.monotonic()

                    while not stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except asyncio.TimeoutError:
                            if (time.monotonic() - last_data_mono) > 45.0:
                                raise TimeoutError(
                                    f"Binance {stream_label} silent for >45s — forcing reconnect"
                                )
                            continue

                        last_data_mono = time.monotonic()
                        msg = json.loads(raw)
                        stream = str(msg.get("stream", ""))
                        data = msg.get("data")
                        if not isinstance(data, dict):
                            continue

                        await self._handle_ws_message(stream_label, stream, data)

            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if mark_book_on_drop:
                    self._book_agg.mark_disconnected(Venue.BINANCE)
                self._health.record_reconnect(Venue.BINANCE, stream_label)
                logger.warning(
                    "Binance %s disconnected (%s). Reconnecting in %.0fs...",
                    stream_label,
                    exc,
                    backoff,
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, 60.0)

    async def _handle_ws_message(
        self,
        stream_label: str,
        stream: str,
        data: dict[str, Any],
    ) -> None:
        now = _utc_now()
        event_ms = data.get("E")
        event_time = _ms_to_utc(event_ms) if event_ms is not None else now
        self._health.record_event(Venue.BINANCE, stream_label, event_time)

        if "@kline_1m" in stream:
            parsed = parse_binance_kline(data)
            if parsed is not None:
                candle, flow = parsed
                await self._db.upsert_candles_1m([candle])
                await self._db.upsert_trade_flows_1m([flow])
        elif "@depth5" in stream:
            parsed_depth = parse_binance_depth(data)
            if parsed_depth is not None:
                symbol, ev_time, bids, asks = parsed_depth
                done = self._book_agg.on_book_update(
                    Venue.BINANCE, symbol, ev_time, bids, asks, has_depth=True
                )
                if done:
                    await self._db.upsert_orderbook_summaries_1m(done)
        elif "forceOrder" in stream:
            liq = parse_binance_liquidation(data)
            if liq is not None:
                await self._db.insert_liquidations([liq])

    async def run_rest_poller(
        self,
        session: aiohttp.ClientSession,
        stop_event: asyncio.Event,
    ) -> None:
        """Poll 1-minute mark candles, OI, mark/index, and funding rates."""
        minute_counter = 0
        while not stop_event.is_set():
            try:
                await self._poll_once(session, fetch_settled_funding=(minute_counter % 10 == 0))
                minute_counter += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error("Binance REST poll error: %s", exc)

            # Align next poll near :05 past the next UTC minute so 1m mark candles are closed
            now = _utc_now()
            sleep_sec = max(5.0, (65.0 - now.second - now.microsecond / 1_000_000.0))
            if sleep_sec > 65.0:
                sleep_sec -= 60.0
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=sleep_sec)
            except asyncio.TimeoutError:
                pass

    async def _poll_once(
        self,
        session: aiohttp.ClientSession,
        fetch_settled_funding: bool,
    ) -> None:
        now = _utc_now()
        current_minute = floor_minute_utc(now)

        # 1. All-symbol mark price, index price & predicted funding in 1 call (weight 10)
        async with session.get(f"{self._rest_base}/fapi/v1/premiumIndex", timeout=15) as resp:
            resp.raise_for_status()
            premium_list = await resp.json()
        premium_by_sym = {item["symbol"]: item for item in premium_list}

        contexts: list[MarketContext1m] = []
        funding_rows: list[FundingRate] = []
        mark_candles: list[MarkCandle1m] = []

        for asset in ALL_ASSETS:
            prem = premium_by_sym.get(asset.binance_symbol)
            mark_px = float(prem["markPrice"]) if prem and prem.get("markPrice") else None
            index_px = float(prem["indexPrice"]) if prem and prem.get("indexPrice") else None
            pred_fund = (
                float(prem["lastFundingRate"])
                if prem and prem.get("lastFundingRate") is not None
                else None
            )
            basis_bps = (
                ((mark_px - index_px) / index_px) * 10_000.0
                if mark_px and index_px and index_px > 0
                else None
            )

            # 2. Current Open Interest (weight 1 per coin)
            oi_base: float | None = None
            oi_usd: float | None = None
            is_complete = True
            try:
                async with session.get(
                    f"{self._rest_base}/fapi/v1/openInterest",
                    params={"symbol": asset.binance_symbol},
                    timeout=10,
                ) as resp:
                    if resp.status == 200:
                        oi_data = await resp.json()
                        oi_base = float(oi_data["openInterest"])
                        if mark_px is not None:
                            oi_usd = oi_base * mark_px
                    else:
                        is_complete = False
            except Exception:
                is_complete = False

            contexts.append(
                MarketContext1m(
                    venue=Venue.BINANCE,
                    symbol=asset.symbol,
                    minute_utc=current_minute,
                    mark_price=mark_px,
                    index_price=index_px,
                    oracle_price=None,
                    open_interest_base=oi_base,
                    open_interest_usd=oi_usd,
                    predicted_funding_rate=pred_fund,
                    basis_bps=basis_bps,
                    is_complete=is_complete,
                )
            )

            if pred_fund is not None and prem and prem.get("nextFundingTime"):
                funding_rows.append(
                    FundingRate(
                        venue=Venue.BINANCE,
                        symbol=asset.symbol,
                        funding_time_utc=_ms_to_utc(prem["nextFundingTime"]),
                        is_settled=False,
                        rate=pred_fund,
                        funding_interval_hours=self._funding_intervals[asset.symbol],
                    )
                )

            # 3. Closed 1-minute mark-price candles (weight 1 per coin)
            try:
                async with session.get(
                    f"{self._rest_base}/fapi/v1/markPriceKlines",
                    params={"symbol": asset.binance_symbol, "interval": "1m", "limit": 3},
                    timeout=10,
                ) as resp:
                    if resp.status == 200:
                        for row in await resp.json():
                            open_dt = _ms_to_utc(row[0])
                            if open_dt < current_minute:
                                mark_candles.append(parse_binance_mark_kline(asset.symbol, row))
            except Exception as exc:
                logger.warning("Binance markPriceKlines failed for %s: %s", asset.symbol, exc)

            # 4. Settled funding history every 10 minutes
            if fetch_settled_funding:
                try:
                    async with session.get(
                        f"{self._rest_base}/fapi/v1/fundingRate",
                        params={"symbol": asset.binance_symbol, "limit": 3},
                        timeout=10,
                    ) as resp:
                        if resp.status == 200:
                            for item in await resp.json():
                                funding_rows.append(
                                    FundingRate(
                                        venue=Venue.BINANCE,
                                        symbol=asset.symbol,
                                        funding_time_utc=_ms_to_utc(item["fundingTime"]),
                                        is_settled=True,
                                        rate=float(item["fundingRate"]),
                                        funding_interval_hours=self._funding_intervals[
                                            asset.symbol
                                        ],
                                    )
                                )
                except Exception as exc:
                    logger.warning("Binance fundingRate failed for %s: %s", asset.symbol, exc)

        await self._db.upsert_market_context_1m(contexts)
        await self._db.upsert_mark_candles_1m(mark_candles)
        await self._db.upsert_funding_rates(funding_rows)

        flushed_books = self._book_agg.flush_closed(now)
        if flushed_books:
            await self._db.upsert_orderbook_summaries_1m(flushed_books)

        self._health.record_event(Venue.BINANCE, "rest_context_1m", _utc_now())

    async def shutdown_flush(self) -> None:
        """Flush open order-book buckets cleanly on process stop."""
        flushed = self._book_agg.flush_all()
        if flushed:
            await self._db.upsert_orderbook_summaries_1m(flushed)