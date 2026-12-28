"""Async PostgreSQL storage layer using asyncpg.

All writes use parameterized SQL and ON CONFLICT upserts (for keyed market
tables) so restarts or reconnects are idempotent and never create duplicates.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import asyncpg

from orb.core.schemas import (
    Candle1m,
    FundingRate,
    LiquidationEvent,
    MarkCandle1m,
    MarketContext1m,
    OrderbookSummary1m,
    RecorderHealth,
    TradeFlow1m,
)

logger = logging.getLogger(__name__)


class Database:
    """Managed asyncpg connection pool for ORB V1."""

    def __init__(self, dsn: str, min_size: int = 2, max_size: int = 10) -> None:
        self._dsn = dsn
        self._min_size = min_size
        self._max_size = max_size
        self._pool: asyncpg.Pool | None = None

    async def connect(self) -> None:
        """Open the PostgreSQL connection pool."""
        if self._pool is not None:
            return
        self._pool = await asyncpg.create_pool(
            dsn=self._dsn,
            min_size=self._min_size,
            max_size=self._max_size,
            command_timeout=30.0,
        )
        logger.info("Connected to PostgreSQL pool (min=%d, max=%d)", self._min_size, self._max_size)

    async def close(self) -> None:
        """Gracefully close the PostgreSQL connection pool."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("Closed PostgreSQL pool")

    @property
    def pool(self) -> asyncpg.Pool:
        if self._pool is None:
            raise RuntimeError("Database.connect() must be called before querying.")
        return self._pool

    async def upsert_instruments(self, rows: Sequence[tuple[Any, ...]]) -> None:
        """Upsert canonical instrument metadata rows."""
        if not rows:
            return
        sql = """
            INSERT INTO instruments (
                venue, symbol, venue_symbol, tier, quote_asset,
                tick_size, lot_size, contract_multiplier, is_active, updated_at_utc
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, NOW())
            ON CONFLICT (venue, symbol) DO UPDATE SET
                venue_symbol = EXCLUDED.venue_symbol,
                tier = EXCLUDED.tier,
                quote_asset = EXCLUDED.quote_asset,
                tick_size = EXCLUDED.tick_size,
                lot_size = EXCLUDED.lot_size,
                contract_multiplier = EXCLUDED.contract_multiplier,
                is_active = EXCLUDED.is_active,
                updated_at_utc = NOW()
        """
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def upsert_candles_1m(self, records: Sequence[Candle1m]) -> None:
        if not records:
            return
        sql = """
            INSERT INTO candles_1m (
                venue, symbol, open_time_utc, open, high, low, close,
                volume_base, volume_quote, taker_buy_base, taker_buy_quote,
                trade_count, is_complete, ingested_at_utc
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14)
            ON CONFLICT (venue, symbol, open_time_utc) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume_base = EXCLUDED.volume_base,
                volume_quote = EXCLUDED.volume_quote,
                taker_buy_base = EXCLUDED.taker_buy_base,
                taker_buy_quote = EXCLUDED.taker_buy_quote,
                trade_count = EXCLUDED.trade_count,
                is_complete = EXCLUDED.is_complete,
                ingested_at_utc = EXCLUDED.ingested_at_utc
        """
        rows = [
            (
                r.venue.value,
                r.symbol,
                r.open_time_utc,
                r.open,
                r.high,
                r.low,
                r.close,
                r.volume_base,
                r.volume_quote,
                r.taker_buy_base,
                r.taker_buy_quote,
                r.trade_count,
                r.is_complete,
                r.ingested_at_utc,
            )
            for r in records
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def upsert_mark_candles_1m(self, records: Sequence[MarkCandle1m]) -> None:
        if not records:
            return
        sql = """
            INSERT INTO mark_candles_1m (
                venue, symbol, open_time_utc, open, high, low, close,
                is_complete, ingested_at_utc
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            ON CONFLICT (venue, symbol, open_time_utc) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                is_complete = EXCLUDED.is_complete,
                ingested_at_utc = EXCLUDED.ingested_at_utc
        """
        rows = [
            (
                r.venue.value,
                r.symbol,
                r.open_time_utc,
                r.open,
                r.high,
                r.low,
                r.close,
                r.is_complete,
                r.ingested_at_utc,
            )
            for r in records
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def upsert_candles_1h_backfill(
        self,
        rows: Sequence[tuple[str, str, datetime, float, float, float, float, float, float]],
    ) -> None:
        """Upsert 1-hour historical backfill candles (e.g. Hyperliquid 5,000 candles)."""
        if not rows:
            return
        sql = """
            INSERT INTO candles_1h_backfill (
                venue, symbol, open_time_utc, open, high, low, close,
                volume_base, volume_quote, ingested_at_utc
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, NOW())
            ON CONFLICT (venue, symbol, open_time_utc) DO UPDATE SET
                open = EXCLUDED.open,
                high = EXCLUDED.high,
                low = EXCLUDED.low,
                close = EXCLUDED.close,
                volume_base = EXCLUDED.volume_base,
                volume_quote = EXCLUDED.volume_quote,
                ingested_at_utc = NOW()
        """
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def upsert_funding_rates(self, records: Sequence[FundingRate]) -> None:
        if not records:
            return
        sql = """
            INSERT INTO funding_rates (
                venue, symbol, funding_time_utc, is_settled,
                rate, funding_interval_hours, ingested_at_utc
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (venue, symbol, funding_time_utc, is_settled) DO UPDATE SET
                rate = EXCLUDED.rate,
                funding_interval_hours = EXCLUDED.funding_interval_hours,
                ingested_at_utc = EXCLUDED.ingested_at_utc
        """
        rows = [
            (
                r.venue.value,
                r.symbol,
                r.funding_time_utc,
                r.is_settled,
                r.rate,
                r.funding_interval_hours,
                r.ingested_at_utc,
            )
            for r in records
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def upsert_market_context_1m(self, records: Sequence[MarketContext1m]) -> None:
        if not records:
            return
        sql = """
            INSERT INTO market_context_1m (
                venue, symbol, minute_utc, mark_price, index_price, oracle_price,
                open_interest_base, open_interest_usd, predicted_funding_rate,
                basis_bps, is_complete, ingested_at_utc
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
            ON CONFLICT (venue, symbol, minute_utc) DO UPDATE SET
                mark_price = COALESCE(EXCLUDED.mark_price, market_context_1m.mark_price),
                index_price = COALESCE(EXCLUDED.index_price, market_context_1m.index_price),
                oracle_price = COALESCE(EXCLUDED.oracle_price, market_context_1m.oracle_price),
                open_interest_base = COALESCE(EXCLUDED.open_interest_base, market_context_1m.open_interest_base),
                open_interest_usd = COALESCE(EXCLUDED.open_interest_usd, market_context_1m.open_interest_usd),
                predicted_funding_rate = COALESCE(EXCLUDED.predicted_funding_rate, market_context_1m.predicted_funding_rate),
                basis_bps = COALESCE(EXCLUDED.basis_bps, market_context_1m.basis_bps),
                is_complete = market_context_1m.is_complete AND EXCLUDED.is_complete,
                ingested_at_utc = EXCLUDED.ingested_at_utc
        """
        rows = [
            (
                r.venue.value,
                r.symbol,
                r.minute_utc,
                r.mark_price,
                r.index_price,
                r.oracle_price,
                r.open_interest_base,
                r.open_interest_usd,
                r.predicted_funding_rate,
                r.basis_bps,
                r.is_complete,
                r.ingested_at_utc,
            )
            for r in records
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def upsert_orderbook_summaries_1m(
        self, records: Sequence[OrderbookSummary1m]
    ) -> None:
        if not records:
            return
        sql = """
            INSERT INTO orderbook_summary_1m (
                venue, symbol, minute_utc,
                spread_bps_min, spread_bps_median, spread_bps_max, spread_bps_close,
                best_bid_size_median, best_ask_size_median,
                bid_depth_10bps_median, ask_depth_10bps_median,
                bid_withdrawal_count, ask_withdrawal_count,
                bid_replenish_count, ask_replenish_count,
                update_count, is_complete, ingested_at_utc
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                $11, $12, $13, $14, $15, $16, $17, $18
            )
            ON CONFLICT (venue, symbol, minute_utc) DO UPDATE SET
                spread_bps_min = EXCLUDED.spread_bps_min,
                spread_bps_median = EXCLUDED.spread_bps_median,
                spread_bps_max = EXCLUDED.spread_bps_max,
                spread_bps_close = EXCLUDED.spread_bps_close,
                best_bid_size_median = EXCLUDED.best_bid_size_median,
                best_ask_size_median = EXCLUDED.best_ask_size_median,
                bid_depth_10bps_median = EXCLUDED.bid_depth_10bps_median,
                ask_depth_10bps_median = EXCLUDED.ask_depth_10bps_median,
                bid_withdrawal_count = EXCLUDED.bid_withdrawal_count,
                ask_withdrawal_count = EXCLUDED.ask_withdrawal_count,
                bid_replenish_count = EXCLUDED.bid_replenish_count,
                ask_replenish_count = EXCLUDED.ask_replenish_count,
                update_count = EXCLUDED.update_count,
                is_complete = EXCLUDED.is_complete,
                ingested_at_utc = EXCLUDED.ingested_at_utc
        """
        rows = [
            (
                r.venue.value,
                r.symbol,
                r.minute_utc,
                r.spread_bps_min,
                r.spread_bps_median,
                r.spread_bps_max,
                r.spread_bps_close,
                r.best_bid_size_median,
                r.best_ask_size_median,
                r.bid_depth_10bps_median,
                r.ask_depth_10bps_median,
                r.bid_withdrawal_count,
                r.ask_withdrawal_count,
                r.bid_replenish_count,
                r.ask_replenish_count,
                r.update_count,
                r.is_complete,
                r.ingested_at_utc,
            )
            for r in records
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def upsert_trade_flows_1m(self, records: Sequence[TradeFlow1m]) -> None:
        if not records:
            return
        sql = """
            INSERT INTO trade_flow_1m (
                venue, symbol, minute_utc, buy_volume_usd, sell_volume_usd,
                cvd_delta_usd, trade_count, largest_trade_usd, is_complete, ingested_at_utc
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            ON CONFLICT (venue, symbol, minute_utc) DO UPDATE SET
                buy_volume_usd = EXCLUDED.buy_volume_usd,
                sell_volume_usd = EXCLUDED.sell_volume_usd,
                cvd_delta_usd = EXCLUDED.cvd_delta_usd,
                trade_count = EXCLUDED.trade_count,
                largest_trade_usd = EXCLUDED.largest_trade_usd,
                is_complete = EXCLUDED.is_complete,
                ingested_at_utc = EXCLUDED.ingested_at_utc
        """
        rows = [
            (
                r.venue.value,
                r.symbol,
                r.minute_utc,
                r.buy_volume_usd,
                r.sell_volume_usd,
                r.cvd_delta_usd,
                r.trade_count,
                r.largest_trade_usd,
                r.is_complete,
                r.ingested_at_utc,
            )
            for r in records
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def insert_liquidations(self, records: Sequence[LiquidationEvent]) -> None:
        if not records:
            return
        sql = """
            INSERT INTO liquidations (
                venue, symbol, event_time_utc, side, price,
                qty_base, notional_usd, is_throttled, ingested_at_utc
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
        """
        rows = [
            (
                r.venue.value,
                r.symbol,
                r.event_time_utc,
                r.side,
                r.price,
                r.qty_base,
                r.notional_usd,
                r.is_throttled,
                r.ingested_at_utc,
            )
            for r in records
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)

    async def insert_recorder_health(self, records: Sequence[RecorderHealth]) -> None:
        if not records:
            return
        sql = """
            INSERT INTO recorder_health (
                venue, stream_name, checked_at_utc, last_event_utc,
                ingestion_lag_ms, dropped_events, reconnect_count, status
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
        """
        rows = [
            (
                r.venue.value,
                r.stream_name,
                r.checked_at_utc,
                r.last_event_utc,
                r.ingestion_lag_ms,
                r.dropped_events,
                r.reconnect_count,
                r.status,
            )
            for r in records
        ]
        async with self.pool.acquire() as conn:
            await conn.executemany(sql, rows)