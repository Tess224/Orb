"""Continuous stream-computed 1-minute aggregators for order books and trades.

Computes minute summaries from every incoming WebSocket update (never from a
single snapshot) so transient spread spikes, liquidity withdrawals, and
replenishments are preserved. Any minute interrupted by a disconnect or
shutdown is explicitly marked is_complete=False.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import median
from typing import Literal, Sequence

from orb.core.assets import Venue
from orb.core.schemas import OrderbookSummary1m, TradeFlow1m

# Relative drop/jump in depth between consecutive ticks counted as withdrawal/replenish
_LIQUIDITY_CHANGE_THRESHOLD = 0.25


def floor_minute_utc(ts: datetime) -> datetime:
    """Floor a timezone-aware timestamp to the start of its UTC minute."""
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("Timestamp must include timezone info (UTC).")
    utc = ts.astimezone(timezone.utc)
    return utc.replace(second=0, microsecond=0)


@dataclass
class _BookBucket:
    venue: Venue
    symbol: str
    minute_utc: datetime
    spreads_bps: list[float] = field(default_factory=list)
    best_bid_sizes: list[float] = field(default_factory=list)
    best_ask_sizes: list[float] = field(default_factory=list)
    bid_depths_10bps: list[float] = field(default_factory=list)
    ask_depths_10bps: list[float] = field(default_factory=list)
    last_bid_liq: float | None = None
    last_ask_liq: float | None = None
    bid_withdrawals: int = 0
    ask_withdrawals: int = 0
    bid_replenishes: int = 0
    ask_replenishes: int = 0
    update_count: int = 0
    is_complete: bool = True

    def to_schema(self) -> OrderbookSummary1m:
        return OrderbookSummary1m(
            venue=self.venue,
            symbol=self.symbol,
            minute_utc=self.minute_utc,
            spread_bps_min=min(self.spreads_bps) if self.spreads_bps else None,
            spread_bps_median=median(self.spreads_bps) if self.spreads_bps else None,
            spread_bps_max=max(self.spreads_bps) if self.spreads_bps else None,
            spread_bps_close=self.spreads_bps[-1] if self.spreads_bps else None,
            best_bid_size_median=(
                median(self.best_bid_sizes) if self.best_bid_sizes else None
            ),
            best_ask_size_median=(
                median(self.best_ask_sizes) if self.best_ask_sizes else None
            ),
            bid_depth_10bps_median=(
                median(self.bid_depths_10bps) if self.bid_depths_10bps else None
            ),
            ask_depth_10bps_median=(
                median(self.ask_depths_10bps) if self.ask_depths_10bps else None
            ),
            bid_withdrawal_count=self.bid_withdrawals,
            ask_withdrawal_count=self.ask_withdrawals,
            bid_replenish_count=self.bid_replenishes,
            ask_replenish_count=self.ask_replenishes,
            update_count=self.update_count,
            is_complete=self.is_complete,
        )


class OrderbookMinuteAggregator:
    """Aggregates live order-book ticks into 1-minute OrderbookSummary1m records."""

    def __init__(self) -> None:
        self._buckets: dict[tuple[Venue, str], _BookBucket] = {}

    def on_book_update(
        self,
        venue: Venue,
        symbol: str,
        event_time_utc: datetime,
        bids: Sequence[tuple[float, float]],
        asks: Sequence[tuple[float, float]],
        has_depth: bool = True,
    ) -> list[OrderbookSummary1m]:
        """Process one book tick and return any newly completed minute summaries."""
        if not bids or not asks:
            return []

        best_bid_px, best_bid_sz = bids[0]
        best_ask_px, best_ask_sz = asks[0]
        if best_bid_px <= 0 or best_ask_px <= 0 or best_ask_px < best_bid_px:
            return []

        minute = floor_minute_utc(event_time_utc)
        key = (venue, symbol)
        completed: list[OrderbookSummary1m] = []

        bucket = self._buckets.get(key)
        if bucket is not None and minute > bucket.minute_utc:
            completed.append(bucket.to_schema())
            bucket = None
        elif bucket is not None and minute < bucket.minute_utc:
            # Ignore out-of-order stale ticks from an already sealed minute
            return []

        if bucket is None:
            bucket = _BookBucket(venue=venue, symbol=symbol, minute_utc=minute)
            self._buckets[key] = bucket

        mid = (best_bid_px + best_ask_px) / 2.0
        spread_bps = ((best_ask_px - best_bid_px) / mid) * 10_000.0
        bucket.spreads_bps.append(spread_bps)
        bucket.best_bid_sizes.append(best_bid_sz)
        bucket.best_ask_sizes.append(best_ask_sz)
        bucket.update_count += 1

        # Compute USD notional depth within 10 bps of mid when multi-level book is present
        bid_liq = best_bid_px * best_bid_sz
        ask_liq = best_ask_px * best_ask_sz
        if has_depth:
            bid_cutoff = mid * (1.0 - 0.001)
            ask_cutoff = mid * (1.0 + 0.001)
            bid_depth = sum(px * sz for px, sz in bids if px >= bid_cutoff)
            ask_depth = sum(px * sz for px, sz in asks if px <= ask_cutoff)
            bucket.bid_depths_10bps.append(bid_depth)
            bucket.ask_depths_10bps.append(ask_depth)
            bid_liq = bid_depth
            ask_liq = ask_depth

        # Track significant liquidity withdrawals and replenishments
        if bucket.last_bid_liq is not None and bucket.last_bid_liq > 0:
            rel = (bid_liq - bucket.last_bid_liq) / bucket.last_bid_liq
            if rel <= -_LIQUIDITY_CHANGE_THRESHOLD:
                bucket.bid_withdrawals += 1
            elif rel >= _LIQUIDITY_CHANGE_THRESHOLD:
                bucket.bid_replenishes += 1

        if bucket.last_ask_liq is not None and bucket.last_ask_liq > 0:
            rel = (ask_liq - bucket.last_ask_liq) / bucket.last_ask_liq
            if rel <= -_LIQUIDITY_CHANGE_THRESHOLD:
                bucket.ask_withdrawals += 1
            elif rel >= _LIQUIDITY_CHANGE_THRESHOLD:
                bucket.ask_replenishes += 1

        bucket.last_bid_liq = bid_liq
        bucket.last_ask_liq = ask_liq
        return completed

    def mark_disconnected(self, venue: Venue, symbol: str | None = None) -> None:
        """Mark active minute bucket(s) as incomplete after a feed drop."""
        for (v, sym), bucket in self._buckets.items():
            if v is venue and (symbol is None or sym == symbol):
                bucket.is_complete = False

    def flush_closed(self, now_utc: datetime) -> list[OrderbookSummary1m]:
        """Flush any active bucket whose UTC minute has already ended."""
        current_minute = floor_minute_utc(now_utc)
        flushed: list[OrderbookSummary1m] = []
        done_keys = [
            key for key, b in self._buckets.items() if b.minute_utc < current_minute
        ]
        for key in done_keys:
            flushed.append(self._buckets.pop(key).to_schema())
        return flushed

    def flush_all(self) -> list[OrderbookSummary1m]:
        """Flush all open buckets on shutdown (marking partial minutes incomplete)."""
        flushed: list[OrderbookSummary1m] = []
        for bucket in self._buckets.values():
            bucket.is_complete = False
            flushed.append(bucket.to_schema())
        self._buckets.clear()
        return flushed


@dataclass
class _TradeBucket:
    venue: Venue
    symbol: str
    minute_utc: datetime
    buy_volume_usd: float = 0.0
    sell_volume_usd: float = 0.0
    trade_count: int = 0
    largest_trade_usd: float = 0.0
    is_complete: bool = True

    def to_schema(self) -> TradeFlow1m:
        return TradeFlow1m(
            venue=self.venue,
            symbol=self.symbol,
            minute_utc=self.minute_utc,
            buy_volume_usd=self.buy_volume_usd,
            sell_volume_usd=self.sell_volume_usd,
            cvd_delta_usd=self.buy_volume_usd - self.sell_volume_usd,
            trade_count=self.trade_count,
            largest_trade_usd=self.largest_trade_usd if self.trade_count > 0 else None,
            is_complete=self.is_complete,
        )


class TradeFlowMinuteAggregator:
    """Aggregates live trade prints into 1-minute TradeFlow1m (CVD) records."""

    def __init__(self) -> None:
        self._buckets: dict[tuple[Venue, str], _TradeBucket] = {}

    def on_trade(
        self,
        venue: Venue,
        symbol: str,
        event_time_utc: datetime,
        side: Literal["buy", "sell"],
        price: float,
        qty_base: float,
    ) -> list[TradeFlow1m]:
        """Process one trade print and return any newly completed minute records."""
        if price <= 0 or qty_base <= 0:
            return []

        minute = floor_minute_utc(event_time_utc)
        key = (venue, symbol)
        completed: list[TradeFlow1m] = []

        bucket = self._buckets.get(key)
        if bucket is not None and minute > bucket.minute_utc:
            completed.append(bucket.to_schema())
            bucket = None
        elif bucket is not None and minute < bucket.minute_utc:
            return []

        if bucket is None:
            bucket = _TradeBucket(venue=venue, symbol=symbol, minute_utc=minute)
            self._buckets[key] = bucket

        notional = price * qty_base
        if side == "buy":
            bucket.buy_volume_usd += notional
        else:
            bucket.sell_volume_usd += notional

        bucket.trade_count += 1
        if notional > bucket.largest_trade_usd:
            bucket.largest_trade_usd = notional
        return completed

    def mark_disconnected(self, venue: Venue, symbol: str | None = None) -> None:
        """Mark active minute bucket(s) as incomplete after a feed drop."""
        for (v, sym), bucket in self._buckets.items():
            if v is venue and (symbol is None or sym == symbol):
                bucket.is_complete = False

    def flush_closed(self, now_utc: datetime) -> list[TradeFlow1m]:
        """Flush any active bucket whose UTC minute has already ended."""
        current_minute = floor_minute_utc(now_utc)
        flushed: list[TradeFlow1m] = []
        done_keys = [
            key for key, b in self._buckets.items() if b.minute_utc < current_minute
        ]
        for key in done_keys:
            flushed.append(self._buckets.pop(key).to_schema())
        return flushed

    def flush_all(self) -> list[TradeFlow1m]:
        """Flush all open buckets on shutdown (marking partial minutes incomplete)."""
        flushed: list[TradeFlow1m] = []
        for bucket in self._buckets.values():
            bucket.is_complete = False
            flushed.append(bucket.to_schema())
        self._buckets.clear()
        return flushed