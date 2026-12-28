"""Unit tests for 1-minute stream aggregators and Telegram alert cooldowns."""

from datetime import datetime, timezone

import pytest

from orb.core.assets import Venue
from orb.data.aggregators import OrderbookMinuteAggregator, TradeFlowMinuteAggregator
from orb.monitoring.alerts import TelegramAlerter


def test_orderbook_aggregator_spread_depth_and_withdrawals() -> None:
    agg = OrderbookMinuteAggregator()
    t1 = datetime(2026, 12, 27, 12, 0, 5, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 27, 12, 0, 20, tzinfo=timezone.utc)
    t3 = datetime(2026, 12, 27, 12, 0, 45, tzinfo=timezone.utc)
    t_next = datetime(2026, 12, 27, 12, 1, 2, tzinfo=timezone.utc)

    # Tick 1: spread = (100.05 - 99.95) / 100.0 * 10000 = 10.0 bps; bid depth = 1000 USD
    assert agg.on_book_update(
        Venue.HYPERLIQUID,
        "SOL",
        t1,
        bids=[(99.95, 10.0), (99.00, 50.0)],  # 99.00 is outside 10 bps
        asks=[(100.05, 10.0)],
    ) == []

    # Tick 2: bid liquidity drops by 50% -> counts as 1 bid withdrawal; spread = 20 bps
    assert agg.on_book_update(
        Venue.HYPERLIQUID,
        "SOL",
        t2,
        bids=[(99.90, 5.0)],
        asks=[(100.10, 10.0)],
    ) == []

    # Tick 3: bid liquidity jumps back up 100% -> counts as 1 bid replenish; spread = 10 bps
    assert agg.on_book_update(
        Venue.HYPERLIQUID,
        "SOL",
        t3,
        bids=[(99.95, 10.0)],
        asks=[(100.05, 10.0)],
    ) == []

    # Next minute triggers sealing of 12:00 UTC bucket
    done = agg.on_book_update(
        Venue.HYPERLIQUID,
        "SOL",
        t_next,
        bids=[(99.95, 10.0)],
        asks=[(100.05, 10.0)],
    )
    assert len(done) == 1
    s = done[0]
    assert s.minute_utc == datetime(2026, 12, 27, 12, 0, 0, tzinfo=timezone.utc)
    assert s.update_count == 3
    assert s.spread_bps_min == pytest.approx(10.0)
    assert s.spread_bps_median == pytest.approx(10.0)
    assert s.spread_bps_max == pytest.approx(20.0)
    assert s.spread_bps_close == pytest.approx(10.0)
    assert s.bid_depth_10bps_median == pytest.approx(999.5)
    assert s.bid_withdrawal_count == 1
    assert s.bid_replenish_count == 1
    assert s.is_complete is True


def test_orderbook_disconnect_marks_incomplete() -> None:
    agg = OrderbookMinuteAggregator()
    t1 = datetime(2026, 12, 27, 12, 0, 10, tzinfo=timezone.utc)
    agg.on_book_update(Venue.BINANCE, "BTC", t1, bids=[(100000.0, 1.0)], asks=[(100001.0, 1.0)])
    agg.mark_disconnected(Venue.BINANCE)

    flushed = agg.flush_closed(datetime(2026, 12, 27, 12, 1, 0, tzinfo=timezone.utc))
    assert len(flushed) == 1
    assert flushed[0].is_complete is False


def test_trade_flow_aggregator_cvd_and_largest_trade() -> None:
    agg = TradeFlowMinuteAggregator()
    t1 = datetime(2026, 12, 27, 12, 0, 10, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 27, 12, 0, 30, tzinfo=timezone.utc)
    t_next = datetime(2026, 12, 27, 12, 1, 5, tzinfo=timezone.utc)

    assert agg.on_trade(Venue.HYPERLIQUID, "SOL", t1, "buy", 200.0, 10.0) == []   # +$2000
    assert agg.on_trade(Venue.HYPERLIQUID, "SOL", t2, "sell", 200.0, 3.0) == []   # -$600

    done = agg.on_trade(Venue.HYPERLIQUID, "SOL", t_next, "buy", 201.0, 1.0)
    assert len(done) == 1
    flow = done[0]
    assert flow.buy_volume_usd == pytest.approx(2000.0)
    assert flow.sell_volume_usd == pytest.approx(600.0)
    assert flow.cvd_delta_usd == pytest.approx(1400.0)
    assert flow.trade_count == 2
    assert flow.largest_trade_usd == pytest.approx(2000.0)
    assert flow.is_complete is True


@pytest.mark.asyncio
async def test_telegram_alerter_cooldown_and_recovery() -> None:
    now = [1000.0]
    sent: list[str] = []

    class FakeAlerter(TelegramAlerter):
        async def _post_telegram(self, text: str) -> bool:
            sent.append(text)
            return True

    alerter = FakeAlerter(
        bot_token="fake-token",
        chat_id="12345",
        cooldown_seconds=900,
        clock=lambda: now[0],
    )

    # First alert sends
    assert await alerter.send_alert("stale:binance", "Binance quiet") is True
    # Repeat within cooldown is suppressed
    now[0] += 60.0
    assert await alerter.send_alert("stale:binance", "Still quiet") is False
    # After cooldown expires, sends again
    now[0] += 900.0
    assert await alerter.send_alert("stale:binance", "Still quiet 2") is True
    # Recovery sends once and clears incident
    assert await alerter.send_recovery("stale:binance", "Back online") is True
    assert await alerter.send_recovery("stale:binance", "Duplicate recovery") is False
    assert len(sent) == 3