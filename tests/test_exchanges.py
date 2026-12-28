"""Unit tests for Binance/Hyperliquid parsers and StreamHealthTracker."""

from datetime import datetime, timedelta, timezone

import pytest

from orb.core.assets import Venue
from orb.data.exchanges.binance_ws import (
    parse_binance_depth,
    parse_binance_kline,
    parse_binance_liquidation,
    parse_binance_mark_kline,
)
from orb.data.exchanges.hyperliquid_ws import (
    parse_hl_asset_ctxs,
    parse_hl_candle,
    parse_hl_l2book,
    parse_hl_trades,
)
from orb.recorder.runner import StreamHealthTracker


def test_binance_kline_ignores_open_and_parses_closed_candle() -> None:
    open_msg = {
        "s": "SOLUSDT",
        "k": {
            "t": 1766836800000,
            "o": "200.0",
            "h": "202.0",
            "l": "199.0",
            "c": "201.0",
            "v": "100.0",
            "q": "20000.0",
            "V": "60.0",
            "Q": "12000.0",
            "n": 42,
            "x": False,
        },
    }
    assert parse_binance_kline(open_msg) is None

    open_msg["k"]["x"] = True
    result = parse_binance_kline(open_msg)
    assert result is not None
    candle, flow = result
    assert candle.symbol == "SOL"
    assert candle.venue is Venue.BINANCE
    assert flow.buy_volume_usd == pytest.approx(12000.0)
    assert flow.sell_volume_usd == pytest.approx(8000.0)
    assert flow.cvd_delta_usd == pytest.approx(4000.0)


def test_binance_depth_sorts_levels_and_drops_zeros() -> None:
    msg = {
        "s": "BTCUSDT",
        "E": 1766836805000,
        "b": [["99990.0", "1.0"], ["100000.0", "2.5"], ["99980.0", "0"]],
        "a": [["100020.0", "3.0"], ["100010.0", "1.5"]],
    }
    parsed = parse_binance_depth(msg)
    assert parsed is not None
    sym, _, bids, asks = parsed
    assert sym == "BTC"
    assert bids == [(100000.0, 2.5), (99990.0, 1.0)]
    assert asks == [(100010.0, 1.5), (100020.0, 3.0)]


def test_binance_liquidation_filters_untracked_coins() -> None:
    untracked = {"o": {"s": "RANDOMUSDT", "S": "SELL", "ap": "1.0", "z": "100", "T": 1766836805000}}
    assert parse_binance_liquidation(untracked) is None

    tracked = {"o": {"s": "ETHUSDT", "S": "SELL", "ap": "3500.0", "z": "2.0", "T": 1766836805000}}
    liq = parse_binance_liquidation(tracked)
    assert liq is not None
    assert liq.symbol == "ETH"
    assert liq.side == "sell"
    assert liq.notional_usd == pytest.approx(7000.0)
    assert liq.is_throttled is True


def test_binance_mark_kline_parser() -> None:
    row = [1766836800000, "200.1", "201.5", "199.8", "200.9"]
    mc = parse_binance_mark_kline("SOL", row)
    assert mc.symbol == "SOL"
    assert mc.high == pytest.approx(201.5)
    assert mc.low == pytest.approx(199.8)


def test_hyperliquid_l2book_candle_and_trades() -> None:
    book_msg = {
        "coin": "SOL",
        "time": 1766836805000,
        "levels": [
            [{"px": "200.0", "sz": "10.0", "n": 2}],
            [{"px": "200.1", "sz": "8.0", "n": 1}],
        ],
    }
    parsed_book = parse_hl_l2book(book_msg)
    assert parsed_book is not None
    assert parsed_book[0] == "SOL"
    assert parsed_book[2] == [(200.0, 10.0)]

    candle = parse_hl_candle(
        {"s": "SOL", "t": 1766836800000, "o": "200", "h": "201", "l": "199", "c": "200.5", "v": "50", "n": 12}
    )
    assert candle is not None
    assert candle.volume_quote == pytest.approx(10025.0)

    trades = parse_hl_trades(
        [
            {"coin": "SOL", "side": "B", "px": "200.0", "sz": "5.0", "time": 1000},  # older than cutoff
            {"coin": "SOL", "side": "B", "px": "200.0", "sz": "5.0", "time": 2000},
            {"coin": "SOL", "side": "A", "px": "199.9", "sz": "2.0", "time": 2500},
        ],
        min_time_ms=1500,
    )
    assert len(trades) == 2
    assert trades[0][2] == "buy"
    assert trades[1][2] == "sell"


def test_hyperliquid_meta_and_asset_ctxs() -> None:
    payload = [
        {"universe": [{"name": "SOL", "szDecimals": 2}, {"name": "UNKNOWN", "szDecimals": 1}]},
        [
            {
                "markPx": "200.2",
                "oraclePx": "200.0",
                "openInterest": "1000.0",
                "funding": "0.0000125",
            },
            {"markPx": "1.0", "oraclePx": "1.0", "openInterest": "10.0", "funding": "0.0"},
        ],
    ]
    minute = datetime(2026, 12, 27, 12, 5, 0, tzinfo=timezone.utc)
    insts, ctxs, fundings = parse_hl_asset_ctxs(payload, minute)
    assert len(insts) == 1
    assert len(ctxs) == 1
    assert ctxs[0].symbol == "SOL"
    assert ctxs[0].open_interest_usd == pytest.approx(200200.0)
    assert ctxs[0].basis_bps == pytest.approx(10.0)
    assert fundings[0].funding_interval_hours == 1
    assert fundings[0].is_settled is False


def test_stream_health_tracker_detects_stale_and_recovery() -> None:
    tracker = StreamHealthTracker(stale_after_seconds=180)
    tracker.register(Venue.BINANCE, "ws_combined")
    t0 = datetime.now(timezone.utc)
    tracker.record_event(Venue.BINANCE, "ws_combined", t0)

    # Fresh event -> ok
    snap_ok = tracker.snapshot(now_utc=t0 + timedelta(seconds=10))
    assert snap_ok[0].status == "ok"

    # Quiet for 4 minutes -> stale
    snap_stale = tracker.snapshot(now_utc=t0 + timedelta(seconds=240))
    assert snap_stale[0].status == "stale"