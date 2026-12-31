"""Unit tests for Phase 4 strictly causal multi-window feature_builder (all 144 features)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa

from orb.research.download_binance import (
    FUNDING_SCHEMA,
    KLINE_1M_SCHEMA,
    METRICS_5M_SCHEMA,
    PRICE_KLINE_SCHEMA,
)
from orb.research.phase4.feature_builder import (
    ALL_FEATURE_NAMES,
    FEATURE_GROUP_BOOK_DEPTH,
    build_phase4_features,
)
from orb.research.phase4.historical_parsers import (
    AGGTRADE_1M_SCHEMA,
    BOOK_DEPTH_SCHEMA,
    write_parquet_atomic,
)


def write_synthetic_phase4_dataset(
    data_dir: Path,
    n_days: int = 10,
    start_dt: datetime = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
    frozen_day_idx: int = 4,
    shock_at_ms: int | None = None,
    inject_pre_up_signal: bool = False,
) -> tuple[int, int, np.ndarray]:
    """Build a synthetic multi-asset Binance Dev dataset (all 9 Parquet families)."""
    hist_dir = data_dir / "historical" / "binance"
    rng = np.random.default_rng(12345)
    start_ms = int(start_dt.timestamp() * 1000)
    n_min = n_days * 1440
    end_ms = start_ms + (n_min - 1) * 60_000
    ts_1m = start_ms + np.arange(n_min, dtype=np.int64) * 60_000

    rets_sol = rng.normal(0.0, 0.0012, size=n_min)
    rets_btc = rng.normal(0.0, 0.0007, size=n_min)
    rets_eth = rng.normal(0.0, 0.0009, size=n_min)

    pre_up_boost = np.zeros(n_min, dtype=np.float64)
    if inject_pre_up_signal:
        for day_k in range(2, n_days - 1):
            for hr_off in (4, 14):
                t_hit = day_k * 1440 + hr_off * 60
                if t_hit + 30 < n_min:
                    pre_up_boost[t_hit - 35 : t_hit] = 1.0
                    rets_sol[t_hit : t_hit + 15] += 0.0045

    px_sol = 100.0 * np.exp(np.cumsum(rets_sol))
    px_btc = 45000.0 * np.exp(np.cumsum(rets_btc))
    px_eth = 2500.0 * np.exp(np.cumsum(rets_eth))

    if shock_at_ms is not None:
        sm = ts_1m >= shock_at_ms
        px_sol = np.where(sm, px_sol * 3.5, px_sol)
        px_btc = np.where(sm, px_btc * 2.2, px_btc)
        px_eth = np.where(sm, px_eth * 2.5, px_eth)

    def _save_price(ds: str, sym: str, px: np.ndarray) -> None:
        tbl = pa.table(
            {"open_time_ms": ts_1m, "open": px, "high": px * 1.0005, "low": px * 0.9995, "close": px},
            schema=PRICE_KLINE_SCHEMA,
        )
        write_parquet_atomic(tbl, hist_dir / ds / f"symbol={sym}" / "2024-01.parquet")

    def _save_kline(sym: str, px: np.ndarray, bias: np.ndarray | None = None) -> None:
        vol_q = rng.uniform(4e5, 9e5, size=n_min)
        if shock_at_ms is not None:
            vol_q = np.where(ts_1m >= shock_at_ms, vol_q * 15.0, vol_q)
        frac = np.full(n_min, 0.50) if bias is None else np.clip(0.50 + 0.35 * bias, 0.1, 0.9)
        if shock_at_ms is not None:
            frac = np.where(ts_1m >= shock_at_ms, 0.95, frac)
        vol_b = vol_q / px
        tbl = pa.table(
            {
                "open_time_ms": ts_1m,
                "open": px, "high": px * 1.0006, "low": px * 0.9994, "close": px,
                "volume_base": vol_b, "volume_quote": vol_q,
                "trade_count": np.full(n_min, 400, dtype=np.int64),
                "taker_buy_base": vol_b * frac, "taker_buy_quote": vol_q * frac,
            },
            schema=KLINE_1M_SCHEMA,
        )
        write_parquet_atomic(tbl, hist_dir / "klines_1m" / f"symbol={sym}" / "2024-01.parquet")

    _save_price("mark_klines_1m", "SOL", px_sol)
    _save_price("index_klines_1m", "SOL", px_sol * 0.9998)
    prem_v = np.where(ts_1m >= shock_at_ms, 0.015, 0.0002) if shock_at_ms is not None else np.full(n_min, 0.0002)
    write_parquet_atomic(
        pa.table(
            {"open_time_ms": ts_1m, "open": prem_v, "high": prem_v, "low": prem_v, "close": prem_v},
            schema=PRICE_KLINE_SCHEMA,
        ),
        hist_dir / "premium_index_1m" / "symbol=SOL" / "2024-01.parquet",
    )
    _save_kline("SOL", px_sol, bias=pre_up_boost)
    _save_kline("BTC", px_btc, bias=pre_up_boost * 0.4)
    _save_kline("ETH", px_eth, bias=pre_up_boost * 0.4)

    tot_q = rng.uniform(5e5, 1.0e6, size=n_min) * (1.0 + 1.2 * pre_up_boost)
    buy_frac = np.clip(0.50 + 0.32 * pre_up_boost + rng.normal(0.0, 0.05, size=n_min), 0.10, 0.92)
    if shock_at_ms is not None:
        sm = ts_1m >= shock_at_ms
        tot_q = np.where(sm, tot_q * 20.0, tot_q)
        buy_frac = np.where(sm, 0.98, buy_frac)
    bq, sq = tot_q * buy_frac, tot_q * (1.0 - buy_frac)
    cnt = np.where(ts_1m >= shock_at_ms, 5000, 500).astype(np.int64) if shock_at_ms is not None else np.full(n_min, 500, dtype=np.int64)

    agg_tbl = pa.table(
        {
            "open_time_ms": ts_1m,
            "buy_base": bq / px_sol, "sell_base": sq / px_sol,
            "buy_quote": bq, "sell_quote": sq,
            "agg_trade_count": cnt,
            "buy_trade_count": (cnt * buy_frac).astype(np.int64),
            "sell_trade_count": cnt - (cnt * buy_frac).astype(np.int64),
            "raw_fill_count": cnt * 2,
            "mid_buy_quote": bq * 0.3, "mid_sell_quote": sq * 0.3,
            "large_buy_quote": bq * (0.20 + 0.25 * pre_up_boost), "large_sell_quote": sq * 0.20,
            "large_buy_count": np.full(n_min, 10, dtype=np.int64),
            "large_sell_count": np.full(n_min, 10, dtype=np.int64),
            "max_trade_quote": tot_q * 0.08,
            "sum_quote_sq": (tot_q * tot_q) / cnt * 2.5,
            "max_buy_run": (8 + 12 * pre_up_boost).astype(np.int64),
            "max_sell_run": np.full(n_min, 8, dtype=np.int64),
            "sign_autocorr_num": (cnt * (0.15 + 0.25 * pre_up_boost)).astype(np.int64),
            "active_seconds": np.full(n_min, 55, dtype=np.int64),
            "max_trades_1s": (25 + 40 * pre_up_boost).astype(np.int64),
            "max_buy_quote_1s": bq * 0.08, "max_sell_quote_1s": sq * 0.08,
            "interarrival_count": cnt - 1,
            "interarrival_sum_ms": np.full(n_min, 59_000.0),
            "interarrival_sq_sum_ms": np.full(n_min, 59_000.0 * 300.0) * (1.0 + 1.5 * pre_up_boost),
            "first_price": px_sol, "last_price": px_sol,
            "high_price": px_sol * 1.0005, "low_price": px_sol * 0.9995, "vwap": px_sol,
            "high_before_low": np.ones(n_min, dtype=np.int64),
            "tick_rv_sq": np.full(n_min, 1.5e-6) * (1.0 + 0.8 * pre_up_boost),
            "signed_flow_cov": np.full(n_min, 2.0e3) * (1.0 + pre_up_boost),
            "signed_flow_var": np.full(n_min, 1.0e10),
            "amihud_sum": np.full(n_min, 5e-8) * (1.0 + 1.2 * pre_up_boost),
            "amihud_count": np.full(n_min, 40, dtype=np.int64),
        },
        schema=AGGTRADE_1M_SCHEMA,
    )
    write_parquet_atomic(agg_tbl, hist_dir / "aggtrades_1m" / "symbol=SOL" / "2024-01.parquet")

    f_ts = start_ms + np.arange(0, n_min, 480, dtype=np.int64) * 60_000
    f_val = np.where(f_ts >= shock_at_ms, 0.01, 0.0001) if shock_at_ms is not None else np.full(f_ts.size, 0.0001)
    write_parquet_atomic(
        pa.table(
            {"funding_time_ms": f_ts, "funding_interval_hours": np.full(f_ts.size, 8, dtype=np.int64), "funding_rate": f_val},
            schema=FUNDING_SCHEMA,
        ),
        hist_dir / "funding_rate" / "symbol=SOL" / "2024-01.parquet",
    )

    m_ts = start_ms + np.arange(0, n_min, 5, dtype=np.int64) * 60_000
    oi_v = 5e8 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=m_ts.size)))
    if shock_at_ms is not None:
        oi_v = np.where(m_ts >= shock_at_ms, oi_v * 4.0, oi_v)
    write_parquet_atomic(
        pa.table(
            {
                "time_ms": m_ts,
                "sum_open_interest": oi_v / 100.0,
                "sum_open_interest_value": oi_v,
                "count_toptrader_long_short_ratio": np.full(m_ts.size, 1.1),
                "sum_toptrader_long_short_ratio": np.where(m_ts >= shock_at_ms, 4.0, 1.15) if shock_at_ms else np.full(m_ts.size, 1.15),
                "count_long_short_ratio": np.full(m_ts.size, 1.05),
                "sum_taker_long_short_vol_ratio": np.full(m_ts.size, 1.02),
            },
            schema=METRICS_5M_SCHEMA,
        ),
        hist_dir / "metrics_5m" / "symbol=SOL" / "2024-01.parquet",
    )

    bd_ts = start_ms + np.arange(0, n_min * 2, dtype=np.int64) * 30_000 + 8_000
    bd_ts = bd_ts[bd_ts <= end_ms]
    bd_min_i = np.clip((bd_ts - start_ms) // 60_000, 0, n_min - 1)
    frozen_m = ((bd_ts - start_ms) // 86_400_000) == frozen_day_idx
    for sym in ("SOL", "BTC"):
        b1 = rng.uniform(4e6, 6e6, size=bd_ts.size)
        a1 = rng.uniform(4e6, 6e6, size=bd_ts.size) * (1.0 - 0.35 * pre_up_boost[bd_min_i])
        if shock_at_ms is not None:
            sm_b = bd_ts >= shock_at_ms
            b1 = np.where(sm_b, b1 * 9.0, b1)
            a1 = np.where(sm_b, a1 * 0.2, a1)
        b1 = np.where(frozen_m, 5_000_000.0, b1)
        a1 = np.where(frozen_m, 5_000_000.0, a1)
        b5 = np.where(frozen_m, 20_000_000.0, b1 * 4.0)
        a5 = np.where(frozen_m, 20_000_000.0, a1 * 4.0)
        bd_tbl = pa.table(
            {
                "time_ms": bd_ts,
                "bid_notional_1pct": b1, "bid_notional_2pct": b1 * 1.8, "bid_notional_3pct": b1 * 2.5,
                "bid_notional_4pct": b1 * 3.2, "bid_notional_5pct": b5,
                "ask_notional_1pct": a1, "ask_notional_2pct": a1 * 1.8, "ask_notional_3pct": a1 * 2.5,
                "ask_notional_4pct": a1 * 3.2, "ask_notional_5pct": a5,
                "bid_depth_1pct": b1 / 100.0, "ask_depth_1pct": a1 / 100.0,
                "bid_depth_5pct": b5 / 100.0, "ask_depth_5pct": a5 / 100.0,
            },
            schema=BOOK_DEPTH_SCHEMA,
        )
        write_parquet_atomic(bd_tbl, hist_dir / "book_depth" / f"symbol={sym}" / "2024-01.parquet")

    dec_ts = start_ms + np.arange(1440, n_min - 240, 5, dtype=np.int64) * 60_000
    return start_ms, end_ms, dec_ts


def test_feature_builder_schema_and_frozen_depth_masking(tmp_path: Path) -> None:
    start_ms, end_ms, dec_ts = write_synthetic_phase4_dataset(tmp_path, n_days=8, frozen_day_idx=4)
    hist_dir = tmp_path / "historical" / "binance"

    frame = build_phase4_features(
        hist_dir=hist_dir,
        decision_open_time_ms=dec_ts,
        symbol="SOL",
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym="2024-01",
        end_ym="2024-01",
        verbose=False,
    )

    assert len(ALL_FEATURE_NAMES) == 144
    assert set(frame.features.keys()) == set(ALL_FEATURE_NAMES)
    for name, arr in frame.features.items():
        assert arr.dtype == np.float32, f"{name} expected float32"
        assert arr.size == dec_ts.size
        assert not bool(np.any(np.isinf(arr))), f"{name} contains +/-inf"

    # Frozen day (day index 4 = 2024-01-05): 00:00:00 strictly reads live 2024-01-04 23:59:38 (< t0),
    # while all 287 interior slots (00:05..23:55) must have depth_is_live == False and NaN depth features.
    day_idx = (dec_ts - start_ms) // 86_400_000
    after_midnight = (dec_ts % 86_400_000) > 0
    frozen_interior = (day_idx == 4) & after_midnight
    live_slots = (day_idx == 3) & after_midnight
    assert not bool(np.any(frame.depth_is_live[frozen_interior]))
    assert bool(np.all(frame.depth_is_live[live_slots]))
    for col in FEATURE_GROUP_BOOK_DEPTH:
        assert bool(np.all(np.isnan(frame.get(col)[frozen_interior]))), f"{col} leaked on frozen day"

    # Explicit coverage_report.json daily_mask overrides live/frozen cleanly
    cov_path = tmp_path / "coverage_report.json"
    cov_path.write_text(
        json.dumps(
            {
                "book_depth_quality": {
                    "SOL": {
                        "daily_mask": {
                            f"2024-01-{d:02d}": {"status": "frozen" if d in (4, 5) else "live"}
                            for d in range(1, 9)
                        }
                    },
                    "BTC": {
                        "daily_mask": {f"2024-01-{d:02d}": {"status": "live"} for d in range(1, 9)}
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    frame_masked = build_phase4_features(
        hist_dir=hist_dir,
        decision_open_time_ms=dec_ts,
        symbol="SOL",
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym="2024-01",
        end_ym="2024-01",
        coverage_report_path=cov_path,
        verbose=False,
    )
    assert not bool(np.any(frame_masked.depth_is_live[(day_idx == 3) & after_midnight]))
    assert not bool(np.any(frame_masked.depth_is_live[day_idx == 4]))
    assert bool(np.all(frame_masked.depth_is_live[(day_idx == 2) & after_midnight]))


def test_feature_builder_strict_zero_lookahead_all_144_features(tmp_path: Path) -> None:
    """Mutating every dataset at >= t0 must produce bit-identical features at <= t0."""
    dir_base = tmp_path / "base"
    dir_shock = tmp_path / "shock"

    start_ms, end_ms, dec_ts = write_synthetic_phase4_dataset(dir_base, n_days=8, frozen_day_idx=2)
    t0 = int(dec_ts[dec_ts.size // 2])
    write_synthetic_phase4_dataset(dir_shock, n_days=8, frozen_day_idx=2, shock_at_ms=t0)

    f_base = build_phase4_features(
        dir_base / "historical" / "binance", dec_ts, "SOL", start_ms, end_ms, "2024-01", "2024-01", verbose=False
    )
    f_shock = build_phase4_features(
        dir_shock / "historical" / "binance", dec_ts, "SOL", start_ms, end_ms, "2024-01", "2024-01", verbose=False
    )

    le_mask = dec_ts <= t0
    for name in ALL_FEATURE_NAMES:
        np.testing.assert_array_equal(
            f_base.get(name)[le_mask],
            f_shock.get(name)[le_mask],
            err_msg=f"LOOKAHEAD DETECTED in feature {name}!",
        )
    np.testing.assert_array_equal(f_base.depth_is_live[le_mask], f_shock.depth_is_live[le_mask])

    after_idx = int(np.searchsorted(dec_ts, t0)) + 2
    assert not math.isclose(
        float(f_base.get("ofi_5m")[after_idx]),
        float(f_shock.get("ofi_5m")[after_idx]),
        rel_tol=1e-3,
    )