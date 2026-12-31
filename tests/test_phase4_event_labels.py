"""Unit tests for Phase 4 Step 5 causal k-sigma event labels & excursion math."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa

from orb.research.download_binance import PRICE_KLINE_SCHEMA
from orb.research.phase4.event_labels import (
    compute_causal_rv_1m,
    compute_horizon_labels,
    format_label_report,
    load_mark_price_grid,
    summarize_horizon_labels,
)
from orb.research.phase4.historical_parsers import write_parquet_atomic


def _make_synthetic_grid(n_minutes: int, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    start_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts = start_ms + np.arange(n_minutes, dtype=np.int64) * 60_000
    lr = rng.normal(0.0, 0.002, size=n_minutes)
    close = 100.0 * np.exp(np.cumsum(lr))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.001, size=n_minutes)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.001, size=n_minutes)))
    return {"open_time_ms": ts, "high": high, "low": low, "close": close}


def test_causal_rv_has_zero_lookahead_when_future_bars_change() -> None:
    grid = _make_synthetic_grid(2000, seed=11)
    sig_orig = compute_causal_rv_1m(grid["close"], lookback_min=60, min_valid_returns=55)

    # Massively shock bar 1000 and everything after it
    shocked_close = grid["close"].copy()
    shocked_close[1000:] *= 5.0
    sig_shocked = compute_causal_rv_1m(shocked_close, lookback_min=60, min_valid_returns=55)

    # At slot 1000 and all earlier slots, sigma MUST be byte-for-byte identical!
    assert np.allclose(sig_orig[:1001], sig_shocked[:1001], equal_nan=True)
    # At slot 1001 (after bar 1000 closed), sigma MUST jump!
    assert sig_shocked[1001] > sig_orig[1001] * 10.0


def test_exact_excursions_first_hit_ties_reversals_and_missing_bar_exclusion() -> None:
    # Build a small deterministic grid (lookback=10, warmup=20, horizon=5, step=5)
    start_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    n = 60
    ts = start_ms + np.arange(n, dtype=np.int64) * 60_000
    close = np.full(n, 100.0, dtype=np.float64)
    # Alternate slight noise in warmup so sigma_1m is well-defined (~0.01)
    for i in range(1, n):
        close[i] = 100.0 * (1.01 if i % 2 == 0 else 1.00)
    high = close.copy()
    low = close.copy()

    # Window A at slot i=20 (P0 = close[19] = 100.0):
    # Up hit (+5%) at minute 2 (slot 21), down hit (-5%) at minute 4 (slot 23), closes flat -> BOTH, up_first, reversed!
    close[19] = 100.0
    high[20:25] = [101.0, 106.0, 102.0, 101.0, 100.5]
    low[20:25] = [99.5, 100.0, 99.0, 94.0, 99.5]
    close[24] = 100.0

    # Window B at slot i=25 (P0 = close[24] = 100.0):
    # Same-minute tie at minute 1 (slot 25): high=110 and low=90!
    high[25:30] = [110.0, 101.0, 101.0, 101.0, 101.0]
    low[25:30] = [90.0, 99.0, 99.0, 99.0, 99.0]
    close[29] = 100.0

    # Window C at slot i=30 (P0 = close[29] = 100.0):
    # Clean UP-only (+6% at min 3, holds at +5% terminal -> NOT reversed!)
    high[30:35] = [100.5, 101.0, 106.0, 105.5, 105.0]
    low[30:35] = [99.8, 100.0, 101.0, 104.0, 104.5]
    close[34] = 105.0

    # Window D at slot i=35: inject missing NaN mark bar at slot 37 -> MUST be dropped!
    high[37] = np.nan

    grid = {"open_time_ms": ts, "high": high, "low": low, "close": close}
    sig_1m = np.full(n, 0.01, dtype=np.float64)  # sigma_5m = 0.01 * sqrt(5) ~= 0.02236
    # Use frozen_k = 2.0 -> theta_k ~= 0.04472 (~4.47%)
    tbl, k_used, _ = compute_horizon_labels(
        grid,
        sig_1m,
        horizon_min=5,
        step_min=5,
        warmup_min=20,
        frozen_k=2.0,
        frozen_vol_cutoffs={"p33": 0.005, "p67": 0.02, "p90": 0.03},
    )
    assert k_used == 2.0
    df = tbl.to_pandas().set_index("open_time_ms")

    # Window D (slot 35) must be excluded because slot 37 had NaN
    assert ts[35] not in df.index

    # Check Window A (slot 20): BOTH, up_first at min 2, down at min 4, reversed=True
    wa = df.loc[ts[20]]
    assert np.isclose(wa["max_up"], 0.06)
    assert np.isclose(wa["max_down"], 0.06)
    assert int(wa["event_class_k"]) == 3
    assert int(wa["first_hit_k"]) == 1
    assert int(wa["time_to_up_k_min"]) == 2
    assert int(wa["time_to_down_k_min"]) == 4
    assert int(wa["time_to_first_k_min"]) == 2
    assert bool(wa["reversed_k"]) is True
    assert bool(wa["event_any_3pct"]) is True
    assert bool(wa["event_any_5pct"]) is True

    # Check Window B (slot 25): same-minute tie -> first_hit_k == 2 (ambiguous) at min 1
    wb = df.loc[ts[25]]
    assert int(wb["event_class_k"]) == 3
    assert int(wb["first_hit_k"]) == 2
    assert int(wb["time_to_first_k_min"]) == 1

    # Check Window C (slot 30): UP-only, held +5% > 0.5 * 4.47% -> NOT reversed!
    wc = df.loc[ts[30]]
    assert int(wc["event_class_k"]) == 1
    assert int(wc["first_hit_k"]) == 1
    assert int(wc["time_to_first_k_min"]) == 3
    assert bool(wc["reversed_k"]) is False


def test_dev_k_calibration_hits_5pct_and_ignores_holdout_files(tmp_path: Path) -> None:
    # Write 2025-06 (Dev) and 2025-07 (Holdout) mark klines; verify loader strictly ignores 2025-07
    hist_dir = tmp_path / "historical" / "binance"
    june_start = int(datetime(2025, 6, 28, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    june_n = 3 * 1440  # June 28, 29, 30
    rng = np.random.default_rng(123)
    ts_j = june_start + np.arange(june_n, dtype=np.int64) * 60_000
    c_j = 150.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0015, size=june_n)))
    tbl_j = pa.table(
        {
            "open_time_ms": ts_j,
            "open": c_j,
            "high": c_j * 1.002,
            "low": c_j * 0.998,
            "close": c_j,
        },
        schema=PRICE_KLINE_SCHEMA,
    )
    write_parquet_atomic(tbl_j, hist_dir / "mark_klines_1m" / "symbol=SOL" / "2025-06.parquet")

    # Add a July holdout file with insane prices — must never be loaded!
    july_ts = int(datetime(2025, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    tbl_july = pa.table(
        {"open_time_ms": [july_ts], "open": [99999.0], "high": [99999.0], "low": [99999.0], "close": [99999.0]},
        schema=PRICE_KLINE_SCHEMA,
    )
    write_parquet_atomic(tbl_july, hist_dir / "mark_klines_1m" / "symbol=SOL" / "2025-07.parquet")

    june_end = june_start + (june_n - 1) * 60_000
    grid = load_mark_price_grid(hist_dir, symbol="SOL", start_ms=june_start, end_ms=june_end, start_ym="2025-06", end_ym="2025-06")
    assert float(np.nanmax(grid["high"])) < 1000.0  # July never touched!

    sig_1m = compute_causal_rv_1m(grid["close"], lookback_min=60, min_valid_returns=55)
    tbl, k_val, cutoffs = compute_horizon_labels(
        grid, sig_1m, horizon_min=15, step_min=5, warmup_min=120, target_event_rate=0.05
    )
    ev_rate = float(np.mean(tbl["event_any_k"].to_numpy(zero_copy_only=False)))
    assert 0.04 <= ev_rate <= 0.06  # ~5% calibrated cleanly
    assert k_val > 0.0
    assert cutoffs["p33"] < cutoffs["p67"] <= cutoffs["p90"]

    summary = summarize_horizon_labels(tbl, "15m", 15, k_val, 1024 * 50)
    report = {
        "elapsed_sec": 1.2,
        "disk_free_gb": 67.5,
        "frozen_thresholds": {"vol_1m_24h_cutoffs": cutoffs},
        "horizons": {h: summary for h in ("5m", "15m", "1h", "4h")},
    }
    text = format_label_report(report)
    assert "PHASE 4 STEP 5" in text
    assert "FROZEN k_H THRESHOLDS" in text