"""Unit tests for Phase 2 feature bundles, known values, and strict zero leakage."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from orb.research.features import (
    FEATURE_SETS,
    HOUR_MS,
    MIN_MS,
    TOUCH_FEATURES,
    attach_cross_market_features,
    compute_hourly_features_from_frame,
    compute_touch_features_from_arrays,
)


def _make_hourly_inputs(symbol: str, n_hours: int = 400, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ms = int(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts = start_ms + np.arange(n_hours, dtype=np.int64) * HOUR_MS

    rets = rng.normal(0.0, 0.006, size=n_hours)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_px = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.001, 0.004, size=n_hours))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.001, 0.004, size=n_hours))
    vol_q = rng.uniform(1e6, 5e6, size=n_hours)
    buy_q = vol_q * rng.uniform(0.35, 0.65, size=n_hours)

    return pd.DataFrame(
        {
            "symbol": symbol,
            "decision_time_ms": ts,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume_quote": vol_q,
            "taker_buy_quote": buy_q,
            "trade_count": rng.integers(500, 5000, size=n_hours).astype(float),
            "mark_close": close * 1.0002,
            "index_close": close,
            "rv_5m": rng.uniform(1e-5, 8e-5, size=n_hours),
            "funding_rate": rng.normal(0.0001, 0.00005, size=n_hours),
            "oi_value": 1e8 * np.exp(np.cumsum(rng.normal(0.0, 0.005, size=n_hours))),
            "toptrader_ls_ratio": rng.uniform(0.8, 1.4, size=n_hours),
            "account_ls_ratio": rng.uniform(0.8, 1.4, size=n_hours),
            "taker_ls_vol_ratio": rng.uniform(0.7, 1.3, size=n_hours),
        }
    )


def test_feature_sets_have_no_duplicates_and_complete_columns() -> None:
    for name, cols in FEATURE_SETS.items():
        assert len(cols) == len(set(cols)), f"Duplicate column in {name}"
    assert set(FEATURE_SETS["model_d_no_chart"]).isdisjoint(FEATURE_SETS["model_a_chart"])
    assert set(FEATURE_SETS["model_a_chart"]).issubset(FEATURE_SETS["model_e_full"])
    assert set(FEATURE_SETS["model_d_no_chart"]).issubset(FEATURE_SETS["model_e_full"])


def test_hourly_features_known_values_and_nan_preservation() -> None:
    df = _make_hourly_inputs("SOL", n_hours=40, seed=3)
    # Row 10: strong upper wick rejection (open=100, close=100.2, low=100.0, high=101.0)
    df.loc[10, ["open", "high", "low", "close"]] = [100.0, 101.0, 100.0, 100.2]
    # Row 10: 80% aggressive buying -> cvd_norm = +0.60
    df.loc[10, ["volume_quote", "taker_buy_quote"]] = [1000.0, 800.0]
    # Row 10: missing OI must remain NaN, never fake 0
    df.loc[10, "oi_value"] = np.nan

    feats = compute_hourly_features_from_frame(df)
    assert feats.loc[10, "upper_wick_ratio_1h"] == pytest.approx(0.8)
    assert feats.loc[10, "body_to_range_1h"] == pytest.approx(0.2)
    assert feats.loc[10, "taker_buy_ratio_1h"] == pytest.approx(0.8)
    assert feats.loc[10, "cvd_norm_1h"] == pytest.approx(0.6)
    assert np.isnan(feats.loc[10, "oi_chg_1h"])
    assert feats.loc[10, "is_sol"] == 1.0 and feats.loc[10, "is_btc"] == 0.0


def test_hourly_features_zero_future_leakage() -> None:
    """Wildly corrupting every column strictly after t_cut must NOT alter rows <= t_cut."""
    btc_clean = _make_hourly_inputs("BTC", n_hours=400, seed=1)
    sol_clean = _make_hourly_inputs("SOL", n_hours=400, seed=2)
    t_cut = 350

    btc_corrupt = btc_clean.copy()
    sol_corrupt = sol_clean.copy()
    for df_c in (btc_corrupt, sol_corrupt):
        for col in (
            "open",
            "high",
            "low",
            "close",
            "volume_quote",
            "taker_buy_quote",
            "mark_close",
            "index_close",
            "rv_5m",
            "funding_rate",
            "oi_value",
            "toptrader_ls_ratio",
        ):
            df_c.loc[t_cut + 1 :, col] *= 9.0

    f_clean = attach_cross_market_features(
        pd.concat(
            [
                compute_hourly_features_from_frame(btc_clean),
                compute_hourly_features_from_frame(sol_clean),
            ],
            ignore_index=True,
        )
    )
    f_corrupt = attach_cross_market_features(
        pd.concat(
            [
                compute_hourly_features_from_frame(btc_corrupt),
                compute_hourly_features_from_frame(sol_corrupt),
            ],
            ignore_index=True,
        )
    )

    cut_ms = int(btc_clean.loc[t_cut, "decision_time_ms"])
    cols = list(FEATURE_SETS["model_e_full"])
    a = f_clean[f_clean["decision_time_ms"] <= cut_ms].sort_values(["symbol", "decision_time_ms"])
    b = f_corrupt[f_corrupt["decision_time_ms"] <= cut_ms].sort_values(["symbol", "decision_time_ms"])

    np.testing.assert_allclose(
        a[cols].to_numpy(dtype=float),
        b[cols].to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )


def test_touch_features_zero_future_leakage_and_clues() -> None:
    """Corrupting 1m candles and 5m OI strictly after touch_observable_time_ms changes nothing."""
    t0 = int(datetime(2025, 2, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    n_mins = 120
    k_ts = t0 - 60 * MIN_MS + np.arange(n_mins, dtype=np.int64) * MIN_MS
    rng = np.random.default_rng(5)
    k_close = 100.0 + np.cumsum(rng.normal(0.0, 0.1, size=n_mins))
    k_open = np.concatenate([[100.0], k_close[:-1]])
    k_high = np.maximum(k_open, k_close) + 0.15
    k_low = np.minimum(k_open, k_close) - 0.15
    k_vq = rng.uniform(50_000, 150_000, size=n_mins)
    k_bq = k_vq * rng.uniform(0.3, 0.7, size=n_mins)

    oi_ts = t0 - 60 * MIN_MS + np.arange(24, dtype=np.int64) * (5 * MIN_MS)
    oi_val = 1e8 + np.arange(24, dtype=np.float64) * 1e5

    # Touch happens on minute open_time = t0 + 19m -> observable at t0 + 20m
    touch_obs_ms = t0 + 20 * MIN_MS
    touches = pd.DataFrame(
        [
            {
                "symbol": "SOL",
                "decision_time_ms": t0,
                "touch_observable_time_ms": touch_obs_ms,
                "touched_side": "upper",
                "minutes_remaining": 40,
                "reference_price": 100.0,
                "theta_scen": 0.01,
                "touch_price": 101.1,
            }
        ]
    )
    hourly_ctx = pd.DataFrame(
        [
            {
                "symbol": "SOL",
                "decision_time_ms": t0,
                "funding_rate": 0.0001,
                "funding_zscore_14d": 1.2,
                "vol_ratio_1h_24h": 1.1,
                "is_btc": 0.0,
                "is_eth": 0.0,
                "is_sol": 1.0,
            }
        ]
    )

    clean = compute_touch_features_from_arrays(
        touches, 1, k_ts, k_open, k_high, k_low, k_close, k_vq, k_bq, oi_ts, oi_val, hourly_ctx
    )

    # Corrupt every 1m candle with open_time >= touch_obs_ms and every 5m OI > touch_obs_ms
    k_close_c = k_close.copy()
    k_vq_c = k_vq.copy()
    k_close_c[k_ts >= touch_obs_ms] *= 10.0
    k_vq_c[k_ts >= touch_obs_ms] *= 50.0
    oi_val_c = oi_val.copy()
    oi_val_c[oi_ts > touch_obs_ms] *= 10.0

    corrupt = compute_touch_features_from_arrays(
        touches, 1, k_ts, k_open, k_high, k_low, k_close_c, k_vq_c, k_bq, oi_ts, oi_val_c, hourly_ctx
    )

    cols = list(TOUCH_FEATURES)
    assert clean[cols].notna().all(axis=None)
    np.testing.assert_allclose(
        clean[cols].to_numpy(dtype=float),
        corrupt[cols].to_numpy(dtype=float),
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )