"""Unit tests for volatility rules, variance additivity, QLIKE, and zero leakage."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from orb.research.volatility import (
    build_hourly_panel_from_bars,
    fit_weekly_seasonality,
    forecast_ewma,
    forecast_garch11,
    forecast_har_rv,
    future_season_sum,
    qlike_score,
)


def _make_synthetic_bars(n_hours: int = 720, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ms = int(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    hour_starts = start_ms + np.arange(n_hours, dtype=np.int64) * 3_600_000
    decision_ms = hour_starts + 3_600_000

    # Mildly time-varying log returns and positive 5m realized variance
    vol = 0.005 * (1.0 + 0.3 * np.sin(np.arange(n_hours) * 2 * np.pi / 24.0))
    rets = rng.normal(0.0, vol)
    closes = 100.0 * np.exp(np.cumsum(rets))
    opens = np.concatenate([[100.0], closes[:-1]])
    rv_5m = np.maximum(vol**2 * rng.lognormal(0.0, 0.25, size=n_hours), 1e-8)

    return pd.DataFrame(
        {
            "decision_time_ms": decision_ms,
            "hour_start_ms": hour_starts,
            "minute_count": np.full(n_hours, 60, dtype=int),
            "bins_5m": np.full(n_hours, 12, dtype=int),
            "open": opens,
            "high": np.maximum(opens, closes) * 1.002,
            "low": np.minimum(opens, closes) * 0.998,
            "close": closes,
            "rv_5m": rv_5m,
        }
    )


def test_warmup_valid_hour_and_bad_hour_pause_rules() -> None:
    bars = _make_synthetic_bars(300)
    # Mark 3 hours inside a 24h window as incomplete (< 55 minutes)
    bars.loc[200:202, "minute_count"] = 40

    panel = build_hourly_panel_from_bars(
        bars, min_minutes_per_hour=55, warmup_hours=168, max_bad_hours_24h=2
    )
    # Warm-up: first 167 valid hours must not be eligible
    assert bool(panel["eligible"].iloc[166]) is False
    assert bool(panel["eligible"].iloc[167]) is True

    # Invalid hours stay NaN (never fake 0)
    assert np.isnan(panel["ret_1h"].iloc[200])
    assert np.isnan(panel["rv_5m"].iloc[200])

    # After 3 bad hours in 24h, forecasts pause even once good hours resume at 203
    assert bool(panel["eligible"].iloc[203]) is False
    # Once the 3 bad hours roll out of the 24h window, eligibility resumes
    assert bool(panel["eligible"].iloc[226]) is True


def test_multi_horizon_adds_variances_not_sigmas() -> None:
    # Four hours at sigma=0.005 (var=2.5e-5 each) -> 4h sigma must be 0.010, NOT 0.020
    season = np.ones(168, dtype=float)
    next_how = np.array([0], dtype=int)
    var_4h = (0.005**2) * future_season_sum(next_how, season, horizon_hours=4)[0]
    assert np.sqrt(var_4h) == pytest.approx(0.010)


def test_qlike_perfect_is_zero_and_penalizes_underprediction_harder() -> None:
    rv = np.array([0.0001, 0.0004])
    assert qlike_score(rv, rv) == pytest.approx(0.0, abs=1e-12)
    # Under-predicting by 2x (0.5 * rv) hurts much more than over-predicting by 2x (2.0 * rv)
    loss_under = qlike_score(rv, rv * 0.5)
    loss_over = qlike_score(rv, rv * 2.0)
    assert loss_under > loss_over > 0.0


def test_zero_future_leakage_across_ewma_har_and_garch() -> None:
    """Perturbing all data after t_cut must NOT change forecasts at any t <= t_cut."""
    bars_clean = _make_synthetic_bars(720, seed=7)
    panel_clean = build_hourly_panel_from_bars(bars_clean)

    train_mask = np.arange(len(panel_clean)) < 480
    season = fit_weekly_seasonality(panel_clean.loc[train_mask])

    # Wildly corrupt every hour strictly after index 550 (in validation)
    t_cut = 550
    bars_corrupt = bars_clean.copy()
    bars_corrupt.loc[t_cut + 1 :, "close"] *= 5.0
    bars_corrupt.loc[t_cut + 1 :, "rv_5m"] *= 50.0
    panel_corrupt = build_hourly_panel_from_bars(bars_corrupt)

    for fn in (
        lambda df: forecast_ewma(df, train_mask, season, 24.0, (1, 4, 24)),
        lambda df: forecast_har_rv(df, train_mask, season, (1, 4, 24)),
        lambda df: forecast_garch11(df, train_mask, season, (1, 4, 24)),
    ):
        f_clean = fn(panel_clean)
        f_corrupt = fn(panel_corrupt)
        for h in (1, 4, 24):
            a = f_clean[h][: t_cut + 1]
            b = f_corrupt[h][: t_cut + 1]
            np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)