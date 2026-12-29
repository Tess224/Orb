"""Unit & integration tests for Step 2 Live Frozen V1 Prediction Engine."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from orb.prediction.live_features import (
    aggregate_5m_mark_bars_to_hourly,
    assemble_live_raw_hourly_frame,
    interpolate_target_price,
)
from orb.prediction.live_service import (
    LivePredictionService,
    evaluate_eligibility,
    format_hourly_telegram_message,
    format_touch_reversal_telegram_message,
    grade_prediction_from_1m_marks,
)
from orb.prediction.vol_freeze import (
    compute_live_har_sigma,
    fit_frozen_har_params_from_panel,
)
from orb.research.features import (
    FEATURE_SETS,
    HOUR_MS,
    MIN_MS,
    attach_cross_market_features,
    compute_hourly_features_from_frame,
)
from orb.research.volatility import build_hourly_panel_from_bars, forecast_har_rv


def test_live_har_sigma_matches_phase2_forecast_har_rv_exactly() -> None:
    """Prove ZERO volatility drift between Phase 2 research HAR-RV and live HAR-RV."""
    rng = np.random.default_rng(77)
    n_hours = 600
    start_ms = int(datetime(2025, 6, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts_ms = np.array([start_ms + i * HOUR_MS for i in range(n_hours)], dtype=np.int64)
    rets = rng.normal(0.0, 0.004, size=n_hours)
    closes = 100.0 * np.exp(np.cumsum(rets))
    opens = np.concatenate([[100.0], closes[:-1]])
    rv_5m = np.maximum(rets**2 * rng.uniform(0.7, 1.3, size=n_hours), 1e-8)

    df_bars = pd.DataFrame(
        {
            "decision_time_ms": ts_ms,
            "minute_count": np.full(n_hours, 60),
            "bins_5m": np.full(n_hours, 12),
            "open": opens,
            "high": np.maximum(opens, closes) * 1.002,
            "low": np.minimum(opens, closes) * 0.998,
            "close": closes,
            "rv_5m": rv_5m,
        }
    )
    panel = build_hourly_panel_from_bars(df_bars)
    train_end = datetime(2025, 6, 18, 0, 0, tzinfo=timezone.utc)
    train_mask = np.asarray(panel.index < train_end, dtype=bool)

    frozen_params = fit_frozen_har_params_from_panel(panel, train_end_utc=train_end, horizons=(1, 4, 24))
    season = np.asarray(frozen_params["season"], dtype=float)
    phase2_vars = forecast_har_rv(panel, train_mask, season, horizons=(1, 4, 24))

    # Compare live HAR-RV at the final hour against Phase 2 forecast_har_rv
    live_sigmas, diag = compute_live_har_sigma(
        decision_times_ms=ts_ms,
        rv_5m=panel["rv_5m"].to_numpy(dtype=float),
        valid_hour=panel["is_valid_hour"].to_numpy(dtype=bool),
        symbol_params=frozen_params,
        horizons=(1, 4, 24),
    )
    assert diag["vol_eligible"] is True
    for h in (1, 4, 24):
        expected_sigma = float(np.sqrt(phase2_vars[h][-1]))
        assert live_sigmas[h] == pytest.approx(expected_sigma, rel=1e-7, abs=1e-10)


def test_interpolate_target_price_reads_70_percent_level_accurately() -> None:
    sigmas = (0.25, 0.5, 1.0, 1.5, 2.0)
    # 0.25s -> 80%, 0.50s -> 60% => exact 70% midpoint is 0.375 sigma!
    probs = np.array([0.80, 0.60, 0.30, 0.12, 0.04])
    up_70 = interpolate_target_price(100_000.0, 0.01, sigmas, probs, direction="up", target_prob=0.70)
    dn_70 = interpolate_target_price(100_000.0, 0.01, sigmas, probs, direction="down", target_prob=0.70)
    assert up_70 == pytest.approx(100_375.0, abs=1e-4)
    assert dn_70 == pytest.approx(99_625.0, abs=1e-4)


def test_eligibility_gate_catches_stale_and_incomplete_data() -> None:
    good_vol = {"vol_eligible": True, "valid_hours_avail": 300, "bad_hours_24h": 0}
    ok = evaluate_eligibility(good_vol, pg_mark_mins_1h=58, pg_feed_age_sec=45.0, reference_price=95000.0, sigma_h=0.005, missing_feature_frac=0.02)
    assert ok.passed is True
    assert ok.reason is None

    bad = evaluate_eligibility(good_vol, pg_mark_mins_1h=40, pg_feed_age_sec=240.0, reference_price=95000.0, sigma_h=0.005, missing_feature_frac=0.25)
    assert bad.passed is False
    assert bad.reason is not None
    assert "stale_live_feed" in bad.reason
    assert "incomplete_live_hour" in bad.reason
    assert "missing_features" in bad.reason


def test_live_rest_assembly_produces_complete_74_feature_vector() -> None:
    """Verify raw Binance REST JSON lists assemble into all 74 Phase 2 features cleanly."""
    rng = np.random.default_rng(11)
    n_hours = 220
    dec_ms = int(datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc).timestamp() * 1000)
    start_ms = dec_ms - n_hours * HOUR_MS

    parts = []
    for sym in ("BTC", "ETH", "SOL"):
        px = 100.0
        klines_1h = []
        index_1h = []
        mark_5m = []
        oi_1h = []
        top_ls = []
        acc_ls = []
        taker_ls = []
        funding = []

        for i in range(n_hours):
            h_open = start_ms + i * HOUR_MS
            o = px
            c = o * float(np.exp(rng.normal(0.0, 0.003)))
            hi = max(o, c) * 1.002
            lo = min(o, c) * 0.998
            klines_1h.append([h_open, str(o), str(hi), str(lo), str(c), "100", h_open + HOUR_MS - 1, "10000", 500, "55", "5500", "0"])
            index_1h.append([h_open, str(o), str(hi), str(lo), str(c * 0.9999), "0", h_open + HOUR_MS - 1])
            for m in range(12):
                m_open = h_open + m * 300_000
                mo = o + (c - o) * (m / 12.0)
                mc = o + (c - o) * ((m + 1) / 12.0) * float(np.exp(rng.normal(0.0, 0.0008)))
                mark_5m.append([m_open, str(mo), str(max(mo, mc)), str(min(mo, mc)), str(mc)])
            t_close = h_open + HOUR_MS
            oi_1h.append({"timestamp": t_close, "sumOpenInterestValue": str(1e8 * (1 + 0.001 * i))})
            top_ls.append({"timestamp": t_close, "longShortRatio": "1.2"})
            acc_ls.append({"timestamp": t_close, "longShortRatio": "1.5"})
            taker_ls.append({"timestamp": t_close, "buySellRatio": "1.05"})
            if i % 8 == 0:
                funding.append({"fundingTime": t_close, "fundingRate": "0.0001"})
            px = c

        raw = assemble_live_raw_hourly_frame(
            symbol=sym,
            decision_time_ms=dec_ms,
            klines_1h=klines_1h,
            mark_5m=mark_5m,
            index_1h=index_1h,
            funding_hist=funding,
            oi_1h=oi_1h,
            toptrader_ls_1h=top_ls,
            account_ls_1h=acc_ls,
            taker_ls_1h=taker_ls,
            lookback_hours=n_hours,
        )
        assert bool(raw["is_valid_hour"].iloc[-1]) is True
        parts.append(compute_hourly_features_from_frame(raw))

    full = attach_cross_market_features(pd.concat(parts, ignore_index=True))
    last_rows = full[full["decision_time_ms"] == dec_ms]
    assert len(last_rows) == 3
    cols = list(FEATURE_SETS["model_e_full"])
    assert len(cols) == 74
    non_null = float(last_rows[cols].notna().mean().mean())
    assert non_null > 0.98


def test_grade_prediction_and_telegram_formatting() -> None:
    t0 = int(datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc).timestamp() * 1000)
    # 60 closed 1m mark bars: surges +1.2% at minute 20, reverses to +0.2% at minute 60 (rise_then_reverse!)
    bars = []
    for m in range(60):
        px = 100.0 * (1.012 if m == 20 else (1.002 if m == 59 else 1.003))
        bars.append((t0 + m * MIN_MS, px, min(px, 100.0), px))

    outcome = grade_prediction_from_1m_marks(
        reference_price=100.0,
        sigma_h=0.01,
        theta_term=0.0033,
        theta_scen=0.0069,
        alpha=0.5,
        ladder_sigmas=(0.25, 0.5, 1.0, 1.5, 2.0),
        mark_bars_1m=bars,
    )
    assert outcome["terminal_class"] == "range"
    assert outcome["scenario_class_alpha_05"] == "rise_then_reverse"
    assert outcome["upside_ladder_hits"]["1s"] is True
    assert outcome["upside_ladder_hits"]["1.5s"] is False

    # Verify non-overlapping horizon schedule
    assert LivePredictionService.horizons_due_for_hour(datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc)) == [1, 4, 24]
    assert LivePredictionService.horizons_due_for_hour(datetime(2026, 12, 29, 4, 0, tzinfo=timezone.utc)) == [1, 4]
    assert LivePredictionService.horizons_due_for_hour(datetime(2026, 12, 29, 5, 0, tzinfo=timezone.utc)) == [1]

    # Verify clean Telegram text formatting
    msg = format_hourly_telegram_message(
        datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc),
        [
            {
                "symbol": "BTC",
                "horizon_hours": 1,
                "reference_price": 94210.0,
                "sigma_h": 0.005,
                "eligibility_passed": True,
                "eligibility_reason": None,
                "scenario_probs": {
                    "whipsaw": 0.05,
                    "rise_and_hold": 0.28,
                    "rise_then_reverse": 0.07,
                    "fall_and_hold": 0.24,
                    "fall_then_recover": 0.06,
                    "range": 0.30,
                },
                "target_ladder": {"target_70_up_price": 94400.0, "target_70_dn_price": 94020.0},
            }
        ],
    )
    assert "BTC $94,210" in msg
    assert "no auto-trading" in msg

    rev_msg = format_touch_reversal_telegram_message(
        symbol="SOL",
        horizon="1h",
        touched_side="upper",
        reference_price=180.0,
        touch_price=181.5,
        minutes_remaining=42,
        prob_reverse_half=0.41,
        theta_scen=0.008,
    )
    assert "HIGH REVERSAL RISK" in rev_msg
    assert "41.0%" in rev_msg


def test_aggregate_5m_mark_bars_ignores_future_bars() -> None:
    dec_ms = int(datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc).timestamp() * 1000)
    h_start = dec_ms - HOUR_MS
    bars = [
        [h_start + m * 300_000, "100", "101", "99", str(100.0 + 0.1 * m)]
        for m in range(12)
    ]
    # Add a future bar AT dec_ms that MUST be excluded
    bars.append([dec_ms, "100", "200", "50", "200"])
    df = aggregate_5m_mark_bars_to_hourly(bars, decision_time_ms=dec_ms)
    assert len(df) == 1
    assert int(df["decision_time_ms"].iloc[0]) == dec_ms
    assert int(df["bins_5m"].iloc[0]) == 12
    assert float(df["mark_close"].iloc[0]) == pytest.approx(101.1)