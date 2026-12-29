"""Unit & end-to-end tests for Step 2.5 Locked Holdout Final Exam and V1 bundles."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from orb.prediction.v1_bundle import V1HorizonBundle
from orb.research.features import FEATURE_SETS, HOUR_MS, TOUCH_FEATURES
from orb.research.models import SCENARIO_NAMES, TERMINAL_NAMES
from orb.research.run_holdout_exam import (
    DAY_MS,
    day_block_bootstrap_bss_ci,
    post_cost_directional_sim,
    run_holdout_exam,
)


def test_day_block_bootstrap_bss_ci_detects_real_skill_and_zero_baseline() -> None:
    # 60 UTC days, 3 correlated coins per day; model strictly lowers squared error every day
    n_days = 60
    days = np.repeat(np.arange(n_days), 3) * DAY_MS
    se_ref = np.full(n_days * 3, 0.25)
    se_good = np.full(n_days * 3, 0.20)  # exactly +20% BSS

    bss, lo, hi = day_block_bootstrap_bss_ci(se_good, se_ref, days, n_boot=500, seed=1)
    assert bss == pytest.approx(20.0, abs=1e-6)
    assert lo == pytest.approx(20.0, abs=1e-6)
    assert hi == pytest.approx(20.0, abs=1e-6)

    # Identical model vs. reference must yield 0% BSS
    bss0, lo0, hi0 = day_block_bootstrap_bss_ci(se_ref, se_ref, days, n_boot=500, seed=1)
    assert bss0 == pytest.approx(0.0, abs=1e-6)
    assert lo0 == pytest.approx(0.0, abs=1e-6)
    assert hi0 == pytest.approx(0.0, abs=1e-6)


def test_post_cost_directional_sim_exact_fee_accounting() -> None:
    # 3 windows: +0.20 edge (long, ret +0.50%), -0.20 edge (short, ret -0.30%), +0.01 edge (filtered out)
    term_probs = np.array(
        [
            [0.50, 0.20, 0.30],  # edge = +0.20 -> long
            [0.25, 0.30, 0.45],  # edge = -0.20 -> short
            [0.34, 0.33, 0.33],  # edge = +0.01 -> skipped at >= 0.05
        ]
    )
    rets = np.array([0.0050, -0.0030, -0.0100])
    sig = np.array([0.0040, 0.0040, 0.0010])

    sim = post_cost_directional_sim(
        term_probs=term_probs,
        terminal_returns=rets,
        sigma_h=sig,
        cost_floor=0.0015,
        edge_thresholds=(0.05,),
        n_coins=1,
    )
    row = sim[0]
    assert row["trades"] == 2
    assert row["win_rate"] == pytest.approx(1.0)
    # Gross avg = (50 bps + 30 bps) / 2 = +40 bps; Net avg = 40 - 15 = +25 bps
    assert row["avg_gross_bps"] == pytest.approx(40.0, abs=1e-6)
    assert row["avg_net_bps"] == pytest.approx(25.0, abs=1e-6)
    assert row["net_ret_per_coin_pct"] == pytest.approx(0.50, abs=1e-6)


def test_run_holdout_exam_end_to_end_and_bundle_roundtrip(tmp_path: Path) -> None:
    """Verify full Step 2.5 pipeline, holdout isolation, and saved V1 joblib bundles."""
    rng = np.random.default_rng(123)
    res_dir = tmp_path / "research"
    models_dir = tmp_path / "models" / "v1"
    res_dir.mkdir(parents=True)

    ladder_sigmas = [0.25, 0.5, 1.0, 1.5, 2.0]
    frozen = {
        "vol_model": "har_rv",
        "alpha_primary": 0.5,
        "alpha_sensitivity": 1.0,
        "cost_floor": 0.0015,
        "ladder_sigmas": ladder_sigmas,
        "holdout_start_utc": "2026-07-01T00:00:00+00:00",
        "horizons": {
            "1h": {"k_terminal": 0.33, "k_scenario": 0.69},
            "4h": {"k_terminal": 0.31, "k_scenario": 0.70},
            "24h": {"k_terminal": 0.30, "k_scenario": 0.68},
        },
    }
    (res_dir / "frozen_thresholds.json").write_text(json.dumps(frozen))

    # Spaced 24h apart so every horizon (1h, 4h, 24h) has clean non-overlapping days
    def _day_block(year: int, month: int, n_days: int) -> list[int]:
        base = int(datetime(year, month, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        return [base + i * 24 * HOUR_MS for i in range(n_days)]

    blocks = [
        ("train", _day_block(2024, 1, 140)),    # fit_core (< 2025-09-01)
        ("val", _day_block(2025, 9, 40)),       # early_stop (2025-09..12)
        ("val", _day_block(2026, 2, 40)),       # calibrate (2026-01..06)
        ("holdout", _day_block(2026, 7, 30)),   # final exam (>= 2026-07-01)
    ]

    all_feat_cols = list(FEATURE_SETS["model_e_full"])
    feat_rows = []
    label_rows_by_h: dict[int, list[dict]] = {1: [], 4: [], 24: []}
    touch_rows_by_h: dict[int, list[dict]] = {1: [], 4: [], 24: []}
    tfeat_rows_by_h: dict[int, list[dict]] = {1: [], 4: [], 24: []}

    for sym in ("BTC", "ETH", "SOL"):
        for split_name, ts_list in blocks:
            for ts in ts_list:
                f_rec = {"symbol": sym, "decision_time_ms": ts}
                for col in all_feat_cols:
                    if col == "is_btc":
                        f_rec[col] = 1.0 if sym == "BTC" else 0.0
                    elif col == "is_eth":
                        f_rec[col] = 1.0 if sym == "ETH" else 0.0
                    elif col == "is_sol":
                        f_rec[col] = 1.0 if sym == "SOL" else 0.0
                    else:
                        f_rec[col] = float(rng.normal(0.0, 1.0))
                feat_rows.append(f_rec)

                for h in (1, 4, 24):
                    l_rec = {
                        "symbol": sym,
                        "decision_time_ms": ts,
                        "split": split_name,
                        "is_non_overlapping": True,
                        "sigma_h": 0.005 * np.sqrt(h),
                        "terminal_return": float(rng.normal(0.0, 0.005 * np.sqrt(h))),
                        "terminal_class": TERMINAL_NAMES[int(rng.integers(0, 3))],
                        "scenario_alpha_05": SCENARIO_NAMES[int(rng.integers(0, 6))],
                        "scenario_alpha_10": SCENARIO_NAMES[int(rng.integers(0, 6))],
                    }
                    u_max = float(rng.exponential(0.8))
                    d_max = float(rng.exponential(0.8))
                    for m in ladder_sigmas:
                        l_rec[f"hit_up_{m:g}s"] = u_max >= m
                        l_rec[f"hit_dn_{m:g}s"] = d_max >= m
                    label_rows_by_h[h].append(l_rec)

                    t_obs = ts + 10 * 60_000
                    touch_rows_by_h[h].append(
                        {
                            "symbol": sym,
                            "decision_time_ms": ts,
                            "touch_observable_time_ms": t_obs,
                            "split": split_name,
                            "is_non_overlapping": True,
                            "minutes_remaining": float(h * 60 - 10),
                            "gave_back_half": bool(rng.random() < 0.30),
                            "reversed_past_start_intrawindow": bool(rng.random() < 0.25),
                            "reversed_past_start_at_end": bool(rng.random() < 0.12),
                        }
                    )
                    tf_rec = {
                        "symbol": sym,
                        "decision_time_ms": ts,
                        "touch_observable_time_ms": t_obs,
                    }
                    for col in TOUCH_FEATURES:
                        tf_rec[col] = float(rng.normal(0.0, 1.0))
                    tfeat_rows_by_h[h].append(tf_rec)

    pd.DataFrame(feat_rows).to_parquet(res_dir / "hourly_features.parquet", index=False)
    for h in (1, 4, 24):
        pd.DataFrame(label_rows_by_h[h]).to_parquet(res_dir / f"labels_{h}h.parquet", index=False)
        pd.DataFrame(touch_rows_by_h[h]).to_parquet(res_dir / f"touch_events_{h}h.parquet", index=False)
        pd.DataFrame(tfeat_rows_by_h[h]).to_parquet(res_dir / f"touch_features_{h}h.parquet", index=False)

    results = run_holdout_exam(res_dir=res_dir, models_dir=models_dir)
    assert (res_dir / "phase2_holdout_results.json").exists()
    assert (models_dir / "v1_manifest.json").exists()

    # Verify holdout counts (30 days * 3 coins = 90) and bundle save/load round-trip
    for h, fname, is_sh in (
        (1, "v1_bundle_1h.joblib", False),
        (4, "v1_bundle_4h.joblib", False),
        (24, "v1_bundle_24h_shadow.joblib", True),
    ):
        assert results["horizons"][f"{h}h"]["n_holdout"] == 90
        assert results["horizons"][f"{h}h"]["is_shadow"] is is_sh
        loaded = V1HorizonBundle.load(models_dir / fname)
        assert loaded.horizon_hours == h
        assert loaded.is_shadow is is_sh

        X_sample = rng.normal(0.0, 1.0, size=(5, len(loaded.feature_names)))
        preds = loaded.predict_hourly(X_sample)
        np.testing.assert_allclose(preds["terminal"].sum(axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(preds["scenario_alpha_05"].sum(axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(preds["scenario_alpha_10"].sum(axis=1), 1.0, atol=1e-5)
        assert np.all(np.diff(preds["ladder_up"], axis=1) <= 1e-12)
        assert np.all(np.diff(preds["ladder_dn"], axis=1) <= 1e-12)

        X_t = rng.normal(0.0, 1.0, size=(4, len(loaded.touch_feature_names)))
        rev_p = loaded.predict_touch_reversal(X_t)
        assert rev_p.shape == (4,)
        assert np.all((rev_p > 0) & (rev_p < 1))