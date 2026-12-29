"""Unit & end-to-end tests for Phase 2 scoring rules, calibration, ladder, and models."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from orb.research.features import FEATURE_SETS, HOUR_MS, TOUCH_FEATURES
from orb.research.models import (
    SCENARIO_NAMES,
    TERMINAL_NAMES,
    TemperatureScaler,
    binary_brier,
    binary_ece,
    brier_skill_score,
    enforce_monotone_decreasing,
    fit_predict_binary,
    fit_predict_multiclass,
    multiclass_brier,
    multiclass_log_loss,
    random_walk_ladder_probs,
    random_walk_scenario_probs,
    random_walk_terminal_probs,
)
from orb.research.run_phase2_eval import run_evaluation


def test_random_walk_analytical_benchmarks() -> None:
    term = random_walk_terminal_probs(0.4307)
    assert len(term) == 3
    assert np.sum(term) == pytest.approx(1.0, abs=1e-6)
    assert term[0] == pytest.approx(1 / 3, abs=0.005)
    assert term[1] == pytest.approx(1 / 3, abs=0.005)
    assert term[2] == pytest.approx(1 / 3, abs=0.005)

    ladder = random_walk_ladder_probs((0.25, 0.5, 1.0, 1.5, 2.0))
    assert ladder[0] == pytest.approx(0.8026, abs=0.002)
    assert ladder[1] == pytest.approx(0.6171, abs=0.002)
    assert ladder[2] == pytest.approx(0.3173, abs=0.002)
    assert ladder[4] == pytest.approx(0.0455, abs=0.002)
    assert np.all(np.diff(ladder) < 0)

    scen = random_walk_scenario_probs(k_scenario=0.70, alpha=0.5, n_paths=10_000)
    assert len(scen) == 6
    assert np.sum(scen) == pytest.approx(1.0, abs=1e-6)
    assert np.all(scen > 0.01)


def test_monotone_ladder_projection_preserves_scale_and_fixes_inversions() -> None:
    raw = np.array(
        [
            [0.75, 0.60, 0.40, 0.20, 0.05],  # already monotone (sums to 2.0, NOT 1.0!)
            [0.50, 0.70, 0.30, 0.40, 0.10],  # inverted rungs!
        ]
    )
    fixed = enforce_monotone_decreasing(raw)
    assert np.all(np.diff(fixed, axis=1) <= 1e-12)
    # Non-exclusive ladder probabilities MUST keep their true scale (not sum to 1)
    assert fixed[0] == pytest.approx(raw[0], abs=1e-5)
    assert fixed[1, 0] == pytest.approx(0.60, abs=1e-5)
    assert fixed[1, 1] == pytest.approx(0.60, abs=1e-5)
    assert fixed[1, 2] == pytest.approx(0.35, abs=1e-5)
    assert fixed[1, 3] == pytest.approx(0.35, abs=1e-5)


def test_temperature_scaler_improves_overconfident_probabilities() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    true_p = np.column_stack([np.full(n, 0.25), np.full(n, 0.50), np.full(n, 0.25)])
    y = np.array([rng.choice(3, p=true_p[i]) for i in range(n)])

    # Artificially sharpen (overconfident) logits by 3x
    overconf = np.exp(np.log(true_p) * 3.0)
    overconf /= overconf.sum(axis=1, keepdims=True)

    loss_before = multiclass_log_loss(y, overconf)
    scaler = TemperatureScaler().fit_multiclass(overconf, y)
    cal = scaler.transform_multiclass(overconf)
    loss_after = multiclass_log_loss(y, cal)

    assert scaler.temperature > 1.5
    assert loss_after < loss_before
    np.testing.assert_allclose(np.sum(cal, axis=1), 1.0, atol=1e-5)


def test_fit_predict_multiclass_and_binary_beat_baseline_on_signal() -> None:
    rng = np.random.default_rng(42)
    n = 1800
    X = rng.normal(0.0, 1.0, size=(n, 4))
    # Clear synthetic signal for both binary and 6-class targets
    logits_bin = 1.8 * X[:, 0] - 1.2 * X[:, 1]
    y_bin = (rng.uniform(0, 1, size=n) < (1.0 / (1.0 + np.exp(-logits_bin)))).astype(float)

    scores = np.column_stack(
        [
            X[:, 0] + X[:, 1],
            2.0 * X[:, 0],
            -X[:, 0] + X[:, 2],
            -2.0 * X[:, 0],
            X[:, 0] - X[:, 2],
            -np.abs(X[:, 0]) + X[:, 3],
        ]
    )
    y_multi = np.argmax(scores + rng.normal(0, 0.5, size=scores.shape), axis=1)

    f_names = ["f0", "f1", "f2", "f3"]
    s_fit, s_es, s_cal = slice(0, 1000), slice(1000, 1250), slice(1250, 1500)
    s_val = slice(1500, 1800)

    # Multiclass check (both logit and lgbm)
    base_p = np.tile(np.bincount(y_multi[:1500], minlength=6) / 1500.0, (300, 1))
    ref_mc = multiclass_brier(y_multi[s_val], base_p)
    for kind in ("logit", "lgbm"):
        res = fit_predict_multiclass(
            kind, f_names, X[s_fit], y_multi[s_fit], X[s_es], y_multi[s_es],
            X[s_cal], y_multi[s_cal], X[s_val], n_classes=6,
        )
        assert res.val_probs.shape == (300, 6)
        assert np.all(np.isfinite(res.val_probs))
        np.testing.assert_allclose(res.val_probs.sum(axis=1), 1.0, atol=1e-5)
        assert brier_skill_score(multiclass_brier(y_multi[s_val], res.val_probs), ref_mc) > 0.10

    # Binary check (both logit and lgbm)
    ref_bin = binary_brier(y_bin[s_val], np.full(300, float(np.mean(y_bin[:1500]))))
    for kind in ("logit", "lgbm"):
        res = fit_predict_binary(
            kind, f_names, X[s_fit], y_bin[s_fit], X[s_es], y_bin[s_es],
            X[s_cal], y_bin[s_cal], X[s_val],
        )
        assert res.val_probs.shape == (300,)
        assert np.all((res.val_probs > 0) & (res.val_probs < 1))
        assert brier_skill_score(binary_brier(y_bin[s_val], res.val_probs), ref_bin) > 0.15
        assert binary_ece(y_bin[s_val], res.val_probs) < 0.15


def test_run_evaluation_end_to_end_and_holdout_blind(tmp_path: Path) -> None:
    """Verify full pipeline executes cleanly and strictly ignores holdout rows."""
    rng = np.random.default_rng(99)
    ladder_sigmas = [0.25, 0.5, 1.0, 1.5, 2.0]
    frozen = {
        "vol_model": "har_rv",
        "alpha_primary": 0.5,
        "ladder_sigmas": ladder_sigmas,
        "horizons": {
            "1h": {"k_terminal": 0.33, "k_scenario": 0.69},
            "4h": {"k_terminal": 0.31, "k_scenario": 0.70},
        },
    }
    (tmp_path / "frozen_thresholds.json").write_text(json.dumps(frozen))

    # Build timestamps spanning fit_core, es, cal, val, and holdout (with purge room)
    def _ts_block(year: int, month: int, n_hours: int) -> list[int]:
        base = int(datetime(year, month, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
        return [base + i * 4 * HOUR_MS for i in range(n_hours)]

    blocks = [
        ("train", _ts_block(2024, 1, 140)),   # fit_core
        ("train", _ts_block(2024, 10, 40)),   # early_stop
        ("train", _ts_block(2025, 2, 40)),    # calibrate
        ("val", _ts_block(2025, 8, 50)),      # validation
        ("holdout", _ts_block(2026, 8, 30)),  # MUST be strictly dropped
    ]

    all_feat_cols = list(FEATURE_SETS["model_e_full"])
    feat_rows = []
    label_rows_by_h: dict[int, list[dict]] = {1: [], 4: []}
    touch_rows_by_h: dict[int, list[dict]] = {1: [], 4: []}
    tfeat_rows_by_h: dict[int, list[dict]] = {1: [], 4: []}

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

                for h in (1, 4):
                    l_rec = {
                        "symbol": sym,
                        "decision_time_ms": ts,
                        "split": split_name,
                        "is_non_overlapping": True,
                        "terminal_class": TERMINAL_NAMES[int(rng.integers(0, 3))],
                        "scenario_alpha_05": SCENARIO_NAMES[int(rng.integers(0, 6))],
                    }
                    # Nested monotone hits for realism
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
                            "gave_back_half": bool(rng.random() < 0.3),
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

    pd.DataFrame(feat_rows).to_parquet(tmp_path / "hourly_features.parquet", index=False)
    for h in (1, 4):
        pd.DataFrame(label_rows_by_h[h]).to_parquet(tmp_path / f"labels_{h}h.parquet", index=False)
        pd.DataFrame(touch_rows_by_h[h]).to_parquet(tmp_path / f"touch_events_{h}h.parquet", index=False)
        pd.DataFrame(tfeat_rows_by_h[h]).to_parquet(tmp_path / f"touch_features_{h}h.parquet", index=False)

    results = run_evaluation(tmp_path)
    assert (tmp_path / "phase2_val_results.json").exists()
    for h_key in ("1h", "4h"):
        # Validation has 50 timestamps * 3 coins = 150 rows; 30 holdout rows MUST be excluded!
        assert results["horizons"][h_key]["terminal"]["n_val"] == 150
        assert results["horizons"][h_key]["scenarios"]["n_val"] == 150
        assert results["horizons"][h_key]["touch_reversals"]["n_val"] == 150
        assert len(results["horizons"][h_key]["target_ladder"]["per_rung"]) == 5