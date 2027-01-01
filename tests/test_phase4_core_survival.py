"""Unit tests for Phase 4 Step 9C (Core Model 3: Discrete-Time Cloglog Survival Analysis)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from orb.research.phase4.causal_folds import run_step8_freeze_and_causal_baseline
from orb.research.phase4.core_survival import (
    _encode_interval_outcomes,
    cloglog_nll_and_grad,
    fit_cloglog_survival,
    format_survival_scoreboard,
    predict_cloglog_survival,
    run_all_core_survival,
)
from orb.research.phase4.evaluation import integrated_brier_score, survival_checkpoints
from orb.research.phase4.event_labels import (
    compute_causal_rv_1m,
    compute_horizon_labels,
    load_mark_price_grid,
)
from orb.research.phase4.historical_parsers import write_parquet_atomic
from orb.research.phase4.kaggle_bundle import export_kaggle_bundle

try:
    from tests.test_phase4_feature_builder import write_synthetic_phase4_dataset
except ImportError:
    from test_phase4_feature_builder import write_synthetic_phase4_dataset


def test_cloglog_analytic_gradient_matches_finite_differences_and_recovers_hazards() -> None:
    rng = np.random.default_rng(7)
    n, p = 3_000, 5
    checkpoints = (2, 4, 6, 8, 10, 12, 15)
    m = len(checkpoints)

    X = rng.standard_normal((n, p)).astype(np.float32)
    true_alpha = np.linspace(-3.8, -2.6, m)
    true_beta = np.array([0.8, -0.6, 0.4, 0.0, -0.3], dtype=np.float64)

    # Simulate exact discrete-time cloglog survival outcomes from true_alpha & true_beta
    eta = X.astype(np.float64) @ true_beta
    ev = np.zeros(n, dtype=bool)
    tf = np.full(n, -1, dtype=np.int16)
    for j, t_val in enumerate(checkpoints):
        h_j = -np.expm1(-np.exp(true_alpha[j] + eta))
        hit_now = (~ev) & (rng.random(n) < h_j)
        ev[hit_now] = True
        tf[hit_now] = int(t_val)

    # 1. Verify exact analytic gradient vs central finite differences to < 1e-7
    surv_c, ev_idx, ev_bins = _encode_interval_outcomes(ev, tf, checkpoints)
    theta0 = rng.normal(0.0, 0.4, size=m + p)
    theta0[:m] -= 3.0
    loss0, grad_a = cloglog_nll_and_grad(theta0, X, surv_c, ev_idx, ev_bins, m, l2_lambda=10.0)
    assert np.isfinite(loss0) and np.all(np.isfinite(grad_a))

    eps = 1e-6
    grad_num = np.empty_like(grad_a)
    for k in range(theta0.size):
        tp, tm = theta0.copy(), theta0.copy()
        tp[k] += eps
        tm[k] -= eps
        lp, _ = cloglog_nll_and_grad(tp, X, surv_c, ev_idx, ev_bins, m, l2_lambda=10.0)
        lm, _ = cloglog_nll_and_grad(tm, X, surv_c, ev_idx, ev_bins, m, l2_lambda=10.0)
        grad_num[k] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(grad_a, grad_num, rtol=1e-5, atol=1e-7)

    # 2. Verify MLE accurately recovers true_beta & beats constant survival IBS
    fit = fit_cloglog_survival(X, ev, tf, checkpoints, l2_lambda=1.0)
    assert fit.converged is True
    assert float(np.corrcoef(fit.beta, true_beta)[0, 1]) > 0.98

    surv, haz, eta_hat, lead = predict_cloglog_survival(fit, X)
    assert surv.shape == (n, m) and haz.shape == (n, m)
    assert float(np.min(surv)) >= 0.0 and float(np.max(surv)) <= 1.0
    assert bool(np.all(np.diff(surv, axis=1) <= 1e-12))  # strictly non-increasing survival curve
    assert float(np.min(lead)) >= 0.0 and float(np.max(lead)) <= 1.0

    ibs_model = integrated_brier_score(ev, tf, surv, checkpoints)
    const_surv = np.broadcast_to(np.mean(surv, axis=0, keepdims=True), surv.shape)
    ibs_const = integrated_brier_score(ev, tf, const_surv, checkpoints)
    assert ibs_model < ibs_const


def test_core_survival_end_to_end_track1_track2_and_bundle_parity(tmp_path: Path) -> None:
    start_ms, end_ms, _ = write_synthetic_phase4_dataset(
        tmp_path,
        n_days=24,
        start_dt=datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        frozen_day_idx=5,
        inject_pre_up_signal=True,
    )
    hist_dir = tmp_path / "historical" / "binance"
    lbl_dir = tmp_path / "research" / "phase4" / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    grid = load_mark_price_grid(hist_dir, "SOL", start_ms=start_ms, end_ms=end_ms, start_ym="2024-01", end_ym="2024-01")
    sig = compute_causal_rv_1m(grid["close"])
    tbl_15m, _, _ = compute_horizon_labels(grid, sig, horizon_min=15, warmup_min=1440)
    write_parquet_atomic(tbl_15m, lbl_dir / "sol_labels_15m.parquet")

    folds = (("F1_JAN15", "2024-01-15", "2024-01-19"), ("F2_JAN19", "2024-01-19", "2024-01-23"))
    base_sb = run_step8_freeze_and_causal_baseline(
        data_dir=tmp_path,
        symbol="SOL",
        horizons=("15m",),
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym="2024-01",
        end_ym="2024-01",
        track1_folds=folds,
        track2_folds=folds,
        track2_min_train_iso="2024-01-01",
        min_free_gb=0.1,
        verbose=False,
    )
    bundle_dir = tmp_path / "bundle"
    export_kaggle_bundle(
        tmp_path, bundle_dir, "SOL", ("15m",), start_ms, end_ms, "2024-01", "2024-01", min_free_gb=0.1, verbose=False
    )

    out_dir = tmp_path / "surv_out"
    sb = run_all_core_survival(
        data_dir=tmp_path,
        prepared_bundle_dir=bundle_dir,
        out_dir=out_dir,
        symbol="SOL",
        horizons=("15m",),
        track1_folds=folds,
        track2_folds=folds,
        track2_min_train_iso="2024-01-01",
        l2_grid=(1.0, 10.0),
        min_free_gb=0.1,
        verbose=False,
    )
    assert sb["spec_sha256"] == base_sb["spec_sha256"]
    assert set(sb["track1_pairwise_gates"]["15m"].keys()) == {"A_vs_Baseline", "B1_vs_A", "B1_vs_Baseline"}
    assert set(sb["track2_pairwise_gates"]["15m"].keys()) == {"A_vs_Baseline", "B1_vs_A", "B2_vs_B1", "B2_vs_Baseline"}

    b1_s = sb["track1_results"]["version_b1"]["15m"]
    b2_s = sb["track2_results"]["version_b2"]["15m"]
    assert b1_s["n_oof_windows"] == base_sb["track1_trade_flow_12fold"]["15m"]["n_oof_windows"]
    assert b2_s["n_oof_windows"] == base_sb["track2_live_depth_8fold"]["15m"]["n_oof_windows"]
    assert b1_s["overall"]["ibs"] is not None and b1_s["overall"]["ibs"] > 0.0
    assert sb["track1_pairwise_gates"]["15m"]["B1_vs_Baseline"]["timing_ibs"]["rel_improvement"] is not None

    # Verify OOF survival & hazard columns in float32 + monotonicity
    oof_p = out_dir / "research" / "phase4" / "models" / "oof" / "survival_t1_version_b1_15m.parquet"
    tbl = pq.read_table(oof_p)
    cps = survival_checkpoints(15)
    surv_mat = np.column_stack([tbl[f"surv_t{c}m"].to_numpy(zero_copy_only=False) for c in cps])
    assert surv_mat.dtype == np.float32
    assert bool(np.all(np.diff(surv_mat, axis=1) <= 1e-6))
    np.testing.assert_allclose(tbl["p_event_k"].to_numpy(zero_copy_only=False), 1.0 - surv_mat[:, -1], atol=1e-5)

    saved = json.loads((out_dir / "research" / "phase4" / "models" / "core_survival_scoreboard.json").read_text())
    txt = format_survival_scoreboard(saved)
    assert "CORE MODEL 3: DISCRETE-TIME CLOGLOG SURVIVAL" in txt
    assert "dIBS=" in txt and "B2_vs_B1" in txt