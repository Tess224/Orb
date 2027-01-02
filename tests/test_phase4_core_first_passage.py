"""Unit tests for Phase 4 Step 9D (Core Model 4: First-Passage Barrier Models)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from orb.research.phase4.causal_folds import run_step8_freeze_and_causal_baseline
from orb.research.phase4.core_first_passage import (
    APPROXIMATION_NOTE,
    _cause_cloglog_nll_grad,
    asymmetric_log_barriers,
    drift_diffusion_barrier_probs,
    encode_competing_risk_outcomes,
    fit_cause_specific_cloglog,
    format_first_passage_scoreboard,
    one_sided_touch_prob,
    predict_competing_risks_cif,
    run_all_core_first_passage,
    two_sided_unconditional_up_first,
    two_sided_up_first_by_T,
)
from orb.research.phase4.evaluation import brier_score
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


def test_drift_diffusion_barriers_match_monte_carlo_and_avoid_overflow() -> None:
    """Verify exact one-sided and two-sided Method-of-Images formulas via Monte Carlo."""
    rng = np.random.default_rng(123)
    n_paths = 25_000
    n_steps = 500
    dt = 1.0 / n_steps
    sqrt_dt = np.sqrt(dt)

    # Asymmetric barriers theta_k = 0.08 -> a = log(1.08)=0.07696, b = -log(0.92)=0.08338
    theta = np.array([0.08], dtype=np.float64)
    a, b = asymmetric_log_barriers(theta)
    assert float(b[0]) > float(a[0]) > 0.0

    for m_val, s_val in [(0.04, 0.12), (-0.05, 0.11), (0.0, 0.10)]:
        dW = rng.standard_normal((n_paths, n_steps))
        increments = m_val * dt + s_val * sqrt_dt * dW
        paths = np.cumsum(increments, axis=1)

        hit_up = np.max(paths, axis=1) >= a[0]
        hit_dn = np.min(paths, axis=1) <= -b[0]
        t_up = np.where(hit_up, np.argmax(paths >= a[0], axis=1), n_steps + 1)
        t_dn = np.where(hit_dn, np.argmax(paths <= -b[0], axis=1), n_steps + 1)
        up_first = hit_up & (t_up < t_dn)
        dn_first = hit_dn & (t_dn < t_up)
        any_exit = hit_up | hit_dn

        mc_up_touch = float(np.mean(hit_up))
        mc_dn_touch = float(np.mean(hit_dn))
        mc_up_first = float(np.mean(up_first))
        mc_dn_first = float(np.mean(dn_first))
        mc_cond_up = float(np.sum(up_first) / max(np.sum(up_first | dn_first), 1))

        pr = drift_diffusion_barrier_probs(theta, np.array([m_val]), np.array([s_val]), n_images=8)
        # Discrete grid slightly under-hits continuous BM by ~O(sqrt(dt)*0.58)
        assert abs(float(pr["p_up_touch"][0]) - mc_up_touch) < 0.035
        assert abs(float(pr["p_dn_touch"][0]) - mc_dn_touch) < 0.035
        assert abs(float(pr["p_up_first"][0]) - mc_up_first) < 0.035
        assert abs(float(pr["p_dn_first"][0]) - mc_dn_first) < 0.035
        assert abs(float(pr["p_up_before_down_cond"][0]) - mc_cond_up) < 0.015
        assert abs(float(pr["p_any"][0]) - float(np.mean(any_exit))) < 0.035
        # Exact theoretical ordering: one-sided touch >= competing first exit
        assert float(pr["p_up_touch"][0]) >= float(pr["p_up_first"][0]) - 1e-12
        assert float(pr["p_dn_touch"][0]) >= float(pr["p_dn_first"][0]) - 1e-12

    # Explicitly verify exact two-sided competing barriers != naive ratio of one-sided touches
    pr_hi = drift_diffusion_barrier_probs(np.array([0.05]), np.array([0.12]), np.array([0.18]), n_images=8)
    assert float(pr_hi["p_up_touch"][0] + pr_hi["p_dn_touch"][0]) > 1.4
    assert float(pr_hi["p_up_first"][0] + pr_hi["p_dn_first"][0]) <= 1.0 + 1e-12
    naive_ratio = float(pr_hi["p_up_touch"][0] / (pr_hi["p_up_touch"][0] + pr_hi["p_dn_touch"][0]))
    exact_cond = float(pr_hi["p_up_before_down_cond"][0])
    assert abs(exact_cond - naive_ratio) > 0.005

    # Strong asymmetric corridor (a=0.02, b=0.08, zero drift): exact ~0.80 vs naive ~0.55
    pu_asym = float(two_sided_up_first_by_T(np.array([0.02]), np.array([0.08]), np.array([0.0]), np.array([0.25]))[0])
    pd_asym = float(two_sided_up_first_by_T(np.array([0.08]), np.array([0.02]), np.array([0.0]), np.array([0.25]))[0])
    one_u = float(one_sided_touch_prob(np.array([0.02]), np.array([0.0]), np.array([0.25]))[0])
    one_d = float(one_sided_touch_prob(np.array([0.08]), np.array([0.0]), np.array([0.25]))[0])
    assert abs((pu_asym / (pu_asym + pd_asym)) - (one_u / (one_u + one_d))) > 0.20

    # Exact zero-drift limit for unconditional P(tau_+a < tau_-b) = b / (a + b)
    p_zero = two_sided_unconditional_up_first(a, b, np.array([0.0]), np.array([0.10]))
    np.testing.assert_allclose(p_zero, b / (a + b), atol=1e-10)

    # Overflow-free across extreme drift / volatility combinations
    ext_th = np.array([0.01, 0.05, 0.20, 0.50, 0.005], dtype=np.float64)
    ext_m = np.array([5.0, -5.0, 0.0, 1e-10, -2.0], dtype=np.float64)
    ext_s = np.array([0.01, 0.01, 5.0, 0.001, 0.02], dtype=np.float64)
    pr_ext = drift_diffusion_barrier_probs(ext_th, ext_m, ext_s, n_images=8)
    for k, arr in pr_ext.items():
        assert bool(np.all(np.isfinite(arr))), f"Non-finite values in {k}: {arr}"
        assert float(np.min(arr)) >= 0.0 and float(np.max(arr)) <= 1.0


def test_competing_risks_cloglog_gradient_and_cif_recovery() -> None:
    """Verify cause-specific analytic gradient (<1e-7) and exact competing-risks CIF recovery."""
    rng = np.random.default_rng(99)
    n, p = 6_000, 4
    checkpoints = (2, 4, 6, 8, 10, 12, 15)
    m = len(checkpoints)

    X64 = rng.standard_normal((n, p)).astype(np.float64)
    alpha_u = np.linspace(-4.2, -3.4, m)
    alpha_d = np.linspace(-4.3, -3.5, m)
    beta_u = np.array([0.9, -0.5, 0.4, 0.0], dtype=np.float64)
    beta_d = np.array([-0.8, 0.6, 0.3, -0.2], dtype=np.float64)

    # Simulate exact grouped continuous-time competing risks
    lam_u = np.exp(X64 @ beta_u)[:, None] * np.exp(alpha_u)[None, :]
    lam_d = np.exp(X64 @ beta_d)[:, None] * np.exp(alpha_d)[None, :]
    fh = np.zeros(n, dtype=np.int8)
    tf = np.full(n, -1, dtype=np.int16)
    for j, t_val in enumerate(checkpoints):
        alive = fh == 0
        lt = lam_u[:, j] + lam_d[:, j]
        p_exit = -np.expm1(-lt)
        exits = alive & (rng.random(n) < p_exit)
        if bool(np.any(exits)):
            prob_up = lam_u[exits, j] / np.maximum(lt[exits], 1e-18)
            is_up = rng.random(int(np.count_nonzero(exits))) < prob_up
            fh[exits] = np.where(is_up, 1, -1).astype(np.int8)
            tf[exits] = int(t_val)

    # 1. Exact analytic gradient check vs central finite differences (including competing censoring)
    sc, ev_idx, ev_bins = encode_competing_risk_outcomes(fh, tf, 1, checkpoints)
    theta0 = rng.normal(0.0, 0.3, size=m + p)
    theta0[:m] -= 3.5
    _, grad_a = _cause_cloglog_nll_grad(theta0, X64, sc, ev_idx, ev_bins, m, l2_lambda=10.0)
    eps = 1e-6
    grad_num = np.empty_like(grad_a)
    for k in range(theta0.size):
        tp, tm = theta0.copy(), theta0.copy()
        tp[k] += eps
        tm[k] -= eps
        lp, _ = _cause_cloglog_nll_grad(tp, X64, sc, ev_idx, ev_bins, m, l2_lambda=10.0)
        lm, _ = _cause_cloglog_nll_grad(tm, X64, sc, ev_idx, ev_bins, m, l2_lambda=10.0)
        grad_num[k] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(grad_a, grad_num, rtol=1e-5, atol=1e-7)

    # 2. Fit both cause-specific hazards on float32 X and verify recovery + exact CIF identities
    X32 = X64.astype(np.float32)
    fit_u = fit_cause_specific_cloglog(X32, fh, tf, 1, checkpoints, l2_lambda=1.0)
    fit_d = fit_cause_specific_cloglog(X32, fh, tf, -1, checkpoints, l2_lambda=1.0)
    assert float(np.corrcoef(fit_u.beta, beta_u)[0, 1]) > 0.96
    assert float(np.corrcoef(fit_d.beta, beta_d)[0, 1]) > 0.96

    pr = predict_competing_risks_cif(fit_u, fit_d, X32)
    np.testing.assert_allclose(pr["cif_up"] + pr["cif_dn"], pr["p_any"], atol=1e-12)
    assert bool(np.all(pr["p_up_touch"] >= pr["cif_up"] - 1e-12))
    assert bool(np.all(pr["p_dn_touch"] >= pr["cif_dn"] - 1e-12))
    assert bool(np.all(np.diff(pr["surv_both"], axis=1) <= 1e-12))

    # Direction-first discrimination must strongly beat 0.25 coin-flip Brier
    dm = (fh == 1) | (fh == -1)
    y_up = (fh[dm] == 1).astype(np.float64)
    assert brier_score(y_up, pr["p_up_before_down"][dm]) < 0.18


def test_core_first_passage_end_to_end_both_variants_and_tracks(tmp_path: Path) -> None:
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

    out_dir = tmp_path / "fp_out"
    sb = run_all_core_first_passage(
        data_dir=tmp_path,
        prepared_bundle_dir=bundle_dir,
        out_dir=out_dir,
        symbol="SOL",
        horizons=("15m",),
        track1_folds=folds,
        track2_folds=folds,
        track2_min_train_iso="2024-01-01",
        cr_l2_grid=(1.0, 10.0),
        min_free_gb=0.1,
        verbose=False,
    )
    assert sb["spec_sha256"] == base_sb["spec_sha256"]
    assert sb["documented_approximation_note"] == APPROXIMATION_NOTE
    assert set(sb["variants"].keys()) == {"drift_diffusion", "competing_risks"}

    for v_name in ("drift_diffusion", "competing_risks"):
        vb = sb["variants"][v_name]
        assert set(vb["track1_pairwise_gates"]["15m"].keys()) == {"A_vs_Baseline", "B1_vs_A", "B1_vs_Baseline"}
        assert set(vb["track2_pairwise_gates"]["15m"].keys()) == {"A_vs_Baseline", "B1_vs_A", "B2_vs_B1", "B2_vs_Baseline"}
        b1_s = vb["track1_results"]["version_b1"]["15m"]
        b2_s = vb["track2_results"]["version_b2"]["15m"]
        assert b1_s["n_oof_windows"] == base_sb["track1_trade_flow_12fold"]["15m"]["n_oof_windows"]
        assert b2_s["n_oof_windows"] == base_sb["track2_live_depth_8fold"]["15m"]["n_oof_windows"]
        assert b1_s["overall"]["fp_up_touch_brier"] is not None
        assert b1_s["overall"]["fp_down_touch_brier"] is not None
        assert b1_s["overall"]["ibs"] is not None

    # Check OOF Parquet schemas & probability bounds
    dd_tbl = pq.read_table(out_dir / "research" / "phase4" / "models" / "oof" / "fp_drift_diffusion_t1_version_b1_15m.parquet")
    cr_tbl = pq.read_table(out_dir / "research" / "phase4" / "models" / "oof" / "fp_competing_risks_t1_version_b1_15m.parquet")
    for col in ("p_event_k", "p_hit_up_k", "p_hit_down_k", "p_up_before_down", "p_up_before_down_inf"):
        arr = dd_tbl[col].to_numpy(zero_copy_only=False)
        assert arr.dtype == np.float32
        assert float(np.min(arr)) >= 0.0 and float(np.max(arr)) <= 1.0
    for col in ("p_event_k", "p_hit_up_k", "p_hit_down_k", "cif_up", "cif_down", "p_up_before_down"):
        arr = cr_tbl[col].to_numpy(zero_copy_only=False)
        assert arr.dtype == np.float32
        assert float(np.min(arr)) >= 0.0 and float(np.max(arr)) <= 1.0

    saved = json.loads((out_dir / "research" / "phase4" / "models" / "core_first_passage_scoreboard.json").read_text())
    txt = format_first_passage_scoreboard(saved)
    assert "VARIANT A — EXACT LOG-SPACE DRIFT-DIFFUSION" in txt
    assert "VARIANT B — COMPETING-RISKS CLOGLOG HAZARDS" in txt
    assert "B2_vs_B1" in txt