"""Unit tests for Phase 4 Step 10A (Challenger 1: Multivariate Marked Hawkes Processes)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from orb.research.phase4.causal_folds import run_step8_freeze_and_causal_baseline
from orb.research.phase4.challenger_hawkes import (
    HALF_LIVES_MIN,
    MAX_SPECTRAL_RADIUS,
    RHOS,
    HawkesEventStreams,
    compute_recursive_kernel_basis,
    export_step10_1m_streams,
    extract_hawkes_events,
    fit_hawkes_mle,
    format_hawkes_scoreboard,
    hawkes_channel_nll_and_grad,
    run_all_challenger_hawkes,
    transform_hawkes_features,
)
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


def test_hawkes_mle_analytic_gradient_and_branching_matrix_recovery() -> None:
    """Verify exact analytic gradient (<1e-7), parameter recovery, and rho(G) < 0.99."""
    rng = np.random.default_rng(42)
    n = 40_000
    c = 4
    k_cnt = len(HALF_LIVES_MIN)

    true_mu = np.array([0.015, 0.012, 0.010, 0.008], dtype=np.float64)
    true_alpha = np.zeros((c, c, k_cnt), dtype=np.float64)
    # Strong self-excitation on fast 5m kernel + BTC->SOL cross-excitation on 5m & 20m kernels
    true_alpha[0, 0, 0] = 0.45
    true_alpha[1, 1, 0] = 0.40
    true_alpha[2, 2, 0] = 0.30
    true_alpha[2, 3, 0] = 0.35
    true_alpha[2, 3, 1] = 0.15
    true_alpha[3, 3, 1] = 0.35
    true_G = np.sum(true_alpha, axis=2)

    # Simulate exact discrete-time marked Hawkes process with unit-mean exponential marks
    events = np.zeros((n, c), dtype=bool)
    marks = np.zeros((n, c), dtype=np.float32)
    r_state = np.zeros((c, k_cnt), dtype=np.float64)
    rhos_arr = np.asarray(RHOS, dtype=np.float64)

    for t in range(n):
        lam = true_mu + np.einsum("ijk,jk->i", true_alpha, r_state)
        p_ev = 1.0 - np.exp(-np.clip(lam, 0.0, 5.0))
        hit = rng.random(c) < p_ev
        events[t] = hit
        if bool(np.any(hit)):
            m_draw = rng.exponential(scale=1.0, size=c)
            marks[t] = np.where(hit, m_draw, 0.0).astype(np.float32)
        r_state = r_state * rhos_arr[None, :] + (1.0 - rhos_arr[None, :]) * marks[t][:, None]

    basis = compute_recursive_kernel_basis(marks, rhos=RHOS)
    streams = HawkesEventStreams(
        open_time_ms=np.arange(n, dtype=np.int64) * 60_000,
        channel_names=("ch0_buy_surge", "ch1_sell_surge", "ch2_sol_jump", "ch3_btc_shock"),
        events=events,
        marks=marks,
        raw_basis=basis,
        valid_mask=np.ones(n, dtype=bool),
    )

    # 1. Finite-difference verification of exact analytic channel gradient (< 1e-7)
    ev0 = events[:, 2]
    phi_ev = basis[ev0].reshape(int(np.count_nonzero(ev0)), c * k_cnt).astype(np.float64)
    phi_sum = np.sum(basis.reshape(n, c * k_cnt), axis=0, dtype=np.float64)
    p0 = np.full(1 + c * k_cnt, 0.03, dtype=np.float64)
    p0[0] = 0.012
    loss0, grad_a = hawkes_channel_nll_and_grad(p0, phi_ev, phi_sum, float(n), l2_penalty=5.0)
    assert np.isfinite(loss0) and np.all(np.isfinite(grad_a))

    eps = 1e-6
    grad_num = np.empty_like(grad_a)
    for idx_p in range(p0.size):
        pp, pm = p0.copy(), p0.copy()
        pp[idx_p] += eps
        pm[idx_p] -= eps
        lp, _ = hawkes_channel_nll_and_grad(pp, phi_ev, phi_sum, float(n), l2_penalty=5.0)
        lm, _ = hawkes_channel_nll_and_grad(pm, phi_ev, phi_sum, float(n), l2_penalty=5.0)
        grad_num[idx_p] = (lp - lm) / (2.0 * eps)
    np.testing.assert_allclose(grad_a, grad_num, rtol=1e-5, atol=1e-7)

    # 2. Verify full multivariate MLE recovers true mu & branching matrix cleanly
    fit = fit_hawkes_mle(streams, np.ones(n, dtype=bool), l2_penalty=1.0)
    assert fit.spectral_radius < MAX_SPECTRAL_RADIUS
    assert bool(np.all(fit.alpha >= 0.0))
    assert float(np.corrcoef(fit.branching_matrix.ravel(), true_G.ravel())[0, 1]) > 0.96
    np.testing.assert_allclose(fit.mu, true_mu, rtol=0.25, atol=0.005)
    # Cross-excitation BTC (j=3) -> SOL (i=2) must be strongly recovered
    assert float(fit.branching_matrix[2, 3]) > 0.35

    # 3. Verify derived features are finite and properly bounded
    X_f, fnames = transform_hawkes_features(fit, streams, np.arange(100, 1000, 5))
    assert X_f.shape == (180, len(fnames)) and X_f.dtype == np.float32
    assert bool(np.all(np.isfinite(X_f)))


def test_hawkes_strict_causality_under_future_shock() -> None:
    """Perturbing bars >= t_cut must leave events, basis, and Hawkes features <= t_cut bit-identical."""
    rng = np.random.default_rng(7)
    n = 3_600  # 2.5 days of 1m bars
    ts = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * 60_000
    sol_c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    btc_c = 50_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0015, n)))
    bq = rng.lognormal(10.0, 0.8, n)
    sq = rng.lognormal(10.0, 0.8, n)

    dec_idx = np.arange(1500, n, 5, dtype=np.intp)
    dec_ts = ts[dec_idx]
    dec_dchg = rng.normal(0.0, 0.08, dec_idx.size)
    dec_live = np.ones(dec_idx.size, dtype=bool)

    cut_pos = 2_400
    cut_ts = int(ts[cut_pos])
    # Shock every 1m bar >= cut_pos and every 5m decision slot strictly > cut_pos
    sol_c_sh = sol_c.copy()
    btc_c_sh = btc_c.copy()
    bq_sh = bq.copy()
    sq_sh = sq.copy()
    sol_c_sh[cut_pos:] *= 5.0
    btc_c_sh[cut_pos:] *= 4.0
    bq_sh[cut_pos:] *= 500.0
    sq_sh[cut_pos:] *= 0.01
    dec_dchg_sh = dec_dchg.copy()
    dec_dchg_sh[dec_ts > cut_ts] = -0.95

    st1 = extract_hawkes_events(
        ts, sol_c, bq, sq, btc_c,
        dec_open_time_ms=dec_ts, dec_tot_depth_chg_5m=dec_dchg, dec_live_depth_mask=dec_live,
        include_depth_channel=True,
    )
    st2 = extract_hawkes_events(
        ts, sol_c_sh, bq_sh, sq_sh, btc_c_sh,
        dec_open_time_ms=dec_ts, dec_tot_depth_chg_5m=dec_dchg_sh, dec_live_depth_mask=dec_live,
        include_depth_channel=True,
    )

    # All pre-event basis states at <= cut_pos depend strictly on bars <= cut_pos - 1 -> bit-identical!
    np.testing.assert_array_equal(st1.raw_basis[: cut_pos + 1], st2.raw_basis[: cut_pos + 1])

    tr_mask = ts < cut_ts
    fit1 = fit_hawkes_mle(st1, tr_mask, l2_penalty=10.0)
    fit2 = fit_hawkes_mle(st2, tr_mask, l2_penalty=10.0)
    np.testing.assert_array_equal(fit1.mu, fit2.mu)
    np.testing.assert_array_equal(fit1.alpha, fit2.alpha)

    slots_before = dec_idx[dec_idx <= cut_pos]
    X1, _ = transform_hawkes_features(fit1, st1, slots_before)
    X2, _ = transform_hawkes_features(fit2, st2, slots_before)
    np.testing.assert_array_equal(X1, X2)


def test_challenger_hawkes_end_to_end_export_streams_and_bundle_parity(tmp_path: Path) -> None:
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
    streams_p = export_step10_1m_streams(
        tmp_path, bundle_dir / "step10_1m_streams_dev.parquet",
        symbol="SOL", start_ms=start_ms, end_ms=end_ms, start_ym="2024-01", end_ym="2024-01", verbose=False,
    )
    assert streams_p.exists()

    out_dir = tmp_path / "hk_out"
    sb = run_all_challenger_hawkes(
        data_dir=tmp_path,
        prepared_bundle_dir=bundle_dir,
        streams_path=streams_p,
        out_dir=out_dir,
        symbol="SOL",
        horizons=("15m",),
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym="2024-01",
        end_ym="2024-01",
        track1_folds=folds,
        track2_folds=folds,
        track2_min_train_iso="2024-01-01",
        c_grid=(0.1, 1.0),
        min_free_gb=0.1,
        verbose=False,
    )
    assert sb["spec_sha256"] == base_sb["spec_sha256"]
    assert set(sb["track1_pairwise_gates"]["15m"].keys()) == {"hawkes_pure_vs_Baseline", "baseline_plus_hawkes_vs_Baseline"}
    assert set(sb["track2_pairwise_gates"]["15m"].keys()) == {"hawkes_pure_vs_Baseline", "baseline_plus_hawkes_vs_Baseline"}

    t1_bh = sb["track1_results"]["baseline_plus_hawkes"]["15m"]
    t2_bh = sb["track2_results"]["baseline_plus_hawkes"]["15m"]
    assert t1_bh["n_oof_windows"] == base_sb["track1_trade_flow_12fold"]["15m"]["n_oof_windows"]
    assert t2_bh["n_oof_windows"] == base_sb["track2_live_depth_8fold"]["15m"]["n_oof_windows"]
    assert t1_bh["mean_spectral_radius"] < MAX_SPECTRAL_RADIUS
    assert t2_bh["mean_spectral_radius"] < MAX_SPECTRAL_RADIUS

    # Verify saved causal Hawkes feature Parquets for Step 11 reuse
    f_t1 = pq.read_table(out_dir / "research" / "phase4" / "models" / "oof" / "hawkes_features_t1_15m.parquet")
    f_t2 = pq.read_table(out_dir / "research" / "phase4" / "models" / "oof" / "hawkes_features_t2_15m.parquet")
    assert f_t1.num_rows == t1_bh["n_oof_windows"]
    assert f_t2.num_rows == t2_bh["n_oof_windows"]
    assert "hawkes_depth_to_jump_share" in f_t2.column_names
    assert "hawkes_depth_to_jump_share" not in f_t1.column_names

    saved = json.loads((out_dir / "research" / "phase4" / "models" / "challenger_hawkes_scoreboard.json").read_text())
    txt = format_hawkes_scoreboard(saved)
    assert "CHALLENGER 1: MULTIVARIATE MARKED HAWKES" in txt
    assert "baseline_plus_hawkes" in txt