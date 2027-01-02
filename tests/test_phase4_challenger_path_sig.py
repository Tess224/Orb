"""Unit tests for Phase 4 Step 10B (Challenger 2: Truncated Depth-2 Path Signatures)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from orb.research.phase4.causal_folds import run_step8_freeze_and_causal_baseline
from orb.research.phase4.challenger_hawkes import export_step10_1m_streams
from orb.research.phase4.challenger_path_sig import (
    TRACK1_PSIG_NAMES,
    TRACK2_PSIG_NAMES,
    build_path_signature_features,
    compute_depth2_signature_batch,
    format_path_sig_scoreboard,
    pack_depth2_signature_features,
    run_all_challenger_path_sig,
)
from orb.research.phase4.event_labels import (
    compute_causal_rv_1m,
    compute_horizon_labels,
    load_mark_price_grid,
)
from orb.research.phase4.experiment_spec import PATH_SIGNATURE_SPEC
from orb.research.phase4.historical_parsers import write_parquet_atomic
from orb.research.phase4.kaggle_bundle import export_kaggle_bundle

try:
    from tests.test_phase4_feature_builder import write_synthetic_phase4_dataset
except ImportError:
    from test_phase4_feature_builder import write_synthetic_phase4_dataset


def test_depth2_signature_chen_shuffle_and_levy_area_identities() -> None:
    """Verify exact Chen's identity, shuffle identity, analytic Levy areas, and frozen dims."""
    assert len(TRACK1_PSIG_NAMES) == int(PATH_SIGNATURE_SPEC["track1_path"]["feature_count"]) == 60
    assert len(TRACK2_PSIG_NAMES) == int(PATH_SIGNATURE_SPEC["track2_live_depth_path"]["feature_count"]) == 84
    assert len(set(TRACK1_PSIG_NAMES)) == 60
    assert len(set(TRACK2_PSIG_NAMES)) == 84

    rng = np.random.default_rng(123)
    deltas = rng.normal(0.0, 1.0, size=(32, 20, 5))
    s1, s2, a2 = compute_depth2_signature_batch(deltas)

    # 1. Exact shuffle identity: S^{i,j} + S^{j,i} == S^i * S^j
    outer = np.einsum("bi,bj->bij", s1, s1)
    np.testing.assert_allclose(s2 + np.swapaxes(s2, 1, 2), outer, rtol=1e-13, atol=1e-13)

    # 2. Exact antisymmetry of Levy areas: A^{i,j} == -A^{j,i} and A^{i,i} == 0
    np.testing.assert_allclose(a2, -np.swapaxes(a2, 1, 2), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.diagonal(a2, axis1=1, axis2=2), 0.0, atol=1e-15)

    # 3. Exact Chen's identity: S(X * Y) == S(X) tensor S(Y)
    split = 7
    s1_a, s2_a, _ = compute_depth2_signature_batch(deltas[:, :split, :])
    s1_b, s2_b, _ = compute_depth2_signature_batch(deltas[:, split:, :])
    np.testing.assert_allclose(s1, s1_a + s1_b, rtol=1e-13, atol=1e-13)
    s2_chen = s2_a + s2_b + np.einsum("bi,bj->bij", s1_a, s1_b)
    np.testing.assert_allclose(s2, s2_chen, rtol=1e-13, atol=1e-13)

    # 4. Analytic Levy signed areas: CCW unit square (+1), CW unit square (-1), pure lead-lag (+0.5 / -0.5 / 0)
    ccw_sq = np.array([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]])
    cw_sq = np.array([[[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]]])
    lead_ij = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    lead_ji = np.array([[[0.0, 1.0], [1.0, 0.0]]])
    sync_ij = np.array([[[0.5, 0.5], [0.5, 0.5]]])

    _, _, a_ccw = compute_depth2_signature_batch(ccw_sq)
    _, _, a_cw = compute_depth2_signature_batch(cw_sq)
    _, _, a_lij = compute_depth2_signature_batch(lead_ij)
    _, _, a_lji = compute_depth2_signature_batch(lead_ji)
    _, _, a_syn = compute_depth2_signature_batch(sync_ij)

    np.testing.assert_allclose(a_ccw[0, 0, 1], +1.0, atol=1e-15)
    np.testing.assert_allclose(a_cw[0, 0, 1], -1.0, atol=1e-15)
    np.testing.assert_allclose(a_lij[0, 0, 1], +0.5, atol=1e-15)
    np.testing.assert_allclose(a_lji[0, 0, 1], -0.5, atol=1e-15)
    np.testing.assert_allclose(a_syn[0, 0, 1], 0.0, atol=1e-15)

    # 5. Packing produces exact invertible bijection of size d*(d+1)
    packed = pack_depth2_signature_features(s1, s2, a2, out_dtype=np.float64)
    assert packed.shape == (32, 30)
    np.testing.assert_allclose(packed[:, :5], s1, atol=1e-14)
    # Recover lower triangle S^{j,i} = S^{i,j} - 2 * A^{i,j}
    ui, uj = np.triu_indices(5, k=0)
    ai, aj = np.triu_indices(5, k=1)
    s2_rec = np.zeros_like(s2)
    s2_rec[:, ui, uj] = packed[:, 5 : 5 + ui.size]
    a_vals = packed[:, 5 + ui.size :]
    s2_rec[:, aj, ai] = s2_rec[:, ai, aj] - 2.0 * a_vals
    np.testing.assert_allclose(s2_rec, s2, rtol=1e-13, atol=1e-13)


def test_path_signatures_strict_causality_and_frozen_depth_mask() -> None:
    """Perturbing bars >= cut_pos must leave Track 1 & Track 2 signatures <= cut_ts bit-identical."""
    rng = np.random.default_rng(19)
    n = 3_600  # 2.5 days of 1m bars
    ts = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * 60_000
    sol_c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    bq = rng.lognormal(10.0, 0.7, n)
    sq = rng.lognormal(10.0, 0.7, n)
    acnt = rng.integers(50, 800, size=n).astype(np.float64)

    dec_idx = np.arange(1500, n, 5, dtype=np.intp)
    dec_ts = ts[dec_idx]
    dec_dchg = rng.normal(0.0, 0.08, dec_idx.size)
    dec_live = np.ones(dec_idx.size, dtype=bool)
    # Mark a frozen depth block in the middle of the history
    dec_live[50:80] = False

    cut_pos = 2_600
    cut_ts = int(ts[cut_pos])
    sol_c_sh = sol_c.copy()
    bq_sh = bq.copy()
    sq_sh = sq.copy()
    acnt_sh = acnt.copy()
    dec_dchg_sh = dec_dchg.copy()

    sol_c_sh[cut_pos:] *= 5.0
    bq_sh[cut_pos:] *= 500.0
    sq_sh[cut_pos:] *= 0.01
    acnt_sh[cut_pos:] *= 100.0
    dec_dchg_sh[dec_ts > cut_ts] = -3.5

    f1 = build_path_signature_features(
        ts, sol_c, bq, sq, acnt, dec_ts,
        dec_tot_depth_chg_5m=dec_dchg, dec_live_depth_mask=dec_live, chunk_size=128,
    )
    f2 = build_path_signature_features(
        ts, sol_c_sh, bq_sh, sq_sh, acnt_sh, dec_ts,
        dec_tot_depth_chg_5m=dec_dchg_sh, dec_live_depth_mask=dec_live, chunk_size=128,
    )

    assert f1.X_track1.shape == (dec_ts.size, 60) and f1.X_track1.dtype == np.float32
    assert f1.X_track2.shape == (dec_ts.size, 84) and f1.X_track2.dtype == np.float32

    before_or_at = dec_ts <= cut_ts
    # Exact bit-identity at every decision timestamp <= cut_ts (including cut_ts itself!)
    np.testing.assert_array_equal(f1.X_track1[before_or_at], f2.X_track1[before_or_at])
    np.testing.assert_array_equal(f1.X_track2[before_or_at], f2.X_track2[before_or_at])

    # Frozen depth slots must be strictly NaN in Track 2, while clean live slots after warmup are finite
    assert bool(np.all(np.isnan(f1.X_track2[50:80])))
    assert bool(np.all(np.isfinite(f1.X_track1[dec_ts == cut_ts])))
    assert bool(np.all(np.isfinite(f1.X_track2[dec_ts == cut_ts])))
    # Time displacement S1_t must equal 1.0 on every valid window
    np.testing.assert_allclose(f1.X_track1[dec_ts == cut_ts, 0], 1.0, atol=1e-6)
    np.testing.assert_allclose(f1.X_track2[dec_ts == cut_ts, 0], 1.0, atol=1e-6)


def test_challenger_path_sig_end_to_end_logistic_and_lgbm(tmp_path: Path) -> None:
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

    out_dir = tmp_path / "psig_out"
    tiny_grid = ({"max_depth": 3, "num_leaves": 7, "min_child_samples": 20, "reg_lambda": 5.0},)
    sb = run_all_challenger_path_sig(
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
        heads=("logistic", "lgbm"),
        c_grid=(0.1, 1.0),
        lgbm_search_grid=tiny_grid,
        n_estimators_max=30,
        early_stopping_rounds=10,
        num_threads=1,
        min_free_gb=0.1,
        verbose=False,
    )
    assert sb["spec_sha256"] == base_sb["spec_sha256"]
    assert sb["track1_feature_count"] == 60 and sb["track2_feature_count"] == 84

    for head in ("logistic", "lgbm"):
        hb = sb["heads"][head]
        assert set(hb["track1_pairwise_gates"]["15m"].keys()) == {
            "path_sig_pure_vs_Baseline",
            "baseline_plus_path_sig_vs_Baseline",
        }
        assert set(hb["track2_pairwise_gates"]["15m"].keys()) == {
            "path_sig_pure_vs_Baseline",
            "baseline_plus_path_sig_vs_Baseline",
        }
        t1_b = hb["track1_results"]["baseline_plus_path_sig"]["15m"]
        t2_b = hb["track2_results"]["baseline_plus_path_sig"]["15m"]
        assert t1_b["n_oof_windows"] == base_sb["track1_trade_flow_12fold"]["15m"]["n_oof_windows"]
        assert t2_b["n_oof_windows"] == base_sb["track2_live_depth_8fold"]["15m"]["n_oof_windows"]
        if head == "lgbm":
            assert t1_b["overall"]["crps_z"] > 0.0
            oof_lgb = pq.read_table(
                out_dir / "research" / "phase4" / "models" / "oof" / "path_sig_lgbm_t1_baseline_plus_path_sig_15m.parquet"
            )
            q_mat = np.column_stack([oof_lgb[f"q{int(round(q * 100)):02d}"].to_numpy() for q in np.arange(0.05, 0.96, 0.05)])
            assert bool(np.all(np.diff(q_mat, axis=1) >= -1e-6))
        else:
            assert t1_b["overall"]["ibs"] > 0.0

    # Verify scoreboard JSON + crisp formatting
    sb_disk = json.loads((out_dir / "research" / "phase4" / "models" / "challenger_path_sig_scoreboard.json").read_text())
    assert sb_disk["spec_sha256"] == base_sb["spec_sha256"]
    txt = format_path_sig_scoreboard(sb)
    assert "CHALLENGER 2: TRUNCATED DEPTH-2 PATH SIGNATURES" in txt
    assert "PREDICTIVE HEAD: LOGISTIC" in txt
    assert "PREDICTIVE HEAD: LGBM" in txt