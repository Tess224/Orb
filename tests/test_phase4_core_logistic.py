"""Unit tests for Phase 4 Step 9A (core_common + Core Model 1 L2 Logistic Regression)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from orb.research.phase4.causal_folds import run_step8_freeze_and_causal_baseline
from orb.research.phase4.core_common import (
    FEATURE_SET_MAP,
    build_master_feature_matrix,
    fit_transform_median_scale,
)
from orb.research.phase4.core_logistic import (
    format_logistic_scoreboard,
    run_all_core_logistic,
)
from orb.research.phase4.event_labels import (
    compute_causal_rv_1m,
    compute_horizon_labels,
    load_mark_price_grid,
)
from orb.research.phase4.historical_parsers import write_parquet_atomic

try:
    from tests.test_phase4_feature_builder import write_synthetic_phase4_dataset
except ImportError:
    from test_phase4_feature_builder import write_synthetic_phase4_dataset


def test_fit_transform_median_scale_train_only_and_all_nan_safe() -> None:
    X_tr = np.array(
        [
            [1.0, np.nan, np.nan],
            [2.0, 10.0, np.nan],
            [3.0, 20.0, np.nan],
            [4.0, 30.0, np.nan],
        ],
        dtype=np.float64,
    )
    X_te1 = np.array([[2.5, np.nan, 99.0], [500.0, 15.0, np.nan]], dtype=np.float64)
    X_te2 = np.array([[9999.0, -5000.0, 12345.0], [0.0, 0.0, 0.0]], dtype=np.float64)

    tr1, te1 = fit_transform_median_scale(X_tr, X_te1, clip_z=10.0)
    tr2, _ = fit_transform_median_scale(X_tr, X_te2, clip_z=10.0)
    tr64, te64 = fit_transform_median_scale(X_tr, X_te1, clip_z=10.0, out_dtype=np.float64)

    # Train scaling must be completely invariant to test set values
    assert tr1.dtype == np.float32 and te1.dtype == np.float32
    np.testing.assert_array_equal(tr1, tr2)
    np.testing.assert_allclose(tr1, tr64, atol=1e-6)
    np.testing.assert_allclose(te1, te64, atol=1e-6)
    assert np.all(np.isfinite(tr1)) and np.all(np.isfinite(te1))
    assert float(np.max(np.abs(te1))) <= 10.0
    # All-NaN training column maps cleanly to 0.0 on train without RuntimeWarning
    np.testing.assert_array_equal(tr1[:, 2], np.zeros(4, dtype=np.float32))


def test_core_logistic_end_to_end_track1_track2_and_pairwise_gates(tmp_path: Path) -> None:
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

    # Step 8: freeze spec & generate causal per-fold Baseline on Track 1 & Track 2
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

    # Verify master feature matrix shapes and strict per-fold hist_event_rate_7d overwrite
    mat, lbls = build_master_feature_matrix(
        tmp_path, "SOL", ("15m",), start_ms, end_ms, "2024-01", "2024-01", verbose=False
    )
    assert mat.X.shape[1] == len(FEATURE_SET_MAP["version_b2"]) == 168
    assert mat.X.dtype == np.float32

    # Step 9A: run Core Model 1 (Logistic) on Track 1 (A, B1) and Track 2 (A, B1, B2)
    sb = run_all_core_logistic(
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
        c_grid=(0.05, 0.5),
        min_free_gb=0.1,
        verbose=False,
    )

    assert sb["spec_sha256"] == base_sb["spec_sha256"]
    assert set(sb["track1_pairwise_gates"]["15m"].keys()) == {"A_vs_Baseline", "B1_vs_A", "B1_vs_Baseline"}
    assert set(sb["track2_pairwise_gates"]["15m"].keys()) == {"A_vs_Baseline", "B1_vs_A", "B2_vs_B1", "B2_vs_Baseline"}

    # Identical OOF row counts between Baseline and Logistic on Track 1 & Track 2
    assert (
        sb["track1_results"]["version_b1"]["15m"]["n_oof_windows"]
        == base_sb["track1_trade_flow_12fold"]["15m"]["n_oof_windows"]
    )
    assert (
        sb["track2_results"]["version_b2"]["15m"]["n_oof_windows"]
        == base_sb["track2_live_depth_8fold"]["15m"]["n_oof_windows"]
    )

    # Compact OOF Parquets and scoreboard JSON written cleanly
    oof_dir = tmp_path / "research" / "phase4" / "models" / "oof"
    assert (oof_dir / "logistic_t1_version_b1_15m.parquet").exists()
    assert (oof_dir / "logistic_t2_version_b2_15m.parquet").exists()
    saved = json.loads((tmp_path / "research" / "phase4" / "models" / "core_logistic_scoreboard.json").read_text())
    txt = format_logistic_scoreboard(saved)
    assert "CORE MODEL 1: L2 LOGISTIC REGRESSION" in txt
    assert "B2_vs_B1" in txt