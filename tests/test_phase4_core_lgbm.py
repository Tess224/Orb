"""Unit tests for Phase 4 Step 9B (Core Model 2: Regularized LightGBM + 19-Quantile CRPS)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from orb.research.phase4.causal_folds import run_step8_freeze_and_causal_baseline
from orb.research.phase4.core_lgbm import (
    FROZEN_LGBM_GRID,
    QUANTILE_LEVELS,
    format_lgbm_scoreboard,
    run_all_core_lgbm,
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


def test_frozen_lgbm_grid_matches_spec_and_quantiles() -> None:
    assert len(FROZEN_LGBM_GRID) == 8
    assert {c["max_depth"] for c in FROZEN_LGBM_GRID} == {3, 5}
    assert {c["num_leaves"] for c in FROZEN_LGBM_GRID} == {7, 15}
    assert {c["min_child_samples"] for c in FROZEN_LGBM_GRID} == {200, 500}
    assert {c["reg_lambda"] for c in FROZEN_LGBM_GRID} == {5.0, 20.0}
    assert len(QUANTILE_LEVELS) == 19
    assert QUANTILE_LEVELS[0] == 0.05 and QUANTILE_LEVELS[-1] == 0.95


def test_core_lgbm_end_to_end_track1_track2_quantiles_and_resume(tmp_path: Path) -> None:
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

    small_grid = (
        {"max_depth": 3, "num_leaves": 7, "min_child_samples": 200, "reg_lambda": 5.0},
        {"max_depth": 5, "num_leaves": 15, "min_child_samples": 200, "reg_lambda": 20.0},
    )
    sb = run_all_core_lgbm(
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
        search_grid=small_grid,
        n_estimators_max=40,
        early_stopping_rounds=10,
        num_threads=2,
        resume=False,
        min_free_gb=0.1,
        verbose=False,
    )

    assert sb["spec_sha256"] == base_sb["spec_sha256"]
    assert set(sb["track1_pairwise_gates"]["15m"].keys()) == {"A_vs_Baseline", "B1_vs_A", "B1_vs_Baseline"}
    assert set(sb["track2_pairwise_gates"]["15m"].keys()) == {"A_vs_Baseline", "B1_vs_A", "B2_vs_B1", "B2_vs_Baseline"}

    # Identical OOF row counts vs Step 8 Baseline + valid CRPS_z & pairwise CRPS gate
    b1_s = sb["track1_results"]["version_b1"]["15m"]
    b2_s = sb["track2_results"]["version_b2"]["15m"]
    assert b1_s["n_oof_windows"] == base_sb["track1_trade_flow_12fold"]["15m"]["n_oof_windows"]
    assert b2_s["n_oof_windows"] == base_sb["track2_live_depth_8fold"]["15m"]["n_oof_windows"]
    assert b1_s["overall"]["crps_z"] is not None and b1_s["overall"]["crps_z"] > 0.0
    assert sb["track1_pairwise_gates"]["15m"]["B1_vs_Baseline"]["magnitude_crps"]["rel_improvement"] is not None
    assert len(b1_s["top15_event_gain_features"]) == 15

    # Verify all 19 quantiles are saved in float32, finite, non-negative, and strictly non-crossing
    oof_p = tmp_path / "research" / "phase4" / "models" / "oof" / "lgbm_t1_version_b1_15m.parquet"
    tbl = pq.read_table(oof_p)
    q_cols = [f"q{int(round(100 * tau)):02d}_exc_z" for tau in QUANTILE_LEVELS]
    q_mat = np.column_stack([tbl[c].to_numpy(zero_copy_only=False) for c in q_cols])
    assert q_mat.dtype == np.float32
    assert np.all(np.isfinite(q_mat)) and float(np.min(q_mat)) >= 0.0
    assert bool(np.all(np.diff(q_mat, axis=1) >= -1e-7))

    # Verify probabilities are valid and 4-class rows sum to 1
    p_cls = np.column_stack([tbl[c].to_numpy(zero_copy_only=False) for c in ("p_cls_none", "p_cls_up", "p_cls_down", "p_cls_both")])
    np.testing.assert_allclose(np.sum(p_cls, axis=1), 1.0, atol=1e-5)

    # Verify checkpoint resume reproduces identical metrics quickly
    sb2 = run_all_core_lgbm(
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
        search_grid=small_grid,
        n_estimators_max=40,
        early_stopping_rounds=10,
        num_threads=2,
        resume=True,
        min_free_gb=0.1,
        verbose=False,
    )
    assert sb2["track1_results"]["version_b1"]["15m"]["overall"] == b1_s["overall"]
    assert sb2["track2_results"]["version_b2"]["15m"]["overall"] == b2_s["overall"]

    saved = json.loads((tmp_path / "research" / "phase4" / "models" / "core_lgbm_scoreboard.json").read_text())
    txt = format_lgbm_scoreboard(saved)
    assert "CORE MODEL 2: REGULARIZED LIGHTGBM" in txt
    assert "dCRPS=" in txt
    assert "B2_vs_B1" in txt