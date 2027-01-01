"""Unit tests for Phase 4 Kaggle prepared bundle, per-fold checkpointing, resume & Phase 3 parity."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from orb.research.phase4.causal_folds import run_step8_freeze_and_causal_baseline
from orb.research.phase4.core_common import build_master_feature_matrix
from orb.research.phase4.core_lgbm import format_lgbm_scoreboard, run_all_core_lgbm
from orb.research.phase4.event_labels import (
    compute_causal_rv_1m,
    compute_horizon_labels,
    load_mark_price_grid,
)
from orb.research.phase4.historical_parsers import write_parquet_atomic
from orb.research.phase4.kaggle_bundle import (
    compare_fold_against_reference,
    export_kaggle_bundle,
    load_prepared_bundle,
)

try:
    from tests.test_phase4_feature_builder import write_synthetic_phase4_dataset
except ImportError:
    from test_phase4_feature_builder import write_synthetic_phase4_dataset


def _setup_synthetic_dev_env(tmp_path: Path) -> tuple[int, int, tuple[tuple[str, str, str], ...]]:
    start_ms, end_ms, _ = write_synthetic_phase4_dataset(
        tmp_path,
        n_days=24,
        start_dt=datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
        frozen_day_idx=5,
        inject_pre_up_signal=True,
    )
    # Plant decoy secrets to ensure export_kaggle_bundle never includes them
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=secret-do-not-export\n", encoding="utf-8")

    hist_dir = tmp_path / "historical" / "binance"
    lbl_dir = tmp_path / "research" / "phase4" / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    grid = load_mark_price_grid(hist_dir, "SOL", start_ms=start_ms, end_ms=end_ms, start_ym="2024-01", end_ym="2024-01")
    sig = compute_causal_rv_1m(grid["close"])
    tbl_15m, _, _ = compute_horizon_labels(grid, sig, horizon_min=15, warmup_min=1440)
    write_parquet_atomic(tbl_15m, lbl_dir / "sol_labels_15m.parquet")

    folds = (("F1_JAN15", "2024-01-15", "2024-01-19"), ("F2_JAN19", "2024-01-19", "2024-01-23"))
    run_step8_freeze_and_causal_baseline(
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
    return start_ms, end_ms, folds


def test_kaggle_bundle_bit_exact_and_secret_free(tmp_path: Path) -> None:
    start_ms, end_ms, _ = _setup_synthetic_dev_env(tmp_path)
    bundle_dir = tmp_path / "kaggle_export"
    manifest = export_kaggle_bundle(
        data_dir=tmp_path,
        out_dir=bundle_dir,
        symbol="SOL",
        horizons=("15m",),
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym="2024-01",
        end_ym="2024-01",
        min_free_gb=0.1,
        verbose=False,
    )
    assert manifest["holdout_strictly_excluded"] is True
    assert manifest["secrets_excluded"] is True
    assert manifest["max_timestamp_ms"] <= end_ms
    assert not (bundle_dir / ".env").exists()
    assert "lightgbm" in manifest["server_environment"]

    # Bit-for-bit parity between live build and prepared Kaggle bundle load
    mat_live, lbl_live = build_master_feature_matrix(
        tmp_path, "SOL", ("15m",), start_ms, end_ms, "2024-01", "2024-01", verbose=False
    )
    mat_b, lbl_b, spec_b, base_b, _ = load_prepared_bundle(
        bundle_dir, symbol="SOL", horizons=("15m",), verify_hashes=True, verbose=False
    )
    assert spec_b["spec_sha256"] == manifest["spec_sha256"]
    assert "track1_trade_flow_12fold" in base_b
    np.testing.assert_array_equal(mat_b.open_time_ms, mat_live.open_time_ms)
    np.testing.assert_array_equal(mat_b.track2_live_mask, mat_live.track2_live_mask)
    np.testing.assert_array_equal(mat_b.X, mat_live.X)
    for k in ("open_time_ms", "high", "low", "close"):
        np.testing.assert_array_equal(mat_b.mark_grid[k], mat_live.mark_grid[k])
    np.testing.assert_array_equal(lbl_b["15m"]["max_excursion_z"], lbl_live["15m"]["max_excursion_z"])


def test_per_fold_checkpoint_multi_session_resume_and_phase3_parity(tmp_path: Path) -> None:
    start_ms, end_ms, folds = _setup_synthetic_dev_env(tmp_path)
    bundle_dir = tmp_path / "kaggle_export"
    export_kaggle_bundle(
        data_dir=tmp_path,
        out_dir=bundle_dir,
        symbol="SOL",
        horizons=("15m",),
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym="2024-01",
        end_ym="2024-01",
        min_free_gb=0.1,
        verbose=False,
    )

    small_grid = ({"max_depth": 3, "num_leaves": 7, "min_child_samples": 200, "reg_lambda": 5.0},)

    # Reference uninterrupted 2-fold run (simulating Lightsail reference)
    ref_out = tmp_path / "ref_lightsail"
    sb_ref = run_all_core_lgbm(
        data_dir=ref_out,
        prepared_bundle_dir=bundle_dir,
        out_dir=ref_out,
        symbol="SOL",
        horizons=("15m",),
        tracks=("track1",),
        versions=("version_a",),
        track1_folds=folds,
        search_grid=small_grid,
        n_estimators_max=30,
        early_stopping_rounds=10,
        num_threads=2,
        resume=False,
        min_free_gb=0.1,
        verbose=False,
    )
    ref_cache_json = ref_out / "research" / "phase4" / "models" / "lgbm_cache" / "lgbm_t1_version_a_15m.json"
    assert ref_cache_json.exists()

    # Kaggle Session 1: run ONLY fold 1 + verify Phase 3 parity against Lightsail reference
    s1_out = tmp_path / "kaggle_s1"
    sb_s1 = run_all_core_lgbm(
        data_dir=s1_out,
        prepared_bundle_dir=bundle_dir,
        out_dir=s1_out,
        symbol="SOL",
        horizons=("15m",),
        tracks=("track1",),
        versions=("version_a",),
        fold_indices={1},
        track1_folds=folds,
        search_grid=small_grid,
        n_estimators_max=30,
        early_stopping_rounds=10,
        num_threads=2,
        compare_ref_path=ref_cache_json,
        min_free_gb=0.1,
        verbose=False,
    )
    assert sb_s1["partial_folds_only"] is True
    assert len(sb_s1["track1_results"]["version_a"]["15m"]["folds"]) == 1
    assert sb_s1["track1_results"]["version_a"]["15m"]["folds"][0]["peak_rss_mb"] > 0.0
    assert not (s1_out / "research" / "phase4" / "models" / "oof" / "lgbm_t1_version_a_15m.parquet").exists()
    assert sb_s1["phase3_parity_checks"][0]["parity_pass"] is True
    assert sb_s1["phase3_parity_checks"][0]["max_metric_abs_diff"] == 0.0
    assert "PHASE 3 ENVIRONMENT PARITY" in format_lgbm_scoreboard(sb_s1)

    # Kaggle Session 2: fresh output dir, resumes Fold 1 from s1_out (--checkpoint-in) and finishes Fold 2
    s2_out = tmp_path / "kaggle_s2"
    sb_s2 = run_all_core_lgbm(
        data_dir=s2_out,
        prepared_bundle_dir=bundle_dir,
        out_dir=s2_out,
        checkpoint_in_dirs=(s1_out,),
        symbol="SOL",
        horizons=("15m",),
        tracks=("track1",),
        versions=("version_a",),
        track1_folds=folds,
        search_grid=small_grid,
        n_estimators_max=30,
        early_stopping_rounds=10,
        num_threads=2,
        resume=True,
        min_free_gb=0.1,
        verbose=False,
    )
    assert sb_s2["partial_folds_only"] is False
    # Bit-for-bit identical overall metrics between uninterrupted run and 2-session resumed run
    assert sb_s2["track1_results"]["version_a"]["15m"]["overall"] == sb_ref["track1_results"]["version_a"]["15m"]["overall"]
    # Fold 1 was mirrored cleanly into s2_out so s2_out is self-contained
    assert (s2_out / "research" / "phase4" / "models" / "lgbm_cache" / "folds" / "lgbm_t1_version_a_15m" / "fold_01_F1_JAN15.npz").exists()

    # Direct unit check of compare_fold_against_reference
    pr = compare_fold_against_reference(sb_s2["track1_results"]["version_a"]["15m"]["folds"][1], ref_cache_json)
    assert pr["parity_pass"] is True and pr["cfg_match"] is True