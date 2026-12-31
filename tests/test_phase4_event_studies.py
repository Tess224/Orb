"""Unit tests for Phase 4 Step 7B (matching, de-clustering, Study A & B, signal ranking)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa

from orb.research.phase4.event_labels import (
    compute_causal_rv_1m,
    compute_horizon_labels,
    load_mark_price_grid,
)
from orb.research.phase4.event_studies import (
    format_event_study_report,
    run_all_event_studies,
)
from orb.research.phase4.historical_parsers import write_parquet_atomic
from orb.research.phase4.matching import (
    binned_mutual_info_binary,
    decluster_event_episodes,
    decluster_trigger_indices,
    match_non_event_controls,
    paired_effect_summary,
)

try:
    from tests.test_phase4_feature_builder import write_synthetic_phase4_dataset
except ImportError:
    from test_phase4_feature_builder import write_synthetic_phase4_dataset


def test_decluster_event_episodes_and_triggers() -> None:
    step = 300_000
    n = 400
    ts = 1_700_000_000_000 + np.arange(n, dtype=np.int64) * step
    ev = np.zeros(n, dtype=bool)
    fh = np.zeros(n, dtype=np.int8)
    tf = np.full(n, -1, dtype=np.int16)

    # Episode 1 crosses at slot 100 -> 40 overlapping preceding 4h windows
    for i in range(60, 100):
        ev[i] = True
        fh[i] = 1
        tf[i] = int((100 - i) * 5)
    # Episode 2 crosses at slot 260 (13.3h later) -> 40 overlapping windows
    for i in range(220, 260):
        ev[i] = True
        fh[i] = 1
        tf[i] = int((260 - i) * 5)

    ep = decluster_event_episodes(ts, ev, fh, tf, horizon_min=240, side=1, target_lead_min=60)
    assert ep["decision_idx"].size == 2
    assert list(ep["lead_min"]) == [60, 60]

    # Cooldown trigger de-clustering collapses consecutive alerts
    trig = np.zeros(n, dtype=bool)
    trig[10:18] = True
    trig[90:95] = True
    kept = decluster_trigger_indices(ts, trig, cooldown_min=60)
    assert list(kept) == [10, 90]


def test_matched_controls_balance_separation_and_mi() -> None:
    rng = np.random.default_rng(7)
    n = 3000
    ts = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000) + np.arange(n, dtype=np.int64) * 300_000
    log_sig = rng.normal(-6.5, 0.4, size=n)
    rv_r = rng.normal(0.0, 0.3, size=n)
    vol_r = rng.normal(0.0, 0.5, size=n)

    ev_mask = np.zeros(n, dtype=bool)
    ev_idx = np.arange(100, 2800, 60, dtype=np.intp)
    ev_mask[ev_idx] = True
    log_sig[ev_idx] += 0.35  # events systematically more volatile pre-match

    ev_m, ctrl_m, bal = match_non_event_controls(
        ev_idx, ~ev_mask, ts, log_sig, rv_r, vol_r, min_sep_ms=12 * 3_600_000
    )
    assert ev_m.size >= 35
    assert not bool(np.any(ev_mask[ctrl_m]))
    assert bool(np.all(np.abs(ts[ctrl_m] - ts[ev_m]) >= 12 * 3_600_000))
    assert abs(bal["smd_post_match"]["log_sigma_24h"]) < 0.15

    # Paired effect summary handles constant differences without SciPy RuntimeWarnings
    st = paired_effect_summary(np.ones(25) * 2.0, np.ones(25) * 1.0, ts[:25])
    assert st["sufficient"] and st["diff_mean"] == 1.0

    # Mutual information distinguishes informative vs pure-noise features
    y = (rng.random(2000) < 0.2).astype(np.int8)
    x_sig = y.astype(np.float64) * 2.0 + rng.normal(0.0, 0.5, size=2000)
    x_noise = rng.normal(0.0, 1.0, size=2000)
    assert binned_mutual_info_binary(x_sig, y) > 0.20
    assert binned_mutual_info_binary(x_noise, y) < 0.02


def test_event_studies_end_to_end_detects_injected_signal(tmp_path: Path) -> None:
    start_ms, end_ms, _ = write_synthetic_phase4_dataset(
        tmp_path, n_days=16, frozen_day_idx=5, inject_pre_up_signal=True
    )
    hist_dir = tmp_path / "historical" / "binance"
    p4_dir = tmp_path / "research" / "phase4"
    lbl_dir = p4_dir / "labels"
    base_dir = p4_dir / "baseline"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    grid = load_mark_price_grid(hist_dir, "SOL", start_ms=start_ms, end_ms=end_ms, start_ym="2024-01", end_ym="2024-01")
    sigma = compute_causal_rv_1m(grid["close"])
    for h_name, h_min in (("1h", 60), ("4h", 240)):
        tbl, _, _ = compute_horizon_labels(grid, sigma, horizon_min=h_min, warmup_min=1440)
        write_parquet_atomic(tbl, lbl_dir / f"sol_labels_{h_name}.parquet")
        ts_h = tbl["open_time_ms"].to_numpy(zero_copy_only=False)
        n_h = ts_h.size
        oof_tbl = pa.table(
            {
                "open_time_ms": ts_h,
                "fold_id": ["F07_2024Q1"] * n_h,
                "p_event_k": np.full(n_h, 0.05, dtype=np.float64),
                "p_cls_up": np.full(n_h, 0.025, dtype=np.float64),
                "p_cls_down": np.full(n_h, 0.025, dtype=np.float64),
            }
        )
        write_parquet_atomic(oof_tbl, base_dir / f"vol_baseline_oof_{h_name}.parquet")

    report = run_all_event_studies(
        data_dir=tmp_path,
        symbol="SOL",
        horizons=("4h", "1h"),
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym="2024-01",
        end_ym="2024-01",
        min_sep_ms=12 * 3_600_000,
        min_free_gb=0.1,
        verbose=False,
    )

    # Injected pre-up OFI signal should show strong positive Cohen's d on 1h UP episodes (15m lead)
    st_ofi = report["study_a"]["horizons"]["1h"]["up"]["features"]["ofi_15m"]
    assert st_ofi["sufficient"]
    assert st_ofi["cohen_d"] > 0.5
    assert st_ofi["ci_excludes_zero"]
    assert "4h" in report["study_a"]["lead_time_anatomy"]
    assert "4h" in report["study_b"]["pressure_vs_absorption"]
    assert "1h" in report["step6_direction_diagnostic"]
    assert "1h" in report["signal_ranking"]

    # JSON output & terminal report formatting succeed cleanly
    saved = p4_dir / "event_study_report.json"
    assert saved.exists()
    parsed = json.loads(saved.read_text(encoding="utf-8"))
    assert parsed["dev_only_holdout_excluded"] is True
    txt = format_event_study_report(parsed)
    assert "PHASE 4 STEP 7" in txt
    assert "STUDY B" in txt
    assert "OBJECTIVE 5" in txt