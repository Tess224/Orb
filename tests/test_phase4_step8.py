"""Unit tests for Phase 4 Step 8 (frozen experiment spec, causal per-fold k_H, pairwise A/B gates)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa

from orb.research.download_binance import PRICE_KLINE_SCHEMA
from orb.research.phase4.causal_folds import (
    _scan_exact_barrier_hits,
    compute_causal_fold_labels,
    evaluate_pairwise_comparison,
    format_step8_scoreboard,
    purged_inner_val_split,
    run_step8_freeze_and_causal_baseline,
)
from orb.research.phase4.evaluation import build_walk_forward_folds
from orb.research.phase4.event_labels import (
    compute_causal_rv_1m,
    compute_horizon_labels,
    load_mark_price_grid,
)
from orb.research.phase4.experiment_spec import (
    BASELINE_FEATURES,
    VERSION_A_FEATURES,
    VERSION_B1_FEATURES,
    VERSION_B2_FEATURES,
    build_frozen_experiment_spec,
    save_frozen_experiment_spec,
    validate_feature_sets,
)
from orb.research.phase4.historical_parsers import BOOK_DEPTH_SCHEMA, write_parquet_atomic


def test_frozen_experiment_spec_nesting_counts_and_deterministic_hash(tmp_path: Path) -> None:
    validate_feature_sets()
    assert len(BASELINE_FEATURES) == 24
    assert len(VERSION_A_FEATURES) == 43
    assert len(VERSION_B1_FEATURES) == 142
    assert len(VERSION_B2_FEATURES) == 168

    s1 = build_frozen_experiment_spec()
    s2 = save_frozen_experiment_spec(tmp_path / "frozen_experiment_spec.json")
    assert s1["spec_sha256"] == s2["spec_sha256"]
    assert (tmp_path / "frozen_experiment_spec.json").exists()

    # Verify all 4 methodological corrections + Step 11 hybrid stage are locked in
    assert s1["anti_leakage_rules"]["step7_role"] == "exploratory_diagnostic_only_zero_posthoc_shortlist"
    assert len(s1["models"]["core_2_lightgbm"]["magnitude_quantile_levels"]) == 19
    assert s1["models"]["core_4_first_passage"]["variants"]["drift_diffusion_physics"]["never_ratio_one_sided"] is True
    assert s1["models"]["challenger_1_hawkes"]["kernel_half_lives_min"] == [5, 20, 90]
    assert s1["models"]["challenger_2_path_signatures"]["truncation_depth"] == 2
    assert s1["step11_hybrid_architecture"]["component_retention_rule"]["standalone_beat_required"] is False
    t2_ids = [c["id"] for c in s1["tracks"]["track2_depth_and_positioning"]["required_pairwise_comparisons"]]
    assert "B2_vs_B1" in t2_ids


def test_causal_fold_labels_zero_lookahead_and_exact_crossing_times() -> None:
    # 1. Exact crossing times + honest same-minute tie test on hand-built 1m bars
    start_ms = int(datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    n_min = 40
    ts_grid = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    hi = np.full(n_min, 100.2, dtype=np.float64)
    lo = np.full(n_min, 99.8, dtype=np.float64)
    # Slot 5 (window 5..9): upper crosses at min 2 (idx 6), lower crosses at min 4 (idx 8)
    hi[6] = 105.0
    lo[8] = 95.0
    # Slot 15 (window 15..19): both cross in SAME minute 3 (idx 17) -> tie == 2
    hi[17] = 106.0
    lo[17] = 94.0

    grid = {"open_time_ms": ts_grid, "high": hi, "low": lo}
    t_up, t_dn, fh, tf = _scan_exact_barrier_hits(
        grid,
        open_time_ms=np.array([ts_grid[5], ts_grid[15], ts_grid[25]], dtype=np.int64),
        p0=np.array([100.0, 100.0, 100.0]),
        sigma_h=np.array([0.01, 0.01, 0.01]),
        k_val=3.0,
        horizon_min=5,
        hit_up=np.array([True, True, False]),
        hit_down=np.array([True, True, False]),
    )
    assert list(t_up) == [2, 3, -1]
    assert list(t_dn) == [4, 3, -1]
    assert list(fh) == [1, 2, 0]
    assert list(tf) == [2, 3, -1]

    # 2. Zero lookahead of per-fold k_fold and vol_cutoffs_fold when test fold is shocked
    rng = np.random.default_rng(11)
    n_days = 100
    n_m = n_days * 1440
    t0_ms = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    ts_m = t0_ms + np.arange(n_m, dtype=np.int64) * 60_000
    px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, size=n_m)))
    g1 = {"open_time_ms": ts_m, "high": px * 1.0005, "low": px * 0.9995, "close": px}
    sig1 = compute_causal_rv_1m(px)
    tbl1, _, _ = compute_horizon_labels(g1, sig1, horizon_min=60, warmup_min=1440)
    cols1 = {c: tbl1[c].to_numpy(zero_copy_only=False) for c in tbl1.column_names}

    fold = build_walk_forward_folds(60, folds_spec=(("F_TEST", "2024-03-01", "2024-04-01"),))[0]
    cfd1 = compute_causal_fold_labels(g1, cols1, fold, horizon_min=60)
    assert cfd1 is not None

    # Shock every test-fold & post-cutoff excursion and sigma by 10x
    cols2 = {k: v.copy() for k, v in cols1.items()}
    future_m = cols2["open_time_ms"] > fold.train_cutoff_ms
    cols2["max_excursion_z"][future_m] *= 10.0
    cols2["max_up_z"][future_m] *= 10.0
    cols2["sigma_1m_24h"][future_m] *= 5.0
    cfd2 = compute_causal_fold_labels(g1, cols2, fold, horizon_min=60)
    assert cfd2 is not None

    assert cfd1.k_fold == cfd2.k_fold
    assert cfd1.vol_cutoffs_fold == cfd2.vol_cutoffs_fold
    np.testing.assert_array_equal(cfd1.train_labels["event_any_k"], cfd2.train_labels["event_any_k"])
    np.testing.assert_array_equal(cfd1.train_hist_rate_7d, cfd2.train_hist_rate_7d)

    # Purged inner val split enforces exact purge + embargo gap
    in_tr, in_va = purged_inner_val_split(cfd1.train_labels["open_time_ms"], horizon_min=60)
    assert int(np.count_nonzero(in_tr)) > 0 and int(np.count_nonzero(in_va)) > 0
    gap_min = (int(cfd1.train_labels["open_time_ms"][in_va][0]) - int(cfd1.train_labels["open_time_ms"][in_tr][-1])) // 60_000
    assert gap_min >= 300  # 60m purge + 240m embargo


def test_evaluate_pairwise_comparison_explicit_ab_gates() -> None:
    def _mk_summary(brier: float, ll: float, crps: float, ibs: float, ece: float = 0.01) -> dict:
        folds = [
            {"fold_id": f"F0{i}", "n_test": 1000, "brier": brier, "log_loss": ll, "crps_z": crps, "ibs": ibs}
            for i in range(1, 9)
        ]
        reg = {
            k: {"count_within_25pct": True, "ece_pass": ece <= 0.03}
            for k in ("overall", "calm", "normal", "wild")
        }
        return {
            "n_oof_windows": 8000,
            "overall": {
                "brier": brier, "log_loss": ll, "crps_z": crps, "ibs": ibs,
                "fp_up_touch_brier": brier * 0.5, "fp_down_touch_brier": brier * 0.5, "fp_up_before_down_brier": 0.24,
            },
            "regimes": reg,
            "warning_2x_prevalence": {"all_windows": {"passes_warning_gate": True}},
            "folds": folds,
        }

    base = _mk_summary(0.050, 0.200, 0.400, 0.025)
    b1 = _mk_summary(0.045, 0.188, 0.380, 0.023)     # beats base cleanly (+10% Brier, +6% LL)
    b2_flat = _mk_summary(0.0445, 0.187, 0.379, 0.023)  # beats base, does NOT clear gate vs B1!

    res_b1_base = evaluate_pairwise_comparison(b1, base, "B1_vs_Baseline")
    assert res_b1_base["event_prob"]["pass"] is True
    assert res_b1_base["magnitude_crps"]["pass"] is True
    assert res_b1_base["timing_ibs"]["pass"] is True

    res_b2_base = evaluate_pairwise_comparison(b2_flat, base, "B2_vs_Baseline")
    res_b2_b1 = evaluate_pairwise_comparison(b2_flat, b1, "B2_vs_B1")
    assert res_b2_base["event_prob"]["pass"] is True
    assert res_b2_b1["event_prob"]["pass"] is False  # Caught: B2 adds <5% Brier / <3% LL over B1


def test_step8_end_to_end_freeze_and_causal_baseline(tmp_path: Path) -> None:
    """Smoke test freezing spec + running Track 1 & Track 2 causal per-fold Baselines."""
    hist_dir = tmp_path / "historical" / "binance"
    lbl_dir = tmp_path / "research" / "phase4" / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(99)
    # 90 days across 2024-01..2024-03
    start_dt = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    start_ms = int(start_dt.timestamp() * 1000)
    n_min = 90 * 1440
    end_ms = start_ms + (n_min - 1) * 60_000
    ts_1m = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0012, size=n_min)))

    # Write monthly mark_klines_1m & live book_depth across 2024-01..2024-03
    for ym, m_start, m_end in (
        ("2024-01", datetime(2024, 1, 1, tzinfo=timezone.utc), datetime(2024, 2, 1, tzinfo=timezone.utc)),
        ("2024-02", datetime(2024, 2, 1, tzinfo=timezone.utc), datetime(2024, 3, 1, tzinfo=timezone.utc)),
        ("2024-03", datetime(2024, 3, 1, tzinfo=timezone.utc), datetime(2024, 4, 1, tzinfo=timezone.utc)),
    ):
        s_ms, e_ms = int(m_start.timestamp() * 1000), int(m_end.timestamp() * 1000)
        m = (ts_1m >= s_ms) & (ts_1m < e_ms)
        if not bool(np.any(m)):
            continue
        p_m = px[m]
        write_parquet_atomic(
            pa.table(
                {"open_time_ms": ts_1m[m], "open": p_m, "high": p_m * 1.0008, "low": p_m * 0.9992, "close": p_m},
                schema=PRICE_KLINE_SCHEMA,
            ),
            hist_dir / "mark_klines_1m" / "symbol=SOL" / f"{ym}.parquet",
        )
        # 5-minute live book_depth snapshots shifted -30s before each 5m clock
        bd_t = ts_1m[m][::5] + 30_000
        for sym in ("SOL", "BTC"):
            b1 = rng.uniform(4e6, 6e6, size=bd_t.size)
            a1 = rng.uniform(4e6, 6e6, size=bd_t.size)
            write_parquet_atomic(
                pa.table(
                    {
                        "time_ms": bd_t,
                        "bid_notional_1pct": b1, "bid_notional_2pct": b1 * 2, "bid_notional_3pct": b1 * 3,
                        "bid_notional_4pct": b1 * 4, "bid_notional_5pct": b1 * 5,
                        "ask_notional_1pct": a1, "ask_notional_2pct": a1 * 2, "ask_notional_3pct": a1 * 3,
                        "ask_notional_4pct": a1 * 4, "ask_notional_5pct": a1 * 5,
                        "bid_depth_1pct": b1 / 100.0, "ask_depth_1pct": a1 / 100.0,
                        "bid_depth_5pct": b1 / 20.0, "ask_depth_5pct": a1 / 20.0,
                    },
                    schema=BOOK_DEPTH_SCHEMA,
                ),
                hist_dir / "book_depth" / f"symbol={sym}" / f"{ym}.parquet",
            )

    grid = load_mark_price_grid(hist_dir, "SOL", start_ms=start_ms, end_ms=end_ms, start_ym="2024-01", end_ym="2024-03")
    sig = compute_causal_rv_1m(grid["close"])
    tbl_15m, _, _ = compute_horizon_labels(grid, sig, horizon_min=15, warmup_min=1440)
    write_parquet_atomic(tbl_15m, lbl_dir / "sol_labels_15m.parquet")

    folds = (("F_2024_02", "2024-02-15", "2024-03-01"), ("F_2024_03", "2024-03-01", "2024-03-20"))
    sb = run_step8_freeze_and_causal_baseline(
        data_dir=tmp_path,
        symbol="SOL",
        horizons=("15m",),
        start_ms=start_ms,
        end_ms=end_ms,
        start_ym="2024-01",
        end_ym="2024-03",
        track1_folds=folds,
        track2_folds=folds,
        track2_min_train_iso="2024-01-01",
        min_free_gb=0.1,
        verbose=False,
    )

    assert "15m" in sb["track1_trade_flow_12fold"]
    assert "15m" in sb["track2_live_depth_8fold"]
    assert (tmp_path / "research" / "phase4" / "frozen_experiment_spec.json").exists()
    parsed = json.loads((tmp_path / "research" / "phase4" / "baseline" / "causal_vol_baseline_scoreboard.json").read_text())
    assert parsed["causal_per_fold_k"] is True
    txt = format_step8_scoreboard(parsed)
    assert "PHASE 4 STEP 8" in txt
    assert "TRACK 2" in txt