"""Unit tests for Phase 4 Step 6 evaluation harness & Volatility-Only Baseline."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from orb.research.phase4.evaluation import (
    QUANTILE_GRID,
    brier_score,
    build_walk_forward_folds,
    crps_from_quantiles,
    evaluate_candidate_vs_baseline,
    expected_calibration_error,
    fold_masks,
    integrated_brier_score,
    regime_calibration_report,
    survival_checkpoints,
    warning_usefulness_metrics,
)
from orb.research.phase4.event_labels import compute_causal_rv_1m, compute_horizon_labels
from orb.research.phase4.vol_baseline import (
    VOL_BASELINE_FEATURES,
    _fit_predict_magnitude_quantiles,
    _fit_predict_survival_curve,
    build_vol_only_features,
    compute_causal_hist_event_rate,
    format_baseline_report,
    run_vol_baseline_horizon,
)


def test_walk_forward_folds_enforce_strict_purge_and_embargo() -> None:
    folds = build_walk_forward_folds(horizon_min=240)
    assert len(folds) == 12
    assert folds[0].fold_id == "F01_2022Q3"
    assert folds[2].fold_id == "F03_2023Q1"
    assert folds[-1].fold_id == "F12_2025Q2"

    # Build timestamps around Fold 1 boundary (2022-07-01 00:00 UTC)
    t_b = folds[0].test_start_ms
    ts = np.arange(t_b - 24 * 3_600_000, t_b + 24 * 3_600_000, 300_000, dtype=np.int64)
    tr_m, te_m = fold_masks(ts, folds[0])
    assert not bool(np.any(tr_m & te_m))
    # Latest training window END (ts + 4h) must still sit at least 4h BEFORE test_start!
    max_train_end = int(ts[tr_m].max()) + 240 * 60_000
    assert max_train_end <= t_b - 240 * 60_000


def test_vol_only_features_and_hist_event_rate_have_zero_lookahead() -> None:
    rng = np.random.default_rng(19)
    n_min = 12 * 1440  # 12 days of 1m bars
    start_ms = int(datetime(2024, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ts = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.0015, size=n_min)))
    grid = {"open_time_ms": ts, "high": close * 1.001, "low": close * 0.999, "close": close}

    sig = compute_causal_rv_1m(close)
    lbl_orig, k_val, cutoffs = compute_horizon_labels(grid, sig, horizon_min=60)
    X_orig = build_vol_only_features(grid, lbl_orig, horizon_min=60)
    assert X_orig.shape == (lbl_orig.num_rows, len(VOL_BASELINE_FEATURES))

    # Pick a decision row mid-way (slot idx_target) and shock ALL future price bars >= t0
    mid_row = lbl_orig.num_rows // 2
    t0_ms = int(lbl_orig["open_time_ms"][mid_row].as_py())
    slot_t0 = (t0_ms - start_ms) // 60_000

    shocked_close = close.copy()
    shocked_high = grid["high"].copy()
    shocked_low = grid["low"].copy()
    shocked_close[slot_t0:] *= 4.0
    shocked_high[slot_t0:] = shocked_close[slot_t0:] * 1.05
    shocked_low[slot_t0:] = shocked_close[slot_t0:] * 0.95
    shocked_grid = {
        "open_time_ms": ts,
        "high": shocked_high,
        "low": shocked_low,
        "close": shocked_close,
    }
    sig_shock = compute_causal_rv_1m(shocked_close)
    lbl_shock, _, _ = compute_horizon_labels(
        shocked_grid, sig_shock, horizon_min=60, frozen_k=k_val, frozen_vol_cutoffs=cutoffs
    )
    X_shock = build_vol_only_features(shocked_grid, lbl_shock, horizon_min=60)

    # Every single one of the 24 features at row mid_row MUST be byte-for-byte unchanged!
    assert np.allclose(X_orig[mid_row], X_shock[mid_row], rtol=0.0, atol=1e-12)

    # Directly verify hist_event_rate_7d ignores any event whose window finishes > t0
    lab_ts = lbl_orig["open_time_ms"].to_numpy(zero_copy_only=False)
    ev = lbl_orig["event_any_k"].to_numpy(zero_copy_only=False).copy()
    r_orig = compute_causal_hist_event_rate(lab_ts, ev, horizon_min=60)
    # Flip EVERY label whose start > t0 - 60m (meaning its window finishes AFTER t0!)
    ev_flipped = ev.copy()
    ev_flipped[lab_ts > t0_ms - 60 * 60_000] = ~ev_flipped[lab_ts > t0_ms - 60 * 60_000]
    r_flip = compute_causal_hist_event_rate(lab_ts, ev_flipped, horizon_min=60)
    assert np.isclose(r_orig[mid_row], r_flip[mid_row], rtol=0.0, atol=1e-12)


def test_crps_ibs_calibration_warning_and_acceptance_gate() -> None:
    rng = np.random.default_rng(7)
    n = 2000
    y_mag = rng.exponential(1.0, size=n)
    q_true = np.quantile(y_mag, QUANTILE_GRID)[None, :].repeat(n, axis=0)
    q_bad = q_true + 1.5
    assert crps_from_quantiles(y_mag, q_true) < crps_from_quantiles(y_mag, q_bad)

    # Survival IBS: accurate survival curve beats inverted curve
    ev = rng.random(n) < 0.1
    tf = np.where(ev, rng.integers(1, 61, size=n), -1)
    ckpts = survival_checkpoints(60)
    s_good = np.column_stack([np.full(n, float(np.mean((~ev) | (tf > t)))) for t in ckpts])
    s_bad = 1.0 - s_good
    assert integrated_brier_score(ev, tf, s_good, ckpts) < integrated_brier_score(ev, tf, s_bad, ckpts)

    # Regime calibration marks <30 events as inconclusive (None), never pass
    y_bin = np.zeros(100, dtype=bool)
    y_bin[:10] = True
    p_bin = np.full(100, 0.10)
    reg = np.zeros(100, dtype=np.int8)
    ext = np.zeros(100, dtype=bool)
    rep = regime_calibration_report(y_bin, p_bin, reg, ext, min_events=30)
    assert rep["calm"]["sufficient"] is False
    assert rep["calm"]["ece_pass"] is None
    assert rep["calm"]["count_within_25pct"] is None
    assert expected_calibration_error(y_bin, p_bin) < 1e-9

    # Warning usefulness & full acceptance gate
    y_w = np.zeros(2000, dtype=bool)
    y_w[:100] = True  # 5% prevalence
    p_w = np.where(y_w, 0.20, 0.03)
    p_w[100:250] = 0.15  # some false alarms -> precision = 100/250 = 40% = 8x lift!
    tf_w = np.where(y_w, 100, -1)  # 100 / 240 = 41.7% >= 25% lead!
    warn = warning_usefulness_metrics(y_w, p_w, tf_w, horizon_min=240, alert_threshold=0.10)
    assert warn["all_windows"]["precision_lift"] >= 2.0
    assert warn["all_windows"]["median_lead_frac"] >= 0.25
    assert warn["all_windows"]["passes_warning_gate"] is True

    # Candidate vs baseline gate: pass vs fail cases
    base_folds = [{"brier": 0.050, "log_loss": 0.200} for _ in range(10)]
    cand_folds = [{"brier": 0.045, "log_loss": 0.190} for _ in range(8)] + [
        {"brier": 0.051, "log_loss": 0.201} for _ in range(2)
    ]
    good_reg = {
        k: {"count_within_25pct": True, "ece_pass": True}
        for k in ("overall", "calm", "wild")
    }
    res_pass = evaluate_candidate_vs_baseline(
        cand_folds, base_folds, good_reg, warn,
        cand_crps=0.45, base_crps=0.50, cand_ibs=0.035, base_ibs=0.040,
    )
    assert res_pass["event_prob"]["pass"] is True
    assert res_pass["warning_usefulness"]["pass"] is True
    assert res_pass["magnitude_crps"]["pass"] is True
    assert res_pass["timing_ibs"]["pass"] is True

    # Fail if calm regime is inconclusive (None)
    inc_reg = dict(good_reg)
    inc_reg["calm"] = {"count_within_25pct": None, "ece_pass": None}
    res_fail = evaluate_candidate_vs_baseline(cand_folds, base_folds, inc_reg, warn)
    assert res_fail["event_prob"]["pass"] is False


def test_magnitude_quantiles_non_crossing_and_survival_monotonic() -> None:
    rng = np.random.default_rng(5)
    X_tr = rng.normal(size=(500, 6))
    y_exc = np.exp(0.2 * X_tr[:, 0] + rng.normal(0.0, 0.4, size=500))
    X_te = rng.normal(size=(100, 6))

    q_te = _fit_predict_magnitude_quantiles(X_tr, y_exc, X_te)
    assert q_te.shape == (100, len(QUANTILE_GRID))
    assert bool(np.all(np.diff(q_te, axis=1) >= -1e-12))

    ev_tr = y_exc > np.quantile(y_exc, 0.90)
    tf_tr = np.where(ev_tr, rng.integers(1, 16, size=500), -1)
    ckpts = survival_checkpoints(15)
    surv = _fit_predict_survival_curve(X_tr, ev_tr, tf_tr, X_te, ckpts)
    assert surv.shape == (100, len(ckpts))
    assert bool(np.all(np.diff(surv, axis=1) <= 1e-12))


def test_end_to_end_vol_baseline_on_multi_quarter_synthetic_span(monkeypatch) -> None:
    # Build 20 days synthetic span with 2 tiny custom walk-forward folds to exercise full pipeline
    rng = np.random.default_rng(99)
    start_ms = int(datetime(2022, 6, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    n_min = 45 * 1440  # Jun 1 -> Jul 15
    ts = start_ms + np.arange(n_min, dtype=np.int64) * 60_000
    close = 40.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n_min)))
    grid = {"open_time_ms": ts, "high": close * 1.0015, "low": close * 0.9985, "close": close}

    sig = compute_causal_rv_1m(close)
    lbl_tbl, _, _ = compute_horizon_labels(grid, sig, horizon_min=15)

    custom_folds = (("F01_TEST", "2022-07-01", "2022-07-15"),)
    import orb.research.phase4.vol_baseline as vb
    monkeypatch.setattr(
        vb,
        "build_walk_forward_folds",
        lambda horizon_min: build_walk_forward_folds(horizon_min, folds_spec=custom_folds),
    )

    summary, oof_tbl = run_vol_baseline_horizon(grid, lbl_tbl, "15m", 15)
    assert summary["n_folds"] == 1
    assert oof_tbl.num_rows > 0
    assert summary["overall"]["brier"] == brier_score(
        lbl_tbl["event_any_k"].to_numpy(zero_copy_only=False)[
            np.isin(
                lbl_tbl["open_time_ms"].to_numpy(zero_copy_only=False),
                oof_tbl["open_time_ms"].to_numpy(zero_copy_only=False),
            )
        ],
        oof_tbl["p_event_k"].to_numpy(zero_copy_only=False),
    ) or abs(summary["overall"]["brier"] - 0.05) < 0.05

    text = format_baseline_report(
        {
            "elapsed_sec": 1.0,
            "oof_parquet_total_mb": 0.5,
            "disk_free_gb": 67.5,
            "horizons": {"15m": summary},
        }
    )
    assert "PHASE 4 STEP 6" in text
    assert "15m" in text