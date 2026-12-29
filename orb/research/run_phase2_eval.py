"""Run the Phase 2 Validation Benchmark & Coin-Specific Chart Experiment.

STRICT HOLDOUT PROTECTION:
- Drops all holdout rows (2026-07-01 to 2026-12-23 UTC) immediately on load.
- Chronological development splits (with purge gap >= H at every boundary):
    * Fit core       : 2023-01-01 to 2024-08-31 UTC
    * Early stop     : 2024-09-01 to 2024-12-31 UTC (LightGBM stopping only)
    * Calibration    : 2025-01-01 to 2025-06-30 UTC (Temperature Scaling only)
    * Validation     : 2025-07-01 to 2026-06-30 UTC (1 full unseen year)
- Evaluates strictly on non-overlapping validation timestamps across BTC, ETH, SOL:
    1. 3-Class Terminal Target (UP / RANGE / DOWN — Benchmarks + Models A-E)
    2. 6 Fixed Scenarios (4 Benchmarks + Models A-E pooled & per-coin + Reversals + Confidence/Coverage)
    3. Separate 5-Rung Price-Target Ladder (10 rungs with monotone PAVA projection & ~70% calibration)
    4. After-Touch Reversal Model (21 minute-level clues vs. base rate)

Run on AWS Lightsail:
    sudo docker compose run --rm --no-deps recorder python -m orb.research.run_phase2_eval
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orb.core.config import get_settings
from orb.research.features import FEATURE_SETS, HOUR_MS, TOUCH_FEATURES
from orb.research.models import (
    SCENARIO_TO_IDX,
    TERMINAL_TO_IDX,
    binary_brier,
    binary_ece,
    binary_log_loss,
    brier_skill_score,
    enforce_monotone_decreasing,
    fit_hist_freq_multiclass,
    fit_predict_binary,
    fit_predict_multiclass,
    multiclass_brier,
    multiclass_classwise_ece,
    multiclass_log_loss,
    probability_bucket_calibration,
    random_walk_ladder_probs,
    random_walk_scenario_probs,
    random_walk_terminal_probs,
    reversal_metrics,
    risk_coverage_multiclass,
)

SYMBOLS = ("BTC", "ETH", "SOL")
PRIMARY_HORIZONS = (1, 4)

# Chronological boundaries strictly inside development (< 2026-07-01 UTC)
FIT_CORE_END_MS = int(datetime(2024, 9, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
EARLY_STOP_END_MS = int(datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
CAL_END_MS = int(datetime(2025, 7, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _split_masks(df: pd.DataFrame, horizon_hours: int) -> dict[str, np.ndarray]:
    """Build purged chronological masks strictly inside dev (zero holdout access)."""
    t0 = df["decision_time_ms"].to_numpy(dtype=np.int64)
    t1 = t0 + horizon_hours * HOUR_MS
    split = df["split"].to_numpy()
    non_ov = df["is_non_overlapping"].to_numpy(dtype=bool)

    return {
        "fit": (split == "train") & (t0 < FIT_CORE_END_MS) & (t1 <= FIT_CORE_END_MS),
        "es": (split == "train")
        & (t0 >= FIT_CORE_END_MS)
        & (t0 < EARLY_STOP_END_MS)
        & (t1 <= EARLY_STOP_END_MS),
        "cal": (split == "train")
        & (t0 >= EARLY_STOP_END_MS)
        & (t0 < CAL_END_MS)
        & (t1 <= CAL_END_MS),
        "val": (split == "val") & non_ov,
    }


def _evaluate_terminal(
    df: pd.DataFrame,
    horizon_hours: int,
    k_terminal: float,
) -> dict[str, Any]:
    """Evaluate 3-class terminal outcomes (UP / RANGE / DOWN) across Models A-E."""
    masks = _split_masks(df, horizon_hours)
    y_all = df["terminal_class"].map(TERMINAL_TO_IDX).to_numpy(dtype=int)

    m_fit, m_es, m_cal, m_val = masks["fit"], masks["es"], masks["cal"], masks["val"]
    m_train_all = m_fit | m_es | m_cal
    y_val = y_all[m_val]

    freq_vec = fit_hist_freq_multiclass(y_all[m_train_all], n_classes=3)
    freq_probs = np.tile(freq_vec, (len(y_val), 1))
    ref_brier = multiclass_brier(y_val, freq_probs)

    rw_vec = random_walk_terminal_probs(k_terminal)
    rw_probs = np.tile(rw_vec, (len(y_val), 1))

    rows: list[dict[str, Any]] = []

    def _record(name: str, probs: np.ndarray, temp: float = 1.0) -> None:
        br = multiclass_brier(y_val, probs)
        ll = multiclass_log_loss(y_val, probs)
        bss = brier_skill_score(br, ref_brier) * 100.0
        ece = multiclass_classwise_ece(y_val, probs)
        acc = float(np.mean(np.argmax(probs, axis=1) == y_val))
        rows.append(
            {
                "name": name,
                "brier": br,
                "bss_pct": bss,
                "log_loss": ll,
                "ece": ece,
                "accuracy": acc,
                "temp": temp,
            }
        )

    _record("bench1_hist_freq", freq_probs)
    _record("bench2_random_walk", rw_probs)

    for feat_key in (
        "vol_only",
        "model_a_chart",
        "model_b_deriv",
        "model_c_flow",
        "model_d_no_chart",
        "model_e_full",
    ):
        cols = list(FEATURE_SETS[feat_key])
        X = df[cols].to_numpy(dtype=np.float64)
        for kind in ("logit", "lgbm"):
            res = fit_predict_multiclass(
                model_kind=kind,
                feature_names=cols,
                X_fit=X[m_fit],
                y_fit=y_all[m_fit],
                X_es=X[m_es],
                y_es=y_all[m_es],
                X_cal=X[m_cal],
                y_cal=y_all[m_cal],
                X_val=X[m_val],
                n_classes=3,
            )
            _record(f"{feat_key}_{kind}", res.val_probs, temp=res.temperature)

    print(f"\n{'=' * 84}", flush=True)
    print(f"1. 3-CLASS TERMINAL (UP/RANGE/DOWN) — {horizon_hours}h (Val N={len(y_val):,d})", flush=True)
    print(f"{'=' * 84}", flush=True)
    print(f"{'Model':<26} | {'Brier':>7} | {'BSS%':>7} | {'LogLoss':>7} | {'ECE':>6} | {'Acc%':>6}", flush=True)
    print("-" * 74, flush=True)
    for r in rows:
        print(
            f"{r['name']:<26} | {r['brier']:7.4f} | {r['bss_pct']:+6.2f}% | "
            f"{r['log_loss']:7.4f} | {r['ece']:6.4f} | {r['accuracy']:5.1%}",
            flush=True,
        )

    best_row = min(rows[2:], key=lambda x: x["brier"])
    return {"n_val": int(len(y_val)), "rows": rows, "best_model": best_row["name"]}


def _evaluate_scenarios(
    df: pd.DataFrame,
    horizon_hours: int,
    k_scenario: float,
    alpha: float,
) -> dict[str, Any]:
    """Run all 4 benchmarks + Models A-E (pooled & per-coin) on the 6 fixed scenarios."""
    masks = _split_masks(df, horizon_hours)
    y_all = df["scenario_alpha_05"].map(SCENARIO_TO_IDX).to_numpy(dtype=int)

    m_fit, m_es, m_cal, m_val = masks["fit"], masks["es"], masks["cal"], masks["val"]
    m_train_all = m_fit | m_es | m_cal
    y_val = y_all[m_val]
    sym_val = df.loc[m_val, "symbol"].to_numpy()

    # Benchmark 1: Historical Frequency
    freq_vec = fit_hist_freq_multiclass(y_all[m_train_all], n_classes=6)
    freq_probs = np.tile(freq_vec, (len(y_val), 1))
    ref_brier = multiclass_brier(y_val, freq_probs)
    base_rev_rate = float(freq_vec[0] + freq_vec[2] + freq_vec[4])

    # Benchmark 2: Random Walk
    rw_vec = random_walk_scenario_probs(k_scenario=k_scenario, alpha=alpha)
    rw_probs = np.tile(rw_vec, (len(y_val), 1))

    rows: list[dict[str, Any]] = []
    pred_store: dict[str, np.ndarray] = {
        "bench1_hist_freq": freq_probs,
        "bench2_random_walk": rw_probs,
    }
    imp_store: dict[str, dict[str, float]] = {}

    def _record(name: str, probs: np.ndarray, temp: float = 1.0) -> None:
        br = multiclass_brier(y_val, probs)
        ll = multiclass_log_loss(y_val, probs)
        bss = brier_skill_score(br, ref_brier)
        ece = multiclass_classwise_ece(y_val, probs)
        rev = reversal_metrics(y_val, probs, base_rev_rate=base_rev_rate)
        rows.append(
            {
                "name": name,
                "brier": br,
                "bss_pct": bss * 100.0,
                "log_loss": ll,
                "ece": ece,
                "rev_brier": rev["rev_brier"],
                "rev_bss_pct": rev["rev_bss"] * 100.0,
                "rev_top10_hit": rev["rev_top10_hit_rate"],
                "temp": temp,
            }
        )
        pred_store[name] = probs

    _record("bench1_hist_freq", freq_probs)
    _record("bench2_random_walk", rw_probs)

    # Pooled Models: Benchmark 3 (vol_only), Benchmark 4 (model_a_chart), Models B, C, D, E
    ablation_order = (
        "vol_only",
        "model_a_chart",
        "model_b_deriv",
        "model_c_flow",
        "model_d_no_chart",
        "model_e_full",
    )
    for feat_key in ablation_order:
        cols = list(FEATURE_SETS[feat_key])
        X = df[cols].to_numpy(dtype=np.float64)
        for kind in ("logit", "lgbm"):
            res = fit_predict_multiclass(
                model_kind=kind,
                feature_names=cols,
                X_fit=X[m_fit],
                y_fit=y_all[m_fit],
                X_es=X[m_es],
                y_es=y_all[m_es],
                X_cal=X[m_cal],
                y_cal=y_all[m_cal],
                X_val=X[m_val],
                n_classes=6,
            )
            label = f"{feat_key}_{kind}"
            _record(label, res.val_probs, temp=res.temperature)
            imp_store[label] = res.feature_importances

    # Separate Per-Coin Models (Model E features minus coin one-hot, trained per asset)
    per_coin_cols = [c for c in FEATURE_SETS["model_e_full"] if not c.startswith("is_")]
    X_pc = df[per_coin_cols].to_numpy(dtype=np.float64)
    syms_all = df["symbol"].to_numpy()
    for kind in ("logit", "lgbm"):
        pc_probs = np.zeros((len(y_val), 6), dtype=np.float64)
        for sym in SYMBOLS:
            sm = syms_all == sym
            sm_val = sym_val == sym
            if not np.any(sm_val):
                continue
            res = fit_predict_multiclass(
                model_kind=kind,
                feature_names=per_coin_cols,
                X_fit=X_pc[m_fit & sm],
                y_fit=y_all[m_fit & sm],
                X_es=X_pc[m_es & sm],
                y_es=y_all[m_es & sm],
                X_cal=X_pc[m_cal & sm],
                y_cal=y_all[m_cal & sm],
                X_val=X_pc[m_val & sm],
                n_classes=6,
            )
            pc_probs[sm_val] = res.val_probs
        _record(f"model_e_per_coin_{kind}", pc_probs)

    # Print Scenario Scoreboard
    print(f"\n{'=' * 92}", flush=True)
    print(f"2. 6-SCENARIO SCOREBOARD — {horizon_hours}h (Validation Jul 2025 – Jun 2026 | N={len(y_val):,d})", flush=True)
    print(f"{'=' * 92}", flush=True)
    print(
        f"{'Model':<26} | {'Brier':>7} | {'BSS%':>7} | {'LogLoss':>7} | {'ECE':>6} | "
        f"{'RevBrier':>8} | {'RevBSS%':>7} | {'Top10Rev':>8}",
        flush=True,
    )
    print("-" * 92, flush=True)
    for r in rows:
        print(
            f"{r['name']:<26} | {r['brier']:7.4f} | {r['bss_pct']:+6.2f}% | {r['log_loss']:7.4f} | "
            f"{r['ece']:6.4f} | {r['rev_brier']:8.4f} | {r['rev_bss_pct']:+6.2f}% | "
            f"{r['rev_top10_hit']:7.1%}",
            flush=True,
        )

    best_row = min(rows[2:], key=lambda x: x["brier"])
    d_best = min((r for r in rows if r["name"].startswith("model_d_no_chart")), key=lambda x: x["brier"])
    e_best = min((r for r in rows if r["name"].startswith("model_e_full")), key=lambda x: x["brier"])
    chart_delta = (d_best["brier"] - e_best["brier"]) / d_best["brier"] * 100.0
    print(
        f"\n  Best {horizon_hours}h Scenario Model : {best_row['name']} "
        f"(Brier={best_row['brier']:.4f}, BSS={best_row['bss_pct']:+.2f}%)",
        flush=True,
    )
    print(
        f"  Chart History Verdict : Model E ({e_best['name']}: {e_best['brier']:.4f}) vs "
        f"Model D ({d_best['name']}: {d_best['brier']:.4f}) -> {chart_delta:+.2f}% Brier improvement",
        flush=True,
    )

    # Per-coin breakdown for best model vs. hist_freq
    best_probs = pred_store[best_row["name"]]
    print(f"  Per-Coin Breakdown ({best_row['name']}):", flush=True)
    per_coin_out: dict[str, Any] = {}
    for sym in SYMBOLS:
        sm = sym_val == sym
        if not np.any(sm):
            continue
        b_m = multiclass_brier(y_val[sm], best_probs[sm])
        b_f = multiclass_brier(y_val[sm], freq_probs[sm])
        bss_c = brier_skill_score(b_m, b_f) * 100.0
        print(f"    {sym}: Brier={b_m:.4f} (Freq={b_f:.4f}, BSS={bss_c:+.2f}%, N={int(sm.sum()):,d})", flush=True)
        per_coin_out[sym] = {"brier": round(b_m, 5), "freq_brier": round(b_f, 5), "bss_pct": round(bss_c, 3)}

    # Risk-Coverage (how accurate are top picks when Orb is confident?)
    rc_rows = risk_coverage_multiclass(y_val, best_probs)
    print(f"  Confidence vs. Coverage ({best_row['name']}):", flush=True)
    printed_rc = False
    for rc in rc_rows:
        if rc["count"] > 0:
            printed_rc = True
            print(
                f"    top_p >= {rc['min_conf']:4.0%}: coverage={rc['coverage']:5.1%} "
                f"(N={rc['count']:5,d}) | pred={rc['mean_conf']:5.1%} | actual={rc['accuracy']:5.1%}",
                flush=True,
            )
    if not printed_rc:
        print("    (No single scenario reached >= 35% confidence on this split)", flush=True)

    top_feats: list[tuple[str, float]] = []
    if best_row["name"] in imp_store:
        top_feats = sorted(imp_store[best_row["name"]].items(), key=lambda x: x[1], reverse=True)[:8]
        print("  Top 8 Features:", ", ".join(f"{k}" for k, _ in top_feats), flush=True)

    return {
        "n_val": int(len(y_val)),
        "rows": rows,
        "best_model": best_row["name"],
        "chart_delta_pct": round(chart_delta, 4),
        "per_coin": per_coin_out,
        "risk_coverage": rc_rows,
        "top_features": [(k, round(v, 5)) for k, v in top_feats],
    }


def _evaluate_target_ladder(
    df: pd.DataFrame,
    horizon_hours: int,
    ladder_sigmas: tuple[float, ...],
) -> dict[str, Any]:
    """Evaluate 10 target-attainment rungs (5 up + 5 down) with monotone projection."""
    masks = _split_masks(df, horizon_hours)
    m_fit, m_es, m_cal, m_val = masks["fit"], masks["es"], masks["cal"], masks["val"]
    m_train_all = m_fit | m_es | m_cal

    up_cols = [f"hit_up_{m:g}s" for m in ladder_sigmas]
    dn_cols = [f"hit_dn_{m:g}s" for m in ladder_sigmas]
    y_up_all = df[up_cols].to_numpy(dtype=np.float64)
    y_dn_all = df[dn_cols].to_numpy(dtype=np.float64)
    y_val_up = y_up_all[m_val]
    y_val_dn = y_dn_all[m_val]
    y_val_flat = np.concatenate([y_val_up.ravel(), y_val_dn.ravel()])

    n_val = int(m_val.sum())
    # Benchmarks: Hist Freq & Exact Analytical Random Walk
    freq_up = np.mean(y_up_all[m_train_all], axis=0)
    freq_dn = np.mean(y_dn_all[m_train_all], axis=0)
    p_freq_up = np.tile(freq_up, (n_val, 1))
    p_freq_dn = np.tile(freq_dn, (n_val, 1))
    p_freq_flat = np.concatenate([p_freq_up.ravel(), p_freq_dn.ravel()])
    ref_brier = binary_brier(y_val_flat, p_freq_flat)

    rw_rung = random_walk_ladder_probs(ladder_sigmas)
    p_rw_up = np.tile(rw_rung, (n_val, 1))
    p_rw_dn = np.tile(rw_rung, (n_val, 1))

    ladder_rows: list[dict[str, Any]] = []
    ladder_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "bench1_hist_freq": (p_freq_up, p_freq_dn),
        "bench2_random_walk": (p_rw_up, p_rw_dn),
    }

    def _score_ladder(name: str, p_up: np.ndarray, p_dn: np.ndarray) -> None:
        p_flat = np.concatenate([p_up.ravel(), p_dn.ravel()])
        br = binary_brier(y_val_flat, p_flat)
        ll = binary_log_loss(y_val_flat, p_flat)
        bss = brier_skill_score(br, ref_brier) * 100.0
        ece = binary_ece(y_val_flat, p_flat)
        ladder_rows.append({"name": name, "brier": br, "bss_pct": bss, "log_loss": ll, "ece": ece})
        ladder_preds[name] = (p_up, p_dn)

    _score_ladder("bench1_hist_freq", p_freq_up, p_freq_dn)
    _score_ladder("bench2_random_walk", p_rw_up, p_rw_dn)

    for feat_key in ("vol_only", "model_d_no_chart", "model_e_full"):
        cols = list(FEATURE_SETS[feat_key])
        X = df[cols].to_numpy(dtype=np.float64)
        for kind in ("logit", "lgbm"):
            up_pred = np.empty((n_val, len(ladder_sigmas)), dtype=np.float64)
            dn_pred = np.empty((n_val, len(ladder_sigmas)), dtype=np.float64)
            for j in range(len(ladder_sigmas)):
                up_pred[:, j] = fit_predict_binary(
                    kind, cols, X[m_fit], y_up_all[m_fit, j], X[m_es], y_up_all[m_es, j],
                    X[m_cal], y_up_all[m_cal, j], X[m_val],
                ).val_probs
                dn_pred[:, j] = fit_predict_binary(
                    kind, cols, X[m_fit], y_dn_all[m_fit, j], X[m_es], y_dn_all[m_es, j],
                    X[m_cal], y_dn_all[m_cal, j], X[m_val],
                ).val_probs

            # Strictly enforce non-increasing probability across farther targets
            up_mono = enforce_monotone_decreasing(up_pred)
            dn_mono = enforce_monotone_decreasing(dn_pred)
            _score_ladder(f"{feat_key}_{kind}", up_mono, dn_mono)

    print(f"\n{'=' * 80}", flush=True)
    print(f"3. PRICE-TARGET LADDER (10 rungs) — {horizon_hours}h (Validation N={n_val:,d})", flush=True)
    print(f"{'=' * 80}", flush=True)
    print(f"{'Model':<26} | {'Brier':>7} | {'BSS%':>7} | {'LogLoss':>7} | {'ECE':>6}", flush=True)
    print("-" * 64, flush=True)
    for r in ladder_rows:
        print(
            f"{r['name']:<26} | {r['brier']:7.4f} | {r['bss_pct']:+6.2f}% | "
            f"{r['log_loss']:7.4f} | {r['ece']:6.4f}",
            flush=True,
        )

    best_l = min(ladder_rows[2:], key=lambda x: x["brier"])
    b_up, b_dn = ladder_preds[best_l["name"]]
    b_flat = np.concatenate([b_up.ravel(), b_dn.ravel()])
    cal_buckets = probability_bucket_calibration(y_val_flat, b_flat)

    print(f"\n  Calibration Check for Best Ladder ({best_l['name']}):", flush=True)
    for b in cal_buckets:
        if b["count"] > 0:
            print(
                f"    {b['bucket']:<15}: pred={b['pred_mean']:5.1%}  "
                f"actual={b['actual_rate']:5.1%}  (N={b['count']:,d}, cov={b['coverage']:5.1%})",
                flush=True,
            )

    per_rung: list[dict[str, Any]] = []
    for j, m in enumerate(ladder_sigmas):
        y_r = np.concatenate([y_val_up[:, j], y_val_dn[:, j]])
        p_r = np.concatenate([b_up[:, j], b_dn[:, j]])
        f_r = np.concatenate([p_freq_up[:, j], p_freq_dn[:, j]])
        br_r = binary_brier(y_r, p_r)
        bss_r = brier_skill_score(br_r, binary_brier(y_r, f_r)) * 100.0
        per_rung.append(
            {
                "sigma": m,
                "pred_mean": round(float(np.mean(p_r)), 4),
                "actual_rate": round(float(np.mean(y_r)), 4),
                "brier": round(br_r, 5),
                "bss_pct": round(bss_r, 2),
            }
        )

    return {
        "rows": ladder_rows,
        "best_model": best_l["name"],
        "calibration_buckets": cal_buckets,
        "per_rung": per_rung,
    }


def _evaluate_touch_reversals(
    touches_df: pd.DataFrame,
    touch_feats_df: pd.DataFrame,
    horizon_hours: int,
) -> dict[str, Any]:
    """Evaluate the dedicated After-Touch Reversal model on clean validation touches."""
    merged = touches_df.merge(
        touch_feats_df,
        on=["symbol", "decision_time_ms", "touch_observable_time_ms"],
        how="inner",
        suffixes=("", "_dup"),
    )
    merged = merged[merged["split"].isin(["train", "val"])].reset_index(drop=True)
    dup_cols = [c for c in merged.columns if c.endswith("_dup")]
    if dup_cols:
        merged = merged.drop(columns=dup_cols)

    masks = _split_masks(merged, horizon_hours)
    m_fit, m_es, m_cal, m_val = masks["fit"], masks["es"], masks["cal"], masks["val"]
    m_train_all = m_fit | m_es | m_cal

    y_all = merged["gave_back_half"].astype(np.float64).to_numpy()
    y_val = y_all[m_val]
    base_rate = float(np.mean(y_all[m_train_all]))
    p_base = np.full(len(y_val), base_rate)
    ref_brier = binary_brier(y_val, p_base)

    cols = list(TOUCH_FEATURES)
    X = merged[cols].to_numpy(dtype=np.float64)

    t_rows: list[dict[str, Any]] = [
        {
            "name": "base_rate",
            "brier": ref_brier,
            "bss_pct": 0.0,
            "log_loss": binary_log_loss(y_val, p_base),
            "ece": binary_ece(y_val, p_base),
            "top20_hit": float(np.mean(y_val)),
        }
    ]
    best_imp: dict[str, float] = {}
    best_brier = float("inf")
    best_name = "base_rate"
    best_probs = p_base

    for kind in ("logit", "lgbm"):
        res = fit_predict_binary(
            kind, cols, X[m_fit], y_all[m_fit], X[m_es], y_all[m_es],
            X[m_cal], y_all[m_cal], X[m_val],
        )
        br = binary_brier(y_val, res.val_probs)
        ll = binary_log_loss(y_val, res.val_probs)
        bss = brier_skill_score(br, ref_brier) * 100.0
        ece = binary_ece(y_val, res.val_probs)
        cutoff = float(np.quantile(res.val_probs, 0.80))
        top20 = float(np.mean(y_val[res.val_probs >= cutoff]))
        t_rows.append(
            {
                "name": f"touch_{kind}",
                "brier": br,
                "bss_pct": bss,
                "log_loss": ll,
                "ece": ece,
                "top20_hit": top20,
            }
        )
        if br < best_brier:
            best_brier = br
            best_name = f"touch_{kind}"
            best_imp = res.feature_importances
            best_probs = res.val_probs

    print(f"\n{'=' * 80}", flush=True)
    print(
        f"4. AFTER-TOUCH REVERSAL MODEL — {horizon_hours}h "
        f"(Val Touches N={len(y_val):,d} | Actual Reversal Rate={float(np.mean(y_val)):.1%})",
        flush=True,
    )
    print(f"{'=' * 80}", flush=True)
    print(f"{'Model':<16} | {'Brier':>7} | {'BSS%':>7} | {'LogLoss':>7} | {'ECE':>6} | {'Top20% Hit':>10}", flush=True)
    print("-" * 68, flush=True)
    for r in t_rows:
        print(
            f"{r['name']:<16} | {r['brier']:7.4f} | {r['bss_pct']:+6.2f}% | "
            f"{r['log_loss']:7.4f} | {r['ece']:6.4f} | {r['top20_hit']:9.1%}",
            flush=True,
        )

    top5 = sorted(best_imp.items(), key=lambda x: x[1], reverse=True)[:5]
    print(f"  Top 5 Reversal Clues ({best_name}): " + ", ".join(k for k, _ in top5), flush=True)

    cal_buckets = probability_bucket_calibration(y_val, best_probs)
    print(f"  Calibration ({best_name}):", flush=True)
    for b in cal_buckets:
        if b["count"] > 0:
            print(
                f"    {b['bucket']:<15}: pred={b['pred_mean']:5.1%}  "
                f"actual={b['actual_rate']:5.1%}  (N={b['count']:,d})",
                flush=True,
            )

    return {
        "n_val": int(len(y_val)),
        "actual_reversal_rate": round(float(np.mean(y_val)), 4),
        "rows": t_rows,
        "best_model": best_name,
        "top5_clues": [(k, round(v, 5)) for k, v in top5],
        "calibration_buckets": cal_buckets,
    }


def run_evaluation(res_dir: Path) -> dict[str, Any]:
    """Run the full Phase 2 validation suite using Parquet artifacts under res_dir."""
    frozen = json.loads((res_dir / "frozen_thresholds.json").read_text())
    hourly_feats = pd.read_parquet(res_dir / "hourly_features.parquet")
    ladder_sigmas = tuple(float(x) for x in frozen["ladder_sigmas"])
    alpha = float(frozen["alpha_primary"])

    print("=" * 92, flush=True)
    print("ORB PHASE 2 — STEP 2.4B: VALIDATION BENCHMARKS & MODEL EVALUATION", flush=True)
    print("Fit: 2023-01..2024-08 | EarlyStop: 2024-09..12 | Calibrate: 2025-01..06 | Val: 2025-07..2026-06", flush=True)
    print("HOLDOUT (2026-07-01..2026-12-23): STRICTLY DROPPED — NEVER TOUCHED HERE", flush=True)
    print("=" * 92, flush=True)

    all_results: dict[str, Any] = {"horizons": {}}

    for h in PRIMARY_HORIZONS:
        print(f"\n>>> Evaluating Horizon {h}h...", flush=True)
        labels = pd.read_parquet(res_dir / f"labels_{h}h.parquet")
        # HARD HOLDOUT GUARD: immediately drop holdout rows before any modeling
        labels = labels[labels["split"].isin(["train", "val"])].reset_index(drop=True)
        assert not (labels["split"] == "holdout").any()

        merged = labels.merge(hourly_feats, on=["symbol", "decision_time_ms"], how="inner")
        k_term = float(frozen["horizons"][f"{h}h"]["k_terminal"])
        k_scen = float(frozen["horizons"][f"{h}h"]["k_scenario"])

        term_res = _evaluate_terminal(merged, h, k_terminal=k_term)
        scen_res = _evaluate_scenarios(merged, h, k_scenario=k_scen, alpha=alpha)
        ladder_res = _evaluate_target_ladder(merged, h, ladder_sigmas=ladder_sigmas)

        touches = pd.read_parquet(res_dir / f"touch_events_{h}h.parquet")
        touches = touches[touches["split"].isin(["train", "val"])].reset_index(drop=True)
        assert not (touches["split"] == "holdout").any()
        touch_feats = pd.read_parquet(res_dir / f"touch_features_{h}h.parquet")
        touch_res = _evaluate_touch_reversals(touches, touch_feats, h)

        all_results["horizons"][f"{h}h"] = {
            "terminal": term_res,
            "scenarios": scen_res,
            "target_ladder": ladder_res,
            "touch_reversals": touch_res,
        }

    out_path = res_dir / "phase2_val_results.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved full Phase 2 validation results to {out_path}", flush=True)
    return all_results


def main() -> None:
    settings = get_settings()
    run_evaluation(settings.orb_data_dir / "research")


if __name__ == "__main__":
    main()