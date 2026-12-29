"""Step 2.5: One-Shot Locked Holdout Final Exam (2026-07-01 to 2026-12-23 UTC).

Trains the frozen V1 winners (model_e_full_lgbm + touch_lgbm) and frozen
comparators strictly on development data before 2026-07-01 UTC (with purge gap
>= H at every boundary), grades them ONCE on the untouched non-overlapping
holdout window, computes day-blocked 95% confidence intervals (accounting for
both intraday autocorrelation and BTC/ETH/SOL cross-asset correlation), runs a
separate 15 bps post-cost directional check, and saves the frozen V1 bundles
under data/models/v1/ for Phase 3 live forecasting.

Run on AWS Lightsail:
    sudo docker compose run --rm --no-deps recorder python -m orb.research.run_holdout_exam
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orb.core.config import get_settings
from orb.prediction.v1_bundle import (
    V1HorizonBundle,
    fit_calibrated_lgbm_binary,
    fit_calibrated_lgbm_multiclass,
)
from orb.research.features import FEATURE_SETS, HOUR_MS, TOUCH_FEATURES
from orb.research.models import (
    SCENARIO_TO_IDX,
    TERMINAL_TO_IDX,
    binary_brier,
    binary_ece,
    binary_log_loss,
    brier_skill_score,
    clip_probs,
    enforce_monotone_decreasing,
    fit_hist_freq_multiclass,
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

BUNDLE_VERSION = "v1.0.0"
SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (1, 4, 24)
SHADOW_HORIZONS = {24}
DAY_MS = 86_400_000
CLOCK_ONLY_TOUCH_FEATURES: tuple[str, ...] = ("minutes_remaining", "frac_window_remaining")

# Final development boundaries strictly < 2026-07-01 UTC (same 4m ES + 6m Cal design)
FINAL_FIT_END_MS = int(datetime(2025, 9, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
FINAL_ES_END_MS = int(datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
HOLDOUT_START_MS = int(datetime(2026, 7, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


# ----------------------------------------------------------------------
# 1. Statistical Uncertainty (Day-Blocked Bootstrap) & Post-Cost Check
# ----------------------------------------------------------------------


def _per_row_multiclass_se(y_true_idx: np.ndarray, probs: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true_idx, dtype=int)
    p = clip_probs(probs)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return np.sum((p - one_hot) ** 2, axis=1)


def _per_row_binary_se(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(probs)
    return (p - y) ** 2


def day_block_bootstrap_bss_ci(
    se_model: np.ndarray,
    se_ref: np.ndarray,
    decision_time_ms: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Compute point BSS% and 95% CI by resampling whole UTC calendar days.

    Grouping by UTC day keeps BTC, ETH, and SOL observations on the same day
    locked in the same bootstrap block, respecting both intraday autocorrelation
    and cross-asset correlation.
    """
    se_m = np.asarray(se_model, dtype=np.float64)
    se_r = np.asarray(se_ref, dtype=np.float64)
    days = np.asarray(decision_time_ms, dtype=np.int64) // DAY_MS

    ref_mean = float(np.mean(se_r))
    point_bss = brier_skill_score(float(np.mean(se_m)), ref_mean) * 100.0

    unique_days, inv = np.unique(days, return_inverse=True)
    n_days = len(unique_days)
    if n_days < 2:
        return point_bss, point_bss, point_bss

    day_n = np.bincount(inv, minlength=n_days).astype(np.float64)
    day_m = np.bincount(inv, weights=se_m, minlength=n_days)
    day_r = np.bincount(inv, weights=se_r, minlength=n_days)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    tot_n = np.sum(day_n[idx], axis=1)
    bm = np.sum(day_m[idx], axis=1) / tot_n
    br = np.sum(day_r[idx], axis=1) / tot_n
    with np.errstate(divide="ignore", invalid="ignore"):
        bss_samples = np.where(br > 0, (1.0 - bm / br) * 100.0, 0.0)

    ci_lo = float(np.quantile(bss_samples, 0.025))
    ci_hi = float(np.quantile(bss_samples, 0.975))
    return point_bss, ci_lo, ci_hi


def post_cost_directional_sim(
    term_probs: np.ndarray,
    terminal_returns: np.ndarray,
    sigma_h: np.ndarray,
    cost_floor: float = 0.0015,
    edge_thresholds: tuple[float, ...] = (0.00, 0.05, 0.10, 0.15),
    n_coins: int = 3,
) -> list[dict[str, Any]]:
    """Honest out-of-sample directional simulation after round-trip transaction fees.

    Uses edge = P(UP) - P(DOWN) from the frozen Terminal model on non-overlapping
    holdout windows. Every entered trade pays `cost_floor` (15 bps round-trip).
    """
    p_up = term_probs[:, 0]
    p_dn = term_probs[:, 2]
    edge = p_up - p_dn
    rets = np.asarray(terminal_returns, dtype=np.float64)
    sig = np.asarray(sigma_h, dtype=np.float64)
    n_total = len(rets)

    configs: list[tuple[str, np.ndarray]] = []
    for thr in edge_thresholds:
        configs.append((f"|P(UP)-P(DN)| >= {thr:.2f}", np.abs(edge) >= thr))
    # Also check selective volatility filter (expected move >= 2x round-trip fee)
    configs.append(
        (
            f"|edge|>=0.05 & sig>={2 * cost_floor * 100:.2f}%",
            (np.abs(edge) >= 0.05) & (sig >= 2.0 * cost_floor),
        )
    )

    out: list[dict[str, Any]] = []
    for label, mask in configs:
        cnt = int(np.sum(mask))
        if cnt == 0:
            out.append(
                {
                    "rule": label,
                    "trades": 0,
                    "coverage": 0.0,
                    "win_rate": None,
                    "avg_gross_bps": None,
                    "avg_net_bps": None,
                    "net_ret_per_coin_pct": None,
                }
            )
            continue

        direction = np.where(edge[mask] >= 0.0, 1.0, -1.0)
        gross = direction * rets[mask]
        net = gross - cost_floor
        out.append(
            {
                "rule": label,
                "trades": cnt,
                "coverage": float(cnt / n_total) if n_total > 0 else 0.0,
                "win_rate": float(np.mean(gross > 0.0)),
                "avg_gross_bps": float(np.mean(gross) * 10_000.0),
                "avg_net_bps": float(np.mean(net) * 10_000.0),
                "net_ret_per_coin_pct": float(np.sum(net) / max(1, n_coins) * 100.0),
            }
        )
    return out


# ----------------------------------------------------------------------
# 2. Split Masks (Strictly Purged Dev < 2026-07-01 vs. Untouched Holdout)
# ----------------------------------------------------------------------


def _holdout_split_masks(df: pd.DataFrame, horizon_hours: int) -> dict[str, np.ndarray]:
    """Build purged chronological dev masks (< 2026-07-01) and non-overlapping holdout."""
    t0 = df["decision_time_ms"].to_numpy(dtype=np.int64)
    t1 = t0 + horizon_hours * HOUR_MS
    split = df["split"].to_numpy()
    non_ov = df["is_non_overlapping"].to_numpy(dtype=bool)
    is_dev = (split == "train") | (split == "val")

    masks = {
        "fit": is_dev & (t0 < FINAL_FIT_END_MS) & (t1 <= FINAL_FIT_END_MS),
        "es": is_dev
        & (t0 >= FINAL_FIT_END_MS)
        & (t0 < FINAL_ES_END_MS)
        & (t1 <= FINAL_ES_END_MS),
        "cal": is_dev
        & (t0 >= FINAL_ES_END_MS)
        & (t0 < HOLDOUT_START_MS)
        & (t1 <= HOLDOUT_START_MS),
        "holdout": (split == "holdout") & (t0 >= HOLDOUT_START_MS) & non_ov,
    }
    # Hard anti-leakage assertions: no dev window may cross holdout_start!
    assert not np.any((masks["fit"] | masks["es"] | masks["cal"]) & (t1 > HOLDOUT_START_MS))
    assert not np.any(masks["holdout"] & (t0 < HOLDOUT_START_MS))
    return masks


# ----------------------------------------------------------------------
# 3. Per-Horizon Final Exam Runner
# ----------------------------------------------------------------------


def _evaluate_horizon_holdout(
    h: int,
    labels_df: pd.DataFrame,
    hourly_feats: pd.DataFrame,
    touches_df: pd.DataFrame,
    touch_feats_df: pd.DataFrame,
    frozen_cfg: dict[str, Any],
    models_dir: Path,
) -> dict[str, Any]:
    is_shadow = h in SHADOW_HORIZONS
    tag = "SHADOW (RESEARCH ONLY)" if is_shadow else "PRIMARY V1"
    ladder_sigmas = tuple(float(x) for x in frozen_cfg["ladder_sigmas"])
    alpha_primary = float(frozen_cfg["alpha_primary"])
    alpha_sens = float(frozen_cfg["alpha_sensitivity"])
    cost_floor = float(frozen_cfg["cost_floor"])
    k_term = float(frozen_cfg["horizons"][f"{h}h"]["k_terminal"])
    k_scen = float(frozen_cfg["horizons"][f"{h}h"]["k_scenario"])

    print(f"\n{'#' * 92}", flush=True)
    print(f"FINAL EXAM — HORIZON {h}h [{tag}] | k_term={k_term:.2f} | k_scen={k_scen:.2f}", flush=True)
    print(f"{'#' * 92}", flush=True)

    merged = labels_df.merge(hourly_feats, on=["symbol", "decision_time_ms"], how="inner")
    masks = _holdout_split_masks(merged, h)
    m_fit, m_es, m_cal, m_ho = masks["fit"], masks["es"], masks["cal"], masks["holdout"]
    m_dev = m_fit | m_es | m_cal

    ts_ho = merged.loc[m_ho, "decision_time_ms"].to_numpy(dtype=np.int64)
    sym_ho = merged.loc[m_ho, "symbol"].to_numpy()
    n_ho = int(m_ho.sum())
    n_days = int(len(np.unique(ts_ho // DAY_MS)))

    # ------------------------------------------------------------------
    # A. 3-Class Terminal (UP / RANGE / DOWN)
    # ------------------------------------------------------------------
    y_term_all = merged["terminal_class"].map(TERMINAL_TO_IDX).to_numpy(dtype=int)
    y_term_ho = y_term_all[m_ho]

    freq_term = np.tile(fit_hist_freq_multiclass(y_term_all[m_dev], n_classes=3), (n_ho, 1))
    rw_term = np.tile(random_walk_terminal_probs(k_term), (n_ho, 1))
    se_ref_term = _per_row_multiclass_se(y_term_ho, freq_term)

    term_rows: list[dict[str, Any]] = []
    term_preds: dict[str, np.ndarray] = {}
    frozen_terminal_model = None

    def _score_term(name: str, probs: np.ndarray) -> None:
        se_m = _per_row_multiclass_se(y_term_ho, probs)
        bss, ci_lo, ci_hi = day_block_bootstrap_bss_ci(se_m, se_ref_term, ts_ho)
        term_rows.append(
            {
                "name": name,
                "brier": multiclass_brier(y_term_ho, probs),
                "bss_pct": round(bss, 3),
                "bss_ci95": [round(ci_lo, 3), round(ci_hi, 3)],
                "log_loss": multiclass_log_loss(y_term_ho, probs),
                "ece": multiclass_classwise_ece(y_term_ho, probs),
                "accuracy": float(np.mean(np.argmax(probs, axis=1) == y_term_ho)),
            }
        )
        term_preds[name] = probs

    _score_term("bench1_hist_freq", freq_term)
    _score_term("bench2_random_walk", rw_term)

    for feat_key in ("vol_only", "model_a_chart", "model_d_no_chart", "model_e_full"):
        cols = list(FEATURE_SETS[feat_key])
        X = merged[cols].to_numpy(dtype=np.float64)
        model = fit_calibrated_lgbm_multiclass(
            cols, X[m_fit], y_term_all[m_fit], X[m_es], y_term_all[m_es],
            X[m_cal], y_term_all[m_cal], n_classes=3,
        )
        _score_term(f"{feat_key}_lgbm", model.predict_proba(X[m_ho]))
        if feat_key == "model_e_full":
            frozen_terminal_model = model

    assert frozen_terminal_model is not None

    print(f"\n1. 3-CLASS TERMINAL (UP/RANGE/DOWN) — {h}h Holdout (N={n_ho:,d} | {n_days} UTC days)", flush=True)
    print(f"{'Model':<24} | {'Brier':>7} | {'BSS%':>7} | {'95% Day-Boot CI':>18} | {'LogLoss':>7} | {'Acc%':>6}", flush=True)
    print("-" * 82, flush=True)
    for r in term_rows:
        ci_txt = f"[{r['bss_ci95'][0]:+6.2f}%, {r['bss_ci95'][1]:+6.2f}%]"
        print(
            f"{r['name']:<24} | {r['brier']:7.4f} | {r['bss_pct']:+6.2f}% | "
            f"{ci_txt:>18} | {r['log_loss']:7.4f} | {r['accuracy']:5.1%}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # B. 6 Fixed Scenarios (alpha=0.5 Primary + alpha=1.0 Sensitivity)
    # ------------------------------------------------------------------
    y_sc05_all = merged["scenario_alpha_05"].map(SCENARIO_TO_IDX).to_numpy(dtype=int)
    y_sc05_ho = y_sc05_all[m_ho]

    freq_sc05_vec = fit_hist_freq_multiclass(y_sc05_all[m_dev], n_classes=6)
    freq_sc05 = np.tile(freq_sc05_vec, (n_ho, 1))
    rw_sc05 = np.tile(random_walk_scenario_probs(k_scen, alpha=alpha_primary), (n_ho, 1))
    se_ref_sc05 = _per_row_multiclass_se(y_sc05_ho, freq_sc05)
    base_rev_rate = float(freq_sc05_vec[0] + freq_sc05_vec[2] + freq_sc05_vec[4])

    sc05_rows: list[dict[str, Any]] = []
    sc05_preds: dict[str, np.ndarray] = {}
    frozen_scen05_model = None

    def _score_sc05(name: str, probs: np.ndarray) -> None:
        se_m = _per_row_multiclass_se(y_sc05_ho, probs)
        bss, ci_lo, ci_hi = day_block_bootstrap_bss_ci(se_m, se_ref_sc05, ts_ho)
        rev = reversal_metrics(y_sc05_ho, probs, base_rev_rate=base_rev_rate)
        sc05_rows.append(
            {
                "name": name,
                "brier": multiclass_brier(y_sc05_ho, probs),
                "bss_pct": round(bss, 3),
                "bss_ci95": [round(ci_lo, 3), round(ci_hi, 3)],
                "log_loss": multiclass_log_loss(y_sc05_ho, probs),
                "ece": multiclass_classwise_ece(y_sc05_ho, probs),
                "rev_bss_pct": round(rev["rev_bss"] * 100.0, 3),
                "rev_top10_hit": round(rev["rev_top10_hit_rate"], 4),
            }
        )
        sc05_preds[name] = probs

    _score_sc05("bench1_hist_freq", freq_sc05)
    _score_sc05("bench2_random_walk", rw_sc05)

    for feat_key in ("vol_only", "model_a_chart", "model_d_no_chart", "model_e_full"):
        cols = list(FEATURE_SETS[feat_key])
        X = merged[cols].to_numpy(dtype=np.float64)
        model = fit_calibrated_lgbm_multiclass(
            cols, X[m_fit], y_sc05_all[m_fit], X[m_es], y_sc05_all[m_es],
            X[m_cal], y_sc05_all[m_cal], n_classes=6,
        )
        _score_sc05(f"{feat_key}_lgbm", model.predict_proba(X[m_ho]))
        if feat_key == "model_e_full":
            frozen_scen05_model = model

    assert frozen_scen05_model is not None

    # Chart-History Holdout Verdict: Model E vs Model D with 95% day-blocked CI
    se_d = _per_row_multiclass_se(y_sc05_ho, sc05_preds["model_d_no_chart_lgbm"])
    se_e = _per_row_multiclass_se(y_sc05_ho, sc05_preds["model_e_full_lgbm"])
    chart_bss, chart_lo, chart_hi = day_block_bootstrap_bss_ci(se_e, se_d, ts_ho)

    # Sensitivity test: alpha = 1.0 (frozen Model E vs Hist Freq)
    y_sc10_all = merged["scenario_alpha_10"].map(SCENARIO_TO_IDX).to_numpy(dtype=int)
    y_sc10_ho = y_sc10_all[m_ho]
    freq_sc10 = np.tile(fit_hist_freq_multiclass(y_sc10_all[m_dev], n_classes=6), (n_ho, 1))
    cols_e = list(FEATURE_SETS["model_e_full"])
    X_e = merged[cols_e].to_numpy(dtype=np.float64)
    frozen_scen10_model = fit_calibrated_lgbm_multiclass(
        cols_e, X_e[m_fit], y_sc10_all[m_fit], X_e[m_es], y_sc10_all[m_es],
        X_e[m_cal], y_sc10_all[m_cal], n_classes=6,
    )
    p_sc10_ho = frozen_scen10_model.predict_proba(X_e[m_ho])
    sc10_bss, sc10_lo, sc10_hi = day_block_bootstrap_bss_ci(
        _per_row_multiclass_se(y_sc10_ho, p_sc10_ho),
        _per_row_multiclass_se(y_sc10_ho, freq_sc10),
        ts_ho,
    )

    print(f"\n2. 6 FIXED SCENARIOS (alpha=0.5 Primary) — {h}h Holdout (N={n_ho:,d})", flush=True)
    print(
        f"{'Model':<24} | {'Brier':>7} | {'BSS%':>7} | {'95% Day-Boot CI':>18} | "
        f"{'LogLoss':>7} | {'ECE':>6} | {'Top10Rev':>8}",
        flush=True,
    )
    print("-" * 92, flush=True)
    for r in sc05_rows:
        ci_txt = f"[{r['bss_ci95'][0]:+6.2f}%, {r['bss_ci95'][1]:+6.2f}%]"
        print(
            f"{r['name']:<24} | {r['brier']:7.4f} | {r['bss_pct']:+6.2f}% | "
            f"{ci_txt:>18} | {r['log_loss']:7.4f} | {r['ece']:6.4f} | {r['rev_top10_hit']:7.1%}",
            flush=True,
        )
    print(
        f"  Chart History (Model E vs D): {chart_bss:+.2f}% BSS "
        f"(95% CI [{chart_lo:+.2f}%, {chart_hi:+.2f}%])",
        flush=True,
    )
    print(
        f"  Side Sensitivity (alpha=1.0): model_e_full_lgbm Brier={multiclass_brier(y_sc10_ho, p_sc10_ho):.4f} "
        f"(Freq={multiclass_brier(y_sc10_ho, freq_sc10):.4f}, BSS={sc10_bss:+.2f}%, "
        f"95% CI [{sc10_lo:+.2f}%, {sc10_hi:+.2f}%])",
        flush=True,
    )

    # Per-coin breakdown for frozen winner
    p_e_sc05 = sc05_preds["model_e_full_lgbm"]
    per_coin_sc: dict[str, Any] = {}
    print("  Per-Coin Breakdown (model_e_full_lgbm):", flush=True)
    for sym in SYMBOLS:
        sm = sym_ho == sym
        if not np.any(sm):
            continue
        bm = multiclass_brier(y_sc05_ho[sm], p_e_sc05[sm])
        bf = multiclass_brier(y_sc05_ho[sm], freq_sc05[sm])
        bs = brier_skill_score(bm, bf) * 100.0
        print(f"    {sym}: Brier={bm:.4f} (Freq={bf:.4f}, BSS={bs:+.2f}%, N={int(sm.sum()):,d})", flush=True)
        per_coin_sc[sym] = {"brier": round(bm, 5), "freq_brier": round(bf, 5), "bss_pct": round(bs, 3)}

    rc_rows = risk_coverage_multiclass(y_sc05_ho, p_e_sc05)
    print("  Confidence vs. Coverage (model_e_full_lgbm):", flush=True)
    printed_rc = False
    for rc in rc_rows:
        if rc["count"] > 0:
            printed_rc = True
            print(
                f"    top_p >= {rc['min_conf']:4.0%}: coverage={rc['coverage']:5.1%} "
                f"(N={rc['count']:4,d}) | pred={rc['mean_conf']:5.1%} | actual={rc['accuracy']:5.1%}",
                flush=True,
            )
    if not printed_rc:
        print("    (No single scenario reached >= 35% confidence on this horizon)", flush=True)

    # ------------------------------------------------------------------
    # C. Separate 5-Rung Price-Target Ladder (10 Binary Rungs + PAVA)
    # ------------------------------------------------------------------
    up_cols = [f"hit_up_{m:g}s" for m in ladder_sigmas]
    dn_cols = [f"hit_dn_{m:g}s" for m in ladder_sigmas]
    y_up_all = merged[up_cols].to_numpy(dtype=np.float64)
    y_dn_all = merged[dn_cols].to_numpy(dtype=np.float64)
    y_up_ho = y_up_all[m_ho]
    y_dn_ho = y_dn_all[m_ho]
    y_lad_flat = np.concatenate([y_up_ho.ravel(), y_dn_ho.ravel()])

    p_freq_up = np.tile(np.mean(y_up_all[m_dev], axis=0), (n_ho, 1))
    p_freq_dn = np.tile(np.mean(y_dn_all[m_dev], axis=0), (n_ho, 1))
    se_ref_lad = 0.5 * (
        np.mean((p_freq_up - y_up_ho) ** 2, axis=1) + np.mean((p_freq_dn - y_dn_ho) ** 2, axis=1)
    )

    rw_rung = random_walk_ladder_probs(ladder_sigmas)
    p_rw_up = np.tile(rw_rung, (n_ho, 1))
    p_rw_dn = np.tile(rw_rung, (n_ho, 1))

    lad_rows: list[dict[str, Any]] = []
    lad_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    frozen_up_models: list[Any] = []
    frozen_dn_models: list[Any] = []

    def _score_ladder(name: str, p_up: np.ndarray, p_dn: np.ndarray) -> None:
        se_m = 0.5 * (
            np.mean((p_up - y_up_ho) ** 2, axis=1) + np.mean((p_dn - y_dn_ho) ** 2, axis=1)
        )
        bss, ci_lo, ci_hi = day_block_bootstrap_bss_ci(se_m, se_ref_lad, ts_ho)
        p_flat = np.concatenate([p_up.ravel(), p_dn.ravel()])
        lad_rows.append(
            {
                "name": name,
                "brier": binary_brier(y_lad_flat, p_flat),
                "bss_pct": round(bss, 3),
                "bss_ci95": [round(ci_lo, 3), round(ci_hi, 3)],
                "log_loss": binary_log_loss(y_lad_flat, p_flat),
                "ece": binary_ece(y_lad_flat, p_flat),
            }
        )
        lad_preds[name] = (p_up, p_dn)

    _score_ladder("bench1_hist_freq", p_freq_up, p_freq_dn)
    _score_ladder("bench2_random_walk", p_rw_up, p_rw_dn)

    for feat_key in ("vol_only", "model_d_no_chart", "model_e_full"):
        cols = list(FEATURE_SETS[feat_key])
        X = merged[cols].to_numpy(dtype=np.float64)
        up_p = np.empty((n_ho, len(ladder_sigmas)), dtype=np.float64)
        dn_p = np.empty((n_ho, len(ladder_sigmas)), dtype=np.float64)
        for j in range(len(ladder_sigmas)):
            mu = fit_calibrated_lgbm_binary(
                cols, X[m_fit], y_up_all[m_fit, j], X[m_es], y_up_all[m_es, j],
                X[m_cal], y_up_all[m_cal, j],
            )
            md = fit_calibrated_lgbm_binary(
                cols, X[m_fit], y_dn_all[m_fit, j], X[m_es], y_dn_all[m_es, j],
                X[m_cal], y_dn_all[m_cal, j],
            )
            up_p[:, j] = mu.predict_proba(X[m_ho])
            dn_p[:, j] = md.predict_proba(X[m_ho])
            if feat_key == "model_e_full":
                frozen_up_models.append(mu)
                frozen_dn_models.append(md)
        _score_ladder(
            f"{feat_key}_lgbm",
            enforce_monotone_decreasing(up_p),
            enforce_monotone_decreasing(dn_p),
        )

    p_e_up, p_e_dn = lad_preds["model_e_full_lgbm"]
    lad_cal = probability_bucket_calibration(
        y_lad_flat, np.concatenate([p_e_up.ravel(), p_e_dn.ravel()])
    )

    print(f"\n3. PRICE-TARGET LADDER (10 rungs) — {h}h Holdout (N={n_ho:,d})", flush=True)
    print(f"{'Model':<24} | {'Brier':>7} | {'BSS%':>7} | {'95% Day-Boot CI':>18} | {'LogLoss':>7} | {'ECE':>6}", flush=True)
    print("-" * 82, flush=True)
    for r in lad_rows:
        ci_txt = f"[{r['bss_ci95'][0]:+6.2f}%, {r['bss_ci95'][1]:+6.2f}%]"
        print(
            f"{r['name']:<24} | {r['brier']:7.4f} | {r['bss_pct']:+6.2f}% | "
            f"{ci_txt:>18} | {r['log_loss']:7.4f} | {r['ece']:6.4f}",
            flush=True,
        )
    print("  Ladder Calibration (model_e_full_lgbm):", flush=True)
    for b in lad_cal:
        if b["count"] > 0:
            print(
                f"    {b['bucket']:<15}: pred={b['pred_mean']:5.1%}  "
                f"actual={b['actual_rate']:5.1%}  (N={b['count']:,d}, cov={b['coverage']:5.1%})",
                flush=True,
            )

    # ------------------------------------------------------------------
    # D. After-Touch Reversal Model (vs. Base Rate AND Clock-Only Baseline)
    # ------------------------------------------------------------------
    t_merged = touches_df.merge(
        touch_feats_df,
        on=["symbol", "decision_time_ms", "touch_observable_time_ms"],
        how="inner",
        suffixes=("", "_dup"),
    )
    dup_cols = [c for c in t_merged.columns if c.endswith("_dup")]
    if dup_cols:
        t_merged = t_merged.drop(columns=dup_cols)

    tm = _holdout_split_masks(t_merged, h)
    tf_fit, tf_es, tf_cal, tf_ho = tm["fit"], tm["es"], tm["cal"], tm["holdout"]
    tf_dev = tf_fit | tf_es | tf_cal

    y_rev_all = t_merged["gave_back_half"].astype(np.float64).to_numpy()
    y_rev_ho = y_rev_all[tf_ho]
    ts_rev_ho = t_merged.loc[tf_ho, "decision_time_ms"].to_numpy(dtype=np.int64)
    n_rev_ho = int(tf_ho.sum())

    base_rev = float(np.mean(y_rev_all[tf_dev]))
    p_rev_base = np.full(n_rev_ho, base_rev)
    se_rev_base = _per_row_binary_se(y_rev_ho, p_rev_base)

    # Clock-only baseline (minutes_remaining + frac_window_remaining only)
    X_clk = t_merged[list(CLOCK_ONLY_TOUCH_FEATURES)].to_numpy(dtype=np.float64)
    clk_model = fit_calibrated_lgbm_binary(
        CLOCK_ONLY_TOUCH_FEATURES,
        X_clk[tf_fit], y_rev_all[tf_fit], X_clk[tf_es], y_rev_all[tf_es],
        X_clk[tf_cal], y_rev_all[tf_cal],
    )
    p_rev_clk = clk_model.predict_proba(X_clk[tf_ho])
    se_rev_clk = _per_row_binary_se(y_rev_ho, p_rev_clk)

    # Full After-Touch Reversal Model (21 clues)
    X_touch = t_merged[list(TOUCH_FEATURES)].to_numpy(dtype=np.float64)
    frozen_touch_model = fit_calibrated_lgbm_binary(
        TOUCH_FEATURES,
        X_touch[tf_fit], y_rev_all[tf_fit], X_touch[tf_es], y_rev_all[tf_es],
        X_touch[tf_cal], y_rev_all[tf_cal],
    )
    p_rev_full = frozen_touch_model.predict_proba(X_touch[tf_ho])
    se_rev_full = _per_row_binary_se(y_rev_ho, p_rev_full)

    # Skill vs. base rate AND incremental skill beyond clock-only!
    clk_bss, clk_lo, clk_hi = day_block_bootstrap_bss_ci(se_rev_clk, se_rev_base, ts_rev_ho)
    full_bss, full_lo, full_hi = day_block_bootstrap_bss_ci(se_rev_full, se_rev_base, ts_rev_ho)
    vs_clk_bss, vs_clk_lo, vs_clk_hi = day_block_bootstrap_bss_ci(se_rev_full, se_rev_clk, ts_rev_ho)

    t_rows = [
        {
            "name": "base_rate",
            "brier": binary_brier(y_rev_ho, p_rev_base),
            "bss_pct": 0.0,
            "bss_ci95": [0.0, 0.0],
            "log_loss": binary_log_loss(y_rev_ho, p_rev_base),
            "ece": binary_ece(y_rev_ho, p_rev_base),
            "top20_hit": float(np.mean(y_rev_ho)),
        },
        {
            "name": "clock_only_lgbm",
            "brier": binary_brier(y_rev_ho, p_rev_clk),
            "bss_pct": round(clk_bss, 3),
            "bss_ci95": [round(clk_lo, 3), round(clk_hi, 3)],
            "log_loss": binary_log_loss(y_rev_ho, p_rev_clk),
            "ece": binary_ece(y_rev_ho, p_rev_clk),
            "top20_hit": float(np.mean(y_rev_ho[p_rev_clk >= float(np.quantile(p_rev_clk, 0.80))])),
        },
        {
            "name": "touch_lgbm_full",
            "brier": binary_brier(y_rev_ho, p_rev_full),
            "bss_pct": round(full_bss, 3),
            "bss_ci95": [round(full_lo, 3), round(full_hi, 3)],
            "log_loss": binary_log_loss(y_rev_ho, p_rev_full),
            "ece": binary_ece(y_rev_ho, p_rev_full),
            "top20_hit": float(np.mean(y_rev_ho[p_rev_full >= float(np.quantile(p_rev_full, 0.80))])),
        },
    ]

    sev_intra = float(t_merged.loc[tf_ho, "reversed_past_start_intrawindow"].mean())
    sev_end = float(t_merged.loc[tf_ho, "reversed_past_start_at_end"].mean())
    top5_clues = sorted(
        frozen_touch_model.feature_importances.items(), key=lambda x: x[1], reverse=True
    )[:5]
    touch_cal = probability_bucket_calibration(y_rev_ho, p_rev_full)

    print(
        f"\n4. AFTER-TOUCH REVERSAL MODEL — {h}h Holdout "
        f"(N={n_rev_ho:,d} | Reversal={float(np.mean(y_rev_ho)):.1%} | "
        f"PastStart intra={sev_intra:.1%}, end={sev_end:.1%})",
        flush=True,
    )
    print(
        f"{'Model':<18} | {'Brier':>7} | {'BSS%':>7} | {'95% Day-Boot CI':>18} | "
        f"{'LogLoss':>7} | {'Top20% Hit':>10}",
        flush=True,
    )
    print("-" * 82, flush=True)
    for r in t_rows:
        ci_txt = f"[{r['bss_ci95'][0]:+6.2f}%, {r['bss_ci95'][1]:+6.2f}%]"
        print(
            f"{r['name']:<18} | {r['brier']:7.4f} | {r['bss_pct']:+6.2f}% | "
            f"{ci_txt:>18} | {r['log_loss']:7.4f} | {r['top20_hit']:9.1%}",
            flush=True,
        )
    print(
        f"  Market Clues Beyond Clock Only (full vs clock_only): {vs_clk_bss:+.2f}% BSS "
        f"(95% CI [{vs_clk_lo:+.2f}%, {vs_clk_hi:+.2f}%])",
        flush=True,
    )
    print("  Top 5 Reversal Clues: " + ", ".join(k for k, _ in top5_clues), flush=True)

    # ------------------------------------------------------------------
    # E. Separate Post-Cost Actionable Check (0.15% Round-Trip Fee)
    # ------------------------------------------------------------------
    post_cost = post_cost_directional_sim(
        term_probs=term_preds["model_e_full_lgbm"],
        terminal_returns=merged.loc[m_ho, "terminal_return"].to_numpy(dtype=np.float64),
        sigma_h=merged.loc[m_ho, "sigma_h"].to_numpy(dtype=np.float64),
        cost_floor=cost_floor,
        n_coins=len(SYMBOLS),
    )
    print(f"\n5. SEPARATE POST-COST DIRECTIONAL CHECK (15 bps fee) — {h}h Holdout", flush=True)
    print(
        f"{'Rule':<28} | {'Trades':>6} | {'Cov%':>6} | {'Win%':>6} | "
        f"{'Gross(bps)':>10} | {'Net(bps)':>9} | {'Net/Coin%':>9}",
        flush=True,
    )
    print("-" * 88, flush=True)
    for pc in post_cost:
        if pc["trades"] == 0:
            print(f"{pc['rule']:<28} |      0 |   0.0% |    n/a |        n/a |       n/a |       n/a", flush=True)
        else:
            print(
                f"{pc['rule']:<28} | {pc['trades']:6,d} | {pc['coverage']:5.1%} | "
                f"{pc['win_rate']:5.1%} | {pc['avg_gross_bps']:+10.2f} | "
                f"{pc['avg_net_bps']:+9.2f} | {pc['net_ret_per_coin_pct']:+8.2f}%",
                flush=True,
            )

    # ------------------------------------------------------------------
    # F. Persist Frozen V1 Horizon Bundle for Phase 3 Live Deployment
    # ------------------------------------------------------------------
    bundle = V1HorizonBundle(
        version=BUNDLE_VERSION,
        horizon_hours=h,
        is_shadow=is_shadow,
        vol_model=str(frozen_cfg["vol_model"]),
        train_cutoff_utc=str(frozen_cfg["holdout_start_utc"]),
        k_terminal=k_term,
        k_scenario=k_scen,
        alpha_primary=alpha_primary,
        alpha_sensitivity=alpha_sens,
        cost_floor=cost_floor,
        ladder_sigmas=ladder_sigmas,
        feature_names=tuple(FEATURE_SETS["model_e_full"]),
        touch_feature_names=tuple(TOUCH_FEATURES),
        terminal_model=frozen_terminal_model,
        scenario_model=frozen_scen05_model,
        scenario_alpha10_model=frozen_scen10_model,
        ladder_up_models=tuple(frozen_up_models),
        ladder_dn_models=tuple(frozen_dn_models),
        touch_model=frozen_touch_model,
    )
    suffix = "_shadow" if is_shadow else ""
    bundle_path = models_dir / f"v1_bundle_{h}h{suffix}.joblib"
    bundle.save(bundle_path)
    print(f"\n  Saved frozen V1 bundle -> {bundle_path}", flush=True)

    return {
        "is_shadow": is_shadow,
        "n_holdout": n_ho,
        "n_utc_days": n_days,
        "bundle_file": bundle_path.name,
        "terminal": {"rows": term_rows},
        "scenarios_alpha_05": {
            "rows": sc05_rows,
            "chart_delta_bss_pct": round(chart_bss, 3),
            "chart_delta_ci95": [round(chart_lo, 3), round(chart_hi, 3)],
            "per_coin": per_coin_sc,
            "risk_coverage": rc_rows,
        },
        "scenarios_alpha_10_side": {
            "brier": round(multiclass_brier(y_sc10_ho, p_sc10_ho), 5),
            "freq_brier": round(multiclass_brier(y_sc10_ho, freq_sc10), 5),
            "bss_pct": round(sc10_bss, 3),
            "bss_ci95": [round(sc10_lo, 3), round(sc10_hi, 3)],
        },
        "target_ladder": {"rows": lad_rows, "calibration_buckets": lad_cal},
        "touch_reversals": {
            "n_holdout": n_rev_ho,
            "actual_reversal_rate": round(float(np.mean(y_rev_ho)), 4),
            "severity_past_start_intra": round(sev_intra, 4),
            "severity_past_start_end": round(sev_end, 4),
            "rows": t_rows,
            "vs_clock_only_bss_pct": round(vs_clk_bss, 3),
            "vs_clock_only_ci95": [round(vs_clk_lo, 3), round(vs_clk_hi, 3)],
            "top5_clues": [(k, round(v, 5)) for k, v in top5_clues],
            "calibration_buckets": touch_cal,
        },
        "post_cost_check": post_cost,
    }


def _write_json_atomic(payload: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.name}.tmp"
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, out_path)


def run_holdout_exam(res_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Execute the one-shot Locked Holdout Final Exam and freeze V1 bundles."""
    frozen_cfg = json.loads((res_dir / "frozen_thresholds.json").read_text())
    hourly_feats = pd.read_parquet(res_dir / "hourly_features.parquet")

    print("=" * 92, flush=True)
    print("ORB PHASE 2 — STEP 2.5: ONE-SHOT LOCKED HOLDOUT FINAL EXAM", flush=True)
    print("Train Core : 2023-01..2025-08 | EarlyStop: 2025-09..12 | Calibrate: 2026-01..06 UTC", flush=True)
    print("FINAL EXAM : 2026-07-01 to 2026-12-23 UTC (Untouched, Non-Overlapping, Day-Bootstrapped)", flush=True)
    print("Frozen V1  : har_rv + model_e_full_lgbm + touch_lgbm (NO post-hoc tuning allowed)", flush=True)
    print("=" * 92, flush=True)

    results: dict[str, Any] = {
        "bundle_version": BUNDLE_VERSION,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_model_family": {
            "hourly": "model_e_full_lgbm",
            "touch_reversal": "touch_lgbm",
            "volatility_ruler": frozen_cfg["vol_model"],
        },
        "horizons": {},
    }

    for h in HORIZONS:
        labels_df = pd.read_parquet(res_dir / f"labels_{h}h.parquet")
        touches_df = pd.read_parquet(res_dir / f"touch_events_{h}h.parquet")
        touch_feats_df = pd.read_parquet(res_dir / f"touch_features_{h}h.parquet")

        results["horizons"][f"{h}h"] = _evaluate_horizon_holdout(
            h=h,
            labels_df=labels_df,
            hourly_feats=hourly_feats,
            touches_df=touches_df,
            touch_feats_df=touch_feats_df,
            frozen_cfg=frozen_cfg,
            models_dir=models_dir,
        )

    out_results = res_dir / "phase2_holdout_results.json"
    _write_json_atomic(results, out_results)

    manifest = {
        "bundle_version": BUNDLE_VERSION,
        "created_at_utc": results["evaluated_at_utc"],
        "train_cutoff_utc": frozen_cfg["holdout_start_utc"],
        "vol_model": frozen_cfg["vol_model"],
        "alpha_primary": frozen_cfg["alpha_primary"],
        "cost_floor": frozen_cfg["cost_floor"],
        "bundles": {
            f"{h}h": {
                "file": results["horizons"][f"{h}h"]["bundle_file"],
                "is_shadow": h in SHADOW_HORIZONS,
            }
            for h in HORIZONS
        },
    }
    _write_json_atomic(manifest, models_dir / "v1_manifest.json")

    print(f"\nSaved Final Exam results -> {out_results}", flush=True)
    print(f"Saved V1 model manifest  -> {models_dir / 'v1_manifest.json'}", flush=True)
    return results


def main() -> None:
    settings = get_settings()
    run_holdout_exam(
        res_dir=settings.orb_data_dir / "research",
        models_dir=settings.orb_data_dir / "models" / "v1",
    )


if __name__ == "__main__":
    main()