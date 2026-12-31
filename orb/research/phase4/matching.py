"""Step 7 (Phase 4): Episode de-clustering, matched-control pairing, and effect statistics.

Provides reusable, leak-free statistical primitives for Bidirectional Event Studies
(Study A & Study B) and Group D information diagnostics:
- ``decluster_event_episodes``: collapses overlapping windows into distinct physical
  episodes separated by at least ``horizon_min``.
- ``decluster_trigger_indices``: cooldown de-clustering for Study B precursor alerts.
- ``match_non_event_controls``: nearest-neighbor KDTree matching on standardized
  volatility + activity inside exact ``(year, utc_6h_bucket)`` strata with strict
  temporal separation and pre/post-match balance diagnostics.
- ``paired_effect_summary``: Cohen's d, 95% vectorized bootstrap CI, rank-biserial
  dominance, Student-t p-value, and yearly sign consistency.
- ``binned_mutual_info_binary``, ``safe_auc``, ``safe_corr``.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score


def fast_utc_years(ts_ms: np.ndarray) -> np.ndarray:
    """Fast vectorized UTC year extraction via unique UTC day epochs."""
    if ts_ms.size == 0:
        return np.empty(0, dtype=np.int16)
    uniq_days, inv = np.unique(ts_ms // 86_400_000, return_inverse=True)
    uniq_yrs = np.array(
        [datetime.fromtimestamp(int(d) * 86400, tz=timezone.utc).year for d in uniq_days],
        dtype=np.int16,
    )
    return uniq_yrs[inv]


def decluster_event_episodes(
    open_time_ms: np.ndarray,
    event_any: np.ndarray,
    first_hit: np.ndarray,
    time_to_first_min: np.ndarray,
    horizon_min: int,
    side: int,
    target_lead_min: int,
    extra_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Collapse overlapping positive windows into distinct non-overlapping episodes."""
    m = np.asarray(event_any, dtype=bool) & (first_hit == side) & (time_to_first_min > 0)
    if extra_mask is not None:
        m = m & np.asarray(extra_mask, dtype=bool)
    cand = np.flatnonzero(m)
    if cand.size == 0:
        return {
            "decision_idx": np.empty(0, dtype=np.intp),
            "hit_slot_ms": np.empty(0, dtype=np.int64),
            "lead_min": np.empty(0, dtype=np.int16),
        }

    # Exact bar open when the barrier is first crossed (t_first == 1 -> bar open_time_ms)
    hit_bar_ms = open_time_ms[cand] + (time_to_first_min[cand].astype(np.int64) - 1) * 60_000
    order = np.lexsort((open_time_ms[cand], hit_bar_ms))
    cand_s = cand[order]
    hit_s = hit_bar_ms[order]
    tf_s = time_to_first_min[cand_s]

    sep_ms = int(horizon_min) * 60_000
    dec_out: list[int] = []
    slot_out: list[int] = []
    lead_out: list[int] = []

    i, n_c = 0, cand_s.size
    while i < n_c:
        anchor = int(hit_s[i])
        j = i + 1
        while j < n_c and int(hit_s[j]) - anchor < sep_ms:
            j += 1
        cl_tf = tf_s[i:j]
        best = int(np.argmin(np.abs(cl_tf.astype(np.int32) - int(target_lead_min))))
        dec_out.append(int(cand_s[i + best]))
        slot_out.append((anchor // 300_000) * 300_000)
        lead_out.append(int(cl_tf[best]))
        i = j

    return {
        "decision_idx": np.asarray(dec_out, dtype=np.intp),
        "hit_slot_ms": np.asarray(slot_out, dtype=np.int64),
        "lead_min": np.asarray(lead_out, dtype=np.int16),
    }


def decluster_trigger_indices(
    open_time_ms: np.ndarray,
    trigger_mask: np.ndarray,
    cooldown_min: int,
) -> np.ndarray:
    """Greedily de-cluster boolean trigger timestamps with strict ``cooldown_min`` spacing."""
    cand = np.flatnonzero(trigger_mask)
    if cand.size == 0:
        return cand
    sep_ms = int(cooldown_min) * 60_000
    kept: list[int] = [int(cand[0])]
    last_ts = int(open_time_ms[cand[0]])
    for idx in cand[1:]:
        t = int(open_time_ms[idx])
        if t - last_ts >= sep_ms:
            kept.append(int(idx))
            last_ts = t
    return np.asarray(kept, dtype=np.intp)


def match_non_event_controls(
    ev_idx: np.ndarray,
    control_pool_mask: np.ndarray,
    open_time_ms: np.ndarray,
    log_sigma_24h: np.ndarray,
    rv_ratio_1h: np.ndarray,
    vol_rel_60m: np.ndarray,
    min_sep_ms: int = 48 * 3_600_000,
    caliper_sd: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Pair each event with a nearest-neighbor volatility/activity/calendar-matched control."""
    if ev_idx.size == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), {"matched_pairs": 0}

    covs = np.column_stack([log_sigma_24h, rv_ratio_1h, vol_rel_60m]).astype(np.float64)
    finite_cov = np.all(np.isfinite(covs), axis=1)
    pool_idx = np.flatnonzero(control_pool_mask & finite_cov)
    ev_valid = ev_idx[finite_cov[ev_idx]]
    if pool_idx.size == 0 or ev_valid.size == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), {"matched_pairs": 0}

    mu = np.mean(covs[pool_idx], axis=0)
    sd = np.maximum(np.std(covs[pool_idx], axis=0), 1e-6)
    z_all = (covs - mu) / sd
    years_all = fast_utc_years(open_time_ms)
    buckets_all = ((open_time_ms // 3_600_000) % 24 // 6).astype(np.int8)

    strata_yb: dict[tuple[int, int], tuple[np.ndarray, cKDTree]] = {}
    strata_y: dict[int, tuple[np.ndarray, cKDTree]] = {}
    pool_y, pool_b = years_all[pool_idx], buckets_all[pool_idx]
    for y in np.unique(pool_y):
        y_i = int(y)
        m_y = pool_y == y
        idx_y = pool_idx[m_y]
        if idx_y.size >= 10:
            strata_y[y_i] = (idx_y, cKDTree(z_all[idx_y]))
        for b in range(4):
            idx_yb = pool_idx[m_y & (pool_b == b)]
            if idx_yb.size >= 20:
                strata_yb[(y_i, b)] = (idx_yb, cKDTree(z_all[idx_yb]))
    global_tree = cKDTree(z_all[pool_idx])

    matched_ev: list[int] = []
    matched_ctrl: list[int] = []
    for ei in ev_valid:
        ei_i = int(ei)
        key_yb = (int(years_all[ei_i]), int(buckets_all[ei_i]))
        if key_yb in strata_yb:
            c_idx, tree = strata_yb[key_yb]
        elif key_yb[0] in strata_y:
            c_idx, tree = strata_y[key_yb[0]]
        else:
            c_idx, tree = pool_idx, global_tree

        k_q = min(25, int(c_idx.size))
        dists, locs = tree.query(z_all[ei_i], k=k_q)
        if k_q == 1:
            dists = np.array([dists], dtype=np.float64)
            locs = np.array([locs], dtype=np.intp)

        t_e = int(open_time_ms[ei_i])
        chosen = -1
        for d_val, loc in zip(dists, locs, strict=True):
            if float(d_val) > caliper_sd:
                break
            ci = int(c_idx[int(loc)])
            if abs(int(open_time_ms[ci]) - t_e) >= min_sep_ms:
                chosen = ci
                break
        if chosen >= 0:
            matched_ev.append(ei_i)
            matched_ctrl.append(chosen)

    ev_m = np.asarray(matched_ev, dtype=np.intp)
    ctrl_m = np.asarray(matched_ctrl, dtype=np.intp)
    balance: dict[str, Any] = {
        "events_requested": int(ev_idx.size),
        "matched_pairs": int(ev_m.size),
        "match_rate_pct": round(100.0 * ev_m.size / max(int(ev_idx.size), 1), 2),
        "smd_pre_match": {},
        "smd_post_match": {},
    }
    if ev_m.size >= 5:
        for col_i, cname in enumerate(("log_sigma_24h", "rv_ratio_1h_24h", "vol_rel_60m")):
            balance["smd_pre_match"][cname] = round(
                float((np.mean(covs[ev_valid, col_i]) - mu[col_i]) / sd[col_i]), 4
            )
            balance["smd_post_match"][cname] = round(
                float((np.mean(covs[ev_m, col_i]) - np.mean(covs[ctrl_m, col_i])) / sd[col_i]), 4
            )
    return ev_m, ctrl_m, balance


def paired_effect_summary(
    ev_vals: np.ndarray,
    ctrl_vals: np.ndarray,
    ev_ts_ms: np.ndarray,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute outlier-resistant paired Event-vs-Control effect statistics + 95% bootstrap CI."""
    ok = np.isfinite(ev_vals) & np.isfinite(ctrl_vals)
    n = int(np.count_nonzero(ok))
    if n < 10:
        return {"n_pairs": n, "sufficient": False}

    e = ev_vals[ok].astype(np.float64, copy=False)
    c = ctrl_vals[ok].astype(np.float64, copy=False)
    d = e - c
    mean_d = float(np.mean(d))
    med_d = float(np.median(d))
    sd_d = float(np.std(d, ddof=1))

    # Exact Student-t survival function (avoids SciPy precision-loss RuntimeWarnings on near-constant diff)
    sd_floor = 1e-9 * max(abs(mean_d), 1.0)
    if sd_d > sd_floor:
        cohen_d = mean_d / sd_d
        t_stat = abs(mean_d) / (sd_d / math.sqrt(float(n)))
        p_val = float(2.0 * student_t.sf(t_stat, df=n - 1))
    else:
        cohen_d = 0.0 if abs(mean_d) <= sd_floor else float(np.sign(mean_d) * 10.0)
        p_val = 1.0 if abs(mean_d) <= sd_floor else 0.0

    rank_bis = float(np.mean(d > 0.0) - np.mean(d < 0.0))

    rng = np.random.default_rng(seed)
    samp = d[rng.integers(0, n, size=(n_boot, n))]
    b_mean = np.mean(samp, axis=1)
    b_sd = np.std(samp, axis=1, ddof=1)
    b_d = np.where(b_sd > sd_floor, b_mean / np.maximum(b_sd, sd_floor), 0.0)
    ci_lo, ci_hi = float(np.quantile(b_d, 0.025)), float(np.quantile(b_d, 0.975))

    yrs = fast_utc_years(ev_ts_ms[ok])
    sign_ref = 1 if mean_d >= 0.0 else -1
    yr_match = yr_total = 0
    for y in np.unique(yrs):
        my = yrs == y
        if int(np.count_nonzero(my)) >= 15:
            yr_total += 1
            if (1 if float(np.mean(d[my])) >= 0.0 else -1) == sign_ref:
                yr_match += 1

    return {
        "n_pairs": n,
        "sufficient": True,
        "ev_median": round(float(np.median(e)), 5),
        "ctrl_median": round(float(np.median(c)), 5),
        "diff_mean": round(mean_d, 5),
        "diff_median": round(med_d, 5),
        "cohen_d": round(cohen_d, 4),
        "ci95_d": [round(ci_lo, 4), round(ci_hi, 4)],
        "ci_excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
        "rank_biserial": round(rank_bis, 4),
        "p_value": float(f"{p_val:.3e}"),
        "yearly_sign_consistent": f"{yr_match}/{yr_total}",
    }


def binned_mutual_info_binary(x: np.ndarray, y_bin: np.ndarray, n_bins: int = 10) -> float:
    """Binned mutual information I(X; Y) in nats for binary Y (Group D diagnostic)."""
    ok = np.isfinite(x)
    if int(np.count_nonzero(ok)) < 50:
        return float("nan")
    xv = x[ok].astype(np.float64, copy=False)
    yv = y_bin[ok].astype(np.int8, copy=False)
    p1 = float(np.mean(yv))
    if p1 <= 1e-6 or p1 >= 1.0 - 1e-6:
        return 0.0
    qs = np.unique(np.quantile(xv, np.linspace(0.0, 1.0, n_bins + 1)))
    if qs.size <= 2:
        return 0.0
    bins = np.clip(np.digitize(xv, qs[1:-1], right=False), 0, qs.size - 2)
    n, mi = float(xv.size), 0.0
    for b in range(qs.size - 1):
        mb = bins == b
        nb = float(np.count_nonzero(mb))
        if nb <= 0.0:
            continue
        pb = nb / n
        n1 = float(np.count_nonzero(yv[mb] == 1))
        n0 = nb - n1
        if n1 > 0.0:
            mi += (n1 / n) * math.log((n1 / n) / (pb * p1))
        if n0 > 0.0:
            mi += (n0 / n) * math.log((n0 / n) / (pb * (1.0 - p1)))
    return max(mi, 0.0)


def safe_auc(y_bin: np.ndarray, x: np.ndarray) -> float | None:
    ok = np.isfinite(x)
    if int(np.count_nonzero(ok)) < 30:
        return None
    yv = y_bin[ok].astype(np.int8, copy=False)
    if int(np.sum(yv == 1)) < 10 or int(np.sum(yv == 0)) < 10:
        return None
    return float(roc_auc_score(yv, x[ok]))


def safe_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(np.count_nonzero(ok)) < 50:
        return None
    xv = x[ok].astype(np.float64, copy=False)
    yv = y[ok].astype(np.float64, copy=False)
    sx, sy = float(np.std(xv)), float(np.std(yv))
    if sx <= 1e-9 * max(abs(float(np.mean(xv))), 1.0) or sy <= 1e-9 * max(abs(float(np.mean(yv))), 1.0):
        return None
    r = float(np.corrcoef(xv, yv)[0, 1])
    return r if np.isfinite(r) else None