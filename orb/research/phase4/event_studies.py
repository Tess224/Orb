"""Step 7 (Phase 4): Bidirectional Event Studies A & B + Step 6 Diagnostic + Signal Ranking.

Strictly Development-period only (``2020-09-14 -> 2025-06-30``; Locked Holdout
``2025-07-01 -> 2026-12-31`` is never touched).

Implements:
- Pillar 0: Step 6 Volatility-Only Baseline Up/Dn diagnostic (mechanism,
  de-clustered non-overlapping accuracy, calm-start vs already-moving).
- Pillar 1 (Study A): Lead-time anatomy (120m->60m->30m->15m) + multi-window
  precursors across all 8 protocol families (5m/15m/30m/60m lookbacks), all 4
  k-sigma horizons + secondary 3% 4h, calm-start isolation, and live-masked
  2023+ ``book_depth`` — paired against volatility/activity/calendar controls.
- Pillar 2 (Study B): False-alarm / no-move rates, opposite-direction squeeze
  rates, +15m/+30m pressure decay, and Objective 5 Pressure-vs-Absorption split.
- Pillar 3: Mutual Information & Incremental Signal Ranking beyond Step 6
  Volatility-Only Baseline OOF residuals.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.event_studies
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from orb.core.config import get_settings
from orb.research.phase4.coverage_audit import DEV_END_MS, DEV_END_YM, DEV_SOL_START_MS
from orb.research.phase4.event_labels import HORIZONS_MIN
from orb.research.phase4.feature_builder import (
    ALL_FEATURE_NAMES,
    FEATURE_GROUP_BOOK_DEPTH,
    Phase4FeatureFrame,
    build_phase4_features,
)
from orb.research.phase4.historical_parsers import check_disk_headroom
from orb.research.phase4.matching import (
    binned_mutual_info_binary,
    decluster_event_episodes,
    decluster_trigger_indices,
    match_non_event_controls,
    paired_effect_summary,
    safe_auc,
    safe_corr,
)

CANONICAL_LEAD_MIN: dict[str, int] = {"5m": 3, "15m": 5, "1h": 15, "4h": 60}

ANATOMY_FEATURES_FLOW: tuple[str, ...] = (
    "sol_ret_z_15m", "sol_abs_ret_z_15m", "agg_buy_vol_rel_15m", "agg_sell_vol_rel_15m",
    "ofi_15m", "large_ofi_15m", "sign_autocorr_15m", "trade_rate_rel_15m",
    "burst_cv_15m", "amihud_rel_15m", "kyle_lambda_norm_15m", "absorption_ratio_15m",
    "tick_rv_ratio_15m", "perp_index_basis_bps", "btc_ret_z_15m", "btc_ofi_15m",
    "eth_ret_z_15m", "sol_oi_chg_1h",
)

ANATOMY_FEATURES_DEPTH: tuple[str, ...] = (
    "depth_1pct_rel_24h", "depth_imb_1pct", "depth_inner_ratio",
    "bid_depth_chg_30m", "ask_depth_chg_30m", "tot_depth_chg_30m",
    "buy_vs_ask1_15m", "sell_vs_bid1_15m", "btc_depth_imb_1pct", "btc_tot_depth_chg_30m",
)

STUDY_A2_FLOW_FEATURES: tuple[str, ...] = tuple(
    f for f in ALL_FEATURE_NAMES if f not in set(FEATURE_GROUP_BOOK_DEPTH)
)


def diagnose_step6_direction(
    data_dir: Path,
    frame: Phase4FeatureFrame,
    labels_by_h: dict[str, dict[str, np.ndarray]],
    horizons: tuple[str, ...] = ("5m", "15m", "1h", "4h"),
) -> dict[str, Any]:
    """Decompose Step 6's 57%-62% conditional Up/Dn accuracy into mechanism & non-overlap."""
    base_dir = data_dir / "research" / "phase4" / "baseline"
    out: dict[str, Any] = {}
    for h_name in horizons:
        oof_path = base_dir / f"vol_baseline_oof_{h_name}.parquet"
        if not oof_path.exists() or h_name not in labels_by_h:
            continue
        lbl = labels_by_h[h_name]
        oof = pq.read_table(oof_path, columns=["open_time_ms", "p_cls_up", "p_cls_down"])
        oof_ts = oof["open_time_ms"].to_numpy(zero_copy_only=False)
        p_up = oof["p_cls_up"].to_numpy(zero_copy_only=False)
        p_dn = oof["p_cls_down"].to_numpy(zero_copy_only=False)

        l_idx = np.searchsorted(lbl["open_time_ms"], oof_ts)
        f_idx = frame.align_indices(oof_ts)
        cls_k = lbl["event_class_k"][l_idx]
        fh_k = lbl["first_hit_k"][l_idx]
        tf_k = lbl["time_to_first_k_min"][l_idx]
        ev_k = lbl["event_any_k"][l_idx]

        single = (cls_k == 1) | (cls_k == 2)
        y_up = (cls_k == 1).astype(np.int8)
        p_up_cond = p_up / np.maximum(p_up + p_dn, 1e-12)
        pred_up = p_up_cond >= 0.5
        ref_ret = frame.get("sol_ret_z_60m" if h_name == "4h" else "sol_ret_z_15m")[f_idx]

        corr_pup = safe_corr(ref_ret[single], p_up_cond[single])
        corr_yup = safe_corr(ref_ret[single], y_up[single].astype(np.float64))
        mech = "MEAN_REVERSION" if (corr_yup is not None and corr_yup < 0.0) else "CONTINUATION"

        h_min = HORIZONS_MIN[h_name]
        ep_up = decluster_event_episodes(
            oof_ts, ev_k & single, fh_k, tf_k, h_min, side=1, target_lead_min=CANONICAL_LEAD_MIN[h_name]
        )["decision_idx"]
        ep_dn = decluster_event_episodes(
            oof_ts, ev_k & single, fh_k, tf_k, h_min, side=-1, target_lead_min=CANONICAL_LEAD_MIN[h_name]
        )["decision_idx"]
        ep_all = np.concatenate([ep_up, ep_dn])
        calm_m = np.isfinite(ref_ret) & (np.abs(ref_ret) < 0.75)
        mov_m = np.isfinite(ref_ret) & (np.abs(ref_ret) >= 0.75)

        def _acc(sel: np.ndarray) -> dict[str, Any]:
            n = int(np.count_nonzero(sel)) if sel.dtype == bool else int(sel.size)
            if n == 0:
                return {"n": 0, "acc_pct": None}
            return {"n": n, "acc_pct": round(100.0 * float(np.mean(pred_up[sel] == (y_up[sel] == 1))), 2)}

        out[h_name] = {
            "mechanism": mech,
            "corr_prior_ret_with_baseline_p_up": round(corr_pup, 4) if corr_pup is not None else None,
            "corr_prior_ret_with_actual_up": round(corr_yup, 4) if corr_yup is not None else None,
            "all_oof_windows": _acc(single),
            "declustered_episodes": _acc(ep_all),
            "declustered_calm_start": _acc(ep_all[calm_m[ep_all]]) if ep_all.size else {"n": 0, "acc_pct": None},
            "declustered_already_moving": _acc(ep_all[mov_m[ep_all]]) if ep_all.size else {"n": 0, "acc_pct": None},
        }
    return out


def _run_matched_panel(
    ev_idx_lbl: np.ndarray,
    ctrl_pool_mask_lbl: np.ndarray,
    lbl: dict[str, np.ndarray],
    frame: Phase4FeatureFrame,
    l2f: np.ndarray,
    feature_names: tuple[str, ...],
    min_sep_ms: int,
) -> dict[str, Any]:
    ts = lbl["open_time_ms"]
    ev_m, ctrl_m, balance = match_non_event_controls(
        ev_idx_lbl, ctrl_pool_mask_lbl, ts,
        np.log(np.maximum(lbl["sigma_1m_24h"], 1e-6)),
        frame.get("sol_rv_ratio_1h_24h")[l2f],
        frame.get("vol_rel_60m")[l2f],
        min_sep_ms=min_sep_ms,
    )
    if ev_m.size < 10:
        return {"balance": balance, "features": {}}
    ev_f, ctrl_f, ev_ts = l2f[ev_m], l2f[ctrl_m], ts[ev_m]
    return {
        "balance": balance,
        "features": {fn: paired_effect_summary(frame.get(fn)[ev_f], frame.get(fn)[ctrl_f], ev_ts) for fn in feature_names},
    }


def _run_up_down_panels(
    lbl: dict[str, np.ndarray],
    frame: Phase4FeatureFrame,
    l2f: np.ndarray,
    ev_col: str,
    fh_col: str,
    tf_col: str,
    horizon_min: int,
    target_lead_min: int,
    feature_names: tuple[str, ...],
    min_sep_ms: int,
    extra_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    ts = lbl["open_time_ms"]
    ctrl_pool = ~lbl[ev_col]
    if extra_mask is not None:
        ctrl_pool = ctrl_pool & extra_mask
    out: dict[str, Any] = {}
    for side_name, side_val in (("up", 1), ("down", -1)):
        ep = decluster_event_episodes(
            ts, lbl[ev_col], lbl[fh_col], lbl[tf_col],
            horizon_min, side=side_val, target_lead_min=target_lead_min, extra_mask=extra_mask,
        )
        panel = _run_matched_panel(ep["decision_idx"], ctrl_pool, lbl, frame, l2f, feature_names, min_sep_ms)
        med_ld = float(np.median(ep["lead_min"])) if ep["lead_min"].size else None
        out[side_name] = {
            "n_distinct_episodes": int(ep["decision_idx"].size),
            "median_lead_min": round(med_ld, 1) if med_ld is not None else None,
            **panel,
        }
    return out


def run_study_a(
    frame: Phase4FeatureFrame,
    labels_by_h: dict[str, dict[str, np.ndarray]],
    horizons: tuple[str, ...] = ("4h", "1h", "15m", "5m"),
    min_sep_ms: int = 48 * 3_600_000,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Study A: Lead-Time Anatomy + Multi-Window Precursors (k-sigma, 3%, Calm-Start, Live Depth)."""
    study_a: dict[str, Any] = {
        "lead_time_anatomy": {},
        "horizons": {},
        "secondary_3pct_4h": {},
        "book_depth_live_2023_2025": {},
        "calm_start_early_warning": {},
    }

    # 1. Lead-Time Anatomy on 4h (120m->60m->30m->15m) & 1h (30m->15m->5m)
    for h_name, leads in (("4h", (120, 60, 30, 15)), ("1h", (30, 15, 5))):
        if h_name not in labels_by_h:
            continue
        if verbose:
            print(f"[Study A1] Lead-time anatomy for {h_name} ({leads}m before crossing)...", flush=True)
        lbl = labels_by_h[h_name]
        ts = lbl["open_time_ms"]
        l2f = frame.align_indices(ts)
        ctrl_pool = ~lbl["event_any_k"]
        ctrl_depth = ctrl_pool & frame.depth_is_live[l2f]
        h_res: dict[str, Any] = {}
        for side_name, side_val in (("up", 1), ("down", -1)):
            hit_slots = decluster_event_episodes(
                ts, lbl["event_any_k"], lbl["first_hit_k"], lbl["time_to_first_k_min"],
                HORIZONS_MIN[h_name], side=side_val, target_lead_min=CANONICAL_LEAD_MIN[h_name],
            )["hit_slot_ms"]
            side_leads: dict[str, Any] = {}
            for ld in leads:
                target_ts = hit_slots - int(ld) * 60_000
                pos = np.searchsorted(ts, target_ts)
                valid = (pos < ts.size) & (ts[np.minimum(pos, ts.size - 1)] == target_ts)
                idx_ld = np.unique(pos[valid]).astype(np.intp)
                flow_r = _run_matched_panel(idx_ld, ctrl_pool, lbl, frame, l2f, ANATOMY_FEATURES_FLOW, min_sep_ms)
                dep_r = _run_matched_panel(
                    idx_ld[frame.depth_is_live[l2f[idx_ld]]], ctrl_depth, lbl, frame, l2f, ANATOMY_FEATURES_DEPTH, min_sep_ms
                )
                side_leads[f"{ld}m"] = {
                    "n_episodes": int(idx_ld.size),
                    "flow_balance": flow_r["balance"],
                    "flow_features": flow_r["features"],
                    "depth_balance": dep_r["balance"],
                    "depth_features": dep_r["features"],
                }
            h_res[side_name] = side_leads
        study_a["lead_time_anatomy"][h_name] = h_res

    # 2. Multi-Window Precursors across ALL 4 horizons
    for h_name in horizons:
        if h_name not in labels_by_h:
            continue
        if verbose:
            print(f"[Study A2] Matched multi-window precursors for {h_name} (Up & Down)...", flush=True)
        lbl = labels_by_h[h_name]
        l2f = frame.align_indices(lbl["open_time_ms"])
        study_a["horizons"][h_name] = {
            "target_lead_min": CANONICAL_LEAD_MIN[h_name],
            **_run_up_down_panels(
                lbl, frame, l2f, "event_any_k", "first_hit_k", "time_to_first_k_min",
                HORIZONS_MIN[h_name], CANONICAL_LEAD_MIN[h_name], STUDY_A2_FLOW_FEATURES, min_sep_ms,
            ),
        }

    # 3. Secondary Fixed 3% Target on 4h
    if "4h" in labels_by_h:
        if verbose:
            print("[Study A2] Secondary fixed-3% 4h event study...", flush=True)
        lbl = labels_by_h["4h"]
        l2f = frame.align_indices(lbl["open_time_ms"])
        study_a["secondary_3pct_4h"] = _run_up_down_panels(
            lbl, frame, l2f, "event_any_3pct", "first_hit_3pct", "time_to_first_3pct_min",
            240, 60, STUDY_A2_FLOW_FEATURES, min_sep_ms,
        )

    # 4. Live-Masked Book Depth (2023-01..2025-06 live non-frozen days only)
    for h_name in ("4h", "1h"):
        if h_name not in labels_by_h:
            continue
        if verbose:
            print(f"[Study A2] Live-masked book_depth study ({h_name}, 2023-01..2025-06)...", flush=True)
        lbl = labels_by_h[h_name]
        l2f = frame.align_indices(lbl["open_time_ms"])
        study_a["book_depth_live_2023_2025"][h_name] = _run_up_down_panels(
            lbl, frame, l2f, "event_any_k", "first_hit_k", "time_to_first_k_min",
            HORIZONS_MIN[h_name], CANONICAL_LEAD_MIN[h_name], FEATURE_GROUP_BOOK_DEPTH, min_sep_ms,
            extra_mask=frame.depth_is_live[l2f],
        )

    # 5. Calm-Start Early-Warning Isolation
    for h_name, ret_col in (("4h", "sol_abs_ret_z_60m"), ("1h", "sol_abs_ret_z_15m")):
        if h_name not in labels_by_h:
            continue
        if verbose:
            print(f"[Study A2] Calm-start isolation ({h_name}: {ret_col} < 0.75)...", flush=True)
        lbl = labels_by_h[h_name]
        l2f = frame.align_indices(lbl["open_time_ms"])
        ar = frame.get(ret_col)[l2f]
        study_a["calm_start_early_warning"][h_name] = {
            "calm_filter": f"{ret_col} < 0.75",
            **_run_up_down_panels(
                lbl, frame, l2f, "event_any_k", "first_hit_k", "time_to_first_k_min",
                HORIZONS_MIN[h_name], CANONICAL_LEAD_MIN[h_name], ANATOMY_FEATURES_FLOW, min_sep_ms,
                extra_mask=np.isfinite(ar) & (ar < 0.75),
            ),
        }
    return study_a


def _build_study_b_triggers(frame: Phase4FeatureFrame, l2f: np.ndarray) -> list[dict[str, Any]]:
    """Define 14 transparent Dev-quantile precursor triggers (trade-flow + live depth)."""
    live_d = frame.depth_is_live[l2f]
    all_m = np.ones(l2f.size, dtype=bool)
    triggers: list[dict[str, Any]] = []

    def _arr(col: str) -> np.ndarray:
        return frame.get(col)[l2f]

    def _q(col: str, q: float, mask: np.ndarray | None = None) -> float:
        v = _arr(col)
        if mask is not None:
            v = v[mask]
        fin = v[np.isfinite(v)]
        return float(np.quantile(fin, q)) if fin.size >= 20 else float("nan")

    def _add(name: str, fam: str, exp_dir: int, mask: np.ndarray, pool: np.ndarray, rule: str, decay: str | None = None) -> None:
        triggers.append({"name": name, "family": fam, "expected_dir": exp_dir, "mask": mask & pool, "pool_mask": pool, "rule": rule, "decay_col": decay})

    for w in (15, 30):
        qhi, qlo = _q(f"ofi_{w}m", 0.95), _q(f"ofi_{w}m", 0.05)
        qb, qs = _q(f"agg_buy_vol_rel_{w}m", 0.85), _q(f"agg_sell_vol_rel_{w}m", 0.85)
        if np.isfinite(qhi) and np.isfinite(qb):
            _add(f"buy_pressure_{w}m", "trade_flow", 1, (_arr(f"ofi_{w}m") >= qhi) & (_arr(f"agg_buy_vol_rel_{w}m") >= qb), all_m, f"ofi_{w}m>={qhi:.3f}&buy>={qb:.2f}", f"ofi_{w}m")
        if np.isfinite(qlo) and np.isfinite(qs):
            _add(f"sell_pressure_{w}m", "trade_flow", -1, (_arr(f"ofi_{w}m") <= qlo) & (_arr(f"agg_sell_vol_rel_{w}m") >= qs), all_m, f"ofi_{w}m<={qlo:.3f}&sell>={qs:.2f}", f"ofi_{w}m")

    qlh, qll = _q("large_ofi_15m", 0.95), _q("large_ofi_15m", 0.05)
    if np.isfinite(qlh):
        _add("whale_buy_15m", "trade_flow", 1, _arr("large_ofi_15m") >= qlh, all_m, f"large_ofi_15m>={qlh:.3f}", "large_ofi_15m")
    if np.isfinite(qll):
        _add("whale_sell_15m", "trade_flow", -1, _arr("large_ofi_15m") <= qll, all_m, f"large_ofi_15m<={qll:.3f}", "large_ofi_15m")

    qtr, qcv = _q("trade_rate_rel_15m", 0.95), _q("burst_cv_15m", 0.75)
    if np.isfinite(qtr) and np.isfinite(qcv):
        _add("trade_burst_15m", "intensity", 0, (_arr("trade_rate_rel_15m") >= qtr) & (_arr("burst_cv_15m") >= qcv), all_m, f"tr>={qtr:.2f}&cv>={qcv:.2f}")

    qami = _q("amihud_rel_15m", 0.95)
    if np.isfinite(qami):
        _add("amihud_impact_spike_15m", "impact", 0, _arr("amihud_rel_15m") >= qami, all_m, f"amihud_15m>={qami:.2f}")

    qbh, qbl, qboh, qbol = _q("btc_ret_z_15m", 0.95), _q("btc_ret_z_15m", 0.05), _q("btc_ofi_15m", 0.85), _q("btc_ofi_15m", 0.15)
    if np.isfinite(qbh) and np.isfinite(qboh):
        _add("btc_shock_up_15m", "cross_asset", 1, (_arr("btc_ret_z_15m") >= qbh) & (_arr("btc_ofi_15m") >= qboh), all_m, f"btc_z>={qbh:.2f}&ofi>={qboh:.2f}")
    if np.isfinite(qbl) and np.isfinite(qbol):
        _add("btc_shock_down_15m", "cross_asset", -1, (_arr("btc_ret_z_15m") <= qbl) & (_arr("btc_ofi_15m") <= qbol), all_m, f"btc_z<={qbl:.2f}&ofi<={qbol:.2f}")

    if int(np.count_nonzero(live_d)) >= 500:
        qbd, qad = _q("bid_depth_chg_30m", 0.05, live_d), _q("ask_depth_chg_30m", 0.05, live_d)
        qba, qsb = _q("buy_vs_ask1_15m", 0.95, live_d), _q("sell_vs_bid1_15m", 0.95, live_d)
        if np.isfinite(qbd):
            _add("bid_depth_drop_30m", "book_depth", -1, _arr("bid_depth_chg_30m") <= qbd, live_d, f"bid_chg_30m<={qbd:.3f}")
        if np.isfinite(qad):
            _add("ask_depth_drop_30m", "book_depth", 1, _arr("ask_depth_chg_30m") <= qad, live_d, f"ask_chg_30m<={qad:.3f}")
        if np.isfinite(qba):
            _add("buy_vs_ask1_surge_15m", "book_depth", 1, (_arr("buy_vs_ask1_15m") >= qba) & (_arr("ofi_15m") > 0.15), live_d, f"buy_vs_ask1>={qba:.2f}&ofi>0.15", "ofi_15m")
        if np.isfinite(qsb):
            _add("sell_vs_bid1_surge_15m", "book_depth", -1, (_arr("sell_vs_bid1_15m") >= qsb) & (_arr("ofi_15m") < -0.15), live_d, f"sell_vs_bid1>={qsb:.2f}&ofi<-0.15", "ofi_15m")
    return triggers


def _compute_pressure_decay(
    trig_idx: np.ndarray,
    ts: np.ndarray,
    val_arr: np.ndarray,
    expected_dir: int,
    ev_mask: np.ndarray,
) -> dict[str, Any]:
    """Measure how often apparent directional pressure decays or flips at +15m and +30m."""
    out: dict[str, Any] = {}
    if trig_idx.size < 10 or expected_dir == 0:
        return out
    t0, v0 = ts[trig_idx], val_arr[trig_idx] * float(expected_dir)
    for lag_m in (15, 30):
        target = t0 + lag_m * 60_000
        pos = np.searchsorted(ts, target)
        safe_p = np.minimum(pos, ts.size - 1)
        vl = val_arr[safe_p] * float(expected_dir)
        valid = (pos < ts.size) & (ts[safe_p] == target) & np.isfinite(v0) & np.isfinite(vl) & (v0 > 1e-6)
        if int(np.count_nonzero(valid)) < 10:
            continue
        dec, flp = vl[valid] < 0.5 * v0[valid], vl[valid] < 0.0
        is_ev, is_no = ev_mask[valid], ~ev_mask[valid]
        out[f"plus_{lag_m}m"] = {
            "all_decay_half_pct": round(100.0 * float(np.mean(dec)), 1),
            "all_flip_sign_pct": round(100.0 * float(np.mean(flp)), 1),
            "no_move_decay_half_pct": round(100.0 * float(np.mean(dec[is_no])), 1) if np.any(is_no) else None,
            "no_move_flip_sign_pct": round(100.0 * float(np.mean(flp[is_no])), 1) if np.any(is_no) else None,
            "hit_move_decay_half_pct": round(100.0 * float(np.mean(dec[is_ev])), 1) if np.any(is_ev) else None,
            "hit_move_flip_sign_pct": round(100.0 * float(np.mean(flp[is_ev])), 1) if np.any(is_ev) else None,
        }
    return out


def _eval_study_b_triggers(
    lbl: dict[str, np.ndarray],
    frame: Phase4FeatureFrame,
    l2f: np.ndarray,
    ev_arr: np.ndarray,
    fh_arr: np.ndarray,
    cooldown_min: int,
    min_sep_ms: int,
    compute_decay: bool,
) -> dict[str, Any]:
    ts = lbl["open_time_ms"]
    span_weeks = max(float(ts[-1] - ts[0]) / (7.0 * 86_400_000.0), 1e-3)
    log_sig = np.log(np.maximum(lbl["sigma_1m_24h"], 1e-6))
    rv_r, vol_r = frame.get("sol_rv_ratio_1h_24h")[l2f], frame.get("vol_rel_60m")[l2f]
    out: dict[str, Any] = {}

    for trig in _build_study_b_triggers(frame, l2f):
        ep_idx = decluster_trigger_indices(ts, trig["mask"], cooldown_min=cooldown_min)
        if ep_idx.size < 15:
            out[trig["name"]] = {"episodes": int(ep_idx.size), "sufficient": False, "rule": trig["rule"]}
            continue
        t_m, c_m, _ = match_non_event_controls(
            ep_idx, trig["pool_mask"] & (~trig["mask"]), ts, log_sig, rv_r, vol_r, min_sep_ms=min_sep_ms
        )
        if t_m.size < 15:
            out[trig["name"]] = {"episodes": int(ep_idx.size), "matched": int(t_m.size), "sufficient": False}
            continue

        exp_dir = int(trig["expected_dir"])
        t_any, c_any = float(np.mean(ev_arr[t_m])), float(np.mean(ev_arr[c_m]))
        same_r = opp_r = c_same = c_opp = lift_same = None
        if exp_dir in (1, -1):
            sm_f = float(np.mean(ev_arr[t_m] & (fh_arr[t_m] == exp_dir)))
            op_f = float(np.mean(ev_arr[t_m] & (fh_arr[t_m] == -exp_dir)))
            csm_f = float(np.mean(ev_arr[c_m] & (fh_arr[c_m] == exp_dir)))
            cop_f = float(np.mean(ev_arr[c_m] & (fh_arr[c_m] == -exp_dir)))
            same_r, opp_r = round(100.0 * sm_f, 2), round(100.0 * op_f, 2)
            c_same, c_opp = round(100.0 * csm_f, 2), round(100.0 * cop_f, 2)
            lift_same = round(sm_f / max(csm_f, 1e-6), 3)

        decay_info: dict[str, Any] = {}
        if compute_decay and trig["decay_col"] is not None:
            hit_m = (ev_arr[t_m] & (fh_arr[t_m] == exp_dir)) if exp_dir != 0 else ev_arr[t_m]
            decay_info = _compute_pressure_decay(t_m, ts, frame.get(trig["decay_col"])[l2f], exp_dir, hit_m)

        pool_weeks = span_weeks * (float(np.count_nonzero(trig["pool_mask"])) / max(ts.size, 1))
        out[trig["name"]] = {
            "sufficient": True,
            "family": trig["family"],
            "expected_dir": exp_dir,
            "rule": trig["rule"],
            "raw_trigger_pct": round(100.0 * float(np.mean(trig["mask"][trig["pool_mask"]])), 3),
            "episodes": int(ep_idx.size),
            "matched_episodes": int(t_m.size),
            "episodes_per_week": round(float(ep_idx.size) / max(pool_weeks, 1e-3), 2),
            "any_event_pct": round(100.0 * t_any, 2),
            "matched_ctrl_any_pct": round(100.0 * c_any, 2),
            "lift_any_vs_matched": round(t_any / max(c_any, 1e-6), 3),
            "no_move_false_alarm_pct": round(100.0 * (1.0 - t_any), 2),
            "same_dir_pct": same_r,
            "matched_ctrl_same_dir_pct": c_same,
            "lift_same_dir_vs_matched": lift_same,
            "opp_dir_squeeze_pct": opp_r,
            "matched_ctrl_opp_dir_pct": c_opp,
            "pressure_decay": decay_info,
        }
    return out


def run_study_b(
    frame: Phase4FeatureFrame,
    labels_by_h: dict[str, dict[str, np.ndarray]],
    horizons: tuple[str, ...] = ("4h", "1h", "15m", "5m"),
    min_sep_ms: int = 48 * 3_600_000,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Study B: False alarms, matched lifts, pressure decay, and Objective 5 absorption split."""
    study_b: dict[str, Any] = {"triggers_by_horizon": {}, "secondary_3pct_4h": {}, "pressure_vs_absorption": {}}

    for h_name in horizons:
        if h_name not in labels_by_h:
            continue
        if verbose:
            print(f"[Study B] Trigger false-alarm & matched-control analysis for {h_name}...", flush=True)
        lbl = labels_by_h[h_name]
        l2f = frame.align_indices(lbl["open_time_ms"])
        study_b["triggers_by_horizon"][h_name] = _eval_study_b_triggers(
            lbl, frame, l2f, lbl["event_any_k"], lbl["first_hit_k"],
            HORIZONS_MIN[h_name], min_sep_ms, compute_decay=(h_name in ("4h", "1h")),
        )

    if "4h" in labels_by_h:
        lbl = labels_by_h["4h"]
        l2f = frame.align_indices(lbl["open_time_ms"])
        study_b["secondary_3pct_4h"] = _eval_study_b_triggers(
            lbl, frame, l2f, lbl["event_any_3pct"], lbl["first_hit_3pct"], 240, min_sep_ms, compute_decay=False
        )

    for h_name in ("4h", "1h"):
        if h_name not in labels_by_h:
            continue
        if verbose:
            print(f"[Study B] Objective 5 Pressure-vs-Absorption split ({h_name})...", flush=True)
        lbl = labels_by_h[h_name]
        ts = lbl["open_time_ms"]
        l2f = frame.align_indices(ts)
        h_min = HORIZONS_MIN[h_name]
        ev_k, fh_k, exc_z = lbl["event_any_k"], lbl["first_hit_k"], lbl["max_excursion_z"]
        ofi15, buy15, sell15 = frame.get("ofi_15m")[l2f], frame.get("agg_buy_vol_rel_15m")[l2f], frame.get("agg_sell_vol_rel_15m")[l2f]
        abs15, live_d = frame.get("absorption_ratio_15m")[l2f], frame.depth_is_live[l2f]
        ask_chg, bid_chg = frame.get("ask_depth_chg_30m")[l2f], frame.get("bid_depth_chg_30m")[l2f]

        def _sum_split(sub: np.ndarray, exp_dir: int) -> dict[str, Any]:
            if sub.size < 10:
                return {"n": int(sub.size), "sufficient": False}
            any_r = float(np.mean(ev_k[sub]))
            return {
                "n": int(sub.size),
                "sufficient": True,
                "any_event_pct": round(100.0 * any_r, 2),
                "same_dir_pct": round(100.0 * float(np.mean(ev_k[sub] & (fh_k[sub] == exp_dir))), 2),
                "opp_dir_pct": round(100.0 * float(np.mean(ev_k[sub] & (fh_k[sub] == -exp_dir))), 2),
                "no_move_pct": round(100.0 * (1.0 - any_r), 2),
                "median_exc_z": round(float(np.median(exc_z[sub])), 3),
            }

        pva_h: dict[str, Any] = {}
        fin_o, fin_b, fin_s = ofi15[np.isfinite(ofi15)], buy15[np.isfinite(buy15)], sell15[np.isfinite(sell15)]
        if fin_o.size >= 50 and fin_b.size >= 50 and fin_s.size >= 50:
            q90, q10 = float(np.quantile(fin_o, 0.90)), float(np.quantile(fin_o, 0.10))
            qb80, qs80 = float(np.quantile(fin_b, 0.80)), float(np.quantile(fin_s, 0.80))
            for s_lbl, exp_d, p_mask, opp_d in (
                ("buy_pressure", 1, (ofi15 >= q90) & (buy15 >= qb80), ask_chg),
                ("sell_pressure", -1, (ofi15 <= q10) & (sell15 >= qs80), bid_chg),
            ):
                s_res: dict[str, Any] = {}
                ep = decluster_trigger_indices(ts, p_mask & np.isfinite(abs15), cooldown_min=h_min)
                if ep.size >= 20:
                    med_a = float(np.median(abs15[ep]))
                    s_res["flow_absorption_split"] = {
                        "median_absorption_cutoff": round(med_a, 3),
                        "absorbed_high_ratio": _sum_split(ep[abs15[ep] >= med_a], exp_d),
                        "cracking_low_ratio": _sum_split(ep[abs15[ep] < med_a], exp_d),
                    }
                ep_d = decluster_trigger_indices(ts, p_mask & live_d & np.isfinite(opp_d), cooldown_min=h_min)
                if ep_d.size >= 20:
                    s_res["book_depth_opposite_side_split"] = {
                        "opposite_depth_thinning": _sum_split(ep_d[opp_d[ep_d] < 0.0], exp_d),
                        "opposite_depth_holding_or_growing": _sum_split(ep_d[opp_d[ep_d] >= 0.0], exp_d),
                    }
                pva_h[s_lbl] = s_res
        study_b["pressure_vs_absorption"][h_name] = pva_h
    return study_b


def compute_signal_ranking(
    data_dir: Path,
    frame: Phase4FeatureFrame,
    labels_by_h: dict[str, dict[str, np.ndarray]],
    horizons: tuple[str, ...] = ("4h", "1h", "15m", "5m"),
    verbose: bool = True,
) -> dict[str, Any]:
    """Rank all 144 features by Univariate AUC, Mutual Info, and Residual Corr beyond Step 6 Baseline."""
    base_dir = data_dir / "research" / "phase4" / "baseline"
    depth_set = set(FEATURE_GROUP_BOOK_DEPTH)
    ranking: dict[str, Any] = {}

    for h_name in horizons:
        if h_name not in labels_by_h:
            continue
        if verbose:
            print(f"[Signal Ranking] Computing AUC, MI & Step-6 residual lift for {h_name}...", flush=True)
        lbl = labels_by_h[h_name]
        ts = lbl["open_time_ms"]
        l2f = frame.align_indices(ts)
        ev_k, fh_k, tf_k = lbl["event_any_k"].astype(np.int8), lbl["first_hit_k"], lbl["time_to_first_k_min"]
        h_min = HORIZONS_MIN[h_name]

        ep_up = decluster_event_episodes(
            ts, lbl["event_any_k"], fh_k, tf_k, h_min, side=1, target_lead_min=CANONICAL_LEAD_MIN[h_name]
        )["decision_idx"]
        ep_dn = decluster_event_episodes(
            ts, lbl["event_any_k"], fh_k, tf_k, h_min, side=-1, target_lead_min=CANONICAL_LEAD_MIN[h_name]
        )["decision_idx"]
        ep_idx = np.concatenate([ep_up, ep_dn])
        ep_y_up = np.concatenate([np.ones(ep_up.size, dtype=np.int8), np.zeros(ep_dn.size, dtype=np.int8)])
        ep_abs_r = frame.get("sol_abs_ret_z_60m" if h_name == "4h" else "sol_abs_ret_z_15m")[l2f[ep_idx]] if ep_idx.size else np.empty(0)
        calm_ep_m = np.isfinite(ep_abs_r) & (ep_abs_r < 0.75)

        oof_path = base_dir / f"vol_baseline_oof_{h_name}.parquet"
        oof_l2f = oof_ev_resid = oof_dir_f_idx = oof_dir_resid = None
        if oof_path.exists():
            oof = pq.read_table(oof_path, columns=["open_time_ms", "p_event_k", "p_cls_up", "p_cls_down"])
            oof_ts = oof["open_time_ms"].to_numpy(zero_copy_only=False)
            oof_l_idx = np.searchsorted(ts, oof_ts)
            oof_l2f = frame.align_indices(oof_ts)
            oof_ev_resid = lbl["event_any_k"][oof_l_idx].astype(np.float64) - oof["p_event_k"].to_numpy(zero_copy_only=False)
            cls_oof = lbl["event_class_k"][oof_l_idx]
            s_m = (cls_oof == 1) | (cls_oof == 2)
            p_u = oof["p_cls_up"].to_numpy(zero_copy_only=False)[s_m]
            p_d = oof["p_cls_down"].to_numpy(zero_copy_only=False)[s_m]
            oof_dir_f_idx = oof_l2f[s_m]
            oof_dir_resid = (cls_oof[s_m] == 1).astype(np.float64) - (p_u / np.maximum(p_u + p_d, 1e-12))

        rows: list[dict[str, Any]] = []
        for fname in ALL_FEATURE_NAMES:
            f_arr = frame.get(fname)
            is_d = fname in depth_set
            m_scope = frame.depth_is_live[l2f] if is_d else np.ones(ts.size, dtype=bool)
            ev_auc = safe_auc(ev_k[m_scope], f_arr[l2f][m_scope])
            ev_mi = binned_mutual_info_binary(f_arr[l2f][m_scope], ev_k[m_scope])
            dir_auc = safe_auc(ep_y_up, f_arr[l2f[ep_idx]]) if ep_idx.size >= 30 else None
            dir_calm = (
                safe_auc(ep_y_up[calm_ep_m], f_arr[l2f[ep_idx[calm_ep_m]]])
                if int(np.count_nonzero(calm_ep_m)) >= 30
                else None
            )
            ev_rc = dir_rc = None
            if oof_l2f is not None and oof_ev_resid is not None:
                dm = frame.depth_is_live[oof_l2f] if is_d else np.ones(oof_l2f.size, dtype=bool)
                ev_rc = safe_corr(f_arr[oof_l2f[dm]], oof_ev_resid[dm])
            if oof_dir_f_idx is not None and oof_dir_resid is not None:
                dm_d = frame.depth_is_live[oof_dir_f_idx] if is_d else np.ones(oof_dir_f_idx.size, dtype=bool)
                dir_rc = safe_corr(f_arr[oof_dir_f_idx[dm_d]], oof_dir_resid[dm_d])

            rows.append(
                {
                    "feature": fname,
                    "scope": "book_depth_live_2023+" if is_d else "full_dev_2020+",
                    "event_auc": round(ev_auc, 4) if ev_auc is not None else None,
                    "event_auc_dev": round(abs(ev_auc - 0.5), 4) if ev_auc is not None else 0.0,
                    "event_mi_nats": round(ev_mi, 5) if np.isfinite(ev_mi) else None,
                    "event_resid_corr": round(ev_rc, 4) if ev_rc is not None else None,
                    "dir_declustered_auc": round(dir_auc, 4) if dir_auc is not None else None,
                    "dir_calm_start_auc": round(dir_calm, 4) if dir_calm is not None else None,
                    "dir_resid_corr": round(dir_rc, 4) if dir_rc is not None else None,
                }
            )

        ranking[h_name] = {
            "top_event_residual_beyond_baseline": sorted(
                [r for r in rows if r["event_resid_corr"] is not None], key=lambda r: abs(r["event_resid_corr"]), reverse=True
            )[:15],
            "top_event_univariate_auc": sorted(rows, key=lambda r: r["event_auc_dev"], reverse=True)[:15],
            "top_direction_declustered": sorted(
                [r for r in rows if r["dir_declustered_auc"] is not None], key=lambda r: abs(r["dir_declustered_auc"] - 0.5), reverse=True
            )[:15],
            "top_direction_calm_start": sorted(
                [r for r in rows if r["dir_calm_start_auc"] is not None], key=lambda r: abs(r["dir_calm_start_auc"] - 0.5), reverse=True
            )[:15],
            "top_book_depth_event_residual": sorted(
                [r for r in rows if r["scope"] == "book_depth_live_2023+" and r["event_resid_corr"] is not None],
                key=lambda r: abs(r["event_resid_corr"]),
                reverse=True,
            )[:10],
            "all_features": rows,
        }
    return ranking


def run_all_event_studies(
    data_dir: Path,
    symbol: str = "SOL",
    horizons: tuple[str, ...] = ("4h", "1h", "15m", "5m"),
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    min_sep_ms: int = 48 * 3_600_000,
    min_free_gb: float = 20.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run complete Step 7 (Diagnostic + Study A + Study B + Signal Ranking) on Dev only."""
    t0 = time.perf_counter()
    check_disk_headroom(data_dir, min_free_gb=min_free_gb)
    hist_dir = data_dir / "historical" / "binance"
    p4_dir = data_dir / "research" / "phase4"
    label_dir = p4_dir / "labels"
    cov_path = p4_dir / "coverage_report.json"

    label_cols = [
        "open_time_ms", "sigma_1m_24h", "vol_regime", "max_excursion_z",
        "event_any_k", "event_class_k", "first_hit_k", "time_to_first_k_min",
        "event_any_3pct", "first_hit_3pct", "time_to_first_3pct_min",
    ]
    labels_by_h: dict[str, dict[str, np.ndarray]] = {}
    master_ts: np.ndarray | None = None
    for h_name in ("5m", "15m", "1h", "4h"):
        if h_name not in horizons:
            continue
        p = label_dir / f"{symbol.lower()}_labels_{h_name}.parquet"
        if not p.exists():
            continue
        tbl = pq.read_table(p, columns=label_cols)
        ts = tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        keep = ts <= int(end_ms)
        labels_by_h[h_name] = {c: tbl[c].to_numpy(zero_copy_only=False)[keep] for c in label_cols}
        if master_ts is None or labels_by_h[h_name]["open_time_ms"].size > master_ts.size:
            master_ts = labels_by_h[h_name]["open_time_ms"]
    if master_ts is None or master_ts.size == 0:
        raise FileNotFoundError(f"No Phase 4 label Parquet files found in {label_dir}")

    frame = build_phase4_features(
        hist_dir=hist_dir, decision_open_time_ms=master_ts, symbol=symbol,
        start_ms=start_ms, end_ms=end_ms, start_ym=start_ym, end_ym=end_ym,
        coverage_report_path=cov_path if cov_path.exists() else None, verbose=verbose,
    )
    if verbose:
        print("[Pillar 0] Diagnosing Step 6 Volatility-Only Baseline Up/Dn accuracy...", flush=True)
    step6_diag = diagnose_step6_direction(data_dir, frame, labels_by_h, horizons=horizons)
    study_a = run_study_a(frame, labels_by_h, horizons=horizons, min_sep_ms=min_sep_ms, verbose=verbose)
    study_b = run_study_b(frame, labels_by_h, horizons=horizons, min_sep_ms=min_sep_ms, verbose=verbose)
    ranking = compute_signal_ranking(data_dir, frame, labels_by_h, horizons=horizons, verbose=verbose)

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": symbol,
        "dev_only_holdout_excluded": True,
        "end_ym": end_ym,
        "n_decision_slots": int(master_ts.size),
        "n_features": len(frame.features),
        "sol_live_book_depth_slots": int(np.count_nonzero(frame.depth_is_live)),
        "feature_build_sec": frame.build_sec,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "disk_free_gb": check_disk_headroom(data_dir, min_free_gb=min_free_gb),
        "step6_direction_diagnostic": step6_diag,
        "study_a": study_a,
        "study_b": study_b,
        "signal_ranking": ranking,
    }
    out_path = p4_dir / "event_study_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _fmt_d(st: dict[str, Any] | None) -> str:
    if not st or not st.get("sufficient"):
        return "   n/a  "
    return f"{st['cohen_d']:+6.3f}{'*' if st.get('ci_excludes_zero') else ' '}"


def format_event_study_report(report: dict[str, Any]) -> str:
    """Format a dense, crystal-clear terminal summary of Step 7 Study A & Study B."""
    lines = [
        "=" * 102,
        "PHASE 4 STEP 7 — BIDIRECTIONAL EVENT STUDIES A & B (DEV ONLY: 2020-09-14 -> 2025-06-30)",
        f"Built in {report['total_elapsed_sec']:.1f}s (features {report['feature_build_sec']:.1f}s) | "
        f"{report['n_features']} causal features | Live depth slots: {report['sol_live_book_depth_slots']:,} | "
        f"Disk free: {report['disk_free_gb']:.1f} GB",
        "=" * 102,
    ]

    diag = report.get("step6_direction_diagnostic", {})
    if diag:
        lines += [
            "\n0. STEP 6 BASELINE UP/DN DIAGNOSTIC (WHY WAS VOL-ONLY BASELINE 57%-62%?)",
            f"  {'Hor':<4} | {'Mechanism':<14} | {'r(ret,Up)':>9} | {'All OOF':>13} | {'Declustered':>13} | {'Calm-Start':>13} | {'AlreadyMov':>13}",
            "  " + "-" * 96,
        ]
        for h in ("5m", "15m", "1h", "4h"):
            if h not in diag:
                continue
            d = diag[h]
            f_acc = lambda k: f"{d[k]['acc_pct']:5.1f}%({d[k]['n']:4d})" if d[k]["acc_pct"] is not None else "n/a"
            cr = f"{d['corr_prior_ret_with_actual_up']:+8.4f}" if d["corr_prior_ret_with_actual_up"] is not None else "     n/a"
            lines.append(
                f"  {h:<4} | {d['mechanism']:<14} | {cr:>9} | {f_acc('all_oof_windows'):>13} | "
                f"{f_acc('declustered_episodes'):>13} | {f_acc('declustered_calm_start'):>13} | {f_acc('declustered_already_moving'):>13}"
            )

    anat_4h = report.get("study_a", {}).get("lead_time_anatomy", {}).get("4h", {})
    if anat_4h:
        leads = ("120m", "60m", "30m", "15m")
        lines += [
            "\n1. STUDY A1 — 4H LEAD-TIME ANATOMY (MATCHED COHEN'S d: EVENT - CONTROL; * = 95% CI != 0)",
            f"  {'Feature':<24} | {'UP 120m':>8} {'UP 60m':>8} {'UP 30m':>8} {'UP 15m':>8} | {'DN 120m':>8} {'DN 60m':>8} {'DN 30m':>8} {'DN 15m':>8}",
            "  " + "-" * 100,
        ]
        for fn in (
            "sol_ret_z_15m", "ofi_15m", "agg_buy_vol_rel_15m", "agg_sell_vol_rel_15m", "large_ofi_15m",
            "trade_rate_rel_15m", "burst_cv_15m", "amihud_rel_15m", "kyle_lambda_norm_15m",
            "absorption_ratio_15m", "perp_index_basis_bps", "btc_ret_z_15m", "btc_ofi_15m", "sol_oi_chg_1h",
        ):
            uc = [_fmt_d(anat_4h.get("up", {}).get(ld, {}).get("flow_features", {}).get(fn)) for ld in leads]
            dc = [_fmt_d(anat_4h.get("down", {}).get(ld, {}).get("flow_features", {}).get(fn)) for ld in leads]
            lines.append(f"  {fn:<24} | {' '.join(uc)} | {' '.join(dc)}")
        lines.append("  -- Live Book Depth (2023-01..2025-06 non-frozen days only) --")
        for fn in ("depth_1pct_rel_24h", "depth_imb_1pct", "bid_depth_chg_30m", "ask_depth_chg_30m", "tot_depth_chg_30m", "buy_vs_ask1_15m", "sell_vs_bid1_15m"):
            uc = [_fmt_d(anat_4h.get("up", {}).get(ld, {}).get("depth_features", {}).get(fn)) for ld in leads]
            dc = [_fmt_d(anat_4h.get("down", {}).get(ld, {}).get("depth_features", {}).get(fn)) for ld in leads]
            lines.append(f"  {fn:<24} | {' '.join(uc)} | {' '.join(dc)}")

    sa_h = report.get("study_a", {}).get("horizons", {})
    if "4h" in sa_h:
        h4 = sa_h["4h"]
        lines.append("\n2. STUDY A2 — 4H DE-CLUSTERED MATCHED BALANCE & TOP PRECURSORS (Target lead ~60m)")
        for sl in ("up", "down"):
            bal = h4[sl]["balance"]
            lines.append(
                f"  {sl.upper()} episodes: {h4[sl]['n_distinct_episodes']:,} (matched {bal.get('matched_pairs', 0):,}, "
                f"post-match SMD={bal.get('smd_post_match', {})})"
            )
            ranked = sorted(
                [(k, v) for k, v in h4[sl].get("features", {}).items() if v.get("sufficient")],
                key=lambda kv: abs(kv[1]["cohen_d"]),
                reverse=True,
            )[:8]
            for fn, st in ranked:
                lines.append(
                    f"    {fn:<25} d={st['cohen_d']:+6.3f} CI=[{st['ci95_d'][0]:+6.3f},{st['ci95_d'][1]:+6.3f}] "
                    f"rb={st['rank_biserial']:+6.3f} yrs={st['yearly_sign_consistent']} p={st['p_value']:.1e}"
                )

    def _top_d_str(fmap: dict[str, Any], k: int = 5) -> str:
        ranked = sorted(
            [(fn, st) for fn, st in fmap.items() if st.get("sufficient")],
            key=lambda kv: abs(kv[1]["cohen_d"]),
            reverse=True,
        )[:k]
        return ", ".join(f"{fn}({st['cohen_d']:+.3f}{'*' if st['ci_excludes_zero'] else ''})" for fn, st in ranked)

    calm_map = report.get("study_a", {}).get("calm_start_early_warning", {})
    bd_map = report.get("study_a", {}).get("book_depth_live_2023_2025", {})
    sec3 = report.get("study_a", {}).get("secondary_3pct_4h", {})
    if calm_map or bd_map or sec3:
        lines.append("\n3. CALM-START EARLY WARNING, LIVE BOOK-DEPTH (2023+) & SECONDARY 3% 4H")
        for h_name in ("4h", "1h"):
            for sl in ("up", "down"):
                s = calm_map.get(h_name, {}).get(sl, {})
                if s:
                    lines.append(f"  {h_name} Calm-Start {sl.upper():<4} (n={s.get('n_distinct_episodes', 0):4d}): {_top_d_str(s.get('features', {}))}")
        for h_name in ("4h", "1h"):
            for sl in ("up", "down"):
                s = bd_map.get(h_name, {}).get(sl, {})
                if s:
                    lines.append(f"  {h_name} Live-Depth {sl.upper():<4} (n={s.get('n_distinct_episodes', 0):4d}): {_top_d_str(s.get('features', {}))}")
        for sl in ("up", "down"):
            s = sec3.get(sl, {})
            if s:
                lines.append(f"  4h Fixed-3%   {sl.upper():<4} (n={s.get('n_distinct_episodes', 0):4d}): {_top_d_str(s.get('features', {}))}")

    sb_h = report.get("study_b", {}).get("triggers_by_horizon", {})
    for h_name in ("4h", "1h"):
        if h_name not in sb_h:
            continue
        lines += [
            f"\n4. STUDY B ({h_name.upper()}) — WHEN PRESSURE PRODUCES NO MOVE (DE-CLUSTERED TRIGGERS vs MATCHED CONTROLS)",
            f"  {'Trigger':<24} | {'Ep/Wk':>5} | {'Any%':>6} {'Ctrl%':>6} {'Lift':>5} | {'NoMv%':>6} | {'Same%':>6} {'Ctrl%':>6} {'Opp%':>6} | Decay30m(No/Hit)",
            "  " + "-" * 102,
        ]
        for tname, td in sb_h[h_name].items():
            if not td.get("sufficient"):
                continue
            sm = f"{td['same_dir_pct']:5.1f}%" if td["same_dir_pct"] is not None else "   n/a"
            csm = f"{td['matched_ctrl_same_dir_pct']:5.1f}%" if td["matched_ctrl_same_dir_pct"] is not None else "   n/a"
            op = f"{td['opp_dir_squeeze_pct']:5.1f}%" if td["opp_dir_squeeze_pct"] is not None else "   n/a"
            dec = td.get("pressure_decay", {}).get("plus_30m", {})
            nm_d, hm_d = dec.get("no_move_decay_half_pct"), dec.get("hit_move_decay_half_pct")
            dec_s = f"{nm_d:.0f}% / {hm_d:.0f}%" if (nm_d is not None and hm_d is not None) else "-"
            lines.append(
                f"  {tname:<24} | {td['episodes_per_week']:5.1f} | {td['any_event_pct']:5.1f}% "
                f"{td['matched_ctrl_any_pct']:5.1f}% {td['lift_any_vs_matched']:4.2f}x | "
                f"{td['no_move_false_alarm_pct']:5.1f}% | {sm} {csm} {op} | {dec_s}"
            )

    pva = report.get("study_b", {}).get("pressure_vs_absorption", {})
    if pva:
        lines.append("\n5. OBJECTIVE 5 — PRESSURE VS ABSORPTION SPLIT (ABSORBED vs CRACKING & DEPTH THINNING)")
        for h_name in ("4h", "1h"):
            for sl, sdict in pva.get(h_name, {}).items():
                fa = sdict.get("flow_absorption_split")
                if fa and fa["absorbed_high_ratio"].get("sufficient") and fa["cracking_low_ratio"].get("sufficient"):
                    ab, cr = fa["absorbed_high_ratio"], fa["cracking_low_ratio"]
                    lines.append(
                        f"  {h_name} {sl:<13} [Flow]: ABSORBED(n={ab['n']:4d}) same={ab['same_dir_pct']:4.1f}% opp={ab['opp_dir_pct']:4.1f}% noMv={ab['no_move_pct']:4.1f}% | "
                        f"CRACKING(n={cr['n']:4d}) same={cr['same_dir_pct']:4.1f}% opp={cr['opp_dir_pct']:4.1f}% noMv={cr['no_move_pct']:4.1f}%"
                    )
                bd = sdict.get("book_depth_opposite_side_split")
                if bd and bd["opposite_depth_thinning"].get("sufficient") and bd["opposite_depth_holding_or_growing"].get("sufficient"):
                    th, hd = bd["opposite_depth_thinning"], bd["opposite_depth_holding_or_growing"]
                    lines.append(
                        f"  {h_name} {sl:<13} [Book]: THINNING(n={th['n']:4d}) same={th['same_dir_pct']:4.1f}% opp={th['opp_dir_pct']:4.1f}% noMv={th['no_move_pct']:4.1f}% | "
                        f"HOLDING (n={hd['n']:4d}) same={hd['same_dir_pct']:4.1f}% opp={hd['opp_dir_pct']:4.1f}% noMv={hd['no_move_pct']:4.1f}%"
                    )

    rk = report.get("signal_ranking", {})
    if rk:
        lines.append("\n6. TOP INCREMENTAL SIGNALS BEYOND STEP 6 VOLATILITY-ONLY BASELINE (RESIDUAL CORR & AUC)")
        for h_name in ("4h", "1h", "15m", "5m"):
            if h_name not in rk:
                continue
            ev_s = ", ".join(f"{r['feature']}({r['event_resid_corr']:+.4f})" for r in rk[h_name].get("top_event_residual_beyond_baseline", [])[:6])
            dr_s = ", ".join(f"{r['feature']}({r['dir_calm_start_auc']:.3f})" for r in rk[h_name].get("top_direction_calm_start", [])[:5])
            dp_s = ", ".join(f"{r['feature']}({r['event_resid_corr']:+.4f})" for r in rk[h_name].get("top_book_depth_event_residual", [])[:4])
            lines.append(f"  {h_name:<3} Event resid : {ev_s}")
            lines.append(f"  {h_name:<3} Calm DirAUC : {dr_s}")
            if dp_s:
                lines.append(f"  {h_name:<3} Depth resid : {dp_s}")

    lines.append("=" * 102)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 4 Step 7: Bidirectional Event Studies A & B.")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    args = parser.parse_args(argv)

    report = run_all_event_studies(
        data_dir=settings.orb_data_dir,
        symbol=args.symbol,
        min_free_gb=args.min_free_gb,
        verbose=True,
    )
    print(format_event_study_report(report))
    print(f"\nSaved JSON report -> {settings.orb_data_dir / 'research' / 'phase4' / 'event_study_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())