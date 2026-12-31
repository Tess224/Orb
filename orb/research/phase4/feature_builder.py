"""Step 7+ (Phase 4): Strictly causal multi-window feature engine (Version A & Version B).

Builds 144 dimensionless, scale-invariant features on the 5-minute decision clock
from free Binance historical archives (Dev ``2020-09-14 -> 2025-06-30`` by default;
Locked Holdout ``>= 2025-07`` strictly excluded unless explicitly unlocked).

Causality guarantee (verified by byte-for-byte shock unit tests):
- At decision timestamp ``t0`` (1m grid index ``i``), every 1-minute bar feature
  reads ONLY completed bars ``<= i - 1`` (``open_time_ms <= t0 - 60_000``).
- Every snapshot feature (``book_depth``, ``metrics_5m``, ``funding_rate``) reads
  ONLY records with timestamp strictly ``< t0`` and enforces freshness bounds.
- Every ``book_depth`` feature masks out Binance frozen-feed outage days (such as
  ``2025-04-16..2025-05-18``) via ``coverage_report.json``'s ``daily_mask``
  (with automatic on-the-fly frozen-day detection fallback).
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from orb.research.phase4.coverage_audit import (
    DEV_END_MS,
    DEV_END_YM,
    DEV_SOL_START_MS,
    list_monthly_parquets,
)
from orb.research.phase4.event_labels import (
    RV_LOOKBACK_MIN,
    RV_MIN_VALID_RETURNS,
    SIGMA_FLOOR,
    compute_causal_rv_1m,
)

LOOKBACK_WINDOWS_MIN: tuple[int, ...] = (5, 15, 30, 60)
_CHUNK_DEC = 20_000
_EPS = 1e-12


def _win(prefix: str, windows: tuple[int, ...] = LOOKBACK_WINDOWS_MIN) -> tuple[str, ...]:
    return tuple(f"{prefix}_{w}m" for w in windows)


FEATURE_GROUP_PRICE_VOL: tuple[str, ...] = (
    *_win("sol_ret_z"),
    *_win("sol_abs_ret_z"),
    "sol_rv_ratio_15m_24h",
    "sol_rv_ratio_1h_24h",
    *_win("sol_hl_range_z"),
)

FEATURE_GROUP_VOLUME: tuple[str, ...] = (
    *_win("vol_rel"),
    "vol_accel_5m_60m",
)

FEATURE_GROUP_AGGRESSIVE_FLOW: tuple[str, ...] = (
    *_win("agg_buy_vol_rel"),
    *_win("agg_sell_vol_rel"),
    *_win("ofi"),
    "ofi_accel_5m_30m",
    *_win("cvd_rel"),
    *_win("large_buy_share"),
    *_win("large_sell_share"),
    *_win("large_ofi"),
    *_win("sign_autocorr"),
    *_win("run_imb"),
)

FEATURE_GROUP_INTENSITY: tuple[str, ...] = (
    *_win("trade_rate_rel"),
    "trade_accel_5m_60m",
    *_win("burst_cv"),
    *_win("peak_1s_intensity"),
    *_win("hhi_conc"),
)

FEATURE_GROUP_IMPACT_LIQ: tuple[str, ...] = (
    *_win("amihud_rel"),
    *_win("kyle_lambda_norm"),
    *_win("tick_rv_ratio"),
    *_win("absorption_ratio"),
    "perp_index_basis_bps",
    "premium_index_bps",
    "premium_chg_15m_bps",
    "premium_chg_60m_bps",
)

FEATURE_GROUP_CROSS_ASSET: tuple[str, ...] = (
    *_win("btc_ret_z"),
    *_win("eth_ret_z"),
    *_win("btc_ofi"),
    *_win("eth_ofi"),
    "btc_vol_rel_15m",
    "btc_vol_rel_60m",
    "eth_vol_rel_15m",
    "eth_vol_rel_60m",
    "btc_rv_ratio_1h_24h",
    "eth_rv_ratio_1h_24h",
    "sol_minus_btc_ret_z_15m",
    "sol_minus_btc_ret_z_60m",
    "sol_funding_bps",
    "sol_oi_chg_1h",
    "sol_oi_chg_4h",
    "sol_top_ls_log",
)

FEATURE_GROUP_BOOK_DEPTH: tuple[str, ...] = (
    "depth_1pct_rel_24h",
    "depth_5pct_rel_24h",
    "depth_imb_1pct",
    "depth_imb_5pct",
    "depth_inner_ratio",
    *_win("bid_depth_chg"),
    *_win("ask_depth_chg"),
    *_win("tot_depth_chg"),
    "buy_vs_ask1_15m",
    "buy_vs_ask1_30m",
    "sell_vs_bid1_15m",
    "sell_vs_bid1_30m",
    "btc_depth_imb_1pct",
    "btc_tot_depth_chg_30m",
)

ALL_FEATURE_NAMES: tuple[str, ...] = (
    FEATURE_GROUP_PRICE_VOL
    + FEATURE_GROUP_VOLUME
    + FEATURE_GROUP_AGGRESSIVE_FLOW
    + FEATURE_GROUP_INTENSITY
    + FEATURE_GROUP_IMPACT_LIQ
    + FEATURE_GROUP_CROSS_ASSET
    + FEATURE_GROUP_BOOK_DEPTH
)


@dataclass(slots=True)
class Phase4FeatureFrame:
    """Compact decision-grid feature container (``float32`` arrays + live masks)."""

    open_time_ms: np.ndarray
    features: dict[str, np.ndarray]
    depth_is_live: np.ndarray
    btc_depth_is_live: np.ndarray
    build_sec: float

    def get(self, name: str) -> np.ndarray:
        return self.features[name]

    def align_indices(self, target_open_time_ms: np.ndarray) -> np.ndarray:
        """Return index mapping ``idx`` such that ``self.open_time_ms[idx] == target``."""
        idx = np.searchsorted(self.open_time_ms, target_open_time_ms)
        if np.any(idx >= self.open_time_ms.size) or not bool(
            np.array_equal(self.open_time_ms[idx], target_open_time_ms)
        ):
            raise ValueError("Target open_time_ms is not a subset of feature frame timestamps")
        return idx.astype(np.intp)


def _safe_div(num: np.ndarray, den: np.ndarray, min_den: float = _EPS) -> np.ndarray:
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > min_den)
    out = np.full(np.broadcast(num, den).shape, np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=valid)
    return out


def _safe_log_ratio(num: np.ndarray, den: np.ndarray, clip: float = 6.0) -> np.ndarray:
    valid = np.isfinite(num) & np.isfinite(den) & (num > _EPS) & (den > _EPS)
    out = np.full(np.broadcast(num, den).shape, np.nan, dtype=np.float64)
    ratio = np.ones_like(out)
    np.divide(num, den, out=ratio, where=valid)
    out[valid] = np.clip(np.log(ratio[valid]), -clip, clip)
    return out


def _as_f32(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


def _rolling_sum_and_cnt_at(
    arr: np.ndarray,
    dec_idx: np.ndarray,
    window_min: int,
    min_valid_frac: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling sum & valid count over ``[i - window_min .. i - 1]``."""
    n_dec = int(dec_idx.size)
    out_sum = np.full(n_dec, np.nan, dtype=np.float64)
    out_cnt = np.zeros(n_dec, dtype=np.int32)
    min_req = max(int(math.ceil(window_min * min_valid_frac)), 1)
    valid_dec = dec_idx >= window_min
    if not bool(np.any(valid_dec)):
        return out_sum, out_cnt
    idx_ok = dec_idx[valid_dec]
    fin = np.isfinite(arr)
    clean = np.where(fin, arr, 0.0)

    if window_min <= 60:
        view_v = np.lib.stride_tricks.sliding_window_view(clean, window_min)
        view_f = np.lib.stride_tricks.sliding_window_view(fin, window_min)
        sums = np.empty(idx_ok.size, dtype=np.float64)
        cnts = np.empty(idx_ok.size, dtype=np.int32)
        for s in range(0, idx_ok.size, _CHUNK_DEC):
            e = min(s + _CHUNK_DEC, idx_ok.size)
            v_i = idx_ok[s:e] - window_min
            sums[s:e] = np.sum(view_v[v_i], axis=1)
            cnts[s:e] = np.sum(view_f[v_i], axis=1)
    else:
        cs_v = np.concatenate(([0.0], np.cumsum(clean, dtype=np.float64)))
        cs_c = np.concatenate(([0], np.cumsum(fin.astype(np.int64))))
        sums = cs_v[idx_ok] - cs_v[idx_ok - window_min]
        cnts = (cs_c[idx_ok] - cs_c[idx_ok - window_min]).astype(np.int32)

    sums[cnts < min_req] = np.nan
    out_sum[valid_dec] = sums
    out_cnt[valid_dec] = cnts
    return out_sum, out_cnt


def _rolling_extrema_at(
    arr: np.ndarray,
    dec_idx: np.ndarray,
    window_min: int,
    mode: str = "max",
    min_valid_frac: float = 0.80,
) -> np.ndarray:
    """Strictly causal rolling max/min over ``[i - window_min .. i - 1]``."""
    n_dec = int(dec_idx.size)
    out = np.full(n_dec, np.nan, dtype=np.float64)
    min_req = max(int(math.ceil(window_min * min_valid_frac)), 1)
    valid_dec = dec_idx >= window_min
    if not bool(np.any(valid_dec)):
        return out
    idx_ok = dec_idx[valid_dec]
    fin = np.isfinite(arr)
    clean = np.where(fin, arr, -np.inf if mode == "max" else np.inf)
    view_v = np.lib.stride_tricks.sliding_window_view(clean, window_min)
    view_f = np.lib.stride_tricks.sliding_window_view(fin, window_min)

    res = np.full(idx_ok.size, np.nan, dtype=np.float64)
    for s in range(0, idx_ok.size, _CHUNK_DEC):
        e = min(s + _CHUNK_DEC, idx_ok.size)
        v_i = idx_ok[s:e] - window_min
        ok = np.sum(view_f[v_i], axis=1) >= min_req
        if bool(np.any(ok)):
            ext = np.max(view_v[v_i], axis=1) if mode == "max" else np.min(view_v[v_i], axis=1)
            chunk = np.full(e - s, np.nan, dtype=np.float64)
            chunk[ok] = ext[ok]
            res[s:e] = chunk
    out[valid_dec] = res
    return out


def _load_1m_columns(
    hist_dir: Path,
    dataset: str,
    symbol: str,
    columns: tuple[str, ...],
    start_ms: int,
    n_slots: int,
    start_ym: str,
    end_ym: str,
) -> dict[str, np.ndarray]:
    """Load selected 1-minute Parquet columns onto a contiguous ``n_slots`` float64 grid."""
    end_open_ms = start_ms + (n_slots - 1) * 60_000
    arrays = {c: np.full(n_slots, np.nan, dtype=np.float64) for c in columns}
    read_cols = ["open_time_ms", *columns]
    for p in list_monthly_parquets(hist_dir, dataset, symbol, start_ym=start_ym, end_ym=end_ym):
        tbl = pq.read_table(p, columns=read_cols)
        if tbl.num_rows == 0:
            continue
        ts = tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        mask = (ts >= start_ms) & (ts <= end_open_ms)
        if not bool(np.any(mask)):
            continue
        idx = ((ts[mask] - start_ms) // 60_000).astype(np.intp)
        for c in columns:
            arrays[c][idx] = tbl[c].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[mask]
    return arrays


def _load_sparse_latest(
    hist_dir: Path,
    dataset: str,
    symbol: str,
    time_col: str,
    value_cols: tuple[str, ...],
    dec_ts: np.ndarray,
    start_ym: str,
    end_ym: str,
    end_ms: int,
    max_age_ms: int,
) -> dict[str, np.ndarray]:
    """Align sparse snapshots (``funding_rate``, ``metrics_5m``) strictly ``< t0``."""
    out = {c: np.full(dec_ts.size, np.nan, dtype=np.float64) for c in value_cols}
    files = list_monthly_parquets(hist_dir, dataset, symbol, start_ym=start_ym, end_ym=end_ym)
    if not files:
        return out
    t_parts: list[np.ndarray] = []
    v_parts: dict[str, list[np.ndarray]] = {c: [] for c in value_cols}
    for p in files:
        tbl = pq.read_table(p, columns=[time_col, *value_cols])
        if tbl.num_rows == 0:
            continue
        tc = tbl[time_col].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        m = tc <= end_ms
        if not bool(np.any(m)):
            continue
        t_parts.append(tc[m])
        for c in value_cols:
            v_parts[c].append(tbl[c].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[m])
    if not t_parts:
        return out
    ts_all = np.concatenate(t_parts)
    order = np.argsort(ts_all, kind="mergesort")
    ts_all = ts_all[order]
    pos = np.searchsorted(ts_all, dec_ts, side="left") - 1
    safe_p = np.maximum(pos, 0)
    fresh = (pos >= 0) & ((dec_ts - ts_all[safe_p]) <= max_age_ms)
    for c in value_cols:
        vals = np.concatenate(v_parts[c])[order]
        out[c][fresh] = vals[safe_p[fresh]]
    return out


def _causal_log_ret_at(close: np.ndarray, dec_idx: np.ndarray, window_min: int) -> np.ndarray:
    """Strictly causal ``log(close[i - 1] / close[i - 1 - window_min])``."""
    out = np.full(dec_idx.size, np.nan, dtype=np.float64)
    ok = dec_idx >= (window_min + 1)
    if bool(np.any(ok)):
        idx_ok = dec_idx[ok]
        out[ok] = _safe_log_ratio(close[idx_ok - 1], close[idx_ok - 1 - window_min], clip=5.0)
    return out


def _lagged_log_change(dec_ts: np.ndarray, vals: np.ndarray, lag_min: int, clip: float = 4.0) -> np.ndarray:
    """Strictly causal ``log(vals[t0] / vals[t0 - lag_min])`` matched by exact timestamp."""
    n = int(dec_ts.size)
    out = np.full(n, np.nan, dtype=np.float64)
    target = dec_ts - int(lag_min) * 60_000
    pos = np.searchsorted(dec_ts, target, side="left")
    safe_pos = np.minimum(pos, max(n - 1, 0))
    exact = (pos < n) & (dec_ts[safe_pos] == target)
    if bool(np.any(exact)):
        out[exact] = _safe_log_ratio(vals[exact], vals[safe_pos[exact]], clip=clip)
    return out


def _load_book_depth_live_days(coverage_report_path: Path | None, symbol: str) -> set[str] | None:
    if coverage_report_path is None or not coverage_report_path.exists():
        return None
    try:
        data = json.loads(coverage_report_path.read_text(encoding="utf-8"))
        mask = data.get("book_depth_quality", {}).get(symbol, {}).get("daily_mask")
        if isinstance(mask, dict) and mask:
            return {d for d, info in mask.items() if info.get("status") == "live"}
    except Exception:
        return None
    return None


def _compute_live_days_from_arrays(
    ts: np.ndarray,
    b1: np.ndarray,
    a1: np.ndarray,
    b5: np.ndarray,
    a5: np.ndarray,
    stale_threshold: float = 0.50,
    min_unique_bid1: int = 5,
) -> set[str]:
    """Fallback frozen-feed day detector matching ``coverage_audit.audit_book_depth_quality``."""
    if ts.size == 0:
        return set()
    uniq_days, starts, counts = np.unique(ts // 86_400_000, return_index=True, return_counts=True)
    live: set[str] = set()
    for dep, st, cnt in zip(uniq_days, starts, counts, strict=True):
        sl = slice(int(st), int(st + cnt))
        b1_d, a1_d, b5_d, a5_d = b1[sl], a1[sl], b5[sl], a5[sl]
        uniq_b1 = int(np.unique(b1_d[np.isfinite(b1_d)]).size)
        if cnt > 1:
            same = (
                (b1_d[1:] == b1_d[:-1]) & (a1_d[1:] == a1_d[:-1])
                & (b5_d[1:] == b5_d[:-1]) & (a5_d[1:] == a5_d[:-1])
            )
            stale_frac = float(np.mean(same))
        else:
            stale_frac = 1.0
        if (stale_frac <= stale_threshold) and (uniq_b1 > min_unique_bid1):
            live.add(datetime.fromtimestamp(int(dep) * 86400, tz=timezone.utc).strftime("%Y-%m-%d"))
    return live


def _extract_book_depth_symbol(
    hist_dir: Path,
    symbol: str,
    dec_ts: np.ndarray,
    end_ms: int,
    end_ym: str,
    coverage_report_path: Path | None,
    max_stale_ms: int = 300_000,
) -> dict[str, np.ndarray]:
    """Load strictly live, strictly causal (``< t0``) ``book_depth`` arrays on ``dec_ts``."""
    n_dec = int(dec_ts.size)
    out = {
        "live": np.zeros(n_dec, dtype=bool),
        "bid1": np.full(n_dec, np.nan, dtype=np.float64),
        "ask1": np.full(n_dec, np.nan, dtype=np.float64),
        "bid5": np.full(n_dec, np.nan, dtype=np.float64),
        "ask5": np.full(n_dec, np.nan, dtype=np.float64),
    }
    files = list_monthly_parquets(hist_dir, "book_depth", symbol, start_ym="2023-01", end_ym=end_ym)
    if not files:
        return out

    col_map = (
        ("bid1", "bid_notional_1pct"),
        ("ask1", "ask_notional_1pct"),
        ("bid5", "bid_notional_5pct"),
        ("ask5", "ask_notional_5pct"),
    )
    read_cols = ["time_ms", *(src for _, src in col_map)]
    ts_parts: list[np.ndarray] = []
    v_parts: dict[str, list[np.ndarray]] = {k: [] for k, _ in col_map}

    for p in files:
        tbl = pq.read_table(p, columns=read_cols)
        if tbl.num_rows == 0:
            continue
        tc = tbl["time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        m = tc <= end_ms
        if not bool(np.any(m)):
            continue
        ts_parts.append(tc[m])
        for k, src in col_map:
            v_parts[k].append(tbl[src].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)[m])
    if not ts_parts:
        return out

    ts_all = np.concatenate(ts_parts)
    order = np.argsort(ts_all, kind="mergesort")
    ts_all = ts_all[order]
    vals = {k: np.concatenate(v_parts[k])[order] for k, _ in col_map}

    live_days = _load_book_depth_live_days(coverage_report_path, symbol)
    if live_days is None:
        live_days = _compute_live_days_from_arrays(
            ts_all, vals["bid1"], vals["ask1"], vals["bid5"], vals["ask5"]
        )
    if not live_days:
        return out

    live_epochs = np.array(
        [int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp() // 86400) for d in sorted(live_days)],
        dtype=np.int64,
    )
    keep = np.isin(ts_all // 86_400_000, live_epochs)
    if not bool(np.any(keep)):
        return out

    ts_l = ts_all[keep]
    pos = np.searchsorted(ts_l, dec_ts, side="left") - 1
    safe_pos = np.maximum(pos, 0)
    age_ms = dec_ts - ts_l[safe_pos]
    ok = (pos >= 0) & (age_ms > 0) & (age_ms <= max_stale_ms)

    aligned = {k: vals[k][keep][safe_pos] for k, _ in col_map}
    for k in aligned:
        ok = ok & np.isfinite(aligned[k]) & (aligned[k] > 0.0)
    out["live"] = ok
    for k in aligned:
        out[k][ok] = aligned[k][ok]
    return out


def build_phase4_features(
    hist_dir: Path,
    decision_open_time_ms: np.ndarray,
    symbol: str = "SOL",
    start_ms: int = DEV_SOL_START_MS,
    end_ms: int = DEV_END_MS,
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    coverage_report_path: Path | None = None,
    verbose: bool = True,
) -> Phase4FeatureFrame:
    """Build the complete strictly causal 144-feature matrix on ``decision_open_time_ms``."""
    t_all = time.perf_counter()
    dec_ts = np.asarray(decision_open_time_ms, dtype=np.int64)
    if dec_ts.ndim != 1 or dec_ts.size == 0 or bool(np.any(dec_ts[1:] <= dec_ts[:-1])):
        raise ValueError("decision_open_time_ms must be a non-empty strictly ascending 1D array")

    end_open_ms = (int(end_ms) // 60_000) * 60_000
    if int(dec_ts[0]) < int(start_ms) or int(dec_ts[-1]) > end_open_ms:
        raise ValueError("decision_open_time_ms falls outside [start_ms, end_ms]")
    n_slots = int((end_open_ms - int(start_ms)) // 60_000) + 1
    dec_idx = ((dec_ts - int(start_ms)) // 60_000).astype(np.intp)
    n_dec = int(dec_ts.size)
    feats: dict[str, np.ndarray] = {}

    def _log(msg: str) -> None:
        if verbose:
            print(f"[feature_builder] {msg} ({time.perf_counter() - t_all:.1f}s)", flush=True)

    # Stage 1: SOL Mark Price, Perp Klines, Index & Premium (Version A + basis/premium)
    _log(f"Stage 1/5: Loading {symbol} mark/klines/index/premium ({n_dec:,} slots)...")
    mk = _load_1m_columns(
        hist_dir, "mark_klines_1m", symbol, ("high", "low", "close"), start_ms, n_slots, start_ym, end_ym
    )
    mk_close = mk["close"]
    sig_1m_24h = compute_causal_rv_1m(mk_close, RV_LOOKBACK_MIN, RV_MIN_VALID_RETURNS)[dec_idx]
    rv_15m = compute_causal_rv_1m(mk_close, 15, 13)[dec_idx]
    rv_1h = compute_causal_rv_1m(mk_close, 60, 54)[dec_idx]
    feats["sol_rv_ratio_15m_24h"] = _as_f32(_safe_log_ratio(rv_15m, sig_1m_24h, clip=4.0))
    feats["sol_rv_ratio_1h_24h"] = _as_f32(_safe_log_ratio(rv_1h, sig_1m_24h, clip=4.0))

    sol_ret_z_cache: dict[int, np.ndarray] = {}
    for w in LOOKBACK_WINDOWS_MIN:
        scale = sig_1m_24h * math.sqrt(float(w))
        ret_z = np.clip(_safe_div(_causal_log_ret_at(mk_close, dec_idx, w), scale), -15.0, 15.0)
        sol_ret_z_cache[w] = ret_z
        feats[f"sol_ret_z_{w}m"] = _as_f32(ret_z)
        feats[f"sol_abs_ret_z_{w}m"] = _as_f32(np.abs(ret_z))
        hi_w = _rolling_extrema_at(mk["high"], dec_idx, w, mode="max")
        lo_w = _rolling_extrema_at(mk["low"], dec_idx, w, mode="min")
        feats[f"sol_hl_range_z_{w}m"] = _as_f32(np.clip(_safe_div(_safe_log_ratio(hi_w, lo_w, clip=5.0), scale), 0.0, 20.0))
    del mk, mk_close, rv_15m, rv_1h

    kl = _load_1m_columns(hist_dir, "klines_1m", symbol, ("close", "volume_quote"), start_ms, n_slots, start_ym, end_ym)
    kl_prev = np.where(dec_idx >= 1, kl["close"][np.maximum(dec_idx - 1, 0)], np.nan)
    v24_s, v24_c = _rolling_sum_and_cnt_at(kl["volume_quote"], dec_idx, 1440, min_valid_frac=0.90)
    v24_pm = _safe_div(v24_s, v24_c.astype(np.float64))
    for w in LOOKBACK_WINDOWS_MIN:
        vs, vc = _rolling_sum_and_cnt_at(kl["volume_quote"], dec_idx, w)
        feats[f"vol_rel_{w}m"] = _as_f32(_safe_log_ratio(_safe_div(vs, vc.astype(np.float64)), v24_pm, clip=5.0))
    feats["vol_accel_5m_60m"] = _as_f32(feats["vol_rel_5m"] - feats["vol_rel_60m"])
    del kl

    idx_kl = _load_1m_columns(hist_dir, "index_klines_1m", symbol, ("close",), start_ms, n_slots, start_ym, end_ym)
    idx_prev = np.where(dec_idx >= 1, idx_kl["close"][np.maximum(dec_idx - 1, 0)], np.nan)
    feats["perp_index_basis_bps"] = _as_f32(np.clip(1e4 * _safe_log_ratio(kl_prev, idx_prev, clip=0.5), -500.0, 500.0))
    del idx_kl, kl_prev, idx_prev

    prem = _load_1m_columns(hist_dir, "premium_index_1m", symbol, ("close",), start_ms, n_slots, start_ym, end_ym)["close"]
    p_now = np.where(dec_idx >= 1, prem[np.maximum(dec_idx - 1, 0)], np.nan)
    p_15 = np.where(dec_idx >= 16, prem[np.maximum(dec_idx - 16, 0)], np.nan)
    p_60 = np.where(dec_idx >= 61, prem[np.maximum(dec_idx - 61, 0)], np.nan)
    feats["premium_index_bps"] = _as_f32(np.clip(1e4 * p_now, -500.0, 500.0))
    feats["premium_chg_15m_bps"] = _as_f32(np.clip(1e4 * (p_now - p_15), -500.0, 500.0))
    feats["premium_chg_60m_bps"] = _as_f32(np.clip(1e4 * (p_now - p_60), -500.0, 500.0))
    del prem, p_now, p_15, p_60
    gc.collect()

    # Stage 2a: SOL aggTrades 1m (Pass A: volumes, OFI, whales, persistence, trade rate)
    _log(f"Stage 2a/5: Loading {symbol} aggtrades_1m (flow/OFI/whales/runs)...")
    agg_a = _load_1m_columns(
        hist_dir, "aggtrades_1m", symbol,
        (
            "buy_quote", "sell_quote", "large_buy_quote", "large_sell_quote",
            "max_buy_run", "max_sell_run", "sign_autocorr_num", "interarrival_count",
            "sum_quote_sq", "agg_trade_count",
        ),
        start_ms, n_slots, start_ym, end_ym,
    )
    tq_24_s, tq_24_c = _rolling_sum_and_cnt_at(agg_a["buy_quote"] + agg_a["sell_quote"], dec_idx, 1440, min_valid_frac=0.90)
    tq_24_pm = _safe_div(tq_24_s, tq_24_c.astype(np.float64))
    ac_24_s, ac_24_c = _rolling_sum_and_cnt_at(agg_a["agg_trade_count"], dec_idx, 1440, min_valid_frac=0.90)
    ac_24_pm = _safe_div(ac_24_s, ac_24_c.astype(np.float64))
    buy_q_cache: dict[int, np.ndarray] = {}
    sell_q_cache: dict[int, np.ndarray] = {}

    for w in LOOKBACK_WINDOWS_MIN:
        bq, bq_c = _rolling_sum_and_cnt_at(agg_a["buy_quote"], dec_idx, w)
        sq, _ = _rolling_sum_and_cnt_at(agg_a["sell_quote"], dec_idx, w)
        tq = bq + sq
        if w in (15, 30):
            buy_q_cache[w], sell_q_cache[w] = bq, sq

        cf = bq_c.astype(np.float64)
        feats[f"agg_buy_vol_rel_{w}m"] = _as_f32(_safe_log_ratio(_safe_div(bq, cf), 0.5 * tq_24_pm, clip=5.0))
        feats[f"agg_sell_vol_rel_{w}m"] = _as_f32(_safe_log_ratio(_safe_div(sq, cf), 0.5 * tq_24_pm, clip=5.0))
        feats[f"ofi_{w}m"] = _as_f32(np.clip(_safe_div(bq - sq, tq), -1.0, 1.0))

        cvd = np.clip(_safe_div(bq - sq, tq_24_pm * cf), -20.0, 20.0)
        feats[f"cvd_rel_{w}m"] = _as_f32(cvd)
        feats[f"absorption_ratio_{w}m"] = _as_f32(np.clip(_safe_div(np.abs(cvd), np.abs(sol_ret_z_cache[w]) + 0.15), 0.0, 30.0))

        lbq, _ = _rolling_sum_and_cnt_at(agg_a["large_buy_quote"], dec_idx, w)
        lsq, _ = _rolling_sum_and_cnt_at(agg_a["large_sell_quote"], dec_idx, w)
        feats[f"large_buy_share_{w}m"] = _as_f32(np.clip(_safe_div(lbq, tq), 0.0, 1.0))
        feats[f"large_sell_share_{w}m"] = _as_f32(np.clip(_safe_div(lsq, tq), 0.0, 1.0))
        feats[f"large_ofi_{w}m"] = _as_f32(np.clip(_safe_div(lbq - lsq, tq), -1.0, 1.0))

        sac, _ = _rolling_sum_and_cnt_at(agg_a["sign_autocorr_num"], dec_idx, w)
        iac, _ = _rolling_sum_and_cnt_at(agg_a["interarrival_count"], dec_idx, w)
        feats[f"sign_autocorr_{w}m"] = _as_f32(np.clip(_safe_div(sac, iac, min_den=5.0), -1.0, 1.0))

        mbr = _rolling_extrema_at(agg_a["max_buy_run"], dec_idx, w, mode="max")
        msr = _rolling_extrema_at(agg_a["max_sell_run"], dec_idx, w, mode="max")
        feats[f"run_imb_{w}m"] = _as_f32(np.clip(_safe_div(mbr - msr, mbr + msr + 1.0), -1.0, 1.0))

        acnt, ac_c = _rolling_sum_and_cnt_at(agg_a["agg_trade_count"], dec_idx, w)
        feats[f"trade_rate_rel_{w}m"] = _as_f32(_safe_log_ratio(_safe_div(acnt, ac_c.astype(np.float64)), ac_24_pm, clip=5.0))

        sq_sum, _ = _rolling_sum_and_cnt_at(agg_a["sum_quote_sq"], dec_idx, w)
        hhi_raw = _safe_div(sq_sum * acnt, tq * tq, min_den=1.0)
        hhi_ok = np.isfinite(hhi_raw) & (hhi_raw >= 1.0)
        hhi_log = np.full(n_dec, np.nan, dtype=np.float64)
        hhi_log[hhi_ok] = np.clip(np.log(hhi_raw[hhi_ok]), 0.0, 10.0)
        feats[f"hhi_conc_{w}m"] = _as_f32(hhi_log)

    feats["ofi_accel_5m_30m"] = _as_f32(feats["ofi_5m"] - feats["ofi_30m"])
    feats["trade_accel_5m_60m"] = _as_f32(feats["trade_rate_rel_5m"] - feats["trade_rate_rel_60m"])
    del agg_a, sol_ret_z_cache
    gc.collect()

    # Stage 2b: SOL aggTrades 1m (Pass B: Hawkes burstiness, Amihud, Kyle's Lambda, tick RV)
    _log(f"Stage 2b/5: Loading {symbol} aggtrades_1m (burstiness/Amihud/Kyle/tickRV)...")
    agg_b = _load_1m_columns(
        hist_dir, "aggtrades_1m", symbol,
        (
            "max_trades_1s", "interarrival_count", "interarrival_sum_ms", "interarrival_sq_sum_ms",
            "tick_rv_sq", "signed_flow_cov", "signed_flow_var", "amihud_sum", "amihud_count",
        ),
        start_ms, n_slots, start_ym, end_ym,
    )
    ami24_s, _ = _rolling_sum_and_cnt_at(agg_b["amihud_sum"], dec_idx, 1440, min_valid_frac=0.90)
    ami24_c, _ = _rolling_sum_and_cnt_at(agg_b["amihud_count"], dec_idx, 1440, min_valid_frac=0.90)
    ami_24h = _safe_div(ami24_s, ami24_c, min_den=50.0)
    ac_24_ps = ac_24_pm / 60.0

    for w in LOOKBACK_WINDOWS_MIN:
        ia_n, _ = _rolling_sum_and_cnt_at(agg_b["interarrival_count"], dec_idx, w)
        ia_s, _ = _rolling_sum_and_cnt_at(agg_b["interarrival_sum_ms"], dec_idx, w)
        ia_s2, _ = _rolling_sum_and_cnt_at(agg_b["interarrival_sq_sum_ms"], dec_idx, w)
        m_dt = _safe_div(ia_s, ia_n, min_den=10.0)
        var_dt = np.maximum(_safe_div(ia_s2, ia_n, min_den=10.0) - m_dt * m_dt, 0.0)
        feats[f"burst_cv_{w}m"] = _as_f32(np.clip(_safe_div(np.sqrt(var_dt), m_dt, min_den=1e-3), 0.0, 25.0))

        pk1s = _rolling_extrema_at(agg_b["max_trades_1s"], dec_idx, w, mode="max")
        feats[f"peak_1s_intensity_{w}m"] = _as_f32(_safe_log_ratio(pk1s, np.maximum(ac_24_ps, 1e-3), clip=6.0))

        ami_s, _ = _rolling_sum_and_cnt_at(agg_b["amihud_sum"], dec_idx, w)
        ami_c, _ = _rolling_sum_and_cnt_at(agg_b["amihud_count"], dec_idx, w)
        feats[f"amihud_rel_{w}m"] = _as_f32(_safe_log_ratio(_safe_div(ami_s, ami_c, min_den=5.0), ami_24h, clip=5.0))

        sf_cov, _ = _rolling_sum_and_cnt_at(agg_b["signed_flow_cov"], dec_idx, w)
        sf_var, _ = _rolling_sum_and_cnt_at(agg_b["signed_flow_var"], dec_idx, w)
        lam = _safe_div(_safe_div(sf_cov, sf_var, min_den=1.0) * tq_24_pm, sig_1m_24h, min_den=SIGMA_FLOOR)
        feats[f"kyle_lambda_norm_{w}m"] = _as_f32(np.clip(lam, -15.0, 15.0))

        trv_sq, trv_c = _rolling_sum_and_cnt_at(agg_b["tick_rv_sq"], dec_idx, w)
        trv_1m = np.sqrt(np.maximum(_safe_div(trv_sq, trv_c.astype(np.float64)), 0.0))
        feats[f"tick_rv_ratio_{w}m"] = _as_f32(_safe_log_ratio(trv_1m, sig_1m_24h, clip=5.0))
    del agg_b, tq_24_pm, ac_24_pm, ac_24_ps, ami_24h, sig_1m_24h
    gc.collect()

    # Stage 3: Cross-Asset BTC & ETH 1m Klines
    _log("Stage 3/5: Loading BTC & ETH cross-asset klines_1m...")
    for cross_sym in ("BTC", "ETH"):
        p_low = cross_sym.lower()
        ckl = _load_1m_columns(
            hist_dir, "klines_1m", cross_sym, ("close", "volume_quote", "taker_buy_quote"),
            start_ms, n_slots, start_ym, end_ym,
        )
        c_close = ckl["close"]
        c_rv24 = compute_causal_rv_1m(c_close, RV_LOOKBACK_MIN, RV_MIN_VALID_RETURNS)[dec_idx]
        c_rv1h = compute_causal_rv_1m(c_close, 60, 54)[dec_idx]
        feats[f"{p_low}_rv_ratio_1h_24h"] = _as_f32(_safe_log_ratio(c_rv1h, c_rv24, clip=4.0))
        cv24_s, cv24_c = _rolling_sum_and_cnt_at(ckl["volume_quote"], dec_idx, 1440, min_valid_frac=0.90)
        cv24_pm = _safe_div(cv24_s, cv24_c.astype(np.float64))

        for w in LOOKBACK_WINDOWS_MIN:
            cz = np.clip(_safe_div(_causal_log_ret_at(c_close, dec_idx, w), c_rv24 * math.sqrt(float(w))), -15.0, 15.0)
            feats[f"{p_low}_ret_z_{w}m"] = _as_f32(cz)
            cv_s, cv_c = _rolling_sum_and_cnt_at(ckl["volume_quote"], dec_idx, w)
            cb_s, _ = _rolling_sum_and_cnt_at(ckl["taker_buy_quote"], dec_idx, w)
            feats[f"{p_low}_ofi_{w}m"] = _as_f32(np.clip(_safe_div(2.0 * cb_s - cv_s, cv_s), -1.0, 1.0))
            if w in (15, 60):
                feats[f"{p_low}_vol_rel_{w}m"] = _as_f32(
                    _safe_log_ratio(_safe_div(cv_s, cv_c.astype(np.float64)), cv24_pm, clip=5.0)
                )
        del ckl, c_close, c_rv24, c_rv1h
        gc.collect()

    feats["sol_minus_btc_ret_z_15m"] = _as_f32(feats["sol_ret_z_15m"] - feats["btc_ret_z_15m"])
    feats["sol_minus_btc_ret_z_60m"] = _as_f32(feats["sol_ret_z_60m"] - feats["btc_ret_z_60m"])

    # Stage 4: Funding Rate & 5m Metrics (OI, Top-Trader L/S)
    _log(f"Stage 4/5: Loading {symbol} funding_rate & metrics_5m...")
    fr = _load_sparse_latest(
        hist_dir, "funding_rate", symbol, "funding_time_ms", ("funding_rate",),
        dec_ts, start_ym, end_ym, end_ms, max_age_ms=24 * 3_600_000,
    )["funding_rate"]
    feats["sol_funding_bps"] = _as_f32(np.clip(1e4 * fr, -200.0, 200.0))

    m5 = _load_sparse_latest(
        hist_dir, "metrics_5m", symbol, "time_ms",
        ("sum_open_interest_value", "sum_toptrader_long_short_ratio"),
        dec_ts, start_ym, end_ym, end_ms, max_age_ms=15 * 60_000,
    )
    oi_v, top_ls = m5["sum_open_interest_value"], m5["sum_toptrader_long_short_ratio"]
    feats["sol_oi_chg_1h"] = _as_f32(_lagged_log_change(dec_ts, oi_v, lag_min=60, clip=2.0))
    feats["sol_oi_chg_4h"] = _as_f32(_lagged_log_change(dec_ts, oi_v, lag_min=240, clip=2.0))
    ls_ok = np.isfinite(top_ls) & (top_ls > _EPS)
    ls_log = np.full(n_dec, np.nan, dtype=np.float64)
    ls_log[ls_ok] = np.clip(np.log(top_ls[ls_ok]), -3.0, 3.0)
    feats["sol_top_ls_log"] = _as_f32(ls_log)

    # Stage 5: Live-Masked Book Depth (2023-01+ ONLY; frozen days -> NaN)
    _log(f"Stage 5/5: Loading live-masked {symbol} & BTC book_depth...")
    bd_sol = _extract_book_depth_symbol(hist_dir, symbol, dec_ts, end_ms, end_ym, coverage_report_path)
    b1, a1, b5, a5 = bd_sol["bid1"], bd_sol["ask1"], bd_sol["bid5"], bd_sol["ask5"]
    tot1, tot5 = b1 + a1, b5 + a5

    def _prior_24h_mean(vals: np.ndarray, min_pts: int = 200) -> np.ndarray:
        fin = np.isfinite(vals)
        cs_v = np.concatenate(([0.0], np.cumsum(np.where(fin, vals, 0.0))))
        cs_c = np.concatenate(([0], np.cumsum(fin.astype(np.int64))))
        left = np.searchsorted(dec_ts, dec_ts - 86_400_000, side="left")
        right = np.arange(n_dec, dtype=np.intp)
        cnt = cs_c[right] - cs_c[left]
        out_m = np.full(n_dec, np.nan, dtype=np.float64)
        ok = cnt >= min_pts
        out_m[ok] = (cs_v[right[ok]] - cs_v[left[ok]]) / cnt[ok]
        return out_m

    feats["depth_1pct_rel_24h"] = _as_f32(_safe_log_ratio(tot1, _prior_24h_mean(tot1), clip=4.0))
    feats["depth_5pct_rel_24h"] = _as_f32(_safe_log_ratio(tot5, _prior_24h_mean(tot5), clip=4.0))
    feats["depth_imb_1pct"] = _as_f32(np.clip(_safe_div(b1 - a1, tot1), -1.0, 1.0))
    feats["depth_imb_5pct"] = _as_f32(np.clip(_safe_div(b5 - a5, tot5), -1.0, 1.0))
    feats["depth_inner_ratio"] = _as_f32(np.clip(_safe_div(tot1, tot5), 0.0, 1.0))

    for w in LOOKBACK_WINDOWS_MIN:
        feats[f"bid_depth_chg_{w}m"] = _as_f32(_lagged_log_change(dec_ts, b1, lag_min=w, clip=4.0))
        feats[f"ask_depth_chg_{w}m"] = _as_f32(_lagged_log_change(dec_ts, a1, lag_min=w, clip=4.0))
        feats[f"tot_depth_chg_{w}m"] = _as_f32(_lagged_log_change(dec_ts, tot1, lag_min=w, clip=4.0))

    for w in (15, 30):
        for name, q_arr, dep_arr in (
            (f"buy_vs_ask1_{w}m", buy_q_cache[w], a1),
            (f"sell_vs_bid1_{w}m", sell_q_cache[w], b1),
        ):
            rat = _safe_div(q_arr, dep_arr)
            ok = np.isfinite(rat) & (rat >= 0.0)
            res = np.full(n_dec, np.nan, dtype=np.float64)
            res[ok] = np.clip(np.log1p(rat[ok]), 0.0, 8.0)
            feats[name] = _as_f32(res)

    bd_btc = _extract_book_depth_symbol(hist_dir, "BTC", dec_ts, end_ms, end_ym, coverage_report_path)
    btc_tot1 = bd_btc["bid1"] + bd_btc["ask1"]
    feats["btc_depth_imb_1pct"] = _as_f32(np.clip(_safe_div(bd_btc["bid1"] - bd_btc["ask1"], btc_tot1), -1.0, 1.0))
    feats["btc_tot_depth_chg_30m"] = _as_f32(_lagged_log_change(dec_ts, btc_tot1, lag_min=30, clip=4.0))

    del buy_q_cache, sell_q_cache
    gc.collect()
    elapsed = round(time.perf_counter() - t_all, 2)
    _log(
        f"Done: {len(feats)} features x {n_dec:,} rows "
        f"(SOL live book_depth slots: {int(np.count_nonzero(bd_sol['live'])):,})"
    )
    return Phase4FeatureFrame(
        open_time_ms=dec_ts,
        features=feats,
        depth_is_live=bd_sol["live"],
        btc_depth_is_live=bd_btc["live"],
        build_sec=elapsed,
    )