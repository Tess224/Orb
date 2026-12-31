"""Streaming, low-memory Binance Vision ZIP parsers for Phase 4 research.

Key disk-safety principles:
- Streams CSVs directly inside ``.zip`` archives without extracting uncompressed
  CSVs to disk.
- Aggregates ``aggTrades`` into rich, additive 1-minute microstructure Parquet
  bars (~60-90 KB/day instead of 20-150 MB/day raw ZIPs).
- Enforces a configurable free-disk safety floor (default 20 GB) before every
  download or write so the live V1 production stack is never endangered.
"""

from __future__ import annotations

import io
import os
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from orb.research.download_binance import KLINE_1M_SCHEMA, PRICE_KLINE_SCHEMA

AGGTRADE_1M_SCHEMA = pa.schema(
    [
        ("open_time_ms", pa.int64()),
        ("buy_base", pa.float64()),
        ("sell_base", pa.float64()),
        ("buy_quote", pa.float64()),
        ("sell_quote", pa.float64()),
        ("agg_trade_count", pa.int64()),
        ("buy_trade_count", pa.int64()),
        ("sell_trade_count", pa.int64()),
        ("raw_fill_count", pa.int64()),
        ("mid_buy_quote", pa.float64()),
        ("mid_sell_quote", pa.float64()),
        ("large_buy_quote", pa.float64()),
        ("large_sell_quote", pa.float64()),
        ("large_buy_count", pa.int64()),
        ("large_sell_count", pa.int64()),
        ("max_trade_quote", pa.float64()),
        ("sum_quote_sq", pa.float64()),
        ("max_buy_run", pa.int64()),
        ("max_sell_run", pa.int64()),
        ("sign_autocorr_num", pa.int64()),
        ("active_seconds", pa.int64()),
        ("max_trades_1s", pa.int64()),
        ("max_buy_quote_1s", pa.float64()),
        ("max_sell_quote_1s", pa.float64()),
        ("interarrival_count", pa.int64()),
        ("interarrival_sum_ms", pa.float64()),
        ("interarrival_sq_sum_ms", pa.float64()),
        ("first_price", pa.float64()),
        ("last_price", pa.float64()),
        ("high_price", pa.float64()),
        ("low_price", pa.float64()),
        ("vwap", pa.float64()),
        ("high_before_low", pa.int64()),
        ("tick_rv_sq", pa.float64()),
        ("signed_flow_cov", pa.float64()),
        ("signed_flow_var", pa.float64()),
        ("amihud_sum", pa.float64()),
        ("amihud_count", pa.int64()),
    ]
)

BOOK_DEPTH_SCHEMA = pa.schema(
    [
        ("time_ms", pa.int64()),
        ("bid_notional_1pct", pa.float64()),
        ("bid_notional_2pct", pa.float64()),
        ("bid_notional_3pct", pa.float64()),
        ("bid_notional_4pct", pa.float64()),
        ("bid_notional_5pct", pa.float64()),
        ("ask_notional_1pct", pa.float64()),
        ("ask_notional_2pct", pa.float64()),
        ("ask_notional_3pct", pa.float64()),
        ("ask_notional_4pct", pa.float64()),
        ("ask_notional_5pct", pa.float64()),
        ("bid_depth_1pct", pa.float64()),
        ("ask_depth_1pct", pa.float64()),
        ("bid_depth_5pct", pa.float64()),
        ("ask_depth_5pct", pa.float64()),
    ]
)

_DEPTH_PCT_TO_NOTIONAL_COL: dict[int, str] = {
    -1: "bid_notional_1pct",
    -2: "bid_notional_2pct",
    -3: "bid_notional_3pct",
    -4: "bid_notional_4pct",
    -5: "bid_notional_5pct",
    1: "ask_notional_1pct",
    2: "ask_notional_2pct",
    3: "ask_notional_3pct",
    4: "ask_notional_4pct",
    5: "ask_notional_5pct",
}

_DEPTH_PCT_TO_BASE_COL: dict[int, str] = {
    -1: "bid_depth_1pct",
    1: "ask_depth_1pct",
    -5: "bid_depth_5pct",
    5: "ask_depth_5pct",
}

_AGG_COL_NAMES = [
    "agg_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "transact_time",
    "is_buyer_maker",
]


def check_disk_headroom(path: Path, min_free_gb: float = 20.0) -> float:
    """Return free GB at ``path`` or raise RuntimeError if below ``min_free_gb``."""
    target = path
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    free_gb = usage.free / (1024.0**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Disk safety floor breached at {target}: {free_gb:.2f} GB free < {min_free_gb:.2f} GB required."
        )
    return round(free_gb, 2)


def write_parquet_atomic(table: pa.Table, out_path: Path) -> int:
    """Atomically write a Zstandard-compressed Parquet file and return size in bytes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp"
    pq.write_table(table, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)
    return out_path.stat().st_size


def _peek_zip_first_line(zf: zipfile.ZipFile, csv_name: str) -> str:
    with zf.open(csv_name, "r") as raw:
        first_bytes = raw.readline()
    return first_bytes.decode("utf-8", errors="ignore").strip()


def _first_csv_member(zf: zipfile.ZipFile) -> str:
    csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
    if not csv_names:
        raise ValueError("ZIP archive contains no .csv member")
    return csv_names[0]


def _normalize_ts_ms(ts: np.ndarray) -> np.ndarray:
    """Normalize integer timestamps to epoch milliseconds (guards against μs)."""
    if ts.size > 0 and int(ts[0]) > 10**14:
        return (ts // 1000).astype(np.int64)
    return ts.astype(np.int64, copy=False)


def _aggregate_minute_slice(
    minute_ms: int,
    agg_id: np.ndarray,
    ts: np.ndarray,
    px: np.ndarray,
    qty: np.ndarray,
    first_id: np.ndarray,
    last_id: np.ndarray,
    is_buyer_maker: np.ndarray,
    out_cols: dict[str, list[Any]],
) -> None:
    """Compute all 38 microstructure statistics for one complete 1-minute slice."""
    n = int(ts.size)
    if n == 0:
        return

    if n > 1 and bool(np.any(agg_id[1:] <= agg_id[:-1])):
        _, uniq_idx = np.unique(agg_id, return_index=True)
        uniq_idx.sort()
        agg_id = agg_id[uniq_idx]
        ts = ts[uniq_idx]
        px = px[uniq_idx]
        qty = qty[uniq_idx]
        first_id = first_id[uniq_idx]
        last_id = last_id[uniq_idx]
        is_buyer_maker = is_buyer_maker[uniq_idx]
        n = int(ts.size)

    if n > 1 and bool(np.any(ts[1:] < ts[:-1])):
        order = np.argsort(ts, kind="mergesort")
        agg_id = agg_id[order]
        ts = ts[order]
        px = px[order]
        qty = qty[order]
        first_id = first_id[order]
        last_id = last_id[order]
        is_buyer_maker = is_buyer_maker[order]

    quote = px * qty
    is_buy = ~is_buyer_maker
    is_sell = is_buyer_maker

    buy_base = float(qty[is_buy].sum())
    sell_base = float(qty[is_sell].sum())
    buy_quote = float(quote[is_buy].sum())
    sell_quote = float(quote[is_sell].sum())
    buy_cnt = int(np.count_nonzero(is_buy))
    sell_cnt = n - buy_cnt
    raw_fills = int(np.sum(np.maximum(last_id - first_id + 1, 1)))

    mid_mask = quote >= 10_000.0
    large_mask = quote >= 50_000.0
    mid_buy_q = float(quote[mid_mask & is_buy].sum())
    mid_sell_q = float(quote[mid_mask & is_sell].sum())
    lg_buy_mask = large_mask & is_buy
    lg_sell_mask = large_mask & is_sell
    lg_buy_q = float(quote[lg_buy_mask].sum())
    lg_sell_q = float(quote[lg_sell_mask].sum())
    lg_buy_cnt = int(np.count_nonzero(lg_buy_mask))
    lg_sell_cnt = int(np.count_nonzero(lg_sell_mask))

    max_q = float(quote.max())
    sum_q_sq = float(np.dot(quote, quote))

    # Order-flow sign runs and lag-1 autocorrelation numerator
    signs = np.where(is_buy, 1, -1).astype(np.int8)
    if n > 1:
        sign_ac_num = int(np.sum(signs[1:].astype(np.int32) * signs[:-1].astype(np.int32)))
        changes = np.flatnonzero(signs[1:] != signs[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [n]))
        lengths = ends - starts
        run_signs = signs[starts]
        buy_runs = lengths[run_signs == 1]
        sell_runs = lengths[run_signs == -1]
        max_buy_run = int(buy_runs.max()) if buy_runs.size else 0
        max_sell_run = int(sell_runs.max()) if sell_runs.size else 0

        dt = np.maximum((ts[1:] - ts[:-1]).astype(np.float64), 0.0)
        ia_cnt = n - 1
        ia_sum = float(dt.sum())
        ia_sq_sum = float(np.dot(dt, dt))
    else:
        sign_ac_num = 0
        max_buy_run = 1 if buy_cnt else 0
        max_sell_run = 1 if sell_cnt else 0
        ia_cnt = 0
        ia_sum = 0.0
        ia_sq_sum = 0.0

    # 1-second sub-minute buckets (0..59) for burstiness, 1s RV, and Kyle's Lambda
    sec = np.clip(((ts - minute_ms) // 1000).astype(np.intp), 0, 59)
    cnt_1s = np.bincount(sec, minlength=60)
    active_secs = int(np.count_nonzero(cnt_1s))
    max_trades_1s = int(cnt_1s.max())

    buy_q_1s = np.bincount(sec, weights=np.where(is_buy, quote, 0.0), minlength=60)
    sell_q_1s = np.bincount(sec, weights=np.where(is_sell, quote, 0.0), minlength=60)
    max_buy_q_1s = float(buy_q_1s.max())
    max_sell_q_1s = float(sell_q_1s.max())

    if n > 1:
        sec_changes = np.flatnonzero(sec[1:] != sec[:-1])
        last_idx = np.concatenate((sec_changes, [n - 1]))
    else:
        last_idx = np.array([0], dtype=np.intp)

    if last_idx.size >= 2:
        sec_px = px[last_idx]
        active_ids = sec[last_idx]
        pos_mask = (sec_px[:-1] > 0.0) & (sec_px[1:] > 0.0)
        if bool(np.any(pos_mask)):
            log_ret = np.log(sec_px[1:][pos_mask] / sec_px[:-1][pos_mask])
            step_ids = active_ids[1:][pos_mask]
            signed_flow = buy_q_1s[step_ids] - sell_q_1s[step_ids]
            tot_flow = buy_q_1s[step_ids] + sell_q_1s[step_ids]
            tick_rv_sq = float(np.dot(log_ret, log_ret))
            sf_cov = float(np.dot(log_ret, signed_flow))
            sf_var = float(np.dot(signed_flow, signed_flow))
            amihud_sum = float(np.sum(np.abs(log_ret) / np.maximum(tot_flow, 1.0)))
            amihud_cnt = int(log_ret.size)
        else:
            tick_rv_sq = sf_cov = sf_var = amihud_sum = 0.0
            amihud_cnt = 0
    else:
        tick_rv_sq = sf_cov = sf_var = amihud_sum = 0.0
        amihud_cnt = 0

    first_px = float(px[0])
    last_px = float(px[-1])
    hi_idx = int(np.argmax(px))
    lo_idx = int(np.argmin(px))
    hi_px = float(px[hi_idx])
    lo_px = float(px[lo_idx])
    hi_before_lo = 1 if hi_idx < lo_idx else (-1 if lo_idx < hi_idx else 0)
    tot_base = buy_base + sell_base
    vwap = (buy_quote + sell_quote) / tot_base if tot_base > 0.0 else last_px

    out_cols["open_time_ms"].append(minute_ms)
    out_cols["buy_base"].append(buy_base)
    out_cols["sell_base"].append(sell_base)
    out_cols["buy_quote"].append(buy_quote)
    out_cols["sell_quote"].append(sell_quote)
    out_cols["agg_trade_count"].append(n)
    out_cols["buy_trade_count"].append(buy_cnt)
    out_cols["sell_trade_count"].append(sell_cnt)
    out_cols["raw_fill_count"].append(raw_fills)
    out_cols["mid_buy_quote"].append(mid_buy_q)
    out_cols["mid_sell_quote"].append(mid_sell_q)
    out_cols["large_buy_quote"].append(lg_buy_q)
    out_cols["large_sell_quote"].append(lg_sell_q)
    out_cols["large_buy_count"].append(lg_buy_cnt)
    out_cols["large_sell_count"].append(lg_sell_cnt)
    out_cols["max_trade_quote"].append(max_q)
    out_cols["sum_quote_sq"].append(sum_q_sq)
    out_cols["max_buy_run"].append(max_buy_run)
    out_cols["max_sell_run"].append(max_sell_run)
    out_cols["sign_autocorr_num"].append(sign_ac_num)
    out_cols["active_seconds"].append(active_secs)
    out_cols["max_trades_1s"].append(max_trades_1s)
    out_cols["max_buy_quote_1s"].append(max_buy_q_1s)
    out_cols["max_sell_quote_1s"].append(max_sell_q_1s)
    out_cols["interarrival_count"].append(ia_cnt)
    out_cols["interarrival_sum_ms"].append(ia_sum)
    out_cols["interarrival_sq_sum_ms"].append(ia_sq_sum)
    out_cols["first_price"].append(first_px)
    out_cols["last_price"].append(last_px)
    out_cols["high_price"].append(hi_px)
    out_cols["low_price"].append(lo_px)
    out_cols["vwap"].append(vwap)
    out_cols["high_before_low"].append(hi_before_lo)
    out_cols["tick_rv_sq"].append(tick_rv_sq)
    out_cols["signed_flow_cov"].append(sf_cov)
    out_cols["signed_flow_var"].append(sf_var)
    out_cols["amihud_sum"].append(amihud_sum)
    out_cols["amihud_count"].append(amihud_cnt)


def _coalesce_duplicate_aggtrade_minutes(table: pa.Table) -> pa.Table:
    """Merge duplicate ``open_time_ms`` rows if an out-of-order chunk split a minute."""
    if table.num_rows <= 1:
        return table
    ts = table["open_time_ms"].to_numpy(zero_copy_only=False)
    if not bool(np.any(ts[1:] == ts[:-1])):
        return table

    df = table.to_pandas()
    sum_cols = {
        "buy_base", "sell_base", "buy_quote", "sell_quote",
        "agg_trade_count", "buy_trade_count", "sell_trade_count", "raw_fill_count",
        "mid_buy_quote", "mid_sell_quote", "large_buy_quote", "large_sell_quote",
        "large_buy_count", "large_sell_count", "sum_quote_sq", "sign_autocorr_num",
        "active_seconds", "interarrival_count", "interarrival_sum_ms",
        "interarrival_sq_sum_ms", "tick_rv_sq", "signed_flow_cov",
        "signed_flow_var", "amihud_sum", "amihud_count",
    }
    max_cols = {
        "max_trade_quote", "max_buy_run", "max_sell_run",
        "max_trades_1s", "max_buy_quote_1s", "max_sell_quote_1s", "high_price",
    }
    agg_spec: dict[str, str] = {}
    for field in AGGTRADE_1M_SCHEMA:
        c = field.name
        if c == "open_time_ms":
            continue
        if c in sum_cols:
            agg_spec[c] = "sum"
        elif c in max_cols:
            agg_spec[c] = "max"
        elif c == "low_price":
            agg_spec[c] = "min"
        elif c in ("first_price", "high_before_low"):
            agg_spec[c] = "first"
        else:
            agg_spec[c] = "last"

    grouped = df.groupby("open_time_ms", sort=True, as_index=False).agg(agg_spec)
    grouped["active_seconds"] = grouped["active_seconds"].clip(upper=60)
    tot_base = grouped["buy_base"] + grouped["sell_base"]
    tot_quote = grouped["buy_quote"] + grouped["sell_quote"]
    grouped["vwap"] = np.where(tot_base > 0.0, tot_quote / tot_base, grouped["last_price"])
    return pa.Table.from_pandas(grouped[AGGTRADE_1M_SCHEMA.names], schema=AGGTRADE_1M_SCHEMA, preserve_index=False)


def _process_chunk_minutes(
    agg_id: np.ndarray,
    ts: np.ndarray,
    px: np.ndarray,
    qty: np.ndarray,
    first_id: np.ndarray,
    last_id: np.ndarray,
    is_buyer_maker: np.ndarray,
    out_cols: dict[str, list[Any]],
    flush_last: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Aggregate complete minutes in a chunk; optionally carry trailing minute."""
    if ts.size == 0:
        return None

    mins = (ts // 60_000) * 60_000
    if ts.size > 1 and bool(np.any(mins[1:] < mins[:-1])):
        order = np.argsort(ts, kind="mergesort")
        agg_id = agg_id[order]
        ts, px, qty = ts[order], px[order], qty[order]
        first_id, last_id = first_id[order], last_id[order]
        is_buyer_maker = is_buyer_maker[order]
        mins = (ts // 60_000) * 60_000

    boundaries = np.flatnonzero(mins[1:] != mins[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [ts.size]))

    stop_groups = len(starts) if flush_last else len(starts) - 1
    for g in range(stop_groups):
        s, e = int(starts[g]), int(ends[g])
        _aggregate_minute_slice(
            int(mins[s]),
            agg_id[s:e],
            ts[s:e],
            px[s:e],
            qty[s:e],
            first_id[s:e],
            last_id[s:e],
            is_buyer_maker[s:e],
            out_cols,
        )

    if flush_last:
        return None
    s_last = int(starts[-1])
    return (
        agg_id[s_last:].copy(),
        ts[s_last:].copy(),
        px[s_last:].copy(),
        qty[s_last:].copy(),
        first_id[s_last:].copy(),
        last_id[s_last:].copy(),
        is_buyer_maker[s_last:].copy(),
    )


def aggregate_aggtrades_zip_to_1m(
    zip_path: Path,
    chunk_rows: int = 500_000,
) -> tuple[pa.Table, dict[str, Any]]:
    """Stream a Binance Futures ``aggTrades`` ZIP into 1-minute microstructure bars."""
    t0 = time.perf_counter()
    out_cols: dict[str, list[Any]] = {field.name: [] for field in AGGTRADE_1M_SCHEMA}
    raw_rows = 0
    carry: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = _first_csv_member(zf)
        first_line = _peek_zip_first_line(zf, csv_name)
        first_token = first_line.split(",", 1)[0].strip() if first_line else ""
        has_header = bool(first_token) and not first_token.isdigit()

        with zf.open(csv_name, "r") as raw_stream:
            text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8", errors="ignore")
            reader = pd.read_csv(
                text_stream,
                names=_AGG_COL_NAMES,
                header=0 if has_header else None,
                dtype={
                    "agg_trade_id": "int64",
                    "price": "float64",
                    "quantity": "float64",
                    "first_trade_id": "int64",
                    "last_trade_id": "int64",
                    "transact_time": "int64",
                    "is_buyer_maker": "object",
                },
                chunksize=chunk_rows,
            )
            for chunk in reader:
                if chunk.empty:
                    continue
                raw_rows += len(chunk)
                agg_id = chunk["agg_trade_id"].to_numpy(dtype=np.int64, copy=False)
                ts = _normalize_ts_ms(chunk["transact_time"].to_numpy(dtype=np.int64, copy=False))
                px = chunk["price"].to_numpy(dtype=np.float64, copy=False)
                qty = chunk["quantity"].to_numpy(dtype=np.float64, copy=False)
                first_id = chunk["first_trade_id"].to_numpy(dtype=np.int64, copy=False)
                last_id = chunk["last_trade_id"].to_numpy(dtype=np.int64, copy=False)
                maker_raw = chunk["is_buyer_maker"]
                if maker_raw.dtype == bool:
                    ibm = maker_raw.to_numpy(dtype=bool, copy=False)
                else:
                    ibm = (
                        maker_raw.astype(str)
                        .str.strip()
                        .str.lower()
                        .isin(("true", "1"))
                        .to_numpy(dtype=bool)
                    )

                if carry is not None:
                    agg_id = np.concatenate((carry[0], agg_id))
                    ts = np.concatenate((carry[1], ts))
                    px = np.concatenate((carry[2], px))
                    qty = np.concatenate((carry[3], qty))
                    first_id = np.concatenate((carry[4], first_id))
                    last_id = np.concatenate((carry[5], last_id))
                    ibm = np.concatenate((carry[6], ibm))

                carry = _process_chunk_minutes(
                    agg_id, ts, px, qty, first_id, last_id, ibm, out_cols, flush_last=False
                )

    if carry is not None:
        _process_chunk_minutes(*carry, out_cols, flush_last=True)

    table = pa.table(out_cols, schema=AGGTRADE_1M_SCHEMA)
    if table.num_rows > 1:
        table = table.sort_by([("open_time_ms", "ascending")])
        table = _coalesce_duplicate_aggtrade_minutes(table)

    elapsed = time.perf_counter() - t0
    stats = {
        "raw_rows": raw_rows,
        "output_minutes": table.num_rows,
        "has_header": has_header,
        "first_line_sample": first_line[:120],
        "parse_sec": round(elapsed, 3),
        "rows_per_sec": round(raw_rows / elapsed, 1) if elapsed > 0.0 else 0.0,
    }
    return table, stats


def parse_book_depth_zip(zip_path: Path) -> tuple[pa.Table, dict[str, Any]]:
    """Stream a Binance Futures ``bookDepth`` daily ZIP into wide snapshot Parquet."""
    t0 = time.perf_counter()
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = _first_csv_member(zf)
        first_line = _peek_zip_first_line(zf, csv_name)
        has_header = first_line.lower().startswith("timestamp")

        with zf.open(csv_name, "r") as raw_stream:
            df = pd.read_csv(
                raw_stream,
                names=["timestamp", "percentage", "depth", "notional"],
                header=0 if has_header else None,
            )

    raw_rows = len(df)
    if df.empty:
        empty = pa.table({f.name: [] for f in BOOK_DEPTH_SCHEMA}, schema=BOOK_DEPTH_SCHEMA)
        return empty, {
            "raw_rows": 0,
            "output_snapshots": 0,
            "has_header": has_header,
            "first_line_sample": first_line[:120],
            "parse_sec": round(time.perf_counter() - t0, 3),
        }

    dt_utc = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    valid = dt_utc.notna()
    df = df.loc[valid].copy()
    dt_utc = dt_utc.loc[valid]
    time_ms = ((dt_utc - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1)).astype(
        np.int64
    )
    df["time_ms"] = time_ms.to_numpy(dtype=np.int64)
    df["pct_int"] = np.rint(pd.to_numeric(df["percentage"], errors="coerce")).astype("Int64")
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
    df["notional"] = pd.to_numeric(df["notional"], errors="coerce")
    df = df.dropna(subset=["pct_int"])

    # Keep last if duplicate (time_ms, pct_int) exists
    df = df.drop_duplicates(subset=["time_ms", "pct_int"], keep="last")
    unique_times = np.sort(df["time_ms"].unique())
    idx_map = pd.Index(unique_times)

    cols: dict[str, Any] = {"time_ms": unique_times}
    for field in BOOK_DEPTH_SCHEMA:
        if field.name != "time_ms":
            cols[field.name] = np.full(len(unique_times), np.nan, dtype=np.float64)

    for pct_val, grp in df.groupby("pct_int", sort=False):
        pct_i = int(pct_val)
        pos = idx_map.get_indexer(grp["time_ms"].to_numpy(dtype=np.int64))
        if pct_i in _DEPTH_PCT_TO_NOTIONAL_COL:
            cols[_DEPTH_PCT_TO_NOTIONAL_COL[pct_i]][pos] = grp["notional"].to_numpy(dtype=np.float64)
        if pct_i in _DEPTH_PCT_TO_BASE_COL:
            cols[_DEPTH_PCT_TO_BASE_COL[pct_i]][pos] = grp["depth"].to_numpy(dtype=np.float64)

    table = pa.table(cols, schema=BOOK_DEPTH_SCHEMA)
    elapsed = time.perf_counter() - t0
    stats = {
        "raw_rows": raw_rows,
        "output_snapshots": table.num_rows,
        "has_header": has_header,
        "first_line_sample": first_line[:120],
        "pct_bands_seen": sorted(int(x) for x in df["pct_int"].unique()),
        "parse_sec": round(elapsed, 3),
    }
    return table, stats


def parse_kline_1m_zip(zip_path: Path) -> tuple[pa.Table, dict[str, Any]]:
    """Parse a Binance Futures 1m ``klines`` ZIP into ``KLINE_1M_SCHEMA``."""
    t0 = time.perf_counter()
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = _first_csv_member(zf)
        first_line = _peek_zip_first_line(zf, csv_name)
        first_tok = first_line.split(",", 1)[0].strip() if first_line else ""
        has_header = bool(first_tok) and not first_tok.isdigit()
        with zf.open(csv_name, "r") as raw_stream:
            df = pd.read_csv(raw_stream, header=0 if has_header else None)

    if df.empty or df.shape[1] < 11:
        empty = pa.table({f.name: [] for f in KLINE_1M_SCHEMA}, schema=KLINE_1M_SCHEMA)
        return empty, {"raw_rows": 0, "has_header": has_header, "parse_sec": round(time.perf_counter() - t0, 3)}

    ts = _normalize_ts_ms(pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=np.int64))
    df = df.iloc[: len(ts)].copy()
    tbl = pa.table(
        {
            "open_time_ms": ts,
            "open": pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=np.float64),
            "high": pd.to_numeric(df.iloc[:, 2], errors="coerce").to_numpy(dtype=np.float64),
            "low": pd.to_numeric(df.iloc[:, 3], errors="coerce").to_numpy(dtype=np.float64),
            "close": pd.to_numeric(df.iloc[:, 4], errors="coerce").to_numpy(dtype=np.float64),
            "volume_base": pd.to_numeric(df.iloc[:, 5], errors="coerce").to_numpy(dtype=np.float64),
            "volume_quote": pd.to_numeric(df.iloc[:, 7], errors="coerce").to_numpy(dtype=np.float64),
            "trade_count": pd.to_numeric(df.iloc[:, 8], errors="coerce").fillna(0).to_numpy(dtype=np.int64),
            "taker_buy_base": pd.to_numeric(df.iloc[:, 9], errors="coerce").to_numpy(dtype=np.float64),
            "taker_buy_quote": pd.to_numeric(df.iloc[:, 10], errors="coerce").to_numpy(dtype=np.float64),
        },
        schema=KLINE_1M_SCHEMA,
    )
    if tbl.num_rows > 1:
        tbl = tbl.sort_by([("open_time_ms", "ascending")])
    return tbl, {
        "raw_rows": tbl.num_rows,
        "has_header": has_header,
        "first_line_sample": first_line[:120],
        "parse_sec": round(time.perf_counter() - t0, 3),
    }


def parse_price_kline_1m_zip(zip_path: Path) -> tuple[pa.Table, dict[str, Any]]:
    """Parse a Binance Futures mark/index/premiumIndex 1m ZIP into ``PRICE_KLINE_SCHEMA``."""
    t0 = time.perf_counter()
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_name = _first_csv_member(zf)
        first_line = _peek_zip_first_line(zf, csv_name)
        first_tok = first_line.split(",", 1)[0].strip() if first_line else ""
        has_header = bool(first_tok) and not first_tok.isdigit()
        with zf.open(csv_name, "r") as raw_stream:
            df = pd.read_csv(raw_stream, header=0 if has_header else None)

    if df.empty or df.shape[1] < 5:
        empty = pa.table({f.name: [] for f in PRICE_KLINE_SCHEMA}, schema=PRICE_KLINE_SCHEMA)
        return empty, {"raw_rows": 0, "has_header": has_header, "parse_sec": round(time.perf_counter() - t0, 3)}

    ts = _normalize_ts_ms(pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna().to_numpy(dtype=np.int64))
    df = df.iloc[: len(ts)].copy()
    tbl = pa.table(
        {
            "open_time_ms": ts,
            "open": pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=np.float64),
            "high": pd.to_numeric(df.iloc[:, 2], errors="coerce").to_numpy(dtype=np.float64),
            "low": pd.to_numeric(df.iloc[:, 3], errors="coerce").to_numpy(dtype=np.float64),
            "close": pd.to_numeric(df.iloc[:, 4], errors="coerce").to_numpy(dtype=np.float64),
        },
        schema=PRICE_KLINE_SCHEMA,
    )
    if tbl.num_rows > 1:
        tbl = tbl.sort_by([("open_time_ms", "ascending")])
    return tbl, {
        "raw_rows": tbl.num_rows,
        "has_header": has_header,
        "first_line_sample": first_line[:120],
        "parse_sec": round(time.perf_counter() - t0, 3),
    }


def cross_check_aggtrades_vs_klines(
    agg_table: pa.Table,
    kline_table: pa.Table,
) -> dict[str, Any]:
    """Verify aggTrades buy/sell sums match klines_1m total & taker-buy volume."""
    agg_df = agg_table.select(["open_time_ms", "buy_base", "sell_base", "buy_quote", "sell_quote"]).to_pandas()
    kl_df = kline_table.select(["open_time_ms", "volume_base", "taker_buy_base", "volume_quote", "taker_buy_quote"]).to_pandas()
    merged = kl_df.merge(agg_df, on="open_time_ms", how="inner")
    if merged.empty:
        return {"matched_minutes": 0, "total_vol_ratio_pct": None, "taker_buy_ratio_pct": None}

    agg_tot_base = (merged["buy_base"] + merged["sell_base"]).to_numpy(dtype=np.float64)
    kl_tot_base = merged["volume_base"].to_numpy(dtype=np.float64)
    agg_buy_base = merged["buy_base"].to_numpy(dtype=np.float64)
    kl_buy_base = merged["taker_buy_base"].to_numpy(dtype=np.float64)

    tot_ratio = 100.0 * float(agg_tot_base.sum()) / max(float(kl_tot_base.sum()), 1e-12)
    buy_ratio = 100.0 * float(agg_buy_base.sum()) / max(float(kl_buy_base.sum()), 1e-12)

    active = kl_tot_base > 0.0
    rel_diff_tot = np.abs(agg_tot_base[active] - kl_tot_base[active]) / kl_tot_base[active]
    active_buy = kl_buy_base > 0.0
    rel_diff_buy = np.abs(agg_buy_base[active_buy] - kl_buy_base[active_buy]) / kl_buy_base[active_buy]

    return {
        "matched_minutes": int(len(merged)),
        "kline_minutes": int(len(kl_df)),
        "agg_minutes": int(len(agg_df)),
        "total_vol_ratio_pct": round(tot_ratio, 4),
        "taker_buy_ratio_pct": round(buy_ratio, 4),
        "median_min_tot_rel_err_pct": round(100.0 * float(np.median(rel_diff_tot)), 4) if rel_diff_tot.size else None,
        "median_min_buy_rel_err_pct": round(100.0 * float(np.median(rel_diff_buy)), 4) if rel_diff_buy.size else None,
    }