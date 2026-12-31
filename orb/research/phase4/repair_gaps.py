"""Surgical repair for Step 4 Binance Vision monthly archive defects.

Fixes two specific archive bugs discovered during the Step 4 audit:
1. Missing whole UTC days inside Binance Vision monthly 1m kline/mark/index/premium
   ZIPs (e.g., SOL 2022-02-26..28 & 2022-04-01..02) — backfills missing days from
   Binance Vision daily ZIPs with automatic Binance Futures public REST fallback.
2. Corrupted or chunk-split SOL ``aggtrades_1m`` months (e.g., 2022-09 2x/4x duplicate
   trades and 2023-11/12 out-of-order chunk splits) — rebuilds ONLY flagged months
   from daily ZIPs with exact ``agg_trade_id`` deduplication.

Re-runs the Development coverage audit at the end to confirm clean results.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.repair_gaps
"""

from __future__ import annotations

import argparse
import asyncio
import socket
import tempfile
from calendar import monthrange
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from orb.core.config import get_settings
from orb.research.download_binance import KLINE_1M_SCHEMA, PRICE_KLINE_SCHEMA
from orb.research.phase4.build_dataset import (
    SYM_TO_BINANCE,
    VISION_BASE,
    _download_zip,
    concat_dedup_tables,
    iter_month_dates,
    iter_year_months,
)
from orb.research.phase4.coverage_audit import (
    DEV_END_YM,
    DEV_SOL_START_MS,
    audit_aggtrades_vs_klines_full,
    format_coverage_report,
    list_monthly_parquets,
    run_dev_coverage_audit,
    save_coverage_report,
)
from orb.research.phase4.historical_parsers import (
    AGGTRADE_1M_SCHEMA,
    aggregate_aggtrades_zip_to_1m,
    check_disk_headroom,
    parse_kline_1m_zip,
    parse_price_kline_1m_zip,
    write_parquet_atomic,
)

# (dataset_dir, vision_type, rest_path, rest_sym_param, schema, parser, is_full_kline)
KLINE_DATASET_SPECS: tuple[tuple[str, str, str, str, pa.Schema, Any, bool], ...] = (
    ("klines_1m", "klines", "/fapi/v1/klines", "symbol", KLINE_1M_SCHEMA, parse_kline_1m_zip, True),
    ("mark_klines_1m", "markPriceKlines", "/fapi/v1/markPriceKlines", "symbol", PRICE_KLINE_SCHEMA, parse_price_kline_1m_zip, False),
    ("index_klines_1m", "indexPriceKlines", "/fapi/v1/indexPriceKlines", "pair", PRICE_KLINE_SCHEMA, parse_price_kline_1m_zip, False),
    ("premium_index_1m", "premiumIndexKlines", "/fapi/v1/premiumIndexKlines", "symbol", PRICE_KLINE_SCHEMA, parse_price_kline_1m_zip, False),
)


def find_incomplete_days_in_month(
    parquet_path: Path,
    ym: str,
    min_start_ms: int = DEV_SOL_START_MS,
    min_rows_per_day: int = 1400,
) -> list[date]:
    """Return UTC dates in ``ym`` that have fewer than ``min_rows_per_day`` 1m bars."""
    y, m = map(int, ym.split("-"))
    all_days = [date(y, m, d) for d in range(1, monthrange(y, m)[1] + 1)]
    eligible = [
        d for d in all_days
        if int(datetime(d.year, d.month, d.day, 23, 59, tzinfo=timezone.utc).timestamp() * 1000) >= min_start_ms
    ]
    if not parquet_path.exists():
        return eligible

    tbl = pq.read_table(parquet_path, columns=["open_time_ms"])
    if tbl.num_rows == 0:
        return eligible

    ts = np.unique(tbl["open_time_ms"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False))
    day_epochs = ts // 86_400_000
    uniq_days, counts = np.unique(day_epochs, return_counts=True)
    count_map = {int(de): int(c) for de, c in zip(uniq_days, counts)}

    incomplete: list[date] = []
    for d in eligible:
        # On SOL onboard day (2020-09-14 07:00 UTC), only 1,020 minutes exist
        day_start_ms = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp() * 1000)
        expected_min = (
            min_rows_per_day
            if day_start_ms >= min_start_ms
            else max(int((day_start_ms + 86_400_000 - min_start_ms) // 60_000) - 40, 1)
        )
        de = day_start_ms // 86_400_000
        if count_map.get(de, 0) < expected_min:
            incomplete.append(d)
    return incomplete


def parse_rest_klines_json(rows: list[list[Any]], is_full_kline: bool) -> pa.Table:
    """Convert Binance Futures REST klines JSON rows into Arrow table."""
    schema = KLINE_1M_SCHEMA if is_full_kline else PRICE_KLINE_SCHEMA
    if not rows:
        return pa.table({f.name: [] for f in schema}, schema=schema)

    if is_full_kline:
        return pa.table(
            {
                "open_time_ms": [int(r[0]) for r in rows],
                "open": [float(r[1]) for r in rows],
                "high": [float(r[2]) for r in rows],
                "low": [float(r[3]) for r in rows],
                "close": [float(r[4]) for r in rows],
                "volume_base": [float(r[5]) for r in rows],
                "volume_quote": [float(r[7]) for r in rows],
                "trade_count": [int(r[8]) for r in rows],
                "taker_buy_base": [float(r[9]) for r in rows],
                "taker_buy_quote": [float(r[10]) for r in rows],
            },
            schema=KLINE_1M_SCHEMA,
        )
    return pa.table(
        {
            "open_time_ms": [int(r[0]) for r in rows],
            "open": [float(r[1]) for r in rows],
            "high": [float(r[2]) for r in rows],
            "low": [float(r[3]) for r in rows],
            "close": [float(r[4]) for r in rows],
        },
        schema=PRICE_KLINE_SCHEMA,
    )


async def _fetch_day_via_rest(
    session: aiohttp.ClientSession,
    rest_base: str,
    rest_path: str,
    param_key: str,
    bsym: str,
    day: date,
    is_full_kline: bool,
) -> pa.Table:
    start_ms = int(datetime(day.year, day.month, day.day, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = start_ms + 86_400_000 - 1
    url = f"{rest_base.rstrip('/')}{rest_path}"
    params = {
        param_key: bsym,
        "interval": "1m",
        "startTime": str(start_ms),
        "endTime": str(end_ms),
        "limit": "1500",
    }
    for attempt in range(3):
        try:
            async with session.get(url, params=params) as resp:
                resp.raise_for_status()
                rows = await resp.json()
            await asyncio.sleep(0.15)
            return parse_rest_klines_json(rows if isinstance(rows, list) else [], is_full_kline)
        except Exception:
            if attempt == 2:
                return parse_rest_klines_json([], is_full_kline)
            await asyncio.sleep(1.5 * (attempt + 1))
    return parse_rest_klines_json([], is_full_kline)


def find_flagged_aggtrade_months(
    hist_dir: Path,
    symbol: str = "SOL",
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
) -> list[str]:
    """Identify SOL ``aggtrades_1m`` months with dupes, >0.5% volume drift, or >60 missing mins."""
    cc = audit_aggtrades_vs_klines_full(hist_dir, symbol=symbol, start_ym=start_ym, end_ym=end_ym)
    flagged = {str(item["month"]) for item in cc.get("flagged_months", []) if "month" in item}

    ag_map = {p.stem: p for p in list_monthly_parquets(hist_dir, "aggtrades_1m", symbol, start_ym, end_ym)}
    kl_map = {p.stem: p for p in list_monthly_parquets(hist_dir, "klines_1m", symbol, start_ym, end_ym)}
    for ym, ag_path in ag_map.items():
        ts = pq.read_table(ag_path, columns=["open_time_ms"])["open_time_ms"].to_numpy(zero_copy_only=False)
        uniq = int(np.unique(ts).size)
        if uniq < len(ts):
            flagged.add(ym)
        elif ym in kl_map:
            kl_uniq = int(
                np.unique(
                    pq.read_table(kl_map[ym], columns=["open_time_ms"])["open_time_ms"].to_numpy(zero_copy_only=False)
                ).size
            )
            if (kl_uniq - uniq) > 60:
                flagged.add(ym)
    return sorted(flagged)


async def run_repair(
    data_dir: Path,
    rest_base: str = "https://fapi.binance.com",
    symbols: tuple[str, ...] = ("SOL", "BTC", "ETH"),
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    min_free_gb: float = 20.0,
) -> None:
    """Repair incomplete kline-family days and rebuild flagged SOL aggTrades months."""
    hist_dir = data_dir / "historical" / "binance"
    sem = asyncio.Semaphore(6)
    connector = aiohttp.TCPConnector(family=socket.AF_INET, limit=10)
    timeout = aiohttp.ClientTimeout(total=300)
    yms = iter_year_months(start_ym, end_ym)

    with tempfile.TemporaryDirectory(prefix="orb_p4_rep_") as tmp_s:
        tmp_dir = Path(tmp_s)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            # 1. Repair missing UTC days in 1m kline-family datasets
            print("=== REPAIR 1: BACKFILLING MISSING 1M KLINE / MARK / INDEX / PREMIUM DAYS ===", flush=True)
            for sym in symbols:
                bsym = SYM_TO_BINANCE[sym]
                for ds_dir, v_type, rest_path, param_key, schema, parser, is_full in KLINE_DATASET_SPECS:
                    fixed_days = 0
                    for ym in yms:
                        pq_path = hist_dir / ds_dir / f"symbol={sym}" / f"{ym}.parquet"
                        bad_days = find_incomplete_days_in_month(pq_path, ym, min_start_ms=DEV_SOL_START_MS)
                        if not bad_days:
                            continue

                        check_disk_headroom(hist_dir, min_free_gb=min_free_gb)
                        add_tables: list[pa.Table] = []
                        if pq_path.exists():
                            add_tables.append(pq.read_table(pq_path))

                        for d in bad_days:
                            url = f"{VISION_BASE}/daily/{v_type}/{bsym}/1m/{bsym}-1m-{d.isoformat()}.zip"
                            zp, _ = await _download_zip(session, sem, url, tmp_dir)
                            day_tbl: pa.Table | None = None
                            if zp is not None:
                                try:
                                    day_tbl, _ = await asyncio.to_thread(parser, zp)
                                finally:
                                    zp.unlink(missing_ok=True)
                            if day_tbl is None or day_tbl.num_rows < 1400:
                                rest_tbl = await _fetch_day_via_rest(
                                    session, rest_base, rest_path, param_key, bsym, d, is_full
                                )
                                if rest_tbl.num_rows > (day_tbl.num_rows if day_tbl is not None else 0):
                                    day_tbl = rest_tbl
                            if day_tbl is not None and day_tbl.num_rows > 0:
                                add_tables.append(day_tbl)
                                fixed_days += 1

                        if len(add_tables) > (1 if pq_path.exists() else 0):
                            merged = concat_dedup_tables(add_tables, schema, "open_time_ms")
                            write_parquet_atomic(merged, pq_path)
                    if fixed_days > 0:
                        print(f"  [repaired] {sym:<4} {ds_dir:<17}: backfilled {fixed_days} missing day(s)", flush=True)

            # 2. Rebuild flagged SOL aggtrades_1m months from daily ZIPs (with exact agg_trade_id dedup)
            flagged_yms = find_flagged_aggtrade_months(hist_dir, symbol="SOL", start_ym=start_ym, end_ym=end_ym)
            print(f"\n=== REPAIR 2: REBUILDING FLAGGED SOL AGGTRADES MONTHS: {flagged_yms} ===", flush=True)
            for ym in flagged_yms:
                check_disk_headroom(hist_dir, min_free_gb=min_free_gb)
                day_tables: list[pa.Table] = []
                for d in iter_month_dates(ym):
                    url = f"{VISION_BASE}/daily/aggTrades/SOLUSDT/SOLUSDT-aggTrades-{d.isoformat()}.zip"
                    zp, _ = await _download_zip(session, sem, url, tmp_dir)
                    if zp is None:
                        continue
                    try:
                        # Process whole day in one chunk -> exact agg_trade_id dedup + zero split minutes
                        tbl, _ = await asyncio.to_thread(aggregate_aggtrades_zip_to_1m, zp, 5_000_000)
                        if tbl.num_rows > 0:
                            day_tables.append(tbl)
                    finally:
                        zp.unlink(missing_ok=True)
                merged = concat_dedup_tables(day_tables, AGGTRADE_1M_SCHEMA, "open_time_ms")
                if merged.num_rows > 0:
                    out_p = hist_dir / "aggtrades_1m" / "symbol=SOL" / f"{ym}.parquet"
                    pq_b = write_parquet_atomic(merged, out_p)
                    print(
                        f"  [rebuilt] SOL aggtrades_1m {ym}: {len(day_tables)} day(s) -> "
                        f"{merged.num_rows:,} unique mins ({pq_b / (1024**2):.2f} MB)",
                        flush=True,
                    )


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Surgical repair for Phase 4 Step 4 archive gaps/dupes.")
    parser.add_argument("--start-ym", default="2020-09")
    parser.add_argument("--end-ym", default=DEV_END_YM)
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument(
        "--report-out",
        type=Path,
        default=settings.orb_data_dir / "research" / "phase4" / "coverage_report.json",
    )
    args = parser.parse_args(argv)

    asyncio.run(
        run_repair(
            data_dir=settings.orb_data_dir,
            rest_base=settings.binance_futures_rest_url,
            start_ym=args.start_ym,
            end_ym=args.end_ym,
            min_free_gb=args.min_free_gb,
        )
    )
    report = run_dev_coverage_audit(data_dir=settings.orb_data_dir, end_ym=args.end_ym)
    print("\n" + format_coverage_report(report))
    save_coverage_report(report, args.report_out)
    print(f"\nUpdated coverage report -> {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())