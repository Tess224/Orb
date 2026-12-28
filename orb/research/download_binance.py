"""Resumable Binance Futures historical data downloader for Track A research.

Downloads public Binance Vision archives (non-commercial research only, per
docs/v1_spec.md) into Zstandard-compressed Parquet files under:
    <ORB_DATA_DIR>/historical/binance/<dataset>/symbol=<SYM>/

Run on AWS Lightsail:
    sudo docker compose run --rm --no-deps recorder python -m orb.research.download_binance
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import io
import logging
import os
import zipfile
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from orb.core.assets import get_asset
from orb.core.config import get_settings

logger = logging.getLogger(__name__)

VISION_BASE = "https://data.binance.vision/data/futures/um"

# ----------------------------------------------------------------------
# Fixed PyArrow Schemas
# ----------------------------------------------------------------------

KLINE_1M_SCHEMA = pa.schema(
    [
        ("open_time_ms", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume_base", pa.float64()),
        ("volume_quote", pa.float64()),
        ("trade_count", pa.int64()),
        ("taker_buy_base", pa.float64()),
        ("taker_buy_quote", pa.float64()),
    ]
)

PRICE_KLINE_SCHEMA = pa.schema(
    [
        ("open_time_ms", pa.int64()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
    ]
)

FUNDING_SCHEMA = pa.schema(
    [
        ("funding_time_ms", pa.int64()),
        ("funding_interval_hours", pa.int64()),
        ("funding_rate", pa.float64()),
    ]
)

METRICS_5M_SCHEMA = pa.schema(
    [
        ("time_ms", pa.int64()),
        ("sum_open_interest", pa.float64()),
        ("sum_open_interest_value", pa.float64()),
        ("count_toptrader_long_short_ratio", pa.float64()),
        ("sum_toptrader_long_short_ratio", pa.float64()),
        ("count_long_short_ratio", pa.float64()),
        ("sum_taker_long_short_vol_ratio", pa.float64()),
    ]
)


# ----------------------------------------------------------------------
# Date Range Helpers & Pure CSV Parsers (Unit-Tested Without Network)
# ----------------------------------------------------------------------


def split_months_and_trailing_days(
    start_date: date,
    end_date: date,
) -> tuple[list[tuple[int, int]], list[date]]:
    """Use monthly zips for complete months, daily zips for a partial final month."""
    months: list[tuple[int, int]] = []
    days: list[date] = []

    y, m = start_date.year, start_date.month
    while (y, m) <= (end_date.year, end_date.month):
        first_day = date(y, m, 1)
        last_day = date(y, m, monthrange(y, m)[1])
        if first_day >= start_date and last_day <= end_date:
            months.append((y, m))
        else:
            d = max(first_day, start_date)
            stop = min(last_day, end_date)
            while d <= stop:
                days.append(d)
                d += timedelta(days=1)
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return months, days


def iter_dates(start_date: date, end_date: date) -> list[date]:
    out: list[date] = []
    d = start_date
    while d <= end_date:
        out.append(d)
        d += timedelta(days=1)
    return out


def _opt_float(value: str) -> float | None:
    s = value.strip()
    if not s or s.lower() in ("nan", "null", "none"):
        return None
    return float(s)


def _is_int_cell(value: str) -> bool:
    s = value.strip()
    return s.isdigit()


def parse_klines_csv(text: str) -> pa.Table:
    """Parse Binance Vision klines CSV (handles both headered and headerless files)."""
    cols: dict[str, list[Any]] = {name: [] for name in KLINE_1M_SCHEMA.names}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 11 or not _is_int_cell(row[0]):
            continue
        cols["open_time_ms"].append(int(row[0]))
        cols["open"].append(float(row[1]))
        cols["high"].append(float(row[2]))
        cols["low"].append(float(row[3]))
        cols["close"].append(float(row[4]))
        cols["volume_base"].append(float(row[5]))
        cols["volume_quote"].append(float(row[7]))
        cols["trade_count"].append(int(row[8]))
        cols["taker_buy_base"].append(float(row[9]))
        cols["taker_buy_quote"].append(float(row[10]))
    return pa.table(cols, schema=KLINE_1M_SCHEMA)


def parse_price_klines_csv(text: str) -> pa.Table:
    """Parse markPriceKlines or indexPriceKlines CSV."""
    cols: dict[str, list[Any]] = {name: [] for name in PRICE_KLINE_SCHEMA.names}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 5 or not _is_int_cell(row[0]):
            continue
        cols["open_time_ms"].append(int(row[0]))
        cols["open"].append(float(row[1]))
        cols["high"].append(float(row[2]))
        cols["low"].append(float(row[3]))
        cols["close"].append(float(row[4]))
    return pa.table(cols, schema=PRICE_KLINE_SCHEMA)


def parse_funding_csv(text: str) -> pa.Table:
    """Parse Binance Vision monthly fundingRate CSV."""
    cols: dict[str, list[Any]] = {name: [] for name in FUNDING_SCHEMA.names}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 3 or not _is_int_cell(row[0]):
            continue
        cols["funding_time_ms"].append(int(row[0]))
        interval = int(row[1]) if _is_int_cell(row[1]) else 8
        cols["funding_interval_hours"].append(interval)
        cols["funding_rate"].append(float(row[2]))
    return pa.table(cols, schema=FUNDING_SCHEMA)


def parse_metrics_csv(text: str) -> pa.Table:
    """Parse Binance Vision daily 5-minute metrics CSV (OI + long/short ratios)."""
    cols: dict[str, list[Any]] = {name: [] for name in METRICS_5M_SCHEMA.names}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 8:
            continue
        raw_ts = row[0].strip()
        if not raw_ts or raw_ts.lower().startswith("create_time"):
            continue
        try:
            dt = datetime.strptime(raw_ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        cols["time_ms"].append(int(dt.timestamp() * 1000))
        cols["sum_open_interest"].append(_opt_float(row[2]))
        cols["sum_open_interest_value"].append(_opt_float(row[3]))
        cols["count_toptrader_long_short_ratio"].append(_opt_float(row[4]))
        cols["sum_toptrader_long_short_ratio"].append(_opt_float(row[5]))
        cols["count_long_short_ratio"].append(_opt_float(row[6]))
        cols["sum_taker_long_short_vol_ratio"].append(_opt_float(row[7]))
    return pa.table(cols, schema=METRICS_5M_SCHEMA)


def _dedup_and_write_parquet(
    tables: list[pa.Table],
    schema: pa.Schema,
    time_col: str,
    out_path: Path,
) -> int:
    """Merge, sort, deduplicate by timestamp, and write Zstd Parquet atomically."""
    non_empty = [t for t in tables if t.num_rows > 0]
    if not non_empty:
        return 0
    combined = pa.concat_tables(non_empty) if len(non_empty) > 1 else non_empty[0]
    combined = combined.sort_by([(time_col, "ascending")])

    # Deduplicate consecutive identical timestamps (keep last)
    ts_list = combined[time_col].to_pylist()
    keep_indices = [
        i for i in range(len(ts_list)) if i == len(ts_list) - 1 or ts_list[i] != ts_list[i + 1]
    ]
    if len(keep_indices) < combined.num_rows:
        combined = combined.take(keep_indices)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp"
    pq.write_table(combined, tmp_path, compression="zstd")
    os.replace(tmp_path, out_path)
    return combined.num_rows


# ----------------------------------------------------------------------
# Async Downloader
# ----------------------------------------------------------------------


async def _fetch_zip_csv_text(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    url: str,
) -> str | None:
    """Download one Binance Vision .zip and return the inner CSV text (or None on 404)."""
    for attempt in range(3):
        try:
            async with sem:
                async with session.get(url, timeout=60) as resp:
                    if resp.status == 404:
                        return None
                    resp.raise_for_status()
                    raw_bytes = await resp.read()
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                if not csv_names:
                    return None
                return zf.read(csv_names[0]).decode("utf-8", errors="ignore")
        except Exception as exc:
            if attempt == 2:
                logger.warning("Failed after 3 attempts: %s (%s)", url, exc)
                return None
            await asyncio.sleep(1.5 * (attempt + 1))
    return None


async def _download_kline_dataset(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    out_root: Path,
    symbol: str,
    binance_symbol: str,
    dataset_dir_name: str,
    vision_type: str,
    interval: str,
    schema: pa.Schema,
    parser: Any,
    start_date: date,
    end_date: date,
) -> None:
    """Download monthly + trailing daily kline zips into monthly Parquet files."""
    months, trailing_days = split_months_and_trailing_days(start_date, end_date)
    dest_dir = out_root / dataset_dir_name / f"symbol={symbol}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Complete months -> one Parquet per month (resumable)
    async def _one_month(y: int, m: int) -> None:
        tag = f"{y:04d}-{m:02d}"
        out_file = dest_dir / f"{tag}.parquet"
        if out_file.exists():
            return
        url = (
            f"{VISION_BASE}/monthly/{vision_type}/{binance_symbol}/{interval}/"
            f"{binance_symbol}-{interval}-{tag}.zip"
        )
        text = await _fetch_zip_csv_text(session, sem, url)
        if text:
            tbl = parser(text)
            _dedup_and_write_parquet([tbl], schema, "open_time_ms", out_file)

    await asyncio.gather(*(_one_month(y, m) for y, m in months))

    # 2. Trailing partial month -> fetch daily zips and merge into YYYY-MM.parquet
    if trailing_days:
        by_ym: dict[str, list[date]] = {}
        for d in trailing_days:
            by_ym.setdefault(d.strftime("%Y-%m"), []).append(d)

        for tag, day_list in by_ym.items():
            out_file = dest_dir / f"{tag}.parquet"
            if out_file.exists():
                continue
            urls = [
                f"{VISION_BASE}/daily/{vision_type}/{binance_symbol}/{interval}/"
                f"{binance_symbol}-{interval}-{d.isoformat()}.zip"
                for d in day_list
            ]
            texts = await asyncio.gather(*(_fetch_zip_csv_text(session, sem, u) for u in urls))
            tables = [parser(t) for t in texts if t]
            _dedup_and_write_parquet(tables, schema, "open_time_ms", out_file)

    logger.info("Finished %s for %s", dataset_dir_name, symbol)


async def _download_funding_dataset(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    out_root: Path,
    rest_base: str,
    symbol: str,
    binance_symbol: str,
    start_date: date,
    end_date: date,
) -> None:
    """Download monthly fundingRate zips + REST fallback for partial final month."""
    months, trailing_days = split_months_and_trailing_days(start_date, end_date)
    dest_dir = out_root / "funding_rate" / f"symbol={symbol}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    async def _one_month(y: int, m: int) -> None:
        tag = f"{y:04d}-{m:02d}"
        out_file = dest_dir / f"{tag}.parquet"
        if out_file.exists():
            return
        url = (
            f"{VISION_BASE}/monthly/fundingRate/{binance_symbol}/"
            f"{binance_symbol}-fundingRate-{tag}.zip"
        )
        text = await _fetch_zip_csv_text(session, sem, url)
        if text:
            tbl = parse_funding_csv(text)
            _dedup_and_write_parquet([tbl], FUNDING_SCHEMA, "funding_time_ms", out_file)

    await asyncio.gather(*(_one_month(y, m) for y, m in months))

    # Partial final month (e.g. Dec 1-23, 2026) -> Binance Futures REST /fapi/v1/fundingRate
    if trailing_days:
        tag = trailing_days[0].strftime("%Y-%m")
        out_file = dest_dir / f"{tag}.parquet"
        if not out_file.exists():
            start_ms = int(
                datetime(
                    trailing_days[0].year,
                    trailing_days[0].month,
                    trailing_days[0].day,
                    tzinfo=timezone.utc,
                ).timestamp()
                * 1000
            )
            end_dt = datetime(
                trailing_days[-1].year,
                trailing_days[-1].month,
                trailing_days[-1].day,
                23,
                59,
                59,
                tzinfo=timezone.utc,
            )
            end_ms = int(end_dt.timestamp() * 1000)

            cols: dict[str, list[Any]] = {name: [] for name in FUNDING_SCHEMA.names}
            cursor = start_ms
            while cursor <= end_ms:
                async with session.get(
                    f"{rest_base.rstrip('/')}/fapi/v1/fundingRate",
                    params={
                        "symbol": binance_symbol,
                        "startTime": cursor,
                        "endTime": end_ms,
                        "limit": 1000,
                    },
                    timeout=15,
                ) as resp:
                    if resp.status != 200:
                        break
                    items = await resp.json()
                if not items:
                    break
                for item in items:
                    cols["funding_time_ms"].append(int(item["fundingTime"]))
                    cols["funding_interval_hours"].append(8)
                    cols["funding_rate"].append(float(item["fundingRate"]))
                cursor = int(items[-1]["fundingTime"]) + 1
                if len(items) < 1000:
                    break

            tbl = pa.table(cols, schema=FUNDING_SCHEMA)
            _dedup_and_write_parquet([tbl], FUNDING_SCHEMA, "funding_time_ms", out_file)

    logger.info("Finished funding_rate for %s", symbol)


async def _download_metrics_dataset(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    out_root: Path,
    symbol: str,
    binance_symbol: str,
    start_date: date,
    end_date: date,
) -> None:
    """Download daily 5-minute Open Interest metrics zips, saved as monthly Parquet."""
    dest_dir = out_root / "metrics_5m" / f"symbol={symbol}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    by_ym: dict[str, list[date]] = {}
    for d in iter_dates(start_date, end_date):
        by_ym.setdefault(d.strftime("%Y-%m"), []).append(d)

    for tag, day_list in sorted(by_ym.items()):
        out_file = dest_dir / f"{tag}.parquet"
        if out_file.exists():
            continue
        urls = [
            f"{VISION_BASE}/daily/metrics/{binance_symbol}/"
            f"{binance_symbol}-metrics-{d.isoformat()}.zip"
            for d in day_list
        ]
        texts = await asyncio.gather(*(_fetch_zip_csv_text(session, sem, u) for u in urls))
        tables = [parse_metrics_csv(t) for t in texts if t]
        _dedup_and_write_parquet(tables, METRICS_5M_SCHEMA, "time_ms", out_file)
        logger.info("Saved metrics_5m %s %s (%d/%d days found)", symbol, tag, len(tables), len(day_list))

    logger.info("Finished metrics_5m for %s", symbol)


def print_coverage_report(out_root: Path, symbols: list[str], holdout_start_ms: int) -> None:
    """Use DuckDB to verify downloaded coverage, disk size, and dev vs. holdout split."""
    print("\n=== TRACK A HISTORICAL DATA COVERAGE REPORT ===")
    total_mb = sum(p.stat().st_size for p in out_root.rglob("*.parquet")) / (1024 * 1024)
    print(f"Total compressed disk size: {total_mb:.1f} MB ({out_root})\n")

    con = duckdb.connect()
    datasets = [
        ("klines_1m", "open_time_ms"),
        ("mark_klines_1m", "open_time_ms"),
        ("index_klines_1h", "open_time_ms"),
        ("funding_rate", "funding_time_ms"),
        ("metrics_5m", "time_ms"),
    ]
    print(f"{'Dataset':<16} | {'Sym':<4} | {'Dev Rows':>10} | {'Holdout Rows':>12} | {'Start (UTC)':<10} | {'End (UTC)':<10}")
    print("-" * 80)
    for ds_name, ts_col in datasets:
        for sym in symbols:
            glob_path = out_root / ds_name / f"symbol={sym}" / "*.parquet"
            if not list((out_root / ds_name / f"symbol={sym}").glob("*.parquet")):
                print(f"{ds_name:<16} | {sym:<4} | {'MISSING':>10} |")
                continue
            row = con.execute(
                f"""
                SELECT
                    SUM(CASE WHEN {ts_col} < {holdout_start_ms} THEN 1 ELSE 0 END) AS dev_rows,
                    SUM(CASE WHEN {ts_col} >= {holdout_start_ms} THEN 1 ELSE 0 END) AS hold_rows,
                    MIN({ts_col}) AS min_ts,
                    MAX({ts_col}) AS max_ts
                FROM read_parquet('{glob_path}')
                """
            ).fetchone()
            dev_rows, hold_rows, min_ts, max_ts = row
            s_dt = datetime.fromtimestamp(min_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            e_dt = datetime.fromtimestamp(max_ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            print(
                f"{ds_name:<16} | {sym:<4} | {int(dev_rows):10,d} | {int(hold_rows):12,d} | "
                f"{s_dt:<10} | {e_dt:<10}"
            )
    con.close()
    print()


async def run_download(symbols: list[str], start_date: date, end_date: date) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    settings = get_settings()
    out_root = settings.orb_data_dir / "historical" / "binance"
    sem = asyncio.Semaphore(6)

    async with aiohttp.ClientSession() as session:
        for sym in symbols:
            asset = get_asset(sym)
            bsym = asset.binance_symbol
            logger.info("=== Downloading %s (%s) from %s to %s ===", sym, bsym, start_date, end_date)
            await _download_kline_dataset(
                session, sem, out_root, sym, bsym,
                "klines_1m", "klines", "1m", KLINE_1M_SCHEMA, parse_klines_csv,
                start_date, end_date,
            )
            await _download_kline_dataset(
                session, sem, out_root, sym, bsym,
                "mark_klines_1m", "markPriceKlines", "1m", PRICE_KLINE_SCHEMA, parse_price_klines_csv,
                start_date, end_date,
            )
            await _download_kline_dataset(
                session, sem, out_root, sym, bsym,
                "index_klines_1h", "indexPriceKlines", "1h", PRICE_KLINE_SCHEMA, parse_price_klines_csv,
                start_date, end_date,
            )
            await _download_funding_dataset(
                session, sem, out_root, settings.binance_futures_rest_url, sym, bsym,
                start_date, end_date,
            )
            await _download_metrics_dataset(
                session, sem, out_root, sym, bsym, start_date, end_date,
            )

    holdout_start_ms = int(settings.holdout_start_utc.timestamp() * 1000)
    print_coverage_report(out_root, symbols, holdout_start_ms)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download historical Binance Futures research data.")
    parser.add_argument("--symbols", nargs="+", default=["BTC", "ETH", "SOL"])
    parser.add_argument("--start", default="2023-01-01", help="Start date YYYY-MM-DD (UTC)")
    parser.add_argument("--end", default="2026-12-23", help="End date YYYY-MM-DD (UTC)")
    args = parser.parse_args()

    asyncio.run(
        run_download(
            symbols=[s.upper() for s in args.symbols],
            start_date=date.fromisoformat(args.start),
            end_date=date.fromisoformat(args.end),
        )
    )


if __name__ == "__main__":
    main()