"""Step 4 (Phase 4): Resumable, disk-safe Development dataset builder (2020-09 -> 2025-06).

Builds clean monthly Zstd-compressed Parquet files under ``data/historical/binance/``:
- Reuses existing ``2023-01..2025-06`` cache files (never re-downloads existing months).
- Strictly stops at ``2025-06`` by default so the holdout (``2025-07..2026-12``) stays locked.
- Streams ``aggTrades`` ZIPs one at a time with a 1-file prefetch pipeline (never writes
  uncompressed CSV to disk; deletes every temp ZIP immediately; enforces a 20 GB free-disk floor).
- Finishes with the full coverage, gap, volume cross-check, and frozen ``book_depth`` audit.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.build_dataset --stage all
"""

from __future__ import annotations

import argparse
import asyncio
import socket
import tempfile
import time
import zipfile
from calendar import monthrange
from datetime import date
from pathlib import Path
from typing import Any

import aiohttp
import pyarrow as pa

from orb.core.config import get_settings
from orb.research.download_binance import (
    FUNDING_SCHEMA,
    KLINE_1M_SCHEMA,
    METRICS_5M_SCHEMA,
    PRICE_KLINE_SCHEMA,
    parse_funding_csv,
    parse_metrics_csv,
)
from orb.research.phase4.coverage_audit import (
    DEV_END_YM,
    format_coverage_report,
    run_dev_coverage_audit,
    save_coverage_report,
)
from orb.research.phase4.historical_parsers import (
    BOOK_DEPTH_SCHEMA,
    aggregate_aggtrades_zip_to_1m,
    check_disk_headroom,
    parse_book_depth_zip,
    parse_kline_1m_zip,
    parse_price_kline_1m_zip,
    write_parquet_atomic,
)

VISION_BASE = "https://data.binance.vision/data/futures/um"
SYM_TO_BINANCE: dict[str, str] = {"SOL": "SOLUSDT", "BTC": "BTCUSDT", "ETH": "ETHUSDT"}

# Verified start months from Step 2 S3 inventory (prevents pointless 404 storms)
METRICS_START_YM: dict[str, str] = {"BTC": "2020-09", "SOL": "2021-12", "ETH": "2021-12"}
BOOK_DEPTH_START_YM = "2023-01"


def iter_year_months(start_ym: str, end_ym: str) -> list[str]:
    """Return inclusive ``YYYY-MM`` strings from ``start_ym`` to ``end_ym``."""
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    out: list[str] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return out


def iter_month_dates(ym: str) -> list[date]:
    y, m = map(int, ym.split("-"))
    n_days = monthrange(y, m)[1]
    return [date(y, m, d) for d in range(1, n_days + 1)]


def concat_dedup_tables(
    tables: list[pa.Table],
    schema: pa.Schema,
    time_col: str,
) -> pa.Table:
    """Concatenate, sort ascending by ``time_col``, and deduplicate (keep last)."""
    non_empty = [t for t in tables if t.num_rows > 0]
    if not non_empty:
        return pa.table({f.name: [] for f in schema}, schema=schema)
    combined = pa.concat_tables(non_empty) if len(non_empty) > 1 else non_empty[0]
    combined = combined.sort_by([(time_col, "ascending")])
    ts = combined[time_col].to_pylist()
    keep = [i for i in range(len(ts)) if i == len(ts) - 1 or ts[i] != ts[i + 1]]
    if len(keep) < combined.num_rows:
        combined = combined.take(keep)
    return combined


async def _download_zip(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    url: str,
    tmp_dir: Path,
) -> tuple[Path | None, int]:
    """Stream a single ZIP URL to a temp file; returns ``(path_or_None, size_bytes)``."""
    for attempt in range(4):
        try:
            async with sem:
                async with session.get(url) as resp:
                    if resp.status == 404:
                        return None, 0
                    resp.raise_for_status()
                    fd, raw_name = tempfile.mkstemp(prefix="orb_p4_", suffix=".zip", dir=tmp_dir)
                    tmp_path = Path(raw_name)
                    size = 0
                    try:
                        with open(fd, "wb") as fh:
                            async for chunk in resp.content.iter_chunked(1024 * 256):
                                fh.write(chunk)
                                size += len(chunk)
                    except Exception:
                        tmp_path.unlink(missing_ok=True)
                        raise
                    return tmp_path, size
        except Exception as exc:
            if attempt == 3:
                print(f"  [WARN] Download failed after 4 tries: {url} ({exc})", flush=True)
                return None, 0
            await asyncio.sleep(1.5 * (attempt + 1))
    return None, 0


def _read_zip_text(zip_path: Path) -> str | None:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            return None
        return zf.read(csv_names[0]).decode("utf-8", errors="ignore")


async def _download_monthly_klines_like(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    hist_dir: Path,
    tmp_dir: Path,
    symbol: str,
    dataset_dir: str,
    vision_type: str,
    parser: Any,
    schema: pa.Schema,
    start_ym: str,
    end_ym: str,
    min_free_gb: float,
) -> int:
    """Download missing monthly 1m kline/mark/index/premiumIndex Parquet files."""
    bsym = SYM_TO_BINANCE[symbol]
    dest_dir = hist_dir / dataset_dir / f"symbol={symbol}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    yms = iter_year_months(start_ym, end_ym)
    missing = [ym for ym in yms if not (dest_dir / f"{ym}.parquet").exists()]
    if not missing:
        return 0

    written = 0

    async def _one(ym: str) -> None:
        nonlocal written
        check_disk_headroom(hist_dir, min_free_gb=min_free_gb)
        url = f"{VISION_BASE}/monthly/{vision_type}/{bsym}/1m/{bsym}-1m-{ym}.zip"
        zp, _ = await _download_zip(session, sem, url, tmp_dir)
        if zp is None:
            # Fallback to daily zips if monthly archive not published yet
            tables: list[pa.Table] = []
            for d in iter_month_dates(ym):
                d_url = f"{VISION_BASE}/daily/{vision_type}/{bsym}/1m/{bsym}-1m-{d.isoformat()}.zip"
                dzp, _ = await _download_zip(session, sem, d_url, tmp_dir)
                if dzp is not None:
                    try:
                        tbl, _ = await asyncio.to_thread(parser, dzp)
                        tables.append(tbl)
                    finally:
                        dzp.unlink(missing_ok=True)
            merged = concat_dedup_tables(tables, schema, "open_time_ms")
            if merged.num_rows > 0:
                write_parquet_atomic(merged, dest_dir / f"{ym}.parquet")
                written += 1
            return

        try:
            tbl, _ = await asyncio.to_thread(parser, zp)
            merged = concat_dedup_tables([tbl], schema, "open_time_ms")
            if merged.num_rows > 0:
                write_parquet_atomic(merged, dest_dir / f"{ym}.parquet")
                written += 1
        finally:
            zp.unlink(missing_ok=True)

    await asyncio.gather(*(_one(ym) for ym in missing))
    print(f"  [core] {dataset_dir:<17} {symbol}: +{written} new month(s) (skipped {len(yms) - len(missing)} cached)", flush=True)
    return written


async def _download_monthly_funding(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    hist_dir: Path,
    tmp_dir: Path,
    symbol: str,
    start_ym: str,
    end_ym: str,
) -> int:
    bsym = SYM_TO_BINANCE[symbol]
    dest_dir = hist_dir / "funding_rate" / f"symbol={symbol}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    yms = iter_year_months(start_ym, end_ym)
    missing = [ym for ym in yms if not (dest_dir / f"{ym}.parquet").exists()]
    if not missing:
        return 0

    written = 0

    async def _one(ym: str) -> None:
        nonlocal written
        url = f"{VISION_BASE}/monthly/fundingRate/{bsym}/{bsym}-fundingRate-{ym}.zip"
        zp, _ = await _download_zip(session, sem, url, tmp_dir)
        if zp is None:
            return
        try:
            txt = await asyncio.to_thread(_read_zip_text, zp)
            if txt:
                tbl = parse_funding_csv(txt)
                merged = concat_dedup_tables([tbl], FUNDING_SCHEMA, "funding_time_ms")
                if merged.num_rows > 0:
                    write_parquet_atomic(merged, dest_dir / f"{ym}.parquet")
                    written += 1
        finally:
            zp.unlink(missing_ok=True)

    await asyncio.gather(*(_one(ym) for ym in missing))
    print(f"  [core] {'funding_rate':<17} {symbol}: +{written} new month(s) (skipped {len(yms) - len(missing)} cached)", flush=True)
    return written


async def _download_daily_compacted_monthly(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    hist_dir: Path,
    tmp_dir: Path,
    symbol: str,
    dataset_dir: str,
    vision_type: str,
    schema: pa.Schema,
    time_col: str,
    start_ym: str,
    end_ym: str,
    min_free_gb: float,
) -> int:
    """Download daily-only archives (metrics / bookDepth) and compact into ``YYYY-MM.parquet``."""
    bsym = SYM_TO_BINANCE[symbol]
    dest_dir = hist_dir / dataset_dir / f"symbol={symbol}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    yms = iter_year_months(start_ym, end_ym)
    missing = [ym for ym in yms if not (dest_dir / f"{ym}.parquet").exists()]
    if not missing:
        return 0

    written = 0
    for idx, ym in enumerate(missing, start=1):
        check_disk_headroom(hist_dir, min_free_gb=min_free_gb)
        days = iter_month_dates(ym)

        async def _one_day(d: date) -> pa.Table | None:
            url = f"{VISION_BASE}/daily/{vision_type}/{bsym}/{bsym}-{vision_type}-{d.isoformat()}.zip"
            zp, _ = await _download_zip(session, sem, url, tmp_dir)
            if zp is None:
                return None
            try:
                if vision_type == "bookDepth":
                    tbl, _ = await asyncio.to_thread(parse_book_depth_zip, zp)
                    return tbl
                txt = await asyncio.to_thread(_read_zip_text, zp)
                return parse_metrics_csv(txt) if txt else None
            finally:
                zp.unlink(missing_ok=True)

        day_tables = [t for t in await asyncio.gather(*(_one_day(d) for d in days)) if t is not None]
        merged = concat_dedup_tables(day_tables, schema, time_col)
        if merged.num_rows > 0:
            write_parquet_atomic(merged, dest_dir / f"{ym}.parquet")
            written += 1
        if idx % 6 == 0 or idx == len(missing):
            print(
                f"  [core] {dataset_dir:<17} {symbol}: {idx}/{len(missing)} month(s) done (latest={ym})",
                flush=True,
            )
    return written


async def run_core_stage(
    data_dir: Path,
    symbols: tuple[str, ...] = ("SOL", "BTC", "ETH"),
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    min_free_gb: float = 20.0,
    concurrency: int = 8,
) -> None:
    """Download all missing non-aggTrades core datasets (reuses existing 2023+ cache)."""
    hist_dir = data_dir / "historical" / "binance"
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(family=socket.AF_INET, limit=concurrency + 4)
    timeout = aiohttp.ClientTimeout(total=180)

    print(f"=== STAGE 1: CORE DATASETS ({start_ym} -> {end_ym}) ===", flush=True)
    with tempfile.TemporaryDirectory(prefix="orb_p4_core_") as tmp_s:
        tmp_dir = Path(tmp_s)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            for sym in symbols:
                await _download_monthly_klines_like(
                    session, sem, hist_dir, tmp_dir, sym,
                    "klines_1m", "klines", parse_kline_1m_zip, KLINE_1M_SCHEMA,
                    start_ym, end_ym, min_free_gb,
                )
                await _download_monthly_klines_like(
                    session, sem, hist_dir, tmp_dir, sym,
                    "mark_klines_1m", "markPriceKlines", parse_price_kline_1m_zip, PRICE_KLINE_SCHEMA,
                    start_ym, end_ym, min_free_gb,
                )
                await _download_monthly_klines_like(
                    session, sem, hist_dir, tmp_dir, sym,
                    "index_klines_1m", "indexPriceKlines", parse_price_kline_1m_zip, PRICE_KLINE_SCHEMA,
                    start_ym, end_ym, min_free_gb,
                )
                await _download_monthly_klines_like(
                    session, sem, hist_dir, tmp_dir, sym,
                    "premium_index_1m", "premiumIndexKlines", parse_price_kline_1m_zip, PRICE_KLINE_SCHEMA,
                    start_ym, end_ym, min_free_gb,
                )
                await _download_monthly_funding(session, sem, hist_dir, tmp_dir, sym, start_ym, end_ym)

                m_start = max(start_ym, METRICS_START_YM.get(sym, start_ym))
                if m_start <= end_ym:
                    await _download_daily_compacted_monthly(
                        session, sem, hist_dir, tmp_dir, sym,
                        "metrics_5m", "metrics", METRICS_5M_SCHEMA, "time_ms",
                        m_start, end_ym, min_free_gb,
                    )

                bd_start = max(start_ym, BOOK_DEPTH_START_YM)
                if bd_start <= end_ym:
                    await _download_daily_compacted_monthly(
                        session, sem, hist_dir, tmp_dir, sym,
                        "book_depth", "bookDepth", BOOK_DEPTH_SCHEMA, "time_ms",
                        bd_start, end_ym, min_free_gb,
                    )


async def run_aggtrades_stage(
    data_dir: Path,
    symbol: str = "SOL",
    start_ym: str = "2020-09",
    end_ym: str = DEV_END_YM,
    min_free_gb: float = 20.0,
) -> None:
    """Stream monthly ``aggTrades`` ZIPs -> compact 1m Parquet with 1-item prefetch."""
    hist_dir = data_dir / "historical" / "binance"
    bsym = SYM_TO_BINANCE[symbol]
    dest_dir = hist_dir / "aggtrades_1m" / f"symbol={symbol}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    yms = iter_year_months(start_ym, end_ym)
    pending = [ym for ym in yms if not (dest_dir / f"{ym}.parquet").exists()]
    print(
        f"=== STAGE 2: {symbol} AGGTRADES -> 1M PARQUET ({len(pending)} pending / {len(yms)} total months) ===",
        flush=True,
    )
    if not pending:
        return

    sem = asyncio.Semaphore(1)
    connector = aiohttp.TCPConnector(family=socket.AF_INET, limit=4)
    timeout = aiohttp.ClientTimeout(total=900)
    queue: asyncio.Queue[tuple[str, Path | None, int, float] | None] = asyncio.Queue(maxsize=1)

    with tempfile.TemporaryDirectory(prefix="orb_p4_agg_") as tmp_s:
        tmp_dir = Path(tmp_s)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            async def _producer() -> None:
                try:
                    for ym in pending:
                        check_disk_headroom(hist_dir, min_free_gb=min_free_gb)
                        t0 = time.perf_counter()
                        url = f"{VISION_BASE}/monthly/aggTrades/{bsym}/{bsym}-aggTrades-{ym}.zip"
                        zp, n_bytes = await _download_zip(session, sem, url, tmp_dir)
                        await queue.put((ym, zp, n_bytes, time.perf_counter() - t0))
                    await queue.put(None)
                except asyncio.CancelledError:
                    raise
                except BaseException:
                    await queue.put(None)
                    raise

            prod_task = asyncio.create_task(_producer())
            done = 0
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    ym, zp, n_bytes, dl_sec = item
                    done += 1
                    if zp is None:
                        print(f"  [{symbol} aggTrades {done:2d}/{len(pending)}] {ym} | MISSING (404)", flush=True)
                        continue
                    try:
                        tbl, stats = await asyncio.to_thread(aggregate_aggtrades_zip_to_1m, zp, 400_000)
                        pq_bytes = write_parquet_atomic(tbl, dest_dir / f"{ym}.parquet")
                        free_gb = check_disk_headroom(hist_dir, min_free_gb=min_free_gb)
                        print(
                            f"  [{symbol} aggTrades {done:2d}/{len(pending)}] {ym} | "
                            f"zip={n_bytes / (1024**2):5.1f} MB -> pq={pq_bytes / (1024**2):4.2f} MB | "
                            f"rows={stats['raw_rows']:10,d} | dl={dl_sec:4.1f}s parse={stats['parse_sec']:5.1f}s | "
                            f"free={free_gb:.1f} GB",
                            flush=True,
                        )
                    finally:
                        zp.unlink(missing_ok=True)
            except BaseException:
                prod_task.cancel()
                raise
            finally:
                if not prod_task.done():
                    prod_task.cancel()
                try:
                    await prod_task
                except asyncio.CancelledError:
                    pass


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 4 Step 4: Build Development dataset & coverage audit.")
    parser.add_argument(
        "--stage",
        choices=("core", "aggtrades", "audit", "all"),
        default="all",
        help="Pipeline stage to run (default: all).",
    )
    parser.add_argument("--start-ym", default="2020-09")
    parser.add_argument("--end-ym", default=DEV_END_YM)
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument(
        "--report-out",
        type=Path,
        default=settings.orb_data_dir / "research" / "phase4" / "coverage_report.json",
    )
    args = parser.parse_args(argv)

    if args.stage in ("core", "all"):
        asyncio.run(
            run_core_stage(
                data_dir=settings.orb_data_dir,
                start_ym=args.start_ym,
                end_ym=args.end_ym,
                min_free_gb=args.min_free_gb,
            )
        )
    if args.stage in ("aggtrades", "all"):
        asyncio.run(
            run_aggtrades_stage(
                data_dir=settings.orb_data_dir,
                symbol="SOL",
                start_ym=args.start_ym,
                end_ym=args.end_ym,
                min_free_gb=args.min_free_gb,
            )
        )
    if args.stage in ("audit", "all"):
        report = run_dev_coverage_audit(data_dir=settings.orb_data_dir, end_ym=args.end_ym)
        print(format_coverage_report(report))
        save_coverage_report(report, args.report_out)
        print(f"\nSaved coverage report -> {args.report_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())