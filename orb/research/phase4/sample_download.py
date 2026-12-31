"""Step 3 (Phase 4): Small 3-day sample download, schema audit & speed benchmark.

Downloads ONLY 3 Development-period sample days (2021-01-15, 2024-03-15,
2025-05-15) for SOLUSDT, BTCUSDT, and ETHUSDT one file at a time, streams each
ZIP directly to compact Parquet, immediately deletes the raw ZIP, cross-checks
``aggTrades`` buy/sell sums against ``klines_1m``, and reports measured speeds
and projected Step 4 disk footprint.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.sample_download
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiohttp

from orb.core.config import get_settings
from orb.research.phase4.historical_parsers import (
    aggregate_aggtrades_zip_to_1m,
    check_disk_headroom,
    cross_check_aggtrades_vs_klines,
    parse_book_depth_zip,
    parse_kline_1m_zip,
    parse_price_kline_1m_zip,
    write_parquet_atomic,
)

VISION_DAILY_BASE = "https://data.binance.vision/data/futures/um/daily"
SAMPLE_SYMBOLS: tuple[str, ...] = ("SOLUSDT", "BTCUSDT", "ETHUSDT")
# All strictly inside the Development period (2020-09-14 .. 2025-06-30)
SAMPLE_DATES: tuple[str, ...] = ("2021-01-15", "2024-03-15", "2025-05-15")


async def _download_to_temp_zip(
    session: aiohttp.ClientSession,
    url: str,
    tmp_dir: Path,
) -> tuple[Path | None, int, float, int]:
    """Stream one ZIP URL to disk; return ``(path_or_None, bytes, elapsed_sec, http_status)``."""
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            async with session.get(url) as resp:
                status = resp.status
                if status == 404:
                    return None, 0, round(time.perf_counter() - t0, 3), 404
                resp.raise_for_status()
                fd, raw_name = tempfile.mkstemp(prefix="orb_p4_", suffix=".zip", dir=tmp_dir)
                tmp_path = Path(raw_name)
                n_bytes = 0
                try:
                    with open(fd, "wb") as fh:
                        async for chunk in resp.content.iter_chunked(1024 * 256):
                            fh.write(chunk)
                            n_bytes += len(chunk)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    raise
                return tmp_path, n_bytes, round(time.perf_counter() - t0, 3), status
        except Exception:
            if attempt == 2:
                raise
            await asyncio.sleep(1.5 * (attempt + 1))
    return None, 0, round(time.perf_counter() - t0, 3), 0


async def run_sample_benchmark(
    data_dir: Path,
    symbols: tuple[str, ...] = SAMPLE_SYMBOLS,
    dates: tuple[str, ...] = SAMPLE_DATES,
    min_free_gb: float = 20.0,
) -> dict[str, Any]:
    """Download, parse, cross-check, and benchmark 3 sample days per symbol."""
    sample_root = data_dir / "research" / "phase4" / "samples"
    sample_root.mkdir(parents=True, exist_ok=True)

    connector = aiohttp.TCPConnector(family=socket.AF_INET, limit=4)
    timeout = aiohttp.ClientTimeout(total=300)
    records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="orb_p4_tmp_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            for sym in symbols:
                for ds in dates:
                    check_disk_headroom(data_dir, min_free_gb=min_free_gb)
                    entry: dict[str, Any] = {"symbol": sym, "date": ds}

                    # 1. klines_1m
                    kl_url = f"{VISION_DAILY_BASE}/klines/{sym}/1m/{sym}-1m-{ds}.zip"
                    kl_zip, kl_bytes, kl_dl, kl_status = await _download_to_temp_zip(session, kl_url, tmp_dir)
                    kl_tbl = None
                    if kl_zip is not None:
                        try:
                            kl_tbl, kl_stats = parse_kline_1m_zip(kl_zip)
                            kl_out = sample_root / "klines_1m" / f"{sym}_{ds}.parquet"
                            kl_pq = write_parquet_atomic(kl_tbl, kl_out)
                            entry["klines_1m"] = {
                                "zip_kb": round(kl_bytes / 1024.0, 1),
                                "parquet_kb": round(kl_pq / 1024.0, 1),
                                "dl_sec": kl_dl,
                                **kl_stats,
                            }
                        finally:
                            kl_zip.unlink(missing_ok=True)
                    else:
                        entry["klines_1m"] = {"http_status": kl_status}

                    # 2. premiumIndexKlines_1m
                    pm_url = f"{VISION_DAILY_BASE}/premiumIndexKlines/{sym}/1m/{sym}-1m-{ds}.zip"
                    pm_zip, pm_bytes, pm_dl, pm_status = await _download_to_temp_zip(session, pm_url, tmp_dir)
                    if pm_zip is not None:
                        try:
                            pm_tbl, pm_stats = parse_price_kline_1m_zip(pm_zip)
                            pm_out = sample_root / "premium_index_1m" / f"{sym}_{ds}.parquet"
                            pm_pq = write_parquet_atomic(pm_tbl, pm_out)
                            entry["premium_index_1m"] = {
                                "zip_kb": round(pm_bytes / 1024.0, 1),
                                "parquet_kb": round(pm_pq / 1024.0, 1),
                                "dl_sec": pm_dl,
                                **pm_stats,
                            }
                        finally:
                            pm_zip.unlink(missing_ok=True)
                    else:
                        entry["premium_index_1m"] = {"http_status": pm_status}

                    # 3. aggTrades -> compact 1m microstructure Parquet (delete ZIP immediately!)
                    ag_url = f"{VISION_DAILY_BASE}/aggTrades/{sym}/{sym}-aggTrades-{ds}.zip"
                    ag_zip, ag_bytes, ag_dl, ag_status = await _download_to_temp_zip(session, ag_url, tmp_dir)
                    ag_tbl = None
                    if ag_zip is not None:
                        try:
                            ag_tbl, ag_stats = aggregate_aggtrades_zip_to_1m(ag_zip)
                            ag_out = sample_root / "aggtrades_1m" / f"{sym}_{ds}.parquet"
                            ag_pq = write_parquet_atomic(ag_tbl, ag_out)
                            entry["aggTrades"] = {
                                "zip_mb": round(ag_bytes / (1024.0**2), 2),
                                "parquet_kb": round(ag_pq / 1024.0, 1),
                                "compression_x": round(ag_bytes / max(ag_pq, 1), 1),
                                "dl_sec": ag_dl,
                                "dl_mb_per_sec": round((ag_bytes / (1024.0**2)) / max(ag_dl, 0.001), 2),
                                **ag_stats,
                            }
                        finally:
                            ag_zip.unlink(missing_ok=True)
                    else:
                        entry["aggTrades"] = {"http_status": ag_status}

                    # 4. Cross-check aggTrades vs klines_1m (proves is_buyer_maker sign!)
                    if ag_tbl is not None and kl_tbl is not None:
                        entry["cross_check"] = cross_check_aggtrades_vs_klines(ag_tbl, kl_tbl)

                    # 5. bookDepth (available 2023-01-01 onwards; 404 expected for 2021)
                    bd_url = f"{VISION_DAILY_BASE}/bookDepth/{sym}/{sym}-bookDepth-{ds}.zip"
                    bd_zip, bd_bytes, bd_dl, bd_status = await _download_to_temp_zip(session, bd_url, tmp_dir)
                    if bd_zip is not None:
                        try:
                            bd_tbl, bd_stats = parse_book_depth_zip(bd_zip)
                            bd_out = sample_root / "book_depth" / f"{sym}_{ds}.parquet"
                            bd_pq = write_parquet_atomic(bd_tbl, bd_out)
                            entry["bookDepth"] = {
                                "zip_kb": round(bd_bytes / 1024.0, 1),
                                "parquet_kb": round(bd_pq / 1024.0, 1),
                                "dl_sec": bd_dl,
                                **bd_stats,
                            }
                        finally:
                            bd_zip.unlink(missing_ok=True)
                    else:
                        entry["bookDepth"] = {"http_status": bd_status}

                    records.append(entry)

    # Measure total sample folder footprint and remaining disk
    sample_bytes = sum(p.stat().st_size for p in sample_root.rglob("*.parquet") if p.is_file())
    free_gb = check_disk_headroom(data_dir, min_free_gb=min_free_gb)

    return {
        "benchmarked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sample_symbols": list(symbols),
        "sample_dates": list(dates),
        "storage": {
            "sample_parquet_total_mb": round(sample_bytes / (1024.0**2), 2),
            "disk_free_gb": free_gb,
        },
        "samples": records,
    }


def format_sample_report(report: dict[str, Any]) -> str:
    """Format the Step 3 sample download, cross-check, and speed report."""
    st = report["storage"]
    lines = [
        "=" * 94,
        "PHASE 4 STEP 3 — SAMPLE DOWNLOAD, SCHEMA AUDIT & SPEED BENCHMARK (DEV DATES ONLY)",
        f"Run at : {report['benchmarked_at_utc']} | Samples kept: {st['sample_parquet_total_mb']:.2f} MB | Disk free: {st['disk_free_gb']:.1f} GB",
        "=" * 94,
        "\n1. AGGTRADES STREAMING -> 1-MIN MICROSTRUCTURE PARQUET & KLINES CROSS-CHECK",
        f"  {'Sym':<7} | {'Date':<10} | {'Zip MB':>6} | {'PQ KB':>6} | {'Ratio':>6} | "
        f"{'Rows':>10} | {'DL s':>5} | {'Parse s':>7} | {'TotVol%':>8} | {'BuyVol%':>8} | {'Hdr':<3}",
        "  " + "-" * 102,
    ]
    for r in report["samples"]:
        ag = r.get("aggTrades", {})
        cc = r.get("cross_check", {})
        if "zip_mb" not in ag:
            lines.append(f"  {r['symbol']:<7} | {r['date']:<10} | HTTP {ag.get('http_status')}")
            continue
        tot_v = f"{cc['total_vol_ratio_pct']:.3f}%" if cc.get("total_vol_ratio_pct") is not None else "n/a"
        buy_v = f"{cc['taker_buy_ratio_pct']:.3f}%" if cc.get("taker_buy_ratio_pct") is not None else "n/a"
        hdr = "yes" if ag.get("has_header") else "no"
        lines.append(
            f"  {r['symbol']:<7} | {r['date']:<10} | {ag['zip_mb']:6.2f} | {ag['parquet_kb']:6.1f} | "
            f"{ag['compression_x']:5.0f}x | {ag['raw_rows']:10,d} | {ag['dl_sec']:5.1f} | "
            f"{ag['parse_sec']:7.2f} | {tot_v:>8} | {buy_v:>8} | {hdr:<3}"
        )

    lines.append("\n2. BOOKDEPTH SAMPLE (±1%..±5% DEPTH BANDS)")
    lines.append(
        f"  {'Sym':<7} | {'Date':<10} | {'Status':<8} | {'Zip KB':>7} | {'PQ KB':>6} | {'Snaps':>6} | {'Bands'}"
    )
    lines.append("  " + "-" * 84)
    for r in report["samples"]:
        bd = r.get("bookDepth", {})
        if "zip_kb" not in bd:
            lines.append(f"  {r['symbol']:<7} | {r['date']:<10} | HTTP {bd.get('http_status')}")
            continue
        lines.append(
            f"  {r['symbol']:<7} | {r['date']:<10} | {'OK':<8} | {bd['zip_kb']:7.1f} | "
            f"{bd['parquet_kb']:6.1f} | {bd['output_snapshots']:6,d} | {bd.get('pct_bands_seen')}"
        )

    # Project Step 4 full Development-period (1,751 days) SOL aggTrades size & time
    sol_rows = [r["aggTrades"] for r in report["samples"] if r["symbol"] == "SOLUSDT" and "parquet_kb" in r.get("aggTrades", {})]
    if sol_rows:
        avg_pq_kb = sum(x["parquet_kb"] for x in sol_rows) / len(sol_rows)
        avg_sec = sum(x["dl_sec"] + x["parse_sec"] for x in sol_rows) / len(sol_rows)
        proj_mb = avg_pq_kb * 1751.0 / 1024.0
        proj_min = avg_sec * 1751.0 / 60.0
        lines.append("\n3. PROJECTED STEP 4 FOOTPRINT (SOL DEV PERIOD: 2020-09-14 -> 2025-06-30)")
        lines.append(
            f"  Est. SOL aggTrades_1m final Parquet : ~{proj_mb:.0f} MB "
            f"(avg {avg_pq_kb:.1f} KB/day across 1,751 dev days)"
        )
        lines.append(
            f"  Est. SOL aggTrades stream+parse time: ~{proj_min:.1f} min sequential "
            f"(~{proj_min / 2.0:.1f} min with 2 workers)"
        )

    lines.append("=" * 94)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Phase 4 Step 3: Small sample download & benchmark.")
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.orb_data_dir / "research" / "phase4" / "sample_audit_report.json",
    )
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    args = parser.parse_args(argv)

    report = asyncio.run(
        run_sample_benchmark(data_dir=settings.orb_data_dir, min_free_gb=args.min_free_gb)
    )
    print(format_sample_report(report))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON report -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())