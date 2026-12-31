"""Step 2 (Phase 4): Zero-download inventory of Binance free historical futures data.

Queries public S3 XML listings on ``data.binance.vision`` (metadata only — 0 MB
of market archives downloaded), probes Binance USD-M Futures REST metadata
endpoints, and scans any existing local historical Parquet cache.

Run on Lightsail without rebuilding or restarting live V1 containers:
    sudo docker run --rm -v "$(pwd)/orb:/app/orb:ro" -v "$(pwd)/data:/app/data" \\
        orb-predictor python -m orb.research.phase4.binance_inventory
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import socket
import xml.etree.ElementTree as ET
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

from orb.core.config import get_settings

S3_VISION_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
SYMBOLS: tuple[str, ...] = ("SOLUSDT", "BTCUSDT", "ETHUSDT")

RESEARCH_START = date(2020, 9, 14)
DEV_END = date(2025, 6, 30)
HOLDOUT_START = date(2025, 7, 1)
HOLDOUT_END = date(2026, 12, 31)

# (dataset_name, relative_prefix_template_under_monthly_or_daily)
DATASETS: tuple[tuple[str, str], ...] = (
    ("klines_1m", "klines/{sym}/1m/"),
    ("markPriceKlines_1m", "markPriceKlines/{sym}/1m/"),
    ("indexPriceKlines_1m", "indexPriceKlines/{sym}/1m/"),
    ("premiumIndexKlines_1m", "premiumIndexKlines/{sym}/1m/"),
    ("aggTrades", "aggTrades/{sym}/"),
    ("trades", "trades/{sym}/"),
    ("bookDepth", "bookDepth/{sym}/"),
    ("metrics", "metrics/{sym}/"),
    ("fundingRate", "fundingRate/{sym}/"),
    ("liquidationSnapshot", "liquidationSnapshot/{sym}/"),
)

_MONTHLY_RE = re.compile(r"-(\d{4}-\d{2})\.zip$")
_DAILY_RE = re.compile(r"-(\d{4}-\d{2}-\d{2})\.zip$")


def _ms_to_utc_str(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def parse_s3_list_xml(xml_text: str) -> tuple[list[tuple[str, int]], bool, str | None]:
    """Parse an S3 ListObjectsV2 XML response into ``(zip_entries, truncated, next_token)``."""
    root = ET.fromstring(xml_text)
    entries: list[tuple[str, int]] = []
    is_truncated = False
    next_token: str | None = None

    for child in root:
        name = _strip_ns(child.tag)
        if name == "IsTruncated":
            is_truncated = (child.text or "").strip().lower() == "true"
        elif name == "NextContinuationToken":
            tok = (child.text or "").strip()
            next_token = tok if tok else None
        elif name == "Contents":
            key = ""
            size = 0
            for field in child:
                fname = _strip_ns(field.tag)
                if fname == "Key":
                    key = (field.text or "").strip()
                elif fname == "Size":
                    size = int((field.text or "0").strip())
            if key.endswith(".zip"):
                entries.append((key, size))

    return entries, is_truncated, next_token


def _iter_months(start_ym: str, end_ym: str) -> list[str]:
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


def _iter_days(start_d: date, end_d: date) -> list[str]:
    out: list[str] = []
    cur = start_d
    while cur <= end_d:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _mb(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024.0 * 1024.0), 2)


def _summarize_cadence(
    entries: list[tuple[str, int]],
    is_monthly: bool,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Summarize monthly or daily zip entries into period map + size/gap stats."""
    pattern = _MONTHLY_RE if is_monthly else _DAILY_RE
    by_period: dict[str, int] = {}
    for key, size in entries:
        m = pattern.search(key)
        if m:
            by_period[m.group(1)] = size

    if not by_period:
        return {}, {
            "file_count": 0,
            "first": None,
            "last": None,
            "missing_count": 0,
            "missing_sample": [],
            "total_mb": 0.0,
            "median_file_mb": None,
            "p95_file_mb": None,
            "max_file_mb": None,
            "max_file_period": None,
        }

    periods = sorted(by_period)
    first_p, last_p = periods[0], periods[-1]
    expected = (
        _iter_months(first_p, last_p)
        if is_monthly
        else _iter_days(date.fromisoformat(first_p), date.fromisoformat(last_p))
    )
    missing = [p for p in expected if p not in by_period]

    sizes = np.asarray([by_period[p] for p in periods], dtype=np.float64)
    max_p = max(periods, key=lambda p: by_period[p])

    return by_period, {
        "file_count": len(periods),
        "first": first_p,
        "last": last_p,
        "missing_count": len(missing),
        "missing_sample": missing[:10],
        "total_mb": _mb(float(np.sum(sizes))),
        "median_file_mb": _mb(float(np.median(sizes))),
        "p95_file_mb": _mb(float(np.percentile(sizes, 95))),
        "max_file_mb": _mb(by_period[max_p]),
        "max_file_period": max_p,
    }


def summarize_archive_entries(
    monthly_entries: list[tuple[str, int]],
    daily_entries: list[tuple[str, int]],
    start_date: date = RESEARCH_START,
    dev_end: date = DEV_END,
    holdout_end: date = HOLDOUT_END,
) -> dict[str, Any]:
    """Combine monthly & daily S3 entries into non-overlapping Phase 4 coverage & size stats."""
    m_map, m_stats = _summarize_cadence(monthly_entries, is_monthly=True)
    d_map, d_stats = _summarize_cadence(daily_entries, is_monthly=False)

    # Effective first/last date across both cadences
    first_candidates: list[str] = []
    last_candidates: list[str] = []
    if m_stats["first"]:
        first_candidates.append(f"{m_stats['first']}-01")
        ly, lm = map(int, m_stats["last"].split("-"))
        last_candidates.append(date(ly, lm, monthrange(ly, lm)[1]).isoformat())
    if d_stats["first"]:
        first_candidates.append(d_stats["first"])
        last_candidates.append(d_stats["last"])

    effective_first = min(first_candidates) if first_candidates else None
    effective_last = max(last_candidates) if last_candidates else None

    if m_map and d_map:
        cadence = "monthly+daily"
    elif m_map:
        cadence = "monthly_only"
    elif d_map:
        cadence = "daily_only"
    else:
        cadence = "unavailable"

    # Compute deduplicated dev (start_date..dev_end) and holdout (dev_end+1..holdout_end) sizes
    def _range_bytes(r_start: date, r_end: date) -> int:
        total = 0
        y, m = r_start.year, r_start.month
        while (y, m) <= (r_end.year, r_end.month):
            ym = f"{y:04d}-{m:02d}"
            first_day = date(y, m, 1)
            last_day = date(y, m, monthrange(y, m)[1])
            full_month_in_range = first_day >= r_start and last_day <= r_end
            if full_month_in_range and ym in m_map:
                total += m_map[ym]
            else:
                d_cur = max(first_day, r_start)
                d_stop = min(last_day, r_end)
                while d_cur <= d_stop:
                    total += d_map.get(d_cur.isoformat(), 0)
                    d_cur += timedelta(days=1)
            if m == 12:
                y, m = y + 1, 1
            else:
                m += 1
        return total

    dev_bytes = _range_bytes(start_date, dev_end)
    holdout_bytes = _range_bytes(dev_end + timedelta(days=1), holdout_end)

    return {
        "available": cadence != "unavailable",
        "cadence": cadence,
        "effective_first": effective_first,
        "effective_last": effective_last,
        "dev_size_mb": _mb(dev_bytes),
        "holdout_size_mb": _mb(holdout_bytes),
        "total_phase4_mb": _mb(dev_bytes + holdout_bytes),
        "monthly": m_stats,
        "daily": d_stats,
    }


async def list_s3_prefix(
    session: aiohttp.ClientSession,
    sem: asyncio.Semaphore,
    prefix: str,
) -> list[tuple[str, int]]:
    """List all ``.zip`` objects and byte sizes under a Binance Vision S3 prefix."""
    all_entries: list[tuple[str, int]] = []
    token: str | None = None

    while True:
        params: dict[str, str] = {
            "list-type": "2",
            "prefix": prefix,
            "max-keys": "1000",
        }
        if token:
            params["continuation-token"] = token

        xml_text: str | None = None
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                async with sem:
                    async with session.get(S3_VISION_URL, params=params) as resp:
                        resp.raise_for_status()
                        xml_text = await resp.text()
                break
            except Exception as exc:
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))

        if xml_text is None:
            raise RuntimeError(f"S3 listing failed for prefix {prefix}: {last_exc}")

        page_entries, truncated, next_token = parse_s3_list_xml(xml_text)
        all_entries.extend(page_entries)
        if not truncated or not next_token:
            break
        token = next_token

    return all_entries


async def probe_binance_rest(
    session: aiohttp.ClientSession,
    rest_base: str,
    symbols: tuple[str, ...] = SYMBOLS,
) -> dict[str, Any]:
    """Run tiny read-only REST probes against Binance Futures public endpoints."""
    base = rest_base.rstrip("/")
    out: dict[str, Any] = {"rest_base": base, "symbols": {}, "endpoints": {}}

    # 1. Exchange info -> exact onboardDate
    try:
        async with session.get(f"{base}/fapi/v1/exchangeInfo") as resp:
            status = resp.status
            data = await resp.json() if status == 200 else {}
        sym_map = {s["symbol"]: s for s in data.get("symbols", []) if isinstance(s, dict)}
        for sym in symbols:
            info = sym_map.get(sym)
            if info:
                out["symbols"][sym] = {
                    "status": info.get("status"),
                    "onboard_utc": _ms_to_utc_str(info.get("onboardDate")),
                }
        out["endpoints"]["exchangeInfo"] = {"http_status": status}
    except Exception as exc:
        out["endpoints"]["exchangeInfo"] = {"error": str(exc)}

    # 2. Earliest SOLUSDT 1m kline from 2020-09-14
    start_ms = int(datetime(2020, 9, 14, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    try:
        async with session.get(
            f"{base}/fapi/v1/klines",
            params={"symbol": "SOLUSDT", "interval": "1m", "startTime": start_ms, "limit": 1},
        ) as resp:
            status = resp.status
            rows = await resp.json() if status == 200 else []
        first_ts = _ms_to_utc_str(int(rows[0][0])) if rows else None
        out["endpoints"]["sol_klines_1m"] = {"http_status": status, "earliest_utc": first_ts}
    except Exception as exc:
        out["endpoints"]["sol_klines_1m"] = {"error": str(exc)}

    # 3. Earliest SOLUSDT funding rate from 2020-09-14
    try:
        async with session.get(
            f"{base}/fapi/v1/fundingRate",
            params={"symbol": "SOLUSDT", "startTime": start_ms, "limit": 1},
        ) as resp:
            status = resp.status
            rows = await resp.json() if status == 200 else []
        first_ts = _ms_to_utc_str(int(rows[0]["fundingTime"])) if rows else None
        out["endpoints"]["sol_fundingRate"] = {"http_status": status, "earliest_utc": first_ts}
    except Exception as exc:
        out["endpoints"]["sol_fundingRate"] = {"error": str(exc)}

    # 4. Open interest history endpoint check
    try:
        async with session.get(
            f"{base}/futures/data/openInterestHist",
            params={"symbol": "SOLUSDT", "period": "5m", "limit": 500},
        ) as resp:
            status = resp.status
            rows = await resp.json() if status == 200 else []
        first_ts = _ms_to_utc_str(int(rows[0]["timestamp"])) if rows else None
        last_ts = _ms_to_utc_str(int(rows[-1]["timestamp"])) if rows else None
        out["endpoints"]["sol_openInterestHist_5m"] = {
            "http_status": status,
            "rows_returned": len(rows) if isinstance(rows, list) else 0,
            "sample_first_utc": first_ts,
            "sample_last_utc": last_ts,
        }
    except Exception as exc:
        out["endpoints"]["sol_openInterestHist_5m"] = {"error": str(exc)}

    # 5. Public forceOrders (liquidations) availability check
    try:
        async with session.get(
            f"{base}/fapi/v1/allForceOrders",
            params={"symbol": "SOLUSDT", "limit": 1},
        ) as resp:
            status = resp.status
            body = await resp.text()
        out["endpoints"]["sol_allForceOrders"] = {
            "http_status": status,
            "detail": body[:160],
        }
    except Exception as exc:
        out["endpoints"]["sol_allForceOrders"] = {"error": str(exc)}

    return out


def scan_local_historical_cache(hist_dir: Path) -> list[dict[str, Any]]:
    """Scan existing local Parquet files under ``data/historical/binance``."""
    if not hist_dir.exists():
        return []

    rows: list[dict[str, Any]] = []
    for ds_dir in sorted(hist_dir.iterdir()):
        if not ds_dir.is_dir():
            continue
        for sym_dir in sorted(ds_dir.glob("symbol=*")):
            if not sym_dir.is_dir():
                continue
            files = sorted(
                p for p in sym_dir.glob("*.parquet") if p.is_file() and not p.name.startswith(".")
            )
            if not files:
                continue
            total_bytes = sum(p.stat().st_size for p in files)
            stems = [p.stem for p in files]
            rows.append(
                {
                    "dataset": ds_dir.name,
                    "symbol": sym_dir.name.removeprefix("symbol="),
                    "file_count": len(files),
                    "first_file": stems[0],
                    "last_file": stems[-1],
                    "size_mb": _mb(total_bytes),
                }
            )
    return rows


async def build_binance_inventory(
    data_dir: Path,
    rest_base: str = "https://fapi.binance.com",
    symbols: tuple[str, ...] = SYMBOLS,
    concurrency: int = 8,
) -> dict[str, Any]:
    """Run the full Step 2 read-only Binance Vision + REST + local-cache inventory."""
    sem = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(family=socket.AF_INET, limit=max(concurrency + 4, 12))
    timeout = aiohttp.ClientTimeout(total=30)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def _probe_one(sym: str, ds_name: str, rel_tmpl: str) -> tuple[str, str, dict[str, Any]]:
            rel = rel_tmpl.format(sym=sym)
            m_prefix = f"data/futures/um/monthly/{rel}"
            d_prefix = f"data/futures/um/daily/{rel}"
            m_entries, d_entries = await asyncio.gather(
                list_s3_prefix(session, sem, m_prefix),
                list_s3_prefix(session, sem, d_prefix),
            )
            return sym, ds_name, summarize_archive_entries(m_entries, d_entries)

        tasks = [
            _probe_one(sym, ds_name, rel_tmpl)
            for sym in symbols
            for ds_name, rel_tmpl in DATASETS
        ]
        rest_task = probe_binance_rest(session, rest_base, symbols=symbols)
        results, rest_info = await asyncio.gather(asyncio.gather(*tasks), rest_task)

    archives: dict[str, dict[str, Any]] = {sym: {} for sym in symbols}
    for sym, ds_name, summary in results:
        archives[sym][ds_name] = summary

    local_cache = scan_local_historical_cache(data_dir / "historical" / "binance")
    disk = shutil.disk_usage(data_dir if data_dir.exists() else Path("/"))

    return {
        "probed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "research_window": {
            "dev_start": RESEARCH_START.isoformat(),
            "dev_end": DEV_END.isoformat(),
            "holdout_start": HOLDOUT_START.isoformat(),
            "holdout_end": HOLDOUT_END.isoformat(),
        },
        "storage": {
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "disk_total_gb": round(disk.total / (1024**3), 2),
            "local_historical_cache_mb": round(sum(r["size_mb"] for r in local_cache), 2),
        },
        "local_cache": local_cache,
        "rest_probe": rest_info,
        "archives": archives,
    }


def _fmt_mb(val: float | None) -> str:
    if val is None:
        return "n/a"
    if val >= 1024.0:
        return f"{val / 1024.0:.2f} GB"
    return f"{val:.1f} MB"


def format_inventory_report(report: dict[str, Any]) -> str:
    """Render the Step 2 inventory dictionary as a compact, readable report."""
    st = report["storage"]
    lines = [
        "=" * 88,
        "PHASE 4 STEP 2 — BINANCE FREE HISTORICAL ARCHIVE INVENTORY (ZERO DATA DOWNLOADED)",
        f"Probed at : {report['probed_at_utc']}   |   Disk free: {st['disk_free_gb']:.1f} / {st['disk_total_gb']:.1f} GB",
        "=" * 88,
    ]

    lines.append("\n1. EXISTING LOCAL CACHE (data/historical/binance)")
    cache = report["local_cache"]
    if not cache:
        lines.append("  None found.")
    else:
        lines.append(f"  Total already cached: {st['local_historical_cache_mb']:.1f} MB")
        for r in cache:
            lines.append(
                f"    {r['dataset']:<20} | {r['symbol']:<4} | "
                f"{r['first_file']} -> {r['last_file']} ({r['file_count']:2d} files, {r['size_mb']:6.1f} MB)"
            )

    rp = report["rest_probe"]
    lines.append("\n2. BINANCE FUTURES PUBLIC REST METADATA")
    for sym, info in rp.get("symbols", {}).items():
        lines.append(f"  {sym:<8} : status={info.get('status')} | onboard={info.get('onboard_utc')}")
    for ep, info in rp.get("endpoints", {}).items():
        lines.append(f"  {ep:<24} : {info}")

    lines.append("\n3. DATA.BINANCE.VISION USD-M FUTURES ARCHIVES (2020-09-14 to 2026-12-31)")
    for sym, ds_map in report["archives"].items():
        lines.append(f"\n  [{sym}]")
        lines.append(
            f"  {'Dataset':<22} | {'Coverage':<23} | {'Cadence':<13} | "
            f"{'Dev Raw':>9} | {'Hold Raw':>9} | {'Max Mon':>9} | {'Max Day':>8} | {'Miss':>4}"
        )
        lines.append("  " + "-" * 114)
        for ds_name, info in ds_map.items():
            if not info["available"]:
                lines.append(f"  {ds_name:<22} | {'UNAVAILABLE':<23} | {'-':<13} | {'-':>9} | {'-':>9} | {'-':>9} | {'-':>8} | {'-':>4}")
                continue
            cov = f"{info['effective_first']}..{info['effective_last']}"
            miss = (
                info["monthly"]["missing_count"]
                if info["cadence"].startswith("monthly")
                else info["daily"]["missing_count"]
            )
            lines.append(
                f"  {ds_name:<22} | {cov:<23} | {info['cadence']:<13} | "
                f"{_fmt_mb(info['dev_size_mb']):>9} | {_fmt_mb(info['holdout_size_mb']):>9} | "
                f"{_fmt_mb(info['monthly']['max_file_mb']):>9} | {_fmt_mb(info['daily']['max_file_mb']):>8} | {miss:4d}"
            )

    lines.append("\n" + "=" * 88)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Phase 4 Step 2: Probe Binance free historical archive availability and sizes."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.orb_data_dir / "research" / "phase4" / "binance_inventory.json",
    )
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args(argv)

    report = asyncio.run(
        build_binance_inventory(
            data_dir=settings.orb_data_dir,
            rest_base=settings.binance_futures_rest_url,
            concurrency=args.concurrency,
        )
    )
    print(format_inventory_report(report))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved JSON inventory -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())