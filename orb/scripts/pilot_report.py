"""24-hour pilot storage, throughput, and feed-health report.

Run inside Docker on AWS Lightsail:
    sudo docker compose exec recorder python -m orb.scripts.pilot_report
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import asyncpg
import duckdb

from orb.core.config import get_settings


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total_bytes / (1024 * 1024)


def _read_mem_mb() -> tuple[float, float] | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    vals: dict[str, float] = {}
    for line in meminfo.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
            vals[parts[0]] = float(parts[1]) / 1024.0
    if "MemTotal:" in vals and "MemAvailable:" in vals:
        used = vals["MemTotal:"] - vals["MemAvailable:"]
        return used, vals["MemTotal:"]
    return None


def _print_parquet_stats(l2_dir: Path) -> None:
    print("\n=== 1. SOL FULL L2 PARQUET STORAGE ===")
    parquet_files = list(l2_dir.glob("venue=*/symbol=*/date=*/*.parquet"))
    if not parquet_files:
        print("No SOL L2 Parquet files found yet (wait ~60s for first flush).")
        return

    for venue_dir in sorted(l2_dir.glob("venue=*")):
        size_mb = _dir_size_mb(venue_dir)
        file_count = len(list(venue_dir.rglob("*.parquet")))
        print(f"  {venue_dir.name:<18} | {size_mb:8.2f} MB | {file_count} Parquet file(s)")

    total_mb = _dir_size_mb(l2_dir)
    print(f"  TOTAL L2 DISK      | {total_mb:8.2f} MB")

    glob_pattern = str(l2_dir / "venue=*" / "symbol=*" / "date=*" / "*.parquet")
    con = duckdb.connect()
    rows = con.execute(
        f"""
        SELECT
            venue,
            event_type,
            COUNT(*) AS events,
            ROUND((MAX(event_time_ms) - MIN(event_time_ms)) / 3600000.0, 2) AS hours_span
        FROM read_parquet('{glob_pattern}')
        GROUP BY venue, event_type
        ORDER BY venue, event_type
        """
    ).fetchall()
    con.close()

    print("\n  Venue        | Type       |      Events | Span (hrs) | Est. MB/day")
    print("  " + "-" * 68)
    for venue, ev_type, count, hours in rows:
        venue_mb = _dir_size_mb(l2_dir / f"venue={venue}")
        est_day = (venue_mb / hours * 24.0) if (hours and hours > 0.05) else 0.0
        print(f"  {venue:<12} | {ev_type:<10} | {count:11,d} | {hours:10.2f} | {est_day:10.1f}")


async def _print_postgres_stats(dsn: str) -> None:
    print("\n=== 2. POSTGRESQL STORAGE & FEED HEALTH ===")
    conn = await asyncpg.connect(dsn)
    try:
        db_size = await conn.fetchval(
            "SELECT pg_size_pretty(pg_database_size(current_database()))"
        )
        print(f"  Total PostgreSQL DB size: {db_size}")

        tables = [
            "instruments",
            "candles_1m",
            "mark_candles_1m",
            "candles_1h_backfill",
            "funding_rates",
            "market_context_1m",
            "orderbook_summary_1m",
            "trade_flow_1m",
            "liquidations",
            "recorder_health",
        ]
        print("\n  Table                 |       Rows | Disk Size")
        print("  " + "-" * 48)
        for tbl in tables:
            cnt = await conn.fetchval(f"SELECT COUNT(*) FROM {tbl}")
            sz = await conn.fetchval("SELECT pg_size_pretty(pg_total_relation_size($1))", tbl)
            print(f"  {tbl:<21} | {cnt:10,d} | {sz}")

        health_rows = await conn.fetch(
            """
            SELECT
                venue,
                stream_name,
                COUNT(*) AS checks,
                SUM(CASE WHEN status = 'stale' THEN 1 ELSE 0 END) AS stale_checks,
                MAX(reconnect_count) AS reconnects,
                MAX(dropped_events) AS dropped,
                ROUND(AVG(ingestion_lag_ms)::numeric, 1) AS avg_lag_ms
            FROM recorder_health
            WHERE checked_at_utc >= NOW() - INTERVAL '24 hours'
            GROUP BY venue, stream_name
            ORDER BY venue, stream_name
            """
        )
        print("\n  Last 24h Stream Health:")
        print("  Venue        | Stream           | Checks | Stale | Reconn | Drops | Avg Lag (ms)")
        print("  " + "-" * 80)
        for r in health_rows:
            lag = f"{r['avg_lag_ms']}" if r["avg_lag_ms"] is not None else "n/a"
            print(
                f"  {r['venue']:<12} | {r['stream_name']:<16} | {r['checks']:6d} | "
                f"{r['stale_checks']:5d} | {r['reconnects']:6d} | {r['dropped']:5d} | {lag}"
            )
    finally:
        await conn.close()


def _print_system_stats(data_dir: Path) -> None:
    print("\n=== 3. SERVER RESOURCES ===")
    disk = shutil.disk_usage(data_dir if data_dir.exists() else Path("/"))
    used_gb = disk.used / (1024**3)
    total_gb = disk.total / (1024**3)
    free_gb = disk.free / (1024**3)
    print(f"  Disk : {used_gb:.1f} GB used / {total_gb:.1f} GB total ({free_gb:.1f} GB free)")

    mem = _read_mem_mb()
    if mem is not None:
        used_mb, total_mb = mem
        print(f"  RAM  : {used_mb:.0f} MB used / {total_mb:.0f} MB total")


async def main() -> None:
    settings = get_settings()
    _print_parquet_stats(settings.orb_data_dir / "l2")
    await _print_postgres_stats(settings.database_url)
    _print_system_stats(settings.orb_data_dir)
    print()


if __name__ == "__main__":
    asyncio.run(main())