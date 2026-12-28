"""Bounded Zstandard-compressed Parquet writer for full L2 order-book capture.

Layout:
    <base_dir>/venue=<venue>/symbol=<symbol>/date=<YYYY-MM-DD>/hour_<HH>_<seq>.parquet

Once a UTC day ends, compact_completed_days() merges all hourly chunks for that
date into a single sorted, Zstd-compressed day.parquet file atomically.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

L2EventType = Literal["snapshot", "diff", "checkpoint"]

L2_ARROW_SCHEMA = pa.schema(
    [
        ("venue", pa.string()),
        ("symbol", pa.string()),
        ("event_type", pa.string()),
        ("event_time_ms", pa.int64()),
        ("ingested_time_ms", pa.int64()),
        ("first_update_id", pa.int64()),
        ("final_update_id", pa.int64()),
        ("prev_final_update_id", pa.int64()),
        ("bids_json", pa.string()),
        ("asks_json", pa.string()),
    ]
)


@dataclass(slots=True)
class L2EventRecord:
    """One raw L2 snapshot, diff update, or periodic full-book checkpoint."""

    venue: str
    symbol: str
    event_type: L2EventType
    event_time_ms: int
    ingested_time_ms: int
    first_update_id: int
    final_update_id: int
    prev_final_update_id: int
    bids_json: str
    asks_json: str


class ParquetL2Writer:
    """Thread-safe, memory-bounded Parquet writer with hourly chunks & daily compaction."""

    def __init__(
        self,
        base_dir: Path,
        max_buffer_events: int = 10_000,
        flush_interval_sec: int = 60,
        on_drop: Callable[[str, int], None] | None = None,
    ) -> None:
        self._base_dir = Path(base_dir)
        self._max_buffer_events = max_buffer_events
        self._flush_interval_sec = flush_interval_sec
        self._on_drop = on_drop
        self._lock = threading.Lock()
        self._buffer: list[L2EventRecord] = []
        self._dropped_total: int = 0
        self._chunk_seq: int = 0

    @property
    def dropped_total(self) -> int:
        with self._lock:
            return self._dropped_total

    @property
    def buffered_count(self) -> int:
        with self._lock:
            return len(self._buffer)

    def append(self, record: L2EventRecord) -> bool:
        """Append one L2 record into the bounded buffer.

        Returns False and increments dropped_total if the buffer is full
        (protects the 4 GB VPS against out-of-memory crashes).
        """
        dropped_venue: str | None = None
        with self._lock:
            if len(self._buffer) >= self._max_buffer_events:
                self._dropped_total += 1
                dropped_venue = record.venue
            else:
                self._buffer.append(record)
                return True

        if dropped_venue is not None and self._on_drop is not None:
            self._on_drop(dropped_venue, 1)
        return False

    def flush(self) -> int:
        """Write all buffered events into hourly Zstd-compressed Parquet chunks."""
        with self._lock:
            if not self._buffer:
                return 0
            batch = self._buffer
            self._buffer = []

        # Group by (venue, symbol, utc_date, utc_hour)
        grouped: dict[tuple[str, str, str, str], list[L2EventRecord]] = {}
        for rec in batch:
            dt = datetime.fromtimestamp(rec.event_time_ms / 1000.0, tz=timezone.utc)
            key = (rec.venue, rec.symbol, dt.strftime("%Y-%m-%d"), dt.strftime("%H"))
            grouped.setdefault(key, []).append(rec)

        written = 0
        ts_tag = int(time.time() * 1000)
        for (venue, symbol, date_str, hour_str), records in grouped.items():
            part_dir = (
                self._base_dir
                / f"venue={venue}"
                / f"symbol={symbol}"
                / f"date={date_str}"
            )
            part_dir.mkdir(parents=True, exist_ok=True)
            self._chunk_seq += 1
            final_path = part_dir / f"hour_{hour_str}_{ts_tag}_{self._chunk_seq}.parquet"
            tmp_path = part_dir / f".{final_path.name}.tmp"

            table = self._records_to_table(records)
            pq.write_table(table, tmp_path, compression="zstd")
            os.replace(tmp_path, final_path)
            written += len(records)

        return written

    def compact_completed_days(self, now_utc: datetime | None = None) -> int:
        """Merge hourly chunks from finished UTC days into one sorted day.parquet."""
        if not self._base_dir.exists():
            return 0
        now = now_utc or datetime.now(timezone.utc)
        today_str = now.astimezone(timezone.utc).strftime("%Y-%m-%d")
        compacted_days = 0

        for date_dir in sorted(self._base_dir.glob("venue=*/symbol=*/date=*")):
            if not date_dir.is_dir():
                continue
            date_str = date_dir.name.removeprefix("date=")
            if date_str >= today_str:
                continue

            hour_files = sorted(date_dir.glob("hour_*.parquet"))
            if not hour_files:
                continue

            day_file = date_dir / "day.parquet"
            sources = ([day_file] if day_file.exists() else []) + hour_files

            try:
                tables = [pq.read_table(p, schema=L2_ARROW_SCHEMA) for p in sources]
                combined = pa.concat_tables(tables)
                combined = combined.sort_by(
                    [("event_time_ms", "ascending"), ("final_update_id", "ascending")]
                )
                tmp_day = date_dir / ".day.parquet.tmp"
                pq.write_table(combined, tmp_day, compression="zstd")
                os.replace(tmp_day, day_file)

                for chunk in hour_files:
                    chunk.unlink(missing_ok=True)
                compacted_days += 1
                logger.info(
                    "Compacted %d chunks into %s (%d rows)",
                    len(hour_files),
                    day_file,
                    combined.num_rows,
                )
            except Exception as exc:
                logger.error("Failed to compact %s: %s", date_dir, exc)

        return compacted_days

    async def run_flush_loop(self, stop_event: asyncio.Event) -> None:
        """Periodically flush buffered L2 rows and compact finished UTC days."""
        ticks = 0
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._flush_interval_sec)
                break
            except asyncio.TimeoutError:
                pass

            try:
                written = await asyncio.to_thread(self.flush)
                if written > 0:
                    logger.debug("Flushed %d SOL L2 records to Parquet", written)
                ticks += 1
                if ticks % 30 == 0:
                    await asyncio.to_thread(self.compact_completed_days)
            except Exception as exc:
                logger.error("Parquet L2 flush error: %s", exc)

    @staticmethod
    def _records_to_table(records: list[L2EventRecord]) -> pa.Table:
        return pa.table(
            {
                "venue": [r.venue for r in records],
                "symbol": [r.symbol for r in records],
                "event_type": [r.event_type for r in records],
                "event_time_ms": [r.event_time_ms for r in records],
                "ingested_time_ms": [r.ingested_time_ms for r in records],
                "first_update_id": [r.first_update_id for r in records],
                "final_update_id": [r.final_update_id for r in records],
                "prev_final_update_id": [r.prev_final_update_id for r in records],
                "bids_json": [r.bids_json for r in records],
                "asks_json": [r.asks_json for r in records],
            },
            schema=L2_ARROW_SCHEMA,
        )