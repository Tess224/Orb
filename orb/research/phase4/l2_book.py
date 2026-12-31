"""Reusable L2 order-book state, Parquet streaming, and Binance diff replay.

Designed for low-memory streaming on 4 GB servers: reads Parquet files in small
batches and uses a bounded min-heap to locally order Binance snapshots, diffs,
and checkpoints by ``final_update_id``.
"""

from __future__ import annotations

import heapq
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq

_HOUR_FILE_RE = re.compile(r"^hour_(\d+)_(\d+)_(\d+)\.parquet$")
_BINANCE_TYPE_RANK: dict[str, int] = {
    "snapshot": 0,
    "diff": 1,
    "checkpoint": 2,
}


def ms_to_iso(ms: int | None) -> str | None:
    """Convert epoch milliseconds to compact UTC ISO-8601 string."""
    if ms is None:
        return None
    return (
        datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%f"
        )[:-3]
        + "Z"
    )


def parse_levels(raw_json: str) -> list[tuple[float, float]]:
    """Parse ``[[price, qty], ...]`` JSON into ``(float, float)`` pairs."""
    if not raw_json or raw_json == "[]":
        return []
    return [(float(lv[0]), float(lv[1])) for lv in json.loads(raw_json)]


def _file_sort_key(path: Path) -> tuple[int, int, int, int, str]:
    """Chronological sort key placing ``day.parquet`` before hourly chunks."""
    if path.name == "day.parquet":
        return (0, -1, -1, -1, path.name)
    m = _HOUR_FILE_RE.match(path.name)
    if m:
        return (1, int(m.group(1)), int(m.group(2)), int(m.group(3)), path.name)
    return (2, 0, 0, 0, path.name)


def list_venue_date_files(
    l2_dir: Path,
    venue: str,
    symbol: str = "SOL",
) -> list[tuple[str, list[Path]]]:
    """Discover non-temporary Parquet files per UTC date in chronological order."""
    symbol_dir = l2_dir / f"venue={venue}" / f"symbol={symbol}"
    if not symbol_dir.exists():
        return []

    results: list[tuple[str, list[Path]]] = []
    for date_dir in sorted(symbol_dir.glob("date=*")):
        if not date_dir.is_dir():
            continue
        date_str = date_dir.name.removeprefix("date=")
        files = [
            p
            for p in date_dir.glob("*.parquet")
            if p.is_file() and not p.name.startswith(".")
        ]
        files.sort(key=_file_sort_key)
        if files:
            results.append((date_str, files))
    return results


@dataclass(slots=True)
class RawL2Row:
    """Lightweight representation of one stored Parquet L2 row."""

    date_str: str
    event_type: str
    event_time_ms: int
    ingested_time_ms: int
    first_update_id: int
    final_update_id: int
    prev_final_update_id: int
    bids_json: str
    asks_json: str


def iter_parquet_rows(
    date_files: list[tuple[str, list[Path]]],
    batch_size: int = 5000,
) -> Iterator[RawL2Row]:
    """Stream L2 rows from Parquet files in bounded batches."""
    cols = [
        "event_type",
        "event_time_ms",
        "ingested_time_ms",
        "first_update_id",
        "final_update_id",
        "prev_final_update_id",
        "bids_json",
        "asks_json",
    ]
    for date_str, files in date_files:
        for path in files:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
                d = batch.to_pydict()
                ev_t, t_ev, t_in = d["event_type"], d["event_time_ms"], d["ingested_time_ms"]
                u_first, u_final, u_prev = (
                    d["first_update_id"],
                    d["final_update_id"],
                    d["prev_final_update_id"],
                )
                bids_c, asks_c = d["bids_json"], d["asks_json"]
                for i in range(len(ev_t)):
                    yield RawL2Row(
                        date_str=date_str,
                        event_type=str(ev_t[i]),
                        event_time_ms=int(t_ev[i]),
                        ingested_time_ms=int(t_in[i]),
                        first_update_id=int(u_first[i]),
                        final_update_id=int(u_final[i]),
                        prev_final_update_id=int(u_prev[i]),
                        bids_json=str(bids_c[i]),
                        asks_json=str(asks_c[i]),
                    )


def reorder_binance_rows(
    rows: Iterator[RawL2Row],
    window_size: int = 128,
) -> Iterator[RawL2Row]:
    """Bounded min-heap reorder by ``(final_update_id, type_rank, arrival_seq)``."""
    heap: list[tuple[int, int, int, RawL2Row]] = []
    for seq, row in enumerate(rows):
        rank = _BINANCE_TYPE_RANK.get(row.event_type, 3)
        heapq.heappush(heap, (row.final_update_id, rank, seq, row))
        if len(heap) > window_size:
            yield heapq.heappop(heap)[3]
    while heap:
        yield heapq.heappop(heap)[3]


class OrderBookState:
    """In-memory L2 order book with O(1) amortized top-of-book tracking."""

    __slots__ = ("bids", "asks", "best_bid", "best_ask")

    def __init__(self) -> None:
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.best_bid: float | None = None
        self.best_ask: float | None = None

    def load_snapshot(
        self,
        bid_levels: list[tuple[float, float]],
        ask_levels: list[tuple[float, float]],
    ) -> None:
        """Replace book contents with a full snapshot."""
        self.bids = {px: qty for px, qty in bid_levels if qty > 0.0}
        self.asks = {px: qty for px, qty in ask_levels if qty > 0.0}
        self.best_bid = max(self.bids) if self.bids else None
        self.best_ask = min(self.asks) if self.asks else None

    def apply_diff(
        self,
        bid_levels: list[tuple[float, float]],
        ask_levels: list[tuple[float, float]],
    ) -> None:
        """Apply incremental price-level updates (qty == 0 removes the level)."""
        bids = self.bids
        best_bid = self.best_bid
        recompute_bid = False
        for px, qty in bid_levels:
            if qty <= 0.0:
                if bids.pop(px, None) is not None and px == best_bid:
                    recompute_bid = True
            else:
                bids[px] = qty
                if best_bid is None or px > best_bid:
                    best_bid = px
        if recompute_bid:
            best_bid = max(bids) if bids else None
        self.best_bid = best_bid

        asks = self.asks
        best_ask = self.best_ask
        recompute_ask = False
        for px, qty in ask_levels:
            if qty <= 0.0:
                if asks.pop(px, None) is not None and px == best_ask:
                    recompute_ask = True
            else:
                asks[px] = qty
                if best_ask is None or px < best_ask:
                    best_ask = px
        if recompute_ask:
            best_ask = min(asks) if asks else None
        self.best_ask = best_ask

    def is_crossed(self) -> bool:
        return (
            self.best_bid is not None
            and self.best_ask is not None
            and self.best_bid >= self.best_ask
        )

    def mid_price(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return 0.5 * (self.best_bid + self.best_ask)

    def spread_bps(self) -> float | None:
        mid = self.mid_price()
        if mid is None or mid <= 0.0 or self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_ask - self.best_bid) / mid * 10_000.0

    def top_levels(
        self, n: int = 10
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Return top-N bids (descending) and top-N asks (ascending)."""
        return (
            heapq.nlargest(n, self.bids.items(), key=lambda kv: kv[0]),
            heapq.nsmallest(n, self.asks.items(), key=lambda kv: kv[0]),
        )

    def depth_snapshot_usd(self) -> dict[str, float]:
        """Compute top-1/5/20 and within-10bps USD notional depth."""
        mid = self.mid_price()
        if mid is None or mid <= 0.0:
            return {"top1_usd": 0.0, "top5_usd": 0.0, "top20_usd": 0.0, "within_10bps_usd": 0.0}

        top_bids, top_asks = self.top_levels(20)
        top1 = (top_bids[0][0] * top_bids[0][1] if top_bids else 0.0) + (
            top_asks[0][0] * top_asks[0][1] if top_asks else 0.0
        )
        top5 = sum(p * q for p, q in top_bids[:5]) + sum(p * q for p, q in top_asks[:5])
        top20 = sum(p * q for p, q in top_bids) + sum(p * q for p, q in top_asks)
        bid_cut, ask_cut = mid * 0.999, mid * 1.001
        within_10bps = sum(p * q for p, q in self.bids.items() if p >= bid_cut) + sum(
            p * q for p, q in self.asks.items() if p <= ask_cut
        )
        return {
            "top1_usd": top1,
            "top5_usd": top5,
            "top20_usd": top20,
            "within_10bps_usd": within_10bps,
        }


def compare_top_levels(
    replayed_book: OrderBookState,
    ckpt_bids: list[tuple[float, float]],
    ckpt_asks: list[tuple[float, float]],
    depth: int = 10,
) -> dict[str, Any]:
    """Compare replayed top-N levels against a REST checkpoint snapshot."""
    rep_bids, rep_asks = replayed_book.top_levels(depth)
    ref_bids = sorted([(p, q) for p, q in ckpt_bids if q > 0.0], reverse=True)[:depth]
    ref_asks = sorted([(p, q) for p, q in ckpt_asks if q > 0.0])[:depth]

    if not rep_bids or not rep_asks or not ref_bids or not ref_asks:
        return {
            "comparable": False,
            "best_bid_match": False,
            "best_ask_match": False,
            "best_bid_qty_match": False,
            "best_ask_qty_match": False,
            "mid_diff_bps": None,
            "top_n_price_match_pct": 0.0,
            "top_n_qty_match_pct": 0.0,
        }

    b_match = math.isclose(rep_bids[0][0], ref_bids[0][0], rel_tol=0.0, abs_tol=1e-9)
    a_match = math.isclose(rep_asks[0][0], ref_asks[0][0], rel_tol=0.0, abs_tol=1e-9)
    bq_match = b_match and math.isclose(rep_bids[0][1], ref_bids[0][1], rel_tol=1e-5, abs_tol=1e-8)
    aq_match = a_match and math.isclose(rep_asks[0][1], ref_asks[0][1], rel_tol=1e-5, abs_tol=1e-8)

    rep_mid = 0.5 * (rep_bids[0][0] + rep_asks[0][0])
    ref_mid = 0.5 * (ref_bids[0][0] + ref_asks[0][0])
    mid_diff = abs(rep_mid - ref_mid) / ref_mid * 10_000.0 if ref_mid > 0.0 else None

    total_slots = len(ref_bids) + len(ref_asks)
    px_ok = 0
    qty_ok = 0
    for rep_side, ref_side in ((rep_bids, ref_bids), (rep_asks, ref_asks)):
        for idx in range(min(len(rep_side), len(ref_side))):
            if math.isclose(rep_side[idx][0], ref_side[idx][0], rel_tol=0.0, abs_tol=1e-9):
                px_ok += 1
                if math.isclose(rep_side[idx][1], ref_side[idx][1], rel_tol=1e-5, abs_tol=1e-8):
                    qty_ok += 1

    return {
        "comparable": True,
        "best_bid_match": b_match,
        "best_ask_match": a_match,
        "best_bid_qty_match": bq_match,
        "best_ask_qty_match": aq_match,
        "mid_diff_bps": round(mid_diff, 4) if mid_diff is not None else None,
        "top_n_price_match_pct": round(100.0 * px_ok / total_slots, 2) if total_slots else 0.0,
        "top_n_qty_match_pct": round(100.0 * qty_ok / total_slots, 2) if total_slots else 0.0,
    }


@dataclass
class BinanceL2Reconstructor:
    """Replays Binance Futures snapshots, diffs, and checkpoints and audits fidelity."""

    sample_every: int = 20
    book: OrderBookState = field(default_factory=OrderBookState)
    initialized: bool = False
    synced: bool = False
    awaiting_bridge: bool = False
    snapshot_last_id: int | None = None
    cur_u: int | None = None

    snapshots_seen: int = 0
    checkpoints_seen: int = 0
    diffs_seen: int = 0
    diffs_applied_synced: int = 0
    diffs_skipped_pre_snapshot: int = 0
    diffs_skipped_unsynced: int = 0
    duplicate_rows: int = 0

    bridge_successes: int = 0
    bridge_failures: int = 0
    bridge_failure_samples: list[dict[str, Any]] = field(default_factory=list)
    sequence_gaps: int = 0
    sequence_gap_samples: list[dict[str, Any]] = field(default_factory=list)
    crossed_books_after_diff: int = 0

    exact_id_checks: list[dict[str, Any]] = field(default_factory=list)
    mid_batch_checks: list[dict[str, Any]] = field(default_factory=list)
    post_gap_resets: int = 0
    stale_late_checkpoints: int = 0

    spread_bps_samples: list[float] = field(default_factory=list)
    top1_usd_samples: list[float] = field(default_factory=list)
    top5_usd_samples: list[float] = field(default_factory=list)
    top20_usd_samples: list[float] = field(default_factory=list)
    within_10bps_usd_samples: list[float] = field(default_factory=list)

    _last_key: tuple[str, int] | None = None

    def process(self, row: RawL2Row) -> None:
        """Process one Binance L2 row in ``(final_update_id, type_rank)`` order."""
        key = (row.event_type, row.final_update_id)
        if key == self._last_key:
            self.duplicate_rows += 1
            return
        self._last_key = key

        if row.event_type == "snapshot":
            self._handle_snapshot(row)
        elif row.event_type == "checkpoint":
            self._handle_checkpoint(row)
        elif row.event_type == "diff":
            self._handle_diff(row)

    def _reset_to_snapshot(self, bids: list[tuple[float, float]], asks: list[tuple[float, float]], last_id: int) -> None:
        self.book.load_snapshot(bids, asks)
        self.initialized = True
        self.synced = False
        self.awaiting_bridge = True
        self.snapshot_last_id = last_id
        self.cur_u = last_id

    def _handle_snapshot(self, row: RawL2Row) -> None:
        self.snapshots_seen += 1
        self._reset_to_snapshot(parse_levels(row.bids_json), parse_levels(row.asks_json), row.final_update_id)

    def _handle_checkpoint(self, row: RawL2Row) -> None:
        self.checkpoints_seen += 1
        bids = parse_levels(row.bids_json)
        asks = parse_levels(row.asks_json)
        ckpt_id = row.final_update_id

        if not self.initialized or not self.synced:
            if self.initialized and not self.awaiting_bridge:
                self.post_gap_resets += 1
            self._reset_to_snapshot(bids, asks, ckpt_id)
            return

        assert self.cur_u is not None
        if ckpt_id == self.cur_u:
            cmp = compare_top_levels(self.book, bids, asks, depth=10)
            cmp["event_time_utc"] = ms_to_iso(row.event_time_ms)
            cmp["update_id"] = ckpt_id
            self.exact_id_checks.append(cmp)
        elif ckpt_id > self.cur_u:
            cmp = compare_top_levels(self.book, bids, asks, depth=10)
            cmp["event_time_utc"] = ms_to_iso(row.event_time_ms)
            cmp["id_delta"] = ckpt_id - self.cur_u
            self.mid_batch_checks.append(cmp)
        else:
            self.stale_late_checkpoints += 1

    def _handle_diff(self, row: RawL2Row) -> None:
        self.diffs_seen += 1
        if not self.initialized:
            self.diffs_skipped_pre_snapshot += 1
            return

        if self.awaiting_bridge:
            assert self.snapshot_last_id is not None
            snap_id = self.snapshot_last_id
            if row.final_update_id <= snap_id:
                self.diffs_skipped_pre_snapshot += 1
                return

            valid_bridge = (
                row.first_update_id <= snap_id <= row.final_update_id
                or row.prev_final_update_id == snap_id
                or row.first_update_id == snap_id + 1
            )
            if valid_bridge:
                self.book.apply_diff(parse_levels(row.bids_json), parse_levels(row.asks_json))
                self.cur_u = row.final_update_id
                self.awaiting_bridge = False
                self.synced = True
                self.bridge_successes += 1
                self.diffs_applied_synced += 1
                self._record_metrics()
            else:
                self.bridge_failures += 1
                self.awaiting_bridge = False
                self.synced = False
                self.diffs_skipped_unsynced += 1
                if len(self.bridge_failure_samples) < 5:
                    self.bridge_failure_samples.append(
                        {
                            "event_time_utc": ms_to_iso(row.event_time_ms),
                            "snapshot_id": snap_id,
                            "U": row.first_update_id,
                            "u": row.final_update_id,
                            "pu": row.prev_final_update_id,
                        }
                    )
            return

        if not self.synced:
            self.diffs_skipped_unsynced += 1
            return

        assert self.cur_u is not None
        if row.prev_final_update_id != self.cur_u:
            self.sequence_gaps += 1
            self.synced = False
            self.diffs_skipped_unsynced += 1
            if len(self.sequence_gap_samples) < 10:
                self.sequence_gap_samples.append(
                    {
                        "event_time_utc": ms_to_iso(row.event_time_ms),
                        "prev_u": self.cur_u,
                        "pu": row.prev_final_update_id,
                        "U": row.first_update_id,
                        "u": row.final_update_id,
                    }
                )
            return

        self.book.apply_diff(parse_levels(row.bids_json), parse_levels(row.asks_json))
        self.cur_u = row.final_update_id
        self.diffs_applied_synced += 1
        self._record_metrics()

    def _record_metrics(self) -> None:
        if self.book.is_crossed():
            self.crossed_books_after_diff += 1
        if self.diffs_applied_synced % self.sample_every == 0:
            sp = self.book.spread_bps()
            if sp is not None:
                self.spread_bps_samples.append(sp)
            depth = self.book.depth_snapshot_usd()
            if depth["top1_usd"] > 0.0:
                self.top1_usd_samples.append(depth["top1_usd"])
                self.top5_usd_samples.append(depth["top5_usd"])
                self.top20_usd_samples.append(depth["top20_usd"])
                self.within_10bps_usd_samples.append(depth["within_10bps_usd"])