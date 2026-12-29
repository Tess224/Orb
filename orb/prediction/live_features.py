"""Live Binance Futures feature assembly reusing exact Phase 2 causal logic.

Fetches trailing public Binance USD-M Futures history (no API key needed) and
routes it through orb.research.features.compute_hourly_features_from_frame and
compute_touch_features_from_arrays so live V1 features have ZERO train-vs-live
drift from Hour 1.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import aiohttp
import numpy as np
import pandas as pd

from orb.research.features import (
    HOUR_MS,
    MIN_MS,
    attach_cross_market_features,
    compute_hourly_features_from_frame,
    compute_touch_features_from_arrays,
)

logger = logging.getLogger(__name__)

PRIMARY_SYMBOLS: tuple[str, ...] = ("BTC", "ETH", "SOL")
FIVE_MIN_MS = 300_000


def aggregate_5m_mark_bars_to_hourly(
    bars_5m: list[list[Any]],
    decision_time_ms: int,
) -> pd.DataFrame:
    """Aggregate Binance 5m markPriceKlines into exact hourly rv_5m and mark_close.

    Matches the 5-minute log-return realized variance logic in
    orb/research/volatility.py and orb/research/features.py.
    """
    rows = []
    for k in bars_5m:
        open_ms = int(k[0])
        if open_ms >= decision_time_ms:
            continue
        o = float(k[1])
        c = float(k[4])
        if o > 0.0 and c > 0.0:
            rows.append((open_ms, o, c))

    if not rows:
        return pd.DataFrame(
            columns=["decision_time_ms", "bins_5m", "mark_close", "rv_5m"]
        )

    df = pd.DataFrame(rows, columns=["bucket_5m", "open_5m", "close_5m"])
    df = df.sort_values("bucket_5m").drop_duplicates("bucket_5m", keep="last").reset_index(drop=True)

    prev_bucket = df["bucket_5m"].shift(1)
    prev_close = df["close_5m"].shift(1)
    is_consec = prev_bucket == (df["bucket_5m"] - FIVE_MIN_MS)
    r5 = np.where(
        is_consec,
        np.log(df["close_5m"] / prev_close),
        np.log(df["close_5m"] / df["open_5m"]),
    )
    df["r5_sq"] = r5 * r5
    df["hour_start_ms"] = (df["bucket_5m"] // HOUR_MS) * HOUR_MS

    grouped = (
        df.groupby("hour_start_ms", as_index=False)
        .agg(
            bins_5m=("r5_sq", "count"),
            mark_close=("close_5m", "last"),
            rv_5m=("r5_sq", "sum"),
        )
        .sort_values("hour_start_ms")
    )
    grouped["decision_time_ms"] = grouped["hour_start_ms"].astype(np.int64) + HOUR_MS
    return grouped[["decision_time_ms", "bins_5m", "mark_close", "rv_5m"]]


def assemble_live_raw_hourly_frame(
    symbol: str,
    decision_time_ms: int,
    klines_1h: list[list[Any]],
    mark_5m: list[list[Any]],
    index_1h: list[list[Any]],
    funding_hist: list[dict[str, Any]],
    oi_1h: list[dict[str, Any]],
    toptrader_ls_1h: list[dict[str, Any]],
    account_ls_1h: list[dict[str, Any]],
    taker_ls_1h: list[dict[str, Any]],
    lookback_hours: int = 360,
) -> pd.DataFrame:
    """Build the exact hourly input frame expected by compute_hourly_features_from_frame."""
    start_ms = decision_time_ms - (lookback_hours - 1) * HOUR_MS
    grid = pd.DataFrame(
        {"decision_time_ms": np.arange(start_ms, decision_time_ms + HOUR_MS, HOUR_MS, dtype=np.int64)}
    )

    # 1. Trade klines 1h (closed iff open_time + 1h <= decision_time_ms)
    k_rows = []
    for k in klines_1h:
        open_ms = int(k[0])
        dec_ms = open_ms + HOUR_MS
        if dec_ms > decision_time_ms:
            continue
        o, h, l, c = float(k[1]), float(k[2]), float(k[3]), float(k[4])
        if o > 0.0 and c > 0.0:
            k_rows.append(
                {
                    "decision_time_ms": dec_ms,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume_quote": float(k[7]),
                    "trade_count": float(k[8]),
                    "taker_buy_quote": float(k[10]),
                }
            )
    df_k = pd.DataFrame(k_rows) if k_rows else pd.DataFrame(
        columns=["decision_time_ms", "open", "high", "low", "close", "volume_quote", "trade_count", "taker_buy_quote"]
    )
    if not df_k.empty:
        df_k = df_k.drop_duplicates("decision_time_ms", keep="last")

    # 2. Mark 5m -> hourly rv_5m & mark_close
    df_m = aggregate_5m_mark_bars_to_hourly(mark_5m, decision_time_ms=decision_time_ms)

    # 3. Index 1h close
    ix_rows = []
    for k in index_1h:
        dec_ms = int(k[0]) + HOUR_MS
        c = float(k[4])
        if dec_ms <= decision_time_ms and c > 0.0:
            ix_rows.append({"decision_time_ms": dec_ms, "index_close": c})
    df_ix = pd.DataFrame(ix_rows).drop_duplicates("decision_time_ms", keep="last") if ix_rows else pd.DataFrame(
        columns=["decision_time_ms", "index_close"]
    )

    df = grid.merge(df_k, on="decision_time_ms", how="left")
    df = df.merge(df_m, on="decision_time_ms", how="left")
    df = df.merge(df_ix, on="decision_time_ms", how="left")

    # Enforce >= 11/12 five-minute mark bins per valid hour
    m_ok = (df["bins_5m"].fillna(0) >= 11) & (df["rv_5m"].fillna(0) > 0.0) & (df["mark_close"].fillna(0) > 0.0)
    df["mark_close"] = np.where(m_ok, df["mark_close"], np.nan)
    df["rv_5m"] = np.where(m_ok, df["rv_5m"], np.nan)
    df["is_valid_hour"] = m_ok

    # 4. Backward as-of joins (<= decision_time_ms)
    def _asof_series(records: list[dict[str, Any]], ts_key: str, val_key: str, col_name: str, tol_ms: int) -> None:
        nonlocal df
        parsed = []
        for r in records:
            if ts_key not in r or val_key not in r:
                continue
            t = int(r[ts_key])
            if t <= decision_time_ms:
                v = float(r[val_key])
                if np.isfinite(v):
                    parsed.append((t, v))
        if not parsed:
            df[col_name] = np.nan
            return
        sub = pd.DataFrame(parsed, columns=["_ts", col_name])
        sub = sub.drop_duplicates("_ts", keep="last").sort_values("_ts")
        sub["_ts"] = sub["_ts"].astype(np.int64)
        df = pd.merge_asof(
            df, sub, left_on="decision_time_ms", right_on="_ts", direction="backward", tolerance=tol_ms
        ).drop(columns=["_ts"])

    _asof_series(funding_hist, "fundingTime", "fundingRate", "funding_rate", 24 * HOUR_MS)
    _asof_series(oi_1h, "timestamp", "sumOpenInterestValue", "oi_value", 2 * HOUR_MS)
    _asof_series(toptrader_ls_1h, "timestamp", "longShortRatio", "toptrader_ls_ratio", 2 * HOUR_MS)
    _asof_series(account_ls_1h, "timestamp", "longShortRatio", "account_ls_ratio", 2 * HOUR_MS)
    _asof_series(taker_ls_1h, "timestamp", "buySellRatio", "taker_ls_vol_ratio", 2 * HOUR_MS)

    df["symbol"] = symbol.upper()
    return df


def interpolate_target_price(
    reference_price: float,
    sigma_h: float,
    ladder_sigmas: tuple[float, ...],
    ladder_probs: np.ndarray,
    direction: str,
    target_prob: float = 0.70,
) -> float:
    """Read an exact price level for a chosen probability (e.g. 70%) from a monotone ladder.

    Uses linear interpolation over (distance_in_sigma, prob) anchored at (0.0, 1.0).
    """
    sig_pts = np.concatenate([[0.0], np.asarray(ladder_sigmas, dtype=np.float64)])
    prob_pts = np.concatenate([[1.0], np.asarray(ladder_probs, dtype=np.float64)])

    if target_prob >= 1.0:
        dist_sig = 0.0
    elif target_prob <= float(prob_pts[-1]):
        dist_sig = float(sig_pts[-1])
    else:
        dist_sig = float(sig_pts[-1])
        for i in range(len(prob_pts) - 1):
            p_hi, p_lo = float(prob_pts[i]), float(prob_pts[i + 1])
            if p_hi >= target_prob >= p_lo:
                if abs(p_hi - p_lo) < 1e-12:
                    dist_sig = float(sig_pts[i])
                else:
                    frac = (p_hi - target_prob) / (p_hi - p_lo)
                    dist_sig = float(sig_pts[i] + frac * (sig_pts[i + 1] - sig_pts[i]))
                break

    delta = dist_sig * sigma_h
    if direction == "up":
        return float(reference_price * (1.0 + delta))
    return float(reference_price * (1.0 - delta))


class BinanceLiveFeatureFetcher:
    """Async Binance Futures public REST client for live hourly & touch feature frames."""

    def __init__(self, base_url: str = "https://fapi.binance.com", timeout_sec: float = 15.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = aiohttp.ClientTimeout(total=timeout_sec)

    async def _get_json(
        self,
        session: aiohttp.ClientSession,
        path: str,
        params: dict[str, Any],
        retries: int = 3,
    ) -> Any:
        url = f"{self._base_url}{path}"
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                async with session.get(url, params=params, timeout=self._timeout) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    text = await resp.text()
                    raise RuntimeError(f"HTTP {resp.status} from {path}: {text[:200]}")
            except Exception as exc:
                last_exc = exc
                if attempt < retries - 1:
                    await asyncio.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"Failed GET {path} after {retries} attempts: {last_exc}") from last_exc

    async def _fetch_5m_mark_history(
        self,
        session: aiohttp.ClientSession,
        venue_symbol: str,
        decision_time_ms: int,
        hours_needed: int = 370,
    ) -> list[list[Any]]:
        """Fetch ~15.4 days of 5m markPriceKlines in 3 small paginated calls."""
        end_ms = decision_time_ms - 1
        start_ms = decision_time_ms - hours_needed * HOUR_MS
        all_bars: list[list[Any]] = []
        cursor_end = end_ms
        for _ in range(4):
            batch = await self._get_json(
                session,
                "/fapi/v1/markPriceKlines",
                {"symbol": venue_symbol, "interval": "5m", "endTime": cursor_end, "limit": 1500},
            )
            if not batch:
                break
            all_bars.extend(batch)
            earliest = int(batch[0][0])
            if earliest <= start_ms or len(batch) < 1500:
                break
            cursor_end = earliest - 1
        return all_bars

    async def fetch_hourly_inputs_and_features(
        self,
        session: aiohttp.ClientSession,
        decision_time_ms: int,
        symbols: tuple[str, ...] = PRIMARY_SYMBOLS,
    ) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        """Fetch trailing 15d inputs for BTC/ETH/SOL and return (raw_by_sym, full_74_features_df)."""
        raw_by_sym: dict[str, pd.DataFrame] = {}
        feat_parts: list[pd.DataFrame] = []

        for sym in symbols:
            vsym = f"{sym}USDT"
            klines_1h, mark_5m, index_1h, funding, oi_1h, top_ls, acc_ls, taker_ls = await asyncio.gather(
                self._get_json(session, "/fapi/v1/klines", {"symbol": vsym, "interval": "1h", "limit": 400}),
                self._fetch_5m_mark_history(session, vsym, decision_time_ms=decision_time_ms),
                self._get_json(session, "/fapi/v1/indexPriceKlines", {"pair": vsym, "interval": "1h", "limit": 400}),
                self._get_json(session, "/fapi/v1/fundingRate", {"symbol": vsym, "limit": 100}),
                self._get_json(session, "/futures/data/openInterestHist", {"symbol": vsym, "period": "1h", "limit": 400}),
                self._get_json(session, "/futures/data/topLongShortAccountRatio", {"symbol": vsym, "period": "1h", "limit": 100}),
                self._get_json(session, "/futures/data/globalLongShortAccountRatio", {"symbol": vsym, "period": "1h", "limit": 100}),
                self._get_json(session, "/futures/data/takerlongshortRatio", {"symbol": vsym, "period": "1h", "limit": 100}),
            )

            raw_df = assemble_live_raw_hourly_frame(
                symbol=sym,
                decision_time_ms=decision_time_ms,
                klines_1h=klines_1h,
                mark_5m=mark_5m,
                index_1h=index_1h,
                funding_hist=funding,
                oi_1h=oi_1h,
                toptrader_ls_1h=top_ls,
                account_ls_1h=acc_ls,
                taker_ls_1h=taker_ls,
            )
            raw_by_sym[sym] = raw_df
            feat_parts.append(compute_hourly_features_from_frame(raw_df))

        hourly_all = attach_cross_market_features(pd.concat(feat_parts, ignore_index=True))
        return raw_by_sym, hourly_all

    async def fetch_1m_mark_window(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        start_ms: int,
        end_ms: int,
    ) -> list[tuple[int, float, float, float]]:
        """Fetch closed 1m mark candles over [start_ms, end_ms) for touch detection & grading."""
        vsym = f"{symbol}USDT"
        out: list[tuple[int, float, float, float]] = []
        cursor = start_ms
        while cursor < end_ms:
            batch = await self._get_json(
                session,
                "/fapi/v1/markPriceKlines",
                {"symbol": vsym, "interval": "1m", "startTime": cursor, "endTime": end_ms - 1, "limit": 1500},
            )
            if not batch:
                break
            for k in batch:
                t = int(k[0])
                if start_ms <= t < end_ms:
                    out.append((t, float(k[2]), float(k[3]), float(k[4])))
            last_t = int(batch[-1][0])
            if len(batch) < 1500 or last_t + MIN_MS <= cursor:
                break
            cursor = last_t + MIN_MS
        return out

    async def build_live_touch_features(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        horizon_hours: int,
        decision_time_ms: int,
        touch_observable_time_ms: int,
        minutes_remaining: int,
        touched_side: str,
        reference_price: float,
        theta_scen: float,
        touch_price: float,
        hourly_ctx_row: dict[str, float],
    ) -> pd.DataFrame:
        """Fetch trailing 90m trade 1m klines + 5m OI and build the exact 21 touch clues."""
        vsym = f"{symbol}USDT"
        k_start = touch_observable_time_ms - 90 * MIN_MS
        klines_1m, oi_5m = await asyncio.gather(
            self._get_json(
                session,
                "/fapi/v1/klines",
                {
                    "symbol": vsym,
                    "interval": "1m",
                    "startTime": k_start,
                    "endTime": touch_observable_time_ms - 1,
                    "limit": 120,
                },
            ),
            self._get_json(
                session,
                "/futures/data/openInterestHist",
                {"symbol": vsym, "period": "5m", "limit": 30},
            ),
        )

        k_rows = [
            (int(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[7]), float(k[10]))
            for k in klines_1m
            if int(k[0]) < touch_observable_time_ms
        ]
        k_rows.sort(key=lambda x: x[0])
        if k_rows:
            k_arr = np.array(k_rows, dtype=np.float64)
            k_ts = k_arr[:, 0].astype(np.int64)
            k_open, k_high, k_low, k_close, k_vq, k_bq = (
                k_arr[:, 1], k_arr[:, 2], k_arr[:, 3], k_arr[:, 4], k_arr[:, 5], k_arr[:, 6]
            )
        else:
            k_ts = np.array([], dtype=np.int64)
            k_open = k_high = k_low = k_close = k_vq = k_bq = np.array([], dtype=np.float64)

        o_rows = [
            (int(r["timestamp"]), float(r["sumOpenInterestValue"]))
            for r in oi_5m
            if int(r["timestamp"]) <= touch_observable_time_ms
        ]
        o_rows.sort(key=lambda x: x[0])
        oi_ts = np.array([x[0] for x in o_rows], dtype=np.int64) if o_rows else np.array([], dtype=np.int64)
        oi_val = np.array([x[1] for x in o_rows], dtype=np.float64) if o_rows else np.array([], dtype=np.float64)

        touches_df = pd.DataFrame(
            [
                {
                    "symbol": symbol,
                    "decision_time_ms": decision_time_ms,
                    "touch_observable_time_ms": touch_observable_time_ms,
                    "minutes_remaining": minutes_remaining,
                    "touched_side": touched_side,
                    "reference_price": reference_price,
                    "theta_scen": theta_scen,
                    "touch_price": touch_price,
                }
            ]
        )
        ctx_df = pd.DataFrame(
            [
                {
                    "symbol": symbol,
                    "decision_time_ms": decision_time_ms,
                    "funding_rate": hourly_ctx_row.get("funding_rate", np.nan),
                    "funding_zscore_14d": hourly_ctx_row.get("funding_zscore_14d", np.nan),
                    "vol_ratio_1h_24h": hourly_ctx_row.get("vol_ratio_1h_24h", np.nan),
                    "is_btc": 1.0 if symbol == "BTC" else 0.0,
                    "is_eth": 1.0 if symbol == "ETH" else 0.0,
                    "is_sol": 1.0 if symbol == "SOL" else 0.0,
                }
            ]
        )
        return compute_touch_features_from_arrays(
            touches_df=touches_df,
            horizon_hours=horizon_hours,
            k_ts=k_ts,
            k_open=k_open,
            k_high=k_high,
            k_low=k_low,
            k_close=k_close,
            k_vol_quote=k_vq,
            k_buy_quote=k_bq,
            oi_ts=oi_ts,
            oi_val=oi_val,
            hourly_ctx=ctx_df,
        )