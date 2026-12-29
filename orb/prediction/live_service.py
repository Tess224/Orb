"""ORB V1 Live Prediction Service (Production Research Track — Zero Auto-Trading).

Runs the frozen Phase 2 V1 bundles (1h, 4h primary + 24h shadow) against live
market conditions without modifying the frozen models:
1. Hourly Forecaster (XX:00:35 UTC): issues append-only predictions for BTC, ETH,
   SOL into PostgreSQL `predictions` with full Eligibility Gate & metadata, and
   sends one tidy combined forecast message to Telegram.
2. After-Touch Reversal Watcher (every 60s): monitors open 1h/4h predictions for
   the first clean touch of +theta_scen or -theta_scen, computes the 21 live
   reversal clues, appends a linked record into `reversal_touch_forecasts`, and
   sends an instant Telegram alert.
3. Automatic Outcome Grader (every 5m): settles matured predictions from exact
   1-minute Binance mark prices into append-only `prediction_outcomes`.
4. Daily Scorecard (00:05 UTC): sends a concise 24h + cumulative live scorecard
   to Telegram so prospective accuracy and calibration are tracked continuously.

Run continuously (Docker service `orb-predictor`):
    python -m orb.prediction.live_service

Run one immediate cycle (useful right after deployment to verify):
    python -m orb.prediction.live_service --once
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import socket
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import aiohttp
import numpy as np
import pandas as pd

from orb.core.config import Settings, get_settings
from orb.prediction.labels import (
    classify_scenario,
    classify_terminal,
    compute_ladder_hits,
    detect_touch_reversal,
)
from orb.prediction.live_features import (
    PRIMARY_SYMBOLS,
    BinanceLiveFeatureFetcher,
    interpolate_target_price,
)
from orb.prediction.v1_bundle import V1HorizonBundle
from orb.prediction.vol_freeze import compute_live_har_sigma
from orb.research.features import MIN_MS
from orb.research.models import (
    REVERSAL_CLASS_INDICES,
    SCENARIO_NAMES,
    TERMINAL_NAMES,
)
from orb.storage.db import Database

logger = logging.getLogger(__name__)

FEATURE_VERSION = "v1_74f"
HIGH_REVERSAL_RISK_THRESHOLD = 0.38  # Proven top-20% zone in Final Exam (~40-42% hit rate)

SCENARIO_LABELS: dict[str, str] = {
    "whipsaw": "Whipsaw",
    "rise_and_hold": "Rise & Hold",
    "rise_then_reverse": "Rise -> Reverse",
    "fall_and_hold": "Fall & Hold",
    "fall_then_recover": "Fall -> Recover",
    "range": "Range",
}


# ----------------------------------------------------------------------
# 1. Pure Eligibility Gate, Outcome Grading & Telegram Formatting Helpers
# ----------------------------------------------------------------------


@dataclass
class EligibilityResult:
    """Explicit pass/fail audit for every live V1 prediction."""

    passed: bool
    reason: str | None


def evaluate_eligibility(
    vol_diag: dict[str, Any],
    pg_mark_mins_1h: int,
    pg_feed_age_sec: float | None,
    reference_price: float,
    sigma_h: float,
    missing_feature_frac: float,
    min_minutes_per_hour: int = 55,
    max_feed_age_sec: int = 180,
    max_missing_feat_frac: float = 0.15,
) -> EligibilityResult:
    """Run all frozen V1 eligibility checks without hiding failed windows."""
    reasons: list[str] = []

    if not np.isfinite(reference_price) or reference_price <= 0.0:
        reasons.append("invalid_reference_price")
    if not np.isfinite(sigma_h) or sigma_h <= 0.0:
        reasons.append("invalid_sigma_h")
    if not vol_diag.get("vol_eligible", False):
        reasons.append(
            f"vol_ineligible(valid_h={vol_diag.get('valid_hours_avail', 0)},"
            f"bad24h={vol_diag.get('bad_hours_24h', 24)})"
        )
    if pg_feed_age_sec is None or pg_feed_age_sec > max_feed_age_sec:
        age_str = "none" if pg_feed_age_sec is None else f"{pg_feed_age_sec:.0f}s"
        reasons.append(f"stale_live_feed({age_str})")
    if pg_mark_mins_1h < min_minutes_per_hour:
        reasons.append(f"incomplete_live_hour({pg_mark_mins_1h}/60)")
    if missing_feature_frac > max_missing_feat_frac:
        reasons.append(f"missing_features({missing_feature_frac:.0%})")

    if reasons:
        return EligibilityResult(passed=False, reason="; ".join(reasons))
    return EligibilityResult(passed=True, reason=None)


def grade_prediction_from_1m_marks(
    reference_price: float,
    sigma_h: float,
    theta_term: float,
    theta_scen: float,
    alpha: float,
    ladder_sigmas: tuple[float, ...],
    mark_bars_1m: list[tuple[int, float, float, float]],
) -> dict[str, Any]:
    """Compute exact append-only outcome fields from closed 1m Binance mark bars."""
    if not mark_bars_1m:
        raise ValueError("Cannot grade prediction with zero 1m mark bars.")

    bars = sorted(mark_bars_1m, key=lambda x: x[0])
    ts_arr = np.array([b[0] for b in bars], dtype=np.int64)
    high_arr = np.array([b[1] for b in bars], dtype=np.float64)
    low_arr = np.array([b[2] for b in bars], dtype=np.float64)
    close_arr = np.array([b[3] for b in bars], dtype=np.float64)

    end_price = float(close_arr[-1])
    terminal_ret = (end_price - reference_price) / reference_price

    max_i = int(np.argmax(high_arr))
    min_i = int(np.argmin(low_arr))
    max_price = float(high_arr[max_i])
    min_price = float(low_arr[min_i])
    max_up = max(0.0, (max_price - reference_price) / reference_price)
    max_down = min(0.0, (min_price - reference_price) / reference_price)

    term_cls = classify_terminal(terminal_ret, theta_term).value
    sc05 = classify_scenario(max_up, max_down, terminal_ret, theta_scen, alpha=alpha).value
    sc10 = classify_scenario(max_up, max_down, terminal_ret, theta_scen, alpha=1.0).value
    u_hits, d_hits = compute_ladder_hits(max_up, max_down, sigma_h, ladder_sigmas)

    touch = detect_touch_reversal(
        ref_price=reference_price,
        high_arr=high_arr,
        low_arr=low_arr,
        close_arr=close_arr,
        time_ms_arr=ts_arr,
        theta_scen=theta_scen,
        alpha=alpha,
    )
    rev_intra = bool(touch.reversed_past_start_intrawindow) if touch is not None else False
    rev_end = bool(touch.reversed_past_start_at_end) if touch is not None else False

    return {
        "end_price": end_price,
        "terminal_return": terminal_ret,
        "terminal_class": term_cls,
        "scenario_class_alpha_05": sc05,
        "scenario_class_alpha_10": sc10,
        "max_up_excursion": max_up,
        "max_down_excursion": max_down,
        "max_price": max_price,
        "min_price": min_price,
        "time_of_max_utc": datetime.fromtimestamp(int(ts_arr[max_i]) / 1000.0, tz=timezone.utc),
        "time_of_min_utc": datetime.fromtimestamp(int(ts_arr[min_i]) / 1000.0, tz=timezone.utc),
        "reversed_past_start_intrawindow": rev_intra,
        "reversed_past_start_at_end": rev_end,
        "upside_ladder_hits": u_hits,
        "downside_ladder_hits": d_hits,
    }


def _fmt_price(px: float) -> str:
    if px >= 1000.0:
        return f"${px:,.0f}"
    if px >= 10.0:
        return f"${px:,.2f}"
    return f"${px:,.4f}"


def format_hourly_telegram_message(
    issued_at_utc: datetime,
    records: list[dict[str, Any]],
) -> str:
    """Format one clean, readable Telegram update for all forecasts issued this hour."""
    ts_str = issued_at_utc.strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"[ORB V1 LIVE] {ts_str}"]

    horizons_present = sorted({int(r["horizon_hours"]) for r in records})
    for h in horizons_present:
        h_recs = [r for r in records if int(r["horizon_hours"]) == h]
        tag = " [SHADOW]" if h == 24 else ""
        lines.append(f"\n--- {h}h Horizon{tag} ---")
        for r in h_recs:
            sym = r["symbol"]
            px = float(r["reference_price"])
            sig = float(r["sigma_h"])
            elig = "OK" if r["eligibility_passed"] else f"PAUSED: {r['eligibility_reason']}"
            sc = r["scenario_probs"]
            top3 = sorted(sc.items(), key=lambda kv: kv[1], reverse=True)[:3]
            top3_str = " | ".join(f"{SCENARIO_LABELS.get(k, k)} {v:.0%}" for k, v in top3)
            rev_tot = sum(float(sc.get(SCENARIO_NAMES[i], 0.0)) for i in REVERSAL_CLASS_INDICES)

            lad = r["target_ladder"]
            t70_u = float(lad["target_70_up_price"])
            t70_d = float(lad["target_70_dn_price"])
            du_pct = (t70_u - px) / px * 100.0
            dd_pct = (t70_d - px) / px * 100.0

            lines.append(f"{sym} {_fmt_price(px)} (1s +/-{sig * 100:.2f}%) [{elig}]")
            lines.append(f"  Top 3: {top3_str}")
            lines.append(f"  Pre-move reversal risk: {rev_tot:.0%}")
            lines.append(
                f"  ~70% Targets: UP {_fmt_price(t70_u)} ({du_pct:+.2f}%) | "
                f"DN {_fmt_price(t70_d)} ({dd_pct:+.2f}%)"
            )

    lines.append("\nFrozen V1 research signal only — no auto-trading.")
    return "\n".join(lines)


def format_touch_reversal_telegram_message(
    symbol: str,
    horizon: str,
    touched_side: str,
    reference_price: float,
    touch_price: float,
    minutes_remaining: int,
    prob_reverse_half: float,
    theta_scen: float,
) -> str:
    """Format an instant Telegram alert when an open 1h/4h barrier line is touched."""
    risk_tag = "HIGH REVERSAL RISK" if prob_reverse_half >= HIGH_REVERSAL_RISK_THRESHOLD else "Watch"
    hold_px = (
        reference_price * (1.0 + 0.5 * theta_scen)
        if touched_side == "upper"
        else reference_price * (1.0 - 0.5 * theta_scen)
    )
    side_word = "UPPER" if touched_side == "upper" else "LOWER"
    giveback_word = "below" if touched_side == "upper" else "above"
    return (
        f"[ORB V1 REVERSAL — {risk_tag}]\n"
        f"{symbol} ({horizon}) touched {side_word} line at {_fmt_price(touch_price)} "
        f"(start {_fmt_price(reference_price)}, {minutes_remaining}m left)\n"
        f"Chance to give back > half (finish {giveback_word} {_fmt_price(hold_px)}): "
        f"{prob_reverse_half:.1%}\n"
        f"Frozen V1 research alert only — no auto-trading."
    )


async def send_telegram_text(
    session: aiohttp.ClientSession,
    bot_token: str,
    chat_id: str,
    text: str,
    retries: int = 3,
) -> bool:
    """Post a plain text message to Telegram over IPv4 with retries (never raises)."""
    token = bot_token.strip()
    chat = chat_id.strip()
    if not token or not chat:
        logger.info("Telegram not configured; skipping outbound message.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = [text[i : i + 3900] for i in range(0, len(text), 3900)]
    ok_all = True
    for chunk in chunks:
        sent = False
        for attempt in range(retries):
            try:
                async with session.post(
                    url,
                    json={"chat_id": chat, "text": chunk},
                    timeout=aiohttp.ClientTimeout(total=15.0),
                ) as resp:
                    if resp.status == 200:
                        sent = True
                        break
                    body = await resp.text()
                    logger.error("Telegram HTTP %d: %s", resp.status, body[:200])
            except Exception as exc:
                logger.warning("Telegram send attempt %d/%d failed: %s", attempt + 1, retries, exc)
            if attempt < retries - 1:
                await asyncio.sleep(1.5 * (attempt + 1))
        if not sent:
            logger.error("Telegram send failed after %d attempts.", retries)
            ok_all = False
    return ok_all


# ----------------------------------------------------------------------
# 2. Live Prediction Service (DB-Backed, Frozen V1 Only)
# ----------------------------------------------------------------------


def _as_dict(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        return json.loads(val)
    return {}


class LivePredictionService:
    """Runs frozen V1 hourly forecasting, touch-reversal watching, and outcome grading."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._db = Database(settings.database_url, min_size=2, max_size=6)
        self._fetcher = BinanceLiveFeatureFetcher(base_url=settings.binance_futures_rest_url)
        self._bundles: dict[int, V1HorizonBundle] = {}
        self._har_params: dict[str, Any] = {}
        self._stop_event = asyncio.Event()
        self._last_scorecard_date: str | None = None

    def load_frozen_artifacts(self) -> None:
        """Load frozen V1 joblib bundles and frozen HAR-RV volatility parameters (read-only)."""
        models_dir = self._settings.orb_data_dir / "models" / "v1"
        har_path = models_dir / "har_rv_frozen.json"
        if not har_path.exists():
            raise FileNotFoundError(
                f"Missing {har_path}. Run `python -m orb.prediction.vol_freeze` once first."
            )
        self._har_params = json.loads(har_path.read_text())

        for h, fname in (
            (1, "v1_bundle_1h.joblib"),
            (4, "v1_bundle_4h.joblib"),
            (24, "v1_bundle_24h_shadow.joblib"),
        ):
            p = models_dir / fname
            if p.exists():
                self._bundles[h] = V1HorizonBundle.load(p)
                logger.info(
                    "Loaded frozen V1 bundle: %s (version=%s, shadow=%s)",
                    fname,
                    self._bundles[h].version,
                    self._bundles[h].is_shadow,
                )

        if 1 not in self._bundles or 4 not in self._bundles:
            raise FileNotFoundError(
                f"Required frozen V1 bundles (1h & 4h) missing under {models_dir}."
            )

    @staticmethod
    def horizons_due_for_hour(decision_time_utc: datetime) -> list[int]:
        """Non-overlapping schedule: 1h every hour, 4h every 4h, 24h shadow at 00:00 UTC."""
        due = [1]
        if decision_time_utc.hour % 4 == 0:
            due.append(4)
        if decision_time_utc.hour == 0:
            due.append(24)
        return due

    async def _query_pg_feed_health(
        self, symbol: str, decision_time_utc: datetime
    ) -> tuple[int, float | None]:
        """Return (mark_candles_1m count in last hour, age in seconds of latest live candle)."""
        hour_start = decision_time_utc - timedelta(hours=1)
        now_utc = datetime.now(timezone.utc)
        async with self._db.pool.acquire() as conn:
            cnt = await conn.fetchval(
                """
                SELECT COUNT(*)
                FROM mark_candles_1m
                WHERE venue = 'binance' AND symbol = $1
                  AND open_time_utc >= $2 AND open_time_utc < $3
                """,
                symbol,
                hour_start,
                decision_time_utc,
            )
            latest_ts = await conn.fetchval(
                """
                SELECT GREATEST(
                    (SELECT MAX(open_time_utc) FROM candles_1m WHERE venue = 'binance' AND symbol = $1),
                    (SELECT MAX(open_time_utc) FROM mark_candles_1m WHERE venue = 'binance' AND symbol = $1)
                )
                """,
                symbol,
            )
        age_sec = (now_utc - latest_ts).total_seconds() if latest_ts is not None else None
        return int(cnt or 0), age_sec

    async def run_hourly_forecast_cycle(
        self,
        session: aiohttp.ClientSession,
        decision_time_utc: datetime,
        force_horizons: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Issue immutable V1 predictions for all horizons due at decision_time_utc."""
        dec_utc = decision_time_utc.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
        dec_ms = int(dec_utc.timestamp() * 1000)

        due_horizons = [
            h for h in (force_horizons or self.horizons_due_for_hour(dec_utc)) if h in self._bundles
        ]
        if not due_horizons:
            return []

        raw_by_sym, hourly_feats = await self._fetcher.fetch_hourly_inputs_and_features(
            session=session,
            decision_time_ms=dec_ms,
            symbols=PRIMARY_SYMBOLS,
        )

        issued_records: list[dict[str, Any]] = []

        for sym in PRIMARY_SYMBOLS:
            raw_df = raw_by_sym[sym]
            sigmas, vol_diag = compute_live_har_sigma(
                decision_times_ms=raw_df["decision_time_ms"].to_numpy(dtype=np.int64),
                rv_5m=raw_df["rv_5m"].to_numpy(dtype=np.float64),
                valid_hour=raw_df["is_valid_hour"].to_numpy(dtype=bool),
                symbol_params=self._har_params["symbols"][sym],
                horizons=tuple(due_horizons),
                warmup_hours=self._settings.volatility_warmup_days * 24,
                max_bad_hours_24h=self._settings.max_bad_hours_in_24h,
            )

            pg_mins_1h, pg_age_sec = await self._query_pg_feed_health(sym, dec_utc)
            sym_feats = hourly_feats[
                (hourly_feats["symbol"] == sym) & (hourly_feats["decision_time_ms"] == dec_ms)
            ]
            if sym_feats.empty:
                logger.error("No feature row computed for %s at %s", sym, dec_utc.isoformat())
                continue

            ref_price = float(raw_df["mark_close"].iloc[-1])
            if not np.isfinite(ref_price) or ref_price <= 0.0:
                valid_marks = raw_df["mark_close"].dropna()
                ref_price = float(valid_marks.iloc[-1]) if not valid_marks.empty else 0.0

            hourly_ctx = {
                "funding_rate": float(sym_feats["funding_rate"].iloc[0])
                if pd.notna(sym_feats["funding_rate"].iloc[0])
                else None,
                "funding_zscore_14d": float(sym_feats["funding_zscore_14d"].iloc[0])
                if pd.notna(sym_feats["funding_zscore_14d"].iloc[0])
                else None,
                "vol_ratio_1h_24h": float(sym_feats["vol_ratio_1h_24h"].iloc[0])
                if pd.notna(sym_feats["vol_ratio_1h_24h"].iloc[0])
                else None,
            }

            for h in due_horizons:
                bundle = self._bundles[h]
                h_str = f"{h}h"

                # Idempotency guard: never duplicate if restarted mid-hour
                async with self._db.pool.acquire() as conn:
                    exists = await conn.fetchval(
                        """
                        SELECT 1 FROM predictions
                        WHERE symbol = $1 AND horizon = $2 AND issued_at_utc = $3
                        LIMIT 1
                        """,
                        sym,
                        h_str,
                        dec_utc,
                    )
                if exists:
                    logger.info("Forecast already exists for %s %s at %s; skipping.", sym, h_str, dec_utc.isoformat())
                    continue

                X = sym_feats[list(bundle.feature_names)].to_numpy(dtype=np.float64)
                missing_frac = float(np.mean(~np.isfinite(X)))
                sigma_h = float(sigmas.get(h, float("nan")))

                elig = evaluate_eligibility(
                    vol_diag=vol_diag,
                    pg_mark_mins_1h=pg_mins_1h,
                    pg_feed_age_sec=pg_age_sec,
                    reference_price=ref_price,
                    sigma_h=sigma_h,
                    missing_feature_frac=missing_frac,
                    min_minutes_per_hour=self._settings.min_minutes_per_valid_hour,
                    max_feed_age_sec=self._settings.stale_feed_alert_seconds,
                )

                # Guard against NaN sigma_h/ref_price when logging a paused forecast
                safe_sigma = sigma_h if (np.isfinite(sigma_h) and sigma_h > 0.0) else 1e-4
                safe_ref = ref_price if (np.isfinite(ref_price) and ref_price > 0.0) else 1.0

                preds = bundle.predict_hourly(X)
                term_vec = preds["terminal"][0]
                sc05_vec = preds["scenario_alpha_05"][0]
                sc10_vec = preds["scenario_alpha_10"][0]
                up_vec = preds["ladder_up"][0]
                dn_vec = preds["ladder_dn"][0]

                theta_term = bundle.k_terminal * safe_sigma
                theta_scen = bundle.k_scenario * safe_sigma
                theta_act = max(theta_scen, bundle.cost_floor)

                scenario_probs = {name: round(float(p), 6) for name, p in zip(SCENARIO_NAMES, sc05_vec)}
                scenario_probs_10 = {name: round(float(p), 6) for name, p in zip(SCENARIO_NAMES, sc10_vec)}
                terminal_probs = {name: round(float(p), 6) for name, p in zip(TERMINAL_NAMES, term_vec)}

                t70_up = interpolate_target_price(
                    safe_ref, safe_sigma, bundle.ladder_sigmas, up_vec, direction="up", target_prob=0.70
                )
                t70_dn = interpolate_target_price(
                    safe_ref, safe_sigma, bundle.ladder_sigmas, dn_vec, direction="down", target_prob=0.70
                )
                target_ladder = {
                    "upside": [
                        {
                            "sigma": float(m),
                            "price": round(safe_ref * (1.0 + float(m) * safe_sigma), 6),
                            "prob": round(float(p), 6),
                        }
                        for m, p in zip(bundle.ladder_sigmas, up_vec)
                    ],
                    "downside": [
                        {
                            "sigma": float(m),
                            "price": round(safe_ref * (1.0 - float(m) * safe_sigma), 6),
                            "prob": round(float(p), 6),
                        }
                        for m, p in zip(bundle.ladder_sigmas, dn_vec)
                    ],
                    "target_70_up_price": round(t70_up, 6),
                    "target_70_dn_price": round(t70_dn, 6),
                    "terminal_probs": terminal_probs,
                }

                top_feats_dict = dict(
                    sorted(bundle.scenario_model.feature_importances.items(), key=lambda kv: kv[1], reverse=True)[:8]
                )
                data_quality = {
                    "is_shadow": bundle.is_shadow,
                    "vol_diag": vol_diag,
                    "pg_mark_mins_1h": pg_mins_1h,
                    "pg_feed_age_sec": round(pg_age_sec, 1) if pg_age_sec is not None else None,
                    "missing_feature_frac": round(missing_frac, 4),
                    "scenario_probs_alpha_10": scenario_probs_10,
                    "hourly_ctx": hourly_ctx,
                }

                pred_id = uuid.uuid4()
                win_end = dec_utc + timedelta(hours=h)

                async with self._db.pool.acquire() as conn:
                    await conn.execute(
                        """
                        INSERT INTO predictions (
                            prediction_id, model_version, feature_version, vol_model_version,
                            symbol, horizon, issued_at_utc, window_end_utc,
                            reference_price, sigma_h, k_terminal, k_scenario, alpha,
                            theta_term, theta_scen, theta_act,
                            scenario_probs, target_ladder,
                            eligibility_passed, eligibility_reason,
                            top_features, data_quality
                        )
                        VALUES (
                            $1, $2, $3, $4,
                            $5, $6, $7, $8,
                            $9, $10, $11, $12, $13,
                            $14, $15, $16,
                            $17::jsonb, $18::jsonb,
                            $19, $20,
                            $21::jsonb, $22::jsonb
                        )
                        """,
                        pred_id,
                        bundle.version,
                        FEATURE_VERSION,
                        bundle.vol_model,
                        sym,
                        h_str,
                        dec_utc,
                        win_end,
                        safe_ref,
                        safe_sigma,
                        bundle.k_terminal,
                        bundle.k_scenario,
                        bundle.alpha_primary,
                        theta_term,
                        theta_scen,
                        theta_act,
                        json.dumps(scenario_probs),
                        json.dumps(target_ladder),
                        elig.passed,
                        elig.reason,
                        json.dumps(top_feats_dict),
                        json.dumps(data_quality),
                    )

                issued_records.append(
                    {
                        "prediction_id": str(pred_id),
                        "symbol": sym,
                        "horizon_hours": h,
                        "reference_price": safe_ref,
                        "sigma_h": safe_sigma,
                        "scenario_probs": scenario_probs,
                        "target_ladder": target_ladder,
                        "eligibility_passed": elig.passed,
                        "eligibility_reason": elig.reason,
                    }
                )
                logger.info(
                    "Issued %s %s forecast (id=%s, px=%.2f, sig=%.4f, eligible=%s)",
                    sym,
                    h_str,
                    pred_id,
                    safe_ref,
                    safe_sigma,
                    elig.passed,
                )

        if issued_records:
            msg = format_hourly_telegram_message(dec_utc, issued_records)
            await send_telegram_text(
                session, self._settings.telegram_bot_token, self._settings.telegram_chat_id, msg
            )

        return issued_records

    async def _load_1m_mark_bars(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        start_utc: datetime,
        end_utc: datetime,
        expected_min_bars: int,
    ) -> list[tuple[int, float, float, float]]:
        """Load 1m mark bars from PostgreSQL first; fill gaps from Binance REST if needed."""
        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT open_time_utc, high, low, close
                FROM mark_candles_1m
                WHERE venue = 'binance' AND symbol = $1
                  AND open_time_utc >= $2 AND open_time_utc < $3
                ORDER BY open_time_utc ASC
                """,
                symbol,
                start_utc,
                end_utc,
            )
        bars = [
            (int(r["open_time_utc"].timestamp() * 1000), float(r["high"]), float(r["low"]), float(r["close"]))
            for r in rows
        ]
        if len(bars) >= expected_min_bars:
            return bars

        start_ms = int(start_utc.timestamp() * 1000)
        end_ms = int(end_utc.timestamp() * 1000)
        rest_bars = await self._fetcher.fetch_1m_mark_window(session, symbol, start_ms, end_ms)
        merged_by_ts = {b[0]: b for b in rest_bars}
        for b in bars:
            merged_by_ts[b[0]] = b
        return sorted(merged_by_ts.values(), key=lambda x: x[0])

    async def run_touch_reversal_check(self, session: aiohttp.ClientSession) -> int:
        """Scan open 1h/4h predictions for first clean barrier touch and fire reversal model."""
        now_utc = datetime.now(timezone.utc)
        async with self._db.pool.acquire() as conn:
            open_preds = await conn.fetch(
                """
                SELECT p.prediction_id, p.symbol, p.horizon, p.issued_at_utc, p.window_end_utc,
                       p.reference_price, p.theta_scen, p.alpha, p.data_quality
                FROM predictions p
                LEFT JOIN reversal_touch_forecasts r ON r.parent_prediction_id = p.prediction_id
                WHERE p.horizon IN ('1h', '4h')
                  AND p.eligibility_passed = TRUE
                  AND p.issued_at_utc <= $1
                  AND p.window_end_utc > $1
                  AND r.touch_forecast_id IS NULL
                ORDER BY p.issued_at_utc ASC
                """,
                now_utc,
            )

        fired = 0
        for rec in open_preds:
            h = int(rec["horizon"].rstrip("h"))
            bundle = self._bundles.get(h)
            if bundle is None:
                continue

            sym = str(rec["symbol"])
            issued_utc: datetime = rec["issued_at_utc"]
            win_end_utc: datetime = rec["window_end_utc"]
            # Check strictly closed 1m candles up to the latest finished minute
            closed_cutoff = now_utc.replace(second=0, microsecond=0)
            if closed_cutoff <= issued_utc:
                continue

            elapsed_mins = int((closed_cutoff - issued_utc).total_seconds() // 60)
            bars = await self._load_1m_mark_bars(
                session, sym, issued_utc, closed_cutoff, expected_min_bars=max(1, elapsed_mins - 1)
            )
            if not bars:
                continue

            ts_arr = np.array([b[0] for b in bars], dtype=np.int64)
            high_arr = np.array([b[1] for b in bars], dtype=np.float64)
            low_arr = np.array([b[2] for b in bars], dtype=np.float64)

            ref_px = float(rec["reference_price"])
            theta_scen = float(rec["theta_scen"])
            upper = ref_px * (1.0 + theta_scen)
            lower = ref_px * (1.0 - theta_scen)

            touch_idx = None
            touched_side = None
            touch_px = None
            for i in range(len(bars)):
                hit_u = high_arr[i] >= upper
                hit_d = low_arr[i] <= lower
                if hit_u and hit_d:
                    # Same-minute double touch = ambiguous whipsaw (per v1_spec §4.1)
                    touch_idx = -1
                    break
                if hit_u:
                    touch_idx = i
                    touched_side = "upper"
                    touch_px = float(high_arr[i])
                    break
                if hit_d:
                    touch_idx = i
                    touched_side = "lower"
                    touch_px = float(low_arr[i])
                    break

            if touch_idx is None or touch_idx < 0 or touched_side is None or touch_px is None:
                continue

            t_obs_ms = int(ts_arr[touch_idx]) + MIN_MS
            win_end_ms = int(win_end_utc.timestamp() * 1000)
            mins_rem = int((win_end_ms - t_obs_ms) // MIN_MS)
            if mins_rem < 1:
                continue

            dq = _as_dict(rec["data_quality"])
            hourly_ctx = dq.get("hourly_ctx", {}) if isinstance(dq, dict) else {}
            tf_df = await self._fetcher.build_live_touch_features(
                session=session,
                symbol=sym,
                horizon_hours=h,
                decision_time_ms=int(issued_utc.timestamp() * 1000),
                touch_observable_time_ms=t_obs_ms,
                minutes_remaining=mins_rem,
                touched_side=touched_side,
                reference_price=ref_px,
                theta_scen=theta_scen,
                touch_price=touch_px,
                hourly_ctx_row=hourly_ctx,
            )
            X_touch = tf_df[list(bundle.touch_feature_names)].to_numpy(dtype=np.float64)
            prob_rev = float(bundle.predict_touch_reversal(X_touch)[0])

            touch_id = uuid.uuid4()
            touched_at_utc = datetime.fromtimestamp(t_obs_ms / 1000.0, tz=timezone.utc)
            top5 = dict(
                sorted(bundle.touch_model.feature_importances.items(), key=lambda kv: kv[1], reverse=True)[:5]
            )
            touch_dq = {
                "minutes_remaining": mins_rem,
                "missing_feature_frac": round(float(np.mean(~np.isfinite(X_touch))), 4),
            }

            async with self._db.pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO reversal_touch_forecasts (
                        touch_forecast_id, parent_prediction_id, model_version,
                        symbol, horizon, touched_side, touched_at_utc, window_end_utc,
                        touch_price, prob_reverse_half, prob_reverse_past_start,
                        top_features, data_quality
                    )
                    VALUES (
                        $1, $2, $3,
                        $4, $5, $6, $7, $8,
                        $9, $10, $11,
                        $12::jsonb, $13::jsonb
                    )
                    """,
                    touch_id,
                    rec["prediction_id"],
                    bundle.version,
                    sym,
                    rec["horizon"],
                    touched_side,
                    touched_at_utc,
                    win_end_utc,
                    touch_px,
                    prob_rev,
                    None,
                    json.dumps(top5),
                    json.dumps(touch_dq),
                )

            msg = format_touch_reversal_telegram_message(
                symbol=sym,
                horizon=str(rec["horizon"]),
                touched_side=touched_side,
                reference_price=ref_px,
                touch_price=touch_px,
                minutes_remaining=mins_rem,
                prob_reverse_half=prob_rev,
                theta_scen=theta_scen,
            )
            await send_telegram_text(
                session, self._settings.telegram_bot_token, self._settings.telegram_chat_id, msg
            )
            fired += 1
            logger.info(
                "Issued touch reversal forecast for %s %s (%s @ %.2f -> P(rev)=%.1f%%)",
                sym,
                rec["horizon"],
                touched_side,
                touch_px,
                prob_rev * 100.0,
            )

        return fired

    async def run_outcome_grading_cycle(self, session: aiohttp.ClientSession) -> int:
        """Grade all matured predictions whose window closed >= 90s ago."""
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=90)
        async with self._db.pool.acquire() as conn:
            due = await conn.fetch(
                """
                SELECT p.prediction_id, p.symbol, p.horizon, p.issued_at_utc, p.window_end_utc,
                       p.reference_price, p.sigma_h, p.theta_term, p.theta_scen, p.alpha
                FROM predictions p
                LEFT JOIN prediction_outcomes o ON o.prediction_id = p.prediction_id
                WHERE p.window_end_utc <= $1
                  AND o.prediction_id IS NULL
                ORDER BY p.window_end_utc ASC
                LIMIT 100
                """,
                cutoff,
            )

        graded = 0
        for rec in due:
            sym = str(rec["symbol"])
            h = int(rec["horizon"].rstrip("h"))
            issued_utc: datetime = rec["issued_at_utc"]
            win_end_utc: datetime = rec["window_end_utc"]
            min_required = h * self._settings.min_minutes_per_valid_hour

            bars = await self._load_1m_mark_bars(
                session, sym, issued_utc, win_end_utc, expected_min_bars=min_required
            )
            if len(bars) < min_required:
                logger.warning(
                    "Insufficient 1m mark bars (%d/%d) to grade %s %s %s; will retry.",
                    len(bars),
                    min_required,
                    sym,
                    rec["horizon"],
                    rec["prediction_id"],
                )
                continue

            outcome = grade_prediction_from_1m_marks(
                reference_price=float(rec["reference_price"]),
                sigma_h=float(rec["sigma_h"]),
                theta_term=float(rec["theta_term"]),
                theta_scen=float(rec["theta_scen"]),
                alpha=float(rec["alpha"]),
                ladder_sigmas=self._settings.target_ladder_sigmas,
                mark_bars_1m=bars,
            )

            async with self._db.pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO prediction_outcomes (
                        prediction_id, end_price, terminal_return, terminal_class,
                        scenario_class_alpha_05, scenario_class_alpha_10,
                        max_up_excursion, max_down_excursion, max_price, min_price,
                        time_of_max_utc, time_of_min_utc,
                        reversed_past_start_intrawindow, reversed_past_start_at_end,
                        upside_ladder_hits, downside_ladder_hits
                    )
                    VALUES (
                        $1, $2, $3, $4,
                        $5, $6,
                        $7, $8, $9, $10,
                        $11, $12,
                        $13, $14,
                        $15::jsonb, $16::jsonb
                    )
                    ON CONFLICT (prediction_id) DO NOTHING
                    """,
                    rec["prediction_id"],
                    outcome["end_price"],
                    outcome["terminal_return"],
                    outcome["terminal_class"],
                    outcome["scenario_class_alpha_05"],
                    outcome["scenario_class_alpha_10"],
                    outcome["max_up_excursion"],
                    outcome["max_down_excursion"],
                    outcome["max_price"],
                    outcome["min_price"],
                    outcome["time_of_max_utc"],
                    outcome["time_of_min_utc"],
                    outcome["reversed_past_start_intrawindow"],
                    outcome["reversed_past_start_at_end"],
                    json.dumps(outcome["upside_ladder_hits"]),
                    json.dumps(outcome["downside_ladder_hits"]),
                )
            graded += 1

        if graded > 0:
            logger.info("Graded %d matured V1 predictions.", graded)
        return graded

    async def send_daily_scorecard_if_due(self, session: aiohttp.ClientSession) -> None:
        """Send one concise daily live performance summary shortly after 00:05 UTC."""
        now_utc = datetime.now(timezone.utc)
        today_str = now_utc.strftime("%Y-%m-%d")
        if now_utc.hour != 0 or now_utc.minute < 5 or self._last_scorecard_date == today_str:
            return
        self._last_scorecard_date = today_str

        async with self._db.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT p.horizon, p.eligibility_passed, p.scenario_probs, p.target_ladder,
                       o.scenario_class_alpha_05, o.upside_ladder_hits, o.downside_ladder_hits
                FROM predictions p
                JOIN prediction_outcomes o ON o.prediction_id = p.prediction_id
                WHERE p.eligibility_passed = TRUE
                ORDER BY p.issued_at_utc ASC
                """
            )
            touch_rows = await conn.fetch(
                """
                SELECT r.prob_reverse_half, r.touched_side, p.theta_scen, p.alpha, o.terminal_return
                FROM reversal_touch_forecasts r
                JOIN predictions p ON p.prediction_id = r.parent_prediction_id
                JOIN prediction_outcomes o ON o.prediction_id = r.parent_prediction_id
                """
            )

        if not rows:
            return

        lines = [f"[ORB V1 DAILY SCORECARD] {today_str} UTC"]
        for h_str in ("1h", "4h", "24h"):
            sub = [r for r in rows if r["horizon"] == h_str]
            if not sub:
                continue
            briers = []
            hits_70_actual = []
            hits_70_pred = []
            for r in sub:
                sc_p = _as_dict(r["scenario_probs"])
                actual_sc = str(r["scenario_class_alpha_05"])
                briers.append(
                    sum(((1.0 if k == actual_sc else 0.0) - float(sc_p.get(k, 0.0))) ** 2 for k in SCENARIO_NAMES)
                )
                lad = _as_dict(r["target_ladder"])
                u_hits = _as_dict(r["upside_ladder_hits"])
                d_hits = _as_dict(r["downside_ladder_hits"])
                for item in lad.get("upside", []):
                    pr = float(item["prob"])
                    if 0.60 <= pr < 0.80:
                        hits_70_pred.append(pr)
                        hits_70_actual.append(1.0 if u_hits.get(f"{float(item['sigma']):g}s") else 0.0)
                for item in lad.get("downside", []):
                    pr = float(item["prob"])
                    if 0.60 <= pr < 0.80:
                        hits_70_pred.append(pr)
                        hits_70_actual.append(1.0 if d_hits.get(f"{float(item['sigma']):g}s") else 0.0)

            tag = " (shadow)" if h_str == "24h" else ""
            b_mean = float(np.mean(briers))
            t70_str = (
                f"~70% bucket: pred={np.mean(hits_70_pred):.1%} vs actual={np.mean(hits_70_actual):.1%} (N={len(hits_70_actual)})"
                if hits_70_actual
                else "~70% bucket: warming up"
            )
            lines.append(f"• {h_str}{tag}: {len(sub)} graded | Brier={b_mean:.4f} | {t70_str}")

        if touch_rows:
            rev_actual = []
            rev_pred = []
            for r in touch_rows:
                hold = float(r["alpha"]) * float(r["theta_scen"])
                ret = float(r["terminal_return"])
                gave_back = (ret < hold) if str(r["touched_side"]) == "upper" else (ret > -hold)
                rev_actual.append(1.0 if gave_back else 0.0)
                rev_pred.append(float(r["prob_reverse_half"]))
            lines.append(
                f"• Touch Reversals: {len(touch_rows)} graded | "
                f"pred={np.mean(rev_pred):.1%} vs actual={np.mean(rev_actual):.1%}"
            )

        await send_telegram_text(
            session, self._settings.telegram_bot_token, self._settings.telegram_chat_id, "\n".join(lines)
        )

    async def _hourly_loop(self, session: aiohttp.ClientSession) -> None:
        while not self._stop_event.is_set():
            now = datetime.now(timezone.utc)
            next_hour = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
            fire_at = next_hour + timedelta(seconds=35)
            wait_sec = max(1.0, (fire_at - now).total_seconds())
            logger.info("Next live V1 forecast cycle scheduled at %s (in %.0fs)", fire_at.isoformat(), wait_sec)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=wait_sec)
                break
            except asyncio.TimeoutError:
                pass

            try:
                await self.run_hourly_forecast_cycle(session, decision_time_utc=next_hour)
            except Exception as exc:
                logger.exception("Hourly forecast cycle error: %s", exc)

    async def _touch_watcher_loop(self, session: aiohttp.ClientSession) -> None:
        while not self._stop_event.is_set():
            try:
                await self.run_touch_reversal_check(session)
            except Exception as exc:
                logger.exception("Touch reversal watcher error: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=60.0)
                break
            except asyncio.TimeoutError:
                pass

    async def _grader_and_scorecard_loop(self, session: aiohttp.ClientSession) -> None:
        while not self._stop_event.is_set():
            try:
                await self.run_outcome_grading_cycle(session)
                await self.send_daily_scorecard_if_due(session)
            except Exception as exc:
                logger.exception("Outcome grader loop error: %s", exc)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=300.0)
                break
            except asyncio.TimeoutError:
                pass

    async def run(self, once: bool = False) -> None:
        self.load_frozen_artifacts()
        await self._db.connect()
        try:
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(family=socket.AF_INET)) as session:
                if once:
                    now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
                    logger.info("Running single V1 live verification cycle for %s...", now_hour.isoformat())
                    await self.run_hourly_forecast_cycle(
                        session, decision_time_utc=now_hour, force_horizons=[1, 4]
                    )
                    await self.run_touch_reversal_check(session)
                    await self.run_outcome_grading_cycle(session)
                    return

                logger.info("ORB V1 Live Predictor started (frozen models, zero auto-trading).")
                # Immediate catch-up grade on startup
                await self.run_outcome_grading_cycle(session)

                tasks = [
                    asyncio.create_task(self._hourly_loop(session), name="hourly_forecaster"),
                    asyncio.create_task(self._touch_watcher_loop(session), name="touch_watcher"),
                    asyncio.create_task(self._grader_and_scorecard_loop(session), name="outcome_grader"),
                ]
                await self._stop_event.wait()
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await self._db.close()

    def request_stop(self) -> None:
        self._stop_event.set()


def main() -> None:
    parser = argparse.ArgumentParser(description="ORB V1 Live Prediction Service")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Issue one immediate 1h+4h forecast cycle for the current UTC hour, check touches/grading, and exit.",
    )
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.orb_log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    service = LivePredictionService(settings)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, service.request_stop)
        except NotImplementedError:
            pass

    try:
        loop.run_until_complete(service.run(once=args.once))
    finally:
        loop.close()


if __name__ == "__main__":
    main()