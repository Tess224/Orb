"""Run the Phase 2 Volatility Tournament across BTC, ETH, and SOL.

Strictly respects the locked holdout: loads ONLY data < 2026-07-01 UTC.
- Train      : 2023-01-01 to 2025-06-30 UTC
- Validation : 2025-07-01 to 2026-06-30 UTC
- Holdout    : 2026-07-01 to 2026-12-23 UTC (NEVER READ HERE)

Run on AWS Lightsail:
    sudo docker compose run --rm --no-deps recorder python -m orb.research.run_vol_tournament
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from orb.core.config import get_settings
from orb.research.volatility import (
    attach_future_realized_variance,
    compute_honesty_diagnostics,
    evaluate_all_models,
    load_hourly_mark_panel,
    non_overlapping_mask,
)

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (1, 4, 24)
MODEL_ORDER = ("flat_baseline", "ewma_12h", "ewma_24h", "ewma_48h", "har_rv", "garch_11")


def main() -> None:
    settings = get_settings()
    hist_root = settings.orb_data_dir / "historical" / "binance"

    train_end = datetime(2025, 7, 1, 0, 0, 0, tzinfo=timezone.utc)
    val_end = settings.holdout_start_utc  # 2026-07-01 00:00:00 UTC (locked boundary)

    print("=" * 76)
    print("ORB PHASE 2 — VOLATILITY TOURNAMENT (QLIKE, LOWER IS BETTER)")
    print(f"Train      : 2023-01-01 to {train_end.strftime('%Y-%m-%d')} UTC")
    print(f"Validation : {train_end.strftime('%Y-%m-%d')} to {val_end.strftime('%Y-%m-%d')} UTC")
    print("Holdout    : LOCKED (never loaded)")
    print("=" * 76)

    per_sym_scores: dict[str, dict[str, dict[int, float]]] = {}
    per_sym_forecasts: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    per_sym_panels: dict[str, pd.DataFrame] = {}

    for sym in SYMBOLS:
        panel = load_hourly_mark_panel(
            hist_root=hist_root,
            symbol=sym,
            end_before_utc=val_end,
            min_minutes_per_hour=settings.min_minutes_per_valid_hour,
            warmup_hours=settings.volatility_warmup_days * 24,
            max_bad_hours_24h=settings.max_bad_hours_in_24h,
        )
        scores, forecasts, _ = evaluate_all_models(
            panel,
            train_end_utc=train_end,
            val_end_utc=val_end,
            horizons=HORIZONS,
        )
        per_sym_scores[sym] = scores
        per_sym_forecasts[sym] = forecasts
        per_sym_panels[sym] = attach_future_realized_variance(panel, horizons=HORIZONS)

    # Print QLIKE comparison per horizon
    winners: dict[str, str] = {}
    avg_table: dict[str, dict[int, float]] = {m: {} for m in MODEL_ORDER}

    for h in HORIZONS:
        print(f"\n--- Horizon: {h}h (non-overlapping validation hours) ---")
        print(f"{'Model':<15} | {'BTC':>8} | {'ETH':>8} | {'SOL':>8} | {'AVG':>8} | {'vs Flat':>9}")
        print("-" * 70)

        flat_avg = float(np.mean([per_sym_scores[s]["flat_baseline"][h] for s in SYMBOLS]))
        best_model = ""
        best_avg = float("inf")

        for m in MODEL_ORDER:
            vals = [per_sym_scores[s][m][h] for s in SYMBOLS]
            avg_v = float(np.mean(vals))
            avg_table[m][h] = avg_v
            pct_imp = ((flat_avg - avg_v) / flat_avg) * 100.0 if flat_avg > 0 else 0.0
            tag = f"{pct_imp:+8.1f}%" if m != "flat_baseline" else " baseline"
            print(
                f"{m:<15} | {vals[0]:8.4f} | {vals[1]:8.4f} | {vals[2]:8.4f} | {avg_v:8.4f} | {tag:>9}"
            )
            if m != "flat_baseline" and avg_v < best_avg:
                best_avg = avg_v
                best_model = m

        winners[f"{h}h"] = best_model
        print(f"  -> Best {h}h model: {best_model} (AVG QLIKE = {best_avg:.4f})")

    # Overall winner across primary horizons (1h + 4h)
    primary_scores = {
        m: float(np.mean([avg_table[m][1], avg_table[m][4]]))
        for m in MODEL_ORDER
        if m != "flat_baseline"
    }
    overall_winner = min(primary_scores, key=primary_scores.__getitem__)

    print("\n" + "=" * 76)
    print(f"OVERALL PRIMARY WINNER (1h & 4h avg QLIKE): {overall_winner}")
    print("=" * 76)

    # Honesty checks (target ratio ~ 1.00) on 1h and 4h for the overall winner
    diagnostics_out: dict[str, Any] = {}
    for h in (1, 4):
        print(f"\n--- Honesty Check for {overall_winner} ({h}h) [Target = 1.00] ---")
        diagnostics_out[f"{h}h"] = {}
        for sym in SYMBOLS:
            df_t = per_sym_panels[sym]
            val_mask = np.asarray(
                (df_t.index >= train_end)
                & (df_t.index < val_end)
                & ((df_t.index + pd.Timedelta(hours=h)) <= val_end),
                dtype=bool,
            )
            eval_mask = val_mask & non_overlapping_mask(df_t.index, h)
            diag = compute_honesty_diagnostics(
                df_t,
                eval_mask=eval_mask,
                realized_var=df_t[f"target_rv_{h}h"].to_numpy(dtype=float),
                forecast_var=per_sym_forecasts[sym][overall_winner][h],
            )
            q_txt = "  ".join(f"{lbl.split()[0]}={val:.2f}" for lbl, val in diag.quintile_ratios)
            print(
                f"  {sym}: overall={diag.overall_ratio:.2f} | "
                f"wknd={diag.weekend_ratio:.2f} | us_open={diag.us_open_weekday_ratio:.2f} | {q_txt}"
            )
            diagnostics_out[f"{h}h"][sym] = {
                "overall": round(diag.overall_ratio, 4),
                "weekend": round(diag.weekend_ratio, 4),
                "us_open_weekday": round(diag.us_open_weekday_ratio, 4),
                "quintiles": {lbl: round(val, 4) for lbl, val in diag.quintile_ratios},
            }

    # Save tournament summary cleanly for Step 2.3
    out_dir = settings.orb_data_dir / "research"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "volatility_winner.json"
    summary = {
        "train_end_utc": train_end.isoformat(),
        "val_end_utc": val_end.isoformat(),
        "overall_primary_winner": overall_winner,
        "best_by_horizon": winners,
        "avg_qlike": {
            m: {f"{h}h": round(avg_table[m][h], 6) for h in HORIZONS}
            for m in MODEL_ORDER
        },
        "per_symbol_qlike": {
            s: {
                m: {f"{h}h": round(per_sym_scores[s][m][h], 6) for h in HORIZONS}
                for m in MODEL_ORDER
            }
            for s in SYMBOLS
        },
        "honesty_diagnostics": diagnostics_out,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved tournament summary to {summary_path}")


if __name__ == "__main__":
    main()