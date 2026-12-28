"""Freeze k thresholds on training data and build official Phase 2 label tables.

Strictly honors docs/v1_spec.md:
- Frozen volatility ruler: har_rv (Option A), fit strictly on < 2025-07-01 UTC.
- Frozen k_terminal & k_scenario: selected strictly on non-overlapping training
  rows (< 2025-07-01 UTC) pooled across BTC, ETH, SOL — one pair per horizon.
- Split purging: any window crossing 2025-07-01 or 2026-07-01 is tagged 'purge'.
- Holdout blindness: holdout rows are saved for final exam only and NEVER printed.

Run on AWS Lightsail:
    sudo docker compose run --rm --no-deps recorder python -m orb.research.build_labels
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from orb.core.config import get_settings
from orb.prediction.labels import (
    SCENARIO_ORDER,
    classify_scenario,
    classify_terminal,
    compute_ladder_hits,
    detect_touch_reversal,
    select_k_scenario,
    select_k_terminal,
)
from orb.research.volatility import (
    fit_weekly_seasonality,
    forecast_har_rv,
    load_hourly_mark_panel,
    non_overlapping_mask,
)

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (1, 4, 24)
HOUR_MS = 3_600_000


def _load_mark_1m_arrays(
    hist_root: Path,
    symbol: str,
    end_before_utc: datetime,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load sorted 1-minute mark-price arrays (time_ms, high, low, close) via DuckDB."""
    glob_path = hist_root / "mark_klines_1m" / f"symbol={symbol}" / "*.parquet"
    end_ms = int(end_before_utc.astimezone(timezone.utc).timestamp() * 1000)

    con = duckdb.connect()
    df = con.execute(
        f"""
        SELECT open_time_ms, high, low, close
        FROM read_parquet('{glob_path}')
        WHERE open_time_ms < {end_ms} AND close > 0
        ORDER BY open_time_ms
        """
    ).df()
    con.close()

    return (
        df["open_time_ms"].to_numpy(dtype=np.int64),
        df["high"].to_numpy(dtype=np.float64),
        df["low"].to_numpy(dtype=np.float64),
        df["close"].to_numpy(dtype=np.float64),
    )


def _assign_split(
    t0_ms: int,
    h_hours: int,
    train_end_ms: int,
    holdout_start_ms: int,
    holdout_end_excl_ms: int,
) -> str:
    """Assign train / val / holdout, or 'purge' if window crosses a boundary."""
    t1_ms = t0_ms + h_hours * HOUR_MS
    if t0_ms < train_end_ms:
        return "train" if t1_ms <= train_end_ms else "purge"
    if t0_ms < holdout_start_ms:
        return "val" if t1_ms <= holdout_start_ms else "purge"
    if t0_ms < holdout_end_excl_ms and t1_ms <= holdout_end_excl_ms:
        return "holdout"
    return "purge"


def _write_parquet_atomic(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.parent / f".{out_path.name}.tmp"
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, out_path)


def main() -> None:
    settings = get_settings()
    hist_root = settings.orb_data_dir / "historical" / "binance"
    out_dir = settings.orb_data_dir / "research"

    train_end = datetime(2025, 7, 1, 0, 0, 0, tzinfo=timezone.utc)
    holdout_start = settings.holdout_start_utc  # 2026-07-01 00:00:00 UTC
    holdout_end_excl = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc)

    train_end_ms = int(train_end.timestamp() * 1000)
    holdout_start_ms = int(holdout_start.timestamp() * 1000)
    holdout_end_excl_ms = int(holdout_end_excl.timestamp() * 1000)

    print("=" * 76)
    print("ORB PHASE 2 — STEP 2.3: FREEZE THRESHOLDS & BUILD OFFICIAL LABELS")
    print("Frozen volatility ruler : har_rv (Option A — 1h, 4h, 24h)")
    print("Holdout (Jul-Dec 2026)  : BLIND (saved only, stats NEVER printed)")
    print("=" * 76)

    # ------------------------------------------------------------------
    # PASS 1: Compute causal har_rv sigma_H & raw window paths (BTC, ETH, SOL)
    # ------------------------------------------------------------------
    base_frames: dict[int, list[pd.DataFrame]] = {h: [] for h in HORIZONS}

    for sym in SYMBOLS:
        print(f"\n[Pass 1] Loading {sym} hourly panel & 1m mark paths...")
        panel = load_hourly_mark_panel(
            hist_root=hist_root,
            symbol=sym,
            end_before_utc=holdout_end_excl,
            min_minutes_per_hour=settings.min_minutes_per_valid_hour,
            warmup_hours=settings.volatility_warmup_days * 24,
            max_bad_hours_24h=settings.max_bad_hours_in_24h,
        )
        train_mask = np.asarray(panel.index < train_end, dtype=bool)
        season = fit_weekly_seasonality(panel.loc[train_mask])
        har_vars = forecast_har_rv(panel, train_mask, season, horizons=HORIZONS)

        m_ts, m_high, m_low, m_close = _load_mark_1m_arrays(hist_root, sym, holdout_end_excl)

        idx_ms = np.asarray(
            (panel.index - pd.Timestamp("1970-01-01", tz="UTC"))
            // pd.Timedelta(milliseconds=1),
            dtype=np.int64,
        )
        valid_hour = panel["is_valid_hour"].to_numpy(dtype=bool)
        eligible = panel["eligible"].to_numpy(dtype=bool)
        ref_closes = panel["close"].to_numpy(dtype=np.float64)
        n = len(panel)

        for h in HORIZONS:
            sigmas = np.sqrt(har_vars[h])
            non_ov = non_overlapping_mask(panel.index, h)
            rows: list[dict[str, Any]] = []

            for i in range(n - h):
                if not eligible[i] or not np.isfinite(sigmas[i]) or sigmas[i] <= 0:
                    continue
                if not np.all(valid_hour[i + 1 : i + 1 + h]):
                    continue
                ref_px = float(ref_closes[i])
                if not np.isfinite(ref_px) or ref_px <= 0:
                    continue

                t0_ms = int(idx_ms[i])
                split = _assign_split(t0_ms, h, train_end_ms, holdout_start_ms, holdout_end_excl_ms)
                if split == "purge":
                    continue

                lo = int(np.searchsorted(m_ts, t0_ms, side="left"))
                hi = int(np.searchsorted(m_ts, t0_ms + h * HOUR_MS, side="left"))
                if hi - lo < h * settings.min_minutes_per_valid_hour:
                    continue

                h_slice = m_high[lo:hi]
                l_slice = m_low[lo:hi]
                t_slice = m_ts[lo:hi]
                end_px = float(m_close[hi - 1])

                max_i = int(np.argmax(h_slice))
                min_i = int(np.argmin(l_slice))
                max_px = float(h_slice[max_i])
                min_px = float(l_slice[min_i])

                rows.append(
                    {
                        "symbol": sym,
                        "decision_time_ms": t0_ms,
                        "window_end_ms": t0_ms + h * HOUR_MS,
                        "split": split,
                        "is_non_overlapping": bool(non_ov[i]),
                        "reference_price": ref_px,
                        "end_price": end_px,
                        "sigma_h": float(sigmas[i]),
                        "terminal_return": (end_px - ref_px) / ref_px,
                        "max_up": max(0.0, (max_px - ref_px) / ref_px),
                        "max_down": min(0.0, (min_px - ref_px) / ref_px),
                        "max_price": max_px,
                        "min_price": min_px,
                        "time_of_max_ms": int(t_slice[max_i]),
                        "time_of_min_ms": int(t_slice[min_i]),
                    }
                )
            base_frames[h].append(pd.DataFrame(rows))

    # ------------------------------------------------------------------
    # FREEZE k_terminal & k_scenario ON TRAINING DATA ONLY
    # ------------------------------------------------------------------
    frozen: dict[str, Any] = {
        "vol_model": "har_rv",
        "alpha_primary": settings.alpha_primary,
        "alpha_sensitivity": settings.alpha_sensitivity,
        "cost_floor": settings.cost_floor,
        "ladder_sigmas": list(settings.target_ladder_sigmas),
        "train_end_utc": train_end.isoformat(),
        "holdout_start_utc": holdout_start.isoformat(),
        "horizons": {},
    }

    combined_by_h: dict[int, pd.DataFrame] = {}
    for h in HORIZONS:
        df_h = pd.concat(base_frames[h], ignore_index=True)
        train_non_ov = df_h[(df_h["split"] == "train") & (df_h["is_non_overlapping"])]

        k_term, term_shares = select_k_terminal(
            train_non_ov["terminal_return"].to_numpy(dtype=float),
            train_non_ov["sigma_h"].to_numpy(dtype=float),
        )
        k_scen, scen_shares = select_k_scenario(
            train_non_ov["max_up"].to_numpy(dtype=float),
            train_non_ov["max_down"].to_numpy(dtype=float),
            train_non_ov["terminal_return"].to_numpy(dtype=float),
            train_non_ov["sigma_h"].to_numpy(dtype=float),
            alpha=settings.alpha_primary,
            min_share=0.05,
        )

        frozen["horizons"][f"{h}h"] = {
            "k_terminal": k_term,
            "k_scenario": k_scen,
            "train_non_overlapping_rows": int(len(train_non_ov)),
            "train_terminal_shares": {k: round(v, 4) for k, v in term_shares.items()},
            "train_scenario_shares_alpha_05": {k: round(v, 4) for k, v in scen_shares.items()},
        }
        combined_by_h[h] = df_h

    out_dir.mkdir(parents=True, exist_ok=True)
    frozen_path = out_dir / "frozen_thresholds.json"
    frozen_path.write_text(json.dumps(frozen, indent=2))
    print(f"\nSaved frozen thresholds to {frozen_path}")

    # ------------------------------------------------------------------
    # PASS 2: Apply Frozen Labels + Extract Exact Touch-Reversal Events
    # ------------------------------------------------------------------
    ladder_sigmas = settings.target_ladder_sigmas

    # Preload 1m mark arrays per symbol once to compute touch events across all horizons
    touch_rows_by_h: dict[int, list[dict[str, Any]]] = {h: [] for h in HORIZONS}
    labeled_by_h: dict[int, list[pd.DataFrame]] = {h: [] for h in HORIZONS}

    for sym in SYMBOLS:
        print(f"[Pass 2] Labeling {sym} scenarios, target ladder & touch reversals...")
        m_ts, m_high, m_low, m_close = _load_mark_1m_arrays(hist_root, sym, holdout_end_excl)

        for h in HORIZONS:
            cfg = frozen["horizons"][f"{h}h"]
            k_term = float(cfg["k_terminal"])
            k_scen = float(cfg["k_scenario"])

            sub = combined_by_h[h]
            sub = sub[sub["symbol"] == sym].copy().reset_index(drop=True)

            theta_term = k_term * sub["sigma_h"].to_numpy(dtype=float)
            theta_scen = k_scen * sub["sigma_h"].to_numpy(dtype=float)
            theta_act = np.maximum(theta_scen, settings.cost_floor)

            sub["k_terminal"] = k_term
            sub["k_scenario"] = k_scen
            sub["theta_term"] = theta_term
            sub["theta_scen"] = theta_scen
            sub["theta_act"] = theta_act

            term_labels: list[str] = []
            scen_05: list[str] = []
            scen_10: list[str] = []
            rev_intra_col: list[bool] = []
            rev_end_col: list[bool] = []
            up_cols: dict[str, list[bool]] = {f"hit_up_{m:g}s": [] for m in ladder_sigmas}
            dn_cols: dict[str, list[bool]] = {f"hit_dn_{m:g}s": [] for m in ladder_sigmas}

            for row in sub.itertuples(index=False):
                term_labels.append(classify_terminal(row.terminal_return, row.theta_term).value)
                scen_05.append(
                    classify_scenario(
                        row.max_up, row.max_down, row.terminal_return, row.theta_scen, alpha=0.5
                    ).value
                )
                scen_10.append(
                    classify_scenario(
                        row.max_up, row.max_down, row.terminal_return, row.theta_scen, alpha=1.0
                    ).value
                )
                u_hits, d_hits = compute_ladder_hits(
                    row.max_up, row.max_down, row.sigma_h, ladder_sigmas
                )
                for m in ladder_sigmas:
                    key = f"{m:g}s"
                    up_cols[f"hit_up_{key}"].append(u_hits[key])
                    dn_cols[f"hit_dn_{key}"].append(d_hits[key])

                lo = int(np.searchsorted(m_ts, row.decision_time_ms, side="left"))
                hi = int(np.searchsorted(m_ts, row.window_end_ms, side="left"))
                touch = detect_touch_reversal(
                    ref_price=row.reference_price,
                    high_arr=m_high[lo:hi],
                    low_arr=m_low[lo:hi],
                    close_arr=m_close[lo:hi],
                    time_ms_arr=m_ts[lo:hi],
                    theta_scen=row.theta_scen,
                    alpha=settings.alpha_primary,
                )
                if touch is None:
                    rev_intra_col.append(False)
                    rev_end_col.append(False)
                else:
                    rev_intra_col.append(touch.reversed_past_start_intrawindow)
                    rev_end_col.append(touch.reversed_past_start_at_end)
                    if (not touch.same_minute_ambiguous) and touch.minutes_remaining >= 1:
                        touch_rows_by_h[h].append(
                            {
                                "symbol": sym,
                                "decision_time_ms": int(row.decision_time_ms),
                                "window_end_ms": int(row.window_end_ms),
                                "split": row.split,
                                "is_non_overlapping": bool(row.is_non_overlapping),
                                "reference_price": float(row.reference_price),
                                "sigma_h": float(row.sigma_h),
                                "theta_scen": float(row.theta_scen),
                                "touched_side": touch.touched_side,
                                "touch_minute_index": touch.touch_minute_index,
                                "touch_observable_time_ms": touch.touch_observable_time_ms,
                                "minutes_remaining": touch.minutes_remaining,
                                "touch_price": touch.touch_price,
                                "gave_back_half": touch.gave_back_half,
                                "reversed_past_start_intrawindow": touch.reversed_past_start_intrawindow,
                                "reversed_past_start_at_end": touch.reversed_past_start_at_end,
                            }
                        )

            sub["terminal_class"] = term_labels
            sub["scenario_alpha_05"] = scen_05
            sub["scenario_alpha_10"] = scen_10
            sub["reversed_past_start_intrawindow"] = rev_intra_col
            sub["reversed_past_start_at_end"] = rev_end_col
            for col_name, vals in up_cols.items():
                sub[col_name] = vals
            for col_name, vals in dn_cols.items():
                sub[col_name] = vals

            labeled_by_h[h].append(sub)

    # Save Parquet files & print TRAIN + VAL summaries ONLY (holdout stays blind!)
    for h in HORIZONS:
        full_labels = pd.concat(labeled_by_h[h], ignore_index=True).sort_values(
            ["decision_time_ms", "symbol"]
        )
        full_touches = pd.DataFrame(touch_rows_by_h[h]).sort_values(
            ["decision_time_ms", "symbol"]
        )

        _write_parquet_atomic(full_labels, out_dir / f"labels_{h}h.parquet")
        _write_parquet_atomic(full_touches, out_dir / f"touch_events_{h}h.parquet")

        cfg = frozen["horizons"][f"{h}h"]
        print(f"\n{'=' * 76}")
        print(
            f"HORIZON {h}h | Frozen k_terminal = {cfg['k_terminal']:.2f} | "
            f"Frozen k_scenario = {cfg['k_scenario']:.2f}"
        )
        print(f"{'=' * 76}")

        for split_name in ("train", "val"):
            df_s = full_labels[(full_labels["split"] == split_name) & (full_labels["is_non_overlapping"])]
            t_s = full_touches[(full_touches["split"] == split_name) & (full_touches["is_non_overlapping"])]
            print(f"\n  [{split_name.upper()} non-overlapping: {len(df_s):,d} windows | {len(t_s):,d} clean touches]")

            # 3-way terminal shares
            t_counts = df_s["terminal_class"].value_counts(normalize=True)
            print(
                f"  Terminal : UP={t_counts.get('up', 0):.1%}  "
                f"RANGE={t_counts.get('range', 0):.1%}  "
                f"DOWN={t_counts.get('down', 0):.1%}"
            )

            # 6 scenarios (alpha=0.5 vs alpha=1.0)
            s05 = df_s["scenario_alpha_05"].value_counts(normalize=True)
            s10 = df_s["scenario_alpha_10"].value_counts(normalize=True)
            print("  Scenarios (alpha=0.5 main | alpha=1.0 side):")
            for sc in SCENARIO_ORDER:
                print(
                    f"    {sc.value:<18}: {s05.get(sc.value, 0):6.1%}  |  {s10.get(sc.value, 0):6.1%}"
                )

            # Ladder hit rates
            u_str = "  ".join(f"{m:g}σ={df_s[f'hit_up_{m:g}s'].mean():.0%}" for m in ladder_sigmas)
            d_str = "  ".join(f"{m:g}σ={df_s[f'hit_dn_{m:g}s'].mean():.0%}" for m in ladder_sigmas)
            print(f"  Ladder UP: {u_str}")
            print(f"  Ladder DN: {d_str}")

            # Touch-triggered reversal base rates
            if len(t_s) > 0:
                print(
                    f"  After-Touch Reversals: gave_back_half={t_s['gave_back_half'].mean():.1%} | "
                    f"past_start(intra)={t_s['reversed_past_start_intrawindow'].mean():.1%} | "
                    f"past_start(end)={t_s['reversed_past_start_at_end'].mean():.1%}"
                )

        n_hold = int(((full_labels["split"] == "holdout") & full_labels["is_non_overlapping"]).sum())
        print(f"\n  [HOLDOUT] {n_hold:,d} non-overlapping windows saved silently (blind — not inspected).")


if __name__ == "__main__":
    main()