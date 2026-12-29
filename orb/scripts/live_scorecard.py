"""Live Prospective V1 Scorecard CLI (reads append-only PostgreSQL tables).

Prints how frozen V1 models are performing in real live markets:
- Total forecasts issued & eligibility pass rate
- Graded outcomes per horizon (1h, 4h, 24h shadow)
- Live 6-scenario Brier score, log loss, and ~70% price-target ladder calibration
- Live After-Touch Reversal performance & calibration

Run on AWS Lightsail:
    sudo docker compose exec predictor python -m orb.scripts.live_scorecard
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import asyncpg
import numpy as np

from orb.core.config import get_settings
from orb.research.models import (
    SCENARIO_NAMES,
    SCENARIO_TO_IDX,
    binary_brier,
    multiclass_brier,
    multiclass_log_loss,
    probability_bucket_calibration,
)


def _as_dict(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if isinstance(val, str):
        return json.loads(val)
    return {}


async def run_report() -> None:
    settings = get_settings()
    conn = await asyncpg.connect(settings.database_url, timeout=15.0)
    try:
        counts = await conn.fetch(
            """
            SELECT horizon,
                   COUNT(*) AS issued,
                   SUM(CASE WHEN eligibility_passed THEN 1 ELSE 0 END) AS eligible,
                   MIN(issued_at_utc) AS first_utc,
                   MAX(issued_at_utc) AS last_utc
            FROM predictions
            GROUP BY horizon
            ORDER BY CASE horizon WHEN '1h' THEN 1 WHEN '4h' THEN 2 ELSE 3 END
            """
        )

        print("=" * 84)
        print("ORB V1 LIVE PROSPECTIVE SCORECARD (FROZEN PRODUCTION TRACK)")
        print("=" * 84)

        if not counts:
            print("No live predictions recorded yet.")
            return

        print(f"\n{'Horizon':<8} | {'Issued':>6} | {'Eligible':>8} | {'Pass%':>6} | {'First (UTC)':<20} | {'Latest (UTC)':<20}")
        print("-" * 84)
        for r in counts:
            iss = int(r["issued"])
            el = int(r["eligible"])
            f_str = r["first_utc"].strftime("%Y-%m-%d %H:%M") if r["first_utc"] else "n/a"
            l_str = r["last_utc"].strftime("%Y-%m-%d %H:%M") if r["last_utc"] else "n/a"
            print(f"{r['horizon']:<8} | {iss:6d} | {el:8d} | {el / max(1, iss):5.1%} | {f_str:<20} | {l_str:<20}")

        graded = await conn.fetch(
            """
            SELECT p.symbol, p.horizon, p.scenario_probs, p.target_ladder,
                   o.scenario_class_alpha_05, o.upside_ladder_hits, o.downside_ladder_hits
            FROM predictions p
            JOIN prediction_outcomes o ON o.prediction_id = p.prediction_id
            WHERE p.eligibility_passed = TRUE
            ORDER BY p.issued_at_utc ASC
            """
        )

        print(f"\nGraded Eligible Outcomes: {len(graded):,d}")
        for h_str in ("1h", "4h", "24h"):
            sub = [r for r in graded if r["horizon"] == h_str]
            if not sub:
                continue

            y_idx = np.array([SCENARIO_TO_IDX[str(r["scenario_class_alpha_05"])] for r in sub], dtype=int)
            probs = np.array(
                [[float(_as_dict(r["scenario_probs"]).get(name, 0.0)) for name in SCENARIO_NAMES] for r in sub],
                dtype=np.float64,
            )
            br = multiclass_brier(y_idx, probs)
            ll = multiclass_log_loss(y_idx, probs)

            lad_y: list[float] = []
            lad_p: list[float] = []
            for r in sub:
                lad = _as_dict(r["target_ladder"])
                uh = _as_dict(r["upside_ladder_hits"])
                dh = _as_dict(r["downside_ladder_hits"])
                for item in lad.get("upside", []):
                    lad_p.append(float(item["prob"]))
                    lad_y.append(1.0 if uh.get(f"{float(item['sigma']):g}s") else 0.0)
                for item in lad.get("downside", []):
                    lad_p.append(float(item["prob"]))
                    lad_y.append(1.0 if dh.get(f"{float(item['sigma']):g}s") else 0.0)

            lad_br = binary_brier(np.array(lad_y), np.array(lad_p)) if lad_y else float("nan")
            tag = " [SHADOW]" if h_str == "24h" else ""
            print(f"\n  --- {h_str}{tag} (N={len(sub):,d}) ---")
            print(f"  6-Scenario : Brier={br:.4f} | LogLoss={ll:.4f}")
            print(f"  Target Lad : Brier={lad_br:.4f}")
            if lad_y:
                for b in probability_bucket_calibration(np.array(lad_y), np.array(lad_p)):
                    if b["count"] > 0:
                        print(
                            f"    {b['bucket']:<15}: pred={b['pred_mean']:5.1%} "
                            f"actual={b['actual_rate']:5.1%} (N={b['count']:,d})"
                        )

        touch_rows = await conn.fetch(
            """
            SELECT r.horizon, r.prob_reverse_half, r.touched_side,
                   p.theta_scen, p.alpha, o.terminal_return
            FROM reversal_touch_forecasts r
            JOIN predictions p ON p.prediction_id = r.parent_prediction_id
            JOIN prediction_outcomes o ON o.prediction_id = r.parent_prediction_id
            """
        )
        print(f"\nGraded After-Touch Reversal Forecasts: {len(touch_rows):,d}")
        if touch_rows:
            rev_flags = []
            for r in touch_rows:
                hold = float(r["alpha"]) * float(r["theta_scen"])
                ret = float(r["terminal_return"])
                gave_back = (ret < hold) if str(r["touched_side"]) == "upper" else (ret > -hold)
                rev_flags.append(1.0 if gave_back else 0.0)
            y_rev = np.array(rev_flags, dtype=np.float64)
            p_rev = np.array([float(r["prob_reverse_half"]) for r in touch_rows], dtype=np.float64)
            print(
                f"  Overall: Brier={binary_brier(y_rev, p_rev):.4f} | "
                f"pred={float(np.mean(p_rev)):.1%} | actual={float(np.mean(y_rev)):.1%}"
            )
    finally:
        await conn.close()


def main() -> None:
    asyncio.run(run_report())


if __name__ == "__main__":
    main()