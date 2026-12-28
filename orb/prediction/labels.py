"""Frozen V1 labeling rules, k-threshold selectors, and touch-reversal detection.

Implements docs/v1_spec.md sections 3, 4, 4.1, and 5 verbatim.
Shared by both Phase 2 historical research and the live V1 prediction engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from orb.core.schemas import ScenarioClass, TerminalClass

SCENARIO_ORDER: tuple[ScenarioClass, ...] = (
    ScenarioClass.WHIPSAW,
    ScenarioClass.RISE_AND_HOLD,
    ScenarioClass.RISE_THEN_REVERSE,
    ScenarioClass.FALL_AND_HOLD,
    ScenarioClass.FALL_THEN_RECOVER,
    ScenarioClass.RANGE,
)


def classify_terminal(terminal_return: float, theta_term: float) -> TerminalClass:
    """Classify 3-way terminal outcome using theta_term."""
    if terminal_return > theta_term:
        return TerminalClass.UP
    if terminal_return < -theta_term:
        return TerminalClass.DOWN
    return TerminalClass.RANGE


def classify_scenario(
    max_up: float,
    max_down: float,
    terminal_return: float,
    theta_scen: float,
    alpha: float = 0.5,
) -> ScenarioClass:
    """Classify into 1 of the 6 mutually exclusive fixed scenarios.

    Priority rule: Whipsaw (both barriers reached) is checked first.
    """
    hit_up = max_up >= theta_scen
    hit_down = max_down <= -theta_scen

    if hit_up and hit_down:
        return ScenarioClass.WHIPSAW
    if hit_up:
        if terminal_return >= alpha * theta_scen:
            return ScenarioClass.RISE_AND_HOLD
        return ScenarioClass.RISE_THEN_REVERSE
    if hit_down:
        if terminal_return <= -alpha * theta_scen:
            return ScenarioClass.FALL_AND_HOLD
        return ScenarioClass.FALL_THEN_RECOVER
    return ScenarioClass.RANGE


def compute_ladder_hits(
    max_up: float,
    max_down: float,
    sigma_h: float,
    ladder_sigmas: tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0),
) -> tuple[dict[str, bool], dict[str, bool]]:
    """Return (upside_hits, downside_hits) across the volatility-scaled ladder."""
    upside = {f"{m:g}s": bool(max_up >= m * sigma_h) for m in ladder_sigmas}
    downside = {f"{m:g}s": bool(max_down <= -m * sigma_h) for m in ladder_sigmas}
    return upside, downside


@dataclass(frozen=True)
class TouchReversalResult:
    """First barrier touch inside an open forecast window and its realized reversal."""

    touched_side: Literal["upper", "lower", "ambiguous"]
    same_minute_ambiguous: bool
    touch_minute_index: int
    touch_observable_time_ms: int
    minutes_remaining: int
    touch_price: float
    gave_back_half: bool
    reversed_past_start_intrawindow: bool
    reversed_past_start_at_end: bool


def detect_touch_reversal(
    ref_price: float,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    time_ms_arr: np.ndarray,
    theta_scen: float,
    alpha: float = 0.5,
) -> TouchReversalResult | None:
    """Detect the first 1-minute candle that touches +theta_scen or -theta_scen.

    Per docs/v1_spec.md §4.1:
    - If neither line is touched, returns None.
    - If both lines are touched within the same 1-minute candle, order is unknown
      (same_minute_ambiguous=True) and must NOT be used as a directional touch.
    - touch_observable_time_ms is the close of the touch minute (open_time + 60s)
      so any live or historical features use strictly information available then.
    """
    if len(high_arr) == 0 or ref_price <= 0:
        return None

    up_ret = (high_arr - ref_price) / ref_price
    dn_ret = (low_arr - ref_price) / ref_price
    up_hits = np.flatnonzero(up_ret >= theta_scen)
    dn_hits = np.flatnonzero(dn_ret <= -theta_scen)

    if len(up_hits) == 0 and len(dn_hits) == 0:
        return None

    first_up = int(up_hits[0]) if len(up_hits) > 0 else None
    first_dn = int(dn_hits[0]) if len(dn_hits) > 0 else None

    end_price = float(close_arr[-1])
    terminal_return = (end_price - ref_price) / ref_price

    # Both barriers touched inside the exact same minute -> order unknown (Whipsaw)
    if first_up is not None and first_dn is not None and first_up == first_dn:
        idx = first_up
        rem = len(high_arr) - 1 - idx
        return TouchReversalResult(
            touched_side="ambiguous",
            same_minute_ambiguous=True,
            touch_minute_index=idx,
            touch_observable_time_ms=int(time_ms_arr[idx]) + 60_000,
            minutes_remaining=rem,
            touch_price=float(close_arr[idx]),
            gave_back_half=abs(terminal_return) < alpha * theta_scen,
            reversed_past_start_intrawindow=True,
            reversed_past_start_at_end=False,
        )

    if first_dn is None or (first_up is not None and first_up < first_dn):
        side: Literal["upper", "lower"] = "upper"
        idx = int(first_up)  # type: ignore[arg-type]
        rem = len(high_arr) - 1 - idx
        gave_back_half = terminal_return < (alpha * theta_scen)
        rev_intra = bool(np.any(low_arr[idx + 1 :] <= ref_price)) if rem > 0 else False
        rev_end = terminal_return <= 0.0
    else:
        side = "lower"
        idx = int(first_dn)
        rem = len(high_arr) - 1 - idx
        gave_back_half = terminal_return > (-alpha * theta_scen)
        rev_intra = bool(np.any(high_arr[idx + 1 :] >= ref_price)) if rem > 0 else False
        rev_end = terminal_return >= 0.0

    return TouchReversalResult(
        touched_side=side,
        same_minute_ambiguous=False,
        touch_minute_index=idx,
        touch_observable_time_ms=int(time_ms_arr[idx]) + 60_000,
        minutes_remaining=rem,
        touch_price=float(close_arr[idx]),
        gave_back_half=gave_back_half,
        reversed_past_start_intrawindow=rev_intra,
        reversed_past_start_at_end=rev_end,
    )


def select_k_terminal(
    returns: np.ndarray,
    sigma_h: np.ndarray,
    k_min: float = 0.30,
    k_max: float = 0.50,
    step: float = 0.01,
) -> tuple[float, dict[str, float]]:
    """Pick k in [0.30, 0.50] where UP, RANGE, DOWN are closest to 1/3 each."""
    mask = np.isfinite(returns) & np.isfinite(sigma_h) & (sigma_h > 0)
    r = returns[mask]
    s = sigma_h[mask]
    if len(r) == 0:
        raise ValueError("No valid training rows for select_k_terminal.")

    n_steps = int(round((k_max - k_min) / step))
    candidates = [round(k_min + i * step, 4) for i in range(n_steps + 1)]

    best_k = candidates[0]
    best_dist = float("inf")
    best_shares: dict[str, float] = {}

    for k in candidates:
        theta = k * s
        p_up = float(np.mean(r > theta))
        p_dn = float(np.mean(r < -theta))
        p_rg = 1.0 - p_up - p_dn
        dist = (p_up - 1 / 3) ** 2 + (p_rg - 1 / 3) ** 2 + (p_dn - 1 / 3) ** 2
        if dist < best_dist:
            best_dist = dist
            best_k = k
            best_shares = {"up": p_up, "range": p_rg, "down": p_dn}

    return best_k, best_shares


def select_k_scenario(
    max_up: np.ndarray,
    max_down: np.ndarray,
    returns: np.ndarray,
    sigma_h: np.ndarray,
    alpha: float = 0.5,
    min_share: float = 0.05,
    k_min: float = 0.30,
    k_max: float = 1.00,
    step: float = 0.01,
) -> tuple[float, dict[str, float]]:
    """Pick the largest k <= 1.00 where every one of the 6 scenarios is >= 5%."""
    mask = (
        np.isfinite(max_up)
        & np.isfinite(max_down)
        & np.isfinite(returns)
        & np.isfinite(sigma_h)
        & (sigma_h > 0)
    )
    mu = max_up[mask]
    md = max_down[mask]
    r = returns[mask]
    s = sigma_h[mask]
    if len(r) == 0:
        raise ValueError("No valid training rows for select_k_scenario.")

    n_steps = int(round((k_max - k_min) / step))
    candidates = [round(k_max - i * step, 4) for i in range(n_steps + 1)]  # descending

    fallback_k = candidates[-1]
    fallback_min = -1.0
    fallback_shares: dict[str, float] = {}

    for k in candidates:
        theta = k * s
        hit_up = mu >= theta
        hit_dn = md <= -theta
        whipsaw = hit_up & hit_dn
        up_only = hit_up & ~hit_dn
        dn_only = hit_dn & ~hit_up
        rng = ~hit_up & ~hit_dn

        shares = {
            ScenarioClass.WHIPSAW.value: float(np.mean(whipsaw)),
            ScenarioClass.RISE_AND_HOLD.value: float(np.mean(up_only & (r >= alpha * theta))),
            ScenarioClass.RISE_THEN_REVERSE.value: float(np.mean(up_only & (r < alpha * theta))),
            ScenarioClass.FALL_AND_HOLD.value: float(np.mean(dn_only & (r <= -alpha * theta))),
            ScenarioClass.FALL_THEN_RECOVER.value: float(np.mean(dn_only & (r > -alpha * theta))),
            ScenarioClass.RANGE.value: float(np.mean(rng)),
        }
        rarest = min(shares.values())
        if rarest >= min_share:
            return k, shares
        if rarest > fallback_min:
            fallback_min = rarest
            fallback_k = k
            fallback_shares = shares

    return fallback_k, fallback_shares