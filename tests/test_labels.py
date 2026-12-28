"""Unit tests for frozen V1 scenario rules, touch reversals, ladder hits, and k selectors."""

import numpy as np
import pytest

from orb.core.schemas import ScenarioClass, TerminalClass
from orb.prediction.labels import (
    classify_scenario,
    classify_terminal,
    compute_ladder_hits,
    detect_touch_reversal,
    select_k_scenario,
    select_k_terminal,
)


def test_classify_terminal_boundaries() -> None:
    assert classify_terminal(0.011, 0.010) is TerminalClass.UP
    assert classify_terminal(-0.011, 0.010) is TerminalClass.DOWN
    assert classify_terminal(0.010, 0.010) is TerminalClass.RANGE
    assert classify_terminal(-0.010, 0.010) is TerminalClass.RANGE
    assert classify_terminal(0.0, 0.010) is TerminalClass.RANGE


def test_classify_scenario_alpha_05_vs_10_and_whipsaw_priority() -> None:
    # Starting at 100,000 with +1% line (101,000), price touches 101,000:
    theta = 0.01

    # Ends at 100,900 (+0.9%) -> alpha=0.5 says Rise and hold; alpha=1.0 says Rise then reverse
    assert classify_scenario(0.012, -0.002, 0.009, theta, alpha=0.5) is ScenarioClass.RISE_AND_HOLD
    assert classify_scenario(0.012, -0.002, 0.009, theta, alpha=1.0) is ScenarioClass.RISE_THEN_REVERSE

    # Ends at 100,200 (+0.2%) -> both say Rise then reverse
    assert classify_scenario(0.012, -0.002, 0.002, theta, alpha=0.5) is ScenarioClass.RISE_THEN_REVERSE
    assert classify_scenario(0.012, -0.002, 0.002, theta, alpha=1.0) is ScenarioClass.RISE_THEN_REVERSE

    # Downside mirror
    assert classify_scenario(0.002, -0.012, -0.006, theta, alpha=0.5) is ScenarioClass.FALL_AND_HOLD
    assert classify_scenario(0.002, -0.012, -0.002, theta, alpha=0.5) is ScenarioClass.FALL_THEN_RECOVER

    # Whipsaw always takes precedence when both barriers are touched
    assert classify_scenario(0.015, -0.015, 0.012, theta, alpha=0.5) is ScenarioClass.WHIPSAW
    assert classify_scenario(0.010, -0.010, -0.012, theta, alpha=1.0) is ScenarioClass.WHIPSAW

    # Neither touched -> Range
    assert classify_scenario(0.009, -0.009, 0.004, theta, alpha=0.5) is ScenarioClass.RANGE


def test_compute_ladder_hits_are_monotone() -> None:
    up, dn = compute_ladder_hits(max_up=0.012, max_down=-0.004, sigma_h=0.010)
    assert up == {"0.25s": True, "0.5s": True, "1s": True, "1.5s": False, "2s": False}
    assert dn == {"0.25s": True, "0.5s": False, "1s": False, "1.5s": False, "2s": False}


def test_detect_touch_reversal_upper_gives_back_and_passes_start() -> None:
    ref = 100.0
    theta = 0.01  # upper line = 101.0, half hold = 100.5
    ts = np.array([1000, 61000, 121000, 181000], dtype=np.int64)
    high = np.array([100.4, 101.2, 100.6, 100.1])  # touches +1% at idx 1
    low = np.array([99.9, 100.2, 99.7, 99.8])      # drops below ref=100.0 at idx 2
    close = np.array([100.3, 101.0, 99.9, 100.0])  # ends at 100.0 (<= ref & < 100.5)

    res = detect_touch_reversal(ref, high, low, close, ts, theta_scen=theta, alpha=0.5)
    assert res is not None
    assert res.same_minute_ambiguous is False
    assert res.touched_side == "upper"
    assert res.touch_minute_index == 1
    assert res.touch_observable_time_ms == 61000 + 60_000
    assert res.minutes_remaining == 2
    assert res.gave_back_half is True
    assert res.reversed_past_start_intrawindow is True
    assert res.reversed_past_start_at_end is True


def test_detect_touch_same_minute_both_lines_is_ambiguous() -> None:
    ref = 100.0
    ts = np.array([1000, 61000], dtype=np.int64)
    high = np.array([101.5, 100.5])  # touches +1% AND -1% in minute 0
    low = np.array([98.5, 100.0])
    close = np.array([100.2, 100.4])

    res = detect_touch_reversal(ref, high, low, close, ts, theta_scen=0.01, alpha=0.5)
    assert res is not None
    assert res.same_minute_ambiguous is True
    assert res.touched_side == "ambiguous"


def test_k_selectors_on_synthetic_random_walk() -> None:
    rng = np.random.default_rng(123)
    n, steps = 8000, 60
    inc = rng.normal(0.0, 0.01 / np.sqrt(steps), size=(n, steps))
    path = np.cumsum(inc, axis=1)
    max_up = np.maximum(path.max(axis=1), 0.0)
    max_dn = np.minimum(path.min(axis=1), 0.0)
    ret = path[:, -1]
    sigma = np.full(n, 0.01)

    k_term, t_shares = select_k_terminal(ret, sigma)
    assert 0.30 <= k_term <= 0.50
    assert t_shares["range"] == pytest.approx(1 / 3, abs=0.05)

    k_scen, s_shares = select_k_scenario(max_up, max_dn, ret, sigma, alpha=0.5, min_share=0.05)
    assert 0.50 <= k_scen <= 0.85
    assert min(s_shares.values()) >= 0.05