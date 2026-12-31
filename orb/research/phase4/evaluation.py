"""Step 6 (Phase 4): Shared walk-forward splits, scoring metrics, and acceptance gates.

Every Phase 4 candidate (Volatility-Only Baseline, Core Models A/B, and
Predictive-Layer Challengers) is evaluated through this exact referee module
using identical chronological folds, purge/embargo rules, and frozen pass/fail
acceptance criteria.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

# Frozen 12 sequential quarterly walk-forward test folds inside Development (2022 Q3 -> 2025 Q2).
# Folds F03..F12 (10 folds) align exactly with the 2023-01-01 -> 2025-06-30 book_depth window.
DEV_QUARTERLY_FOLDS: tuple[tuple[str, str, str], ...] = (
    ("F01_2022Q3", "2022-07-01", "2022-10-01"),
    ("F02_2022Q4", "2022-10-01", "2023-01-01"),
    ("F03_2023Q1", "2023-01-01", "2023-04-01"),
    ("F04_2023Q2", "2023-04-01", "2023-07-01"),
    ("F05_2023Q3", "2023-07-01", "2023-10-01"),
    ("F06_2023Q4", "2023-10-01", "2024-01-01"),
    ("F07_2024Q1", "2024-01-01", "2024-04-01"),
    ("F08_2024Q2", "2024-04-01", "2024-07-01"),
    ("F09_2024Q3", "2024-07-01", "2024-10-01"),
    ("F10_2024Q4", "2024-10-01", "2025-01-01"),
    ("F11_2025Q1", "2025-01-01", "2025-04-01"),
    ("F12_2025Q2", "2025-04-01", "2025-07-01"),
)

# Frozen Phase 4 acceptance thresholds
MIN_BRIER_IMPROVEMENT = 0.05       # >= 5% relative Brier improvement
MIN_LOGLOSS_IMPROVEMENT = 0.03     # >= 3% relative log-loss improvement
MIN_FOLD_WIN_RATE = 0.70           # beat baseline in >= 70% of walk-forward folds
MAX_COUNT_RATIO_ERR = 0.25         # predicted event counts within +-25% of actual
MAX_ECE = 0.03                     # ECE <= 0.03 in calm and wild regimes
MIN_REGIME_EVENTS = 30             # < 30 events -> inconclusive (never pass)
MIN_CRPS_IMPROVEMENT = 0.03        # >= 3% relative CRPS improvement
MIN_IBS_IMPROVEMENT = 0.03         # >= 3% relative Integrated Brier improvement
MIN_PRECISION_LIFT = 2.0           # alert precision >= 2x underlying prevalence
MIN_MEDIAN_LEAD_FRAC = 0.25        # median warning lead time >= 25% of forecast window

QUANTILE_GRID: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(1, 20))


def _iso_date_to_ms(iso_day: str) -> int:
    y, m, d = map(int, iso_day.split("-"))
    return int(datetime(y, m, d, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """One expanding chronological walk-forward fold with strict purge & embargo."""

    fold_id: str
    test_start_iso: str
    test_end_iso: str
    train_cutoff_ms: int
    test_start_ms: int
    test_end_ms: int
    purge_min: int
    embargo_min: int


def build_walk_forward_folds(
    horizon_min: int,
    embargo_min: int | None = None,
    folds_spec: tuple[tuple[str, str, str], ...] = DEV_QUARTERLY_FOLDS,
) -> list[WalkForwardFold]:
    """Build expanding walk-forward folds enforcing ``train_ts + H + embargo <= test_start``."""
    emb = max(horizon_min, 240) if embargo_min is None else int(embargo_min)
    gap_ms = (int(horizon_min) + emb) * 60_000
    out: list[WalkForwardFold] = []
    for fid, s_iso, e_iso in folds_spec:
        t_start = _iso_date_to_ms(s_iso)
        t_end = _iso_date_to_ms(e_iso)
        out.append(
            WalkForwardFold(
                fold_id=fid,
                test_start_iso=s_iso,
                test_end_iso=e_iso,
                train_cutoff_ms=t_start - gap_ms,
                test_start_ms=t_start,
                test_end_ms=t_end,
                purge_min=int(horizon_min),
                embargo_min=emb,
            )
        )
    return out


def fold_masks(
    open_time_ms: np.ndarray,
    fold: WalkForwardFold,
    min_train_ms: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(train_mask, test_mask)`` with zero temporal overlap."""
    train_m = open_time_ms <= fold.train_cutoff_ms
    if min_train_ms is not None:
        train_m = train_m & (open_time_ms >= min_train_ms)
    test_m = (open_time_ms >= fold.test_start_ms) & (open_time_ms < fold.test_end_ms)
    return train_m, test_m


def brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def log_loss_binary(y_true: np.ndarray, p_pred: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def multiclass_log_loss(y_cls: np.ndarray, probs: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y_cls, dtype=np.intp)
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(y.size), y])))


def multiclass_brier(y_cls: np.ndarray, probs: np.ndarray) -> float:
    y = np.asarray(y_cls, dtype=np.intp)
    p = np.asarray(probs, dtype=np.float64)
    n, k = p.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute standard 10-bin Expected Calibration Error (ECE)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    n = y.size
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bin_ids == b
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def regime_calibration_report(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    vol_regime: np.ndarray,
    vol_extreme: np.ndarray,
    min_events: int = MIN_REGIME_EVENTS,
) -> dict[str, dict[str, Any]]:
    """Evaluate Brier, log-loss, ECE, and predicted/actual count ratio by regime."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(p_pred, dtype=np.float64), 0.0, 1.0)
    reg = np.asarray(vol_regime, dtype=np.int8)
    ext = np.asarray(vol_extreme, dtype=bool)

    slices: tuple[tuple[str, np.ndarray], ...] = (
        ("overall", np.ones(y.size, dtype=bool)),
        ("calm", reg == 0),
        ("normal", reg == 1),
        ("wild", reg == 2),
        ("extreme_top10", ext),
    )
    out: dict[str, dict[str, Any]] = {}
    for name, mask in slices:
        n = int(np.count_nonzero(mask))
        if n == 0:
            out[name] = {"n": 0, "actual_events": 0, "sufficient": False}
            continue
        ys, ps = y[mask], p[mask]
        actual = int(np.sum(ys > 0.5))
        pred_cnt = float(np.sum(ps))
        sufficient = actual >= min_events
        ratio = (pred_cnt / actual) if actual > 0 else None
        ece = expected_calibration_error(ys, ps)
        out[name] = {
            "n": n,
            "actual_events": actual,
            "pred_events": round(pred_cnt, 1),
            "prevalence_pct": round(100.0 * actual / n, 3),
            "count_ratio": round(ratio, 4) if ratio is not None else None,
            "sufficient": sufficient,
            "count_within_25pct": (
                bool(abs(ratio - 1.0) <= MAX_COUNT_RATIO_ERR)
                if (sufficient and ratio is not None)
                else None
            ),
            "ece": round(ece, 5),
            "ece_pass": bool(ece <= MAX_ECE) if sufficient else None,
            "brier": round(brier_score(ys, ps), 6),
            "log_loss": round(log_loss_binary(ys, ps), 6),
        }
    return out


def warning_usefulness_metrics(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    time_to_first_min: np.ndarray,
    horizon_min: int,
    alert_threshold: float | np.ndarray,
    step_min: int = 5,
) -> dict[str, Any]:
    """Measure alert precision lift over prevalence and median warning lead time."""
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(p_pred, dtype=np.float64)
    tf = np.asarray(time_to_first_min, dtype=np.float64)
    n = y.size
    if n == 0:
        return {"alerts": 0, "precision": None, "precision_lift": None, "median_lead_frac": None}

    th_arr = (
        np.full(n, float(alert_threshold), dtype=np.float64)
        if np.ndim(alert_threshold) == 0
        else np.asarray(alert_threshold, dtype=np.float64)
    )

    def _calc(
        ym: np.ndarray,
        pm: np.ndarray,
        tfm: np.ndarray,
        thm: np.ndarray,
        stride_min: int,
    ) -> dict[str, Any]:
        prev = float(np.mean(ym))
        alerts = pm >= thm
        n_alerts = int(np.count_nonzero(alerts))
        tp = alerts & ym
        n_tp = int(np.count_nonzero(tp))
        n_pos = int(np.count_nonzero(ym))
        weeks = max((ym.size * stride_min) / (7.0 * 1440.0), 1e-6)
        prec = (n_tp / n_alerts) if n_alerts > 0 else None
        lift = (prec / prev) if (prec is not None and prev > 0.0) else None
        recall = (n_tp / n_pos) if n_pos > 0 else None
        valid_leads = tfm[tp & (tfm > 0)]
        med_lead_min = float(np.median(valid_leads)) if valid_leads.size > 0 else None
        med_lead_frac = (med_lead_min / float(horizon_min)) if med_lead_min is not None else None
        return {
            "alerts": n_alerts,
            "true_positives": n_tp,
            "false_alarms_per_week": round((n_alerts - n_tp) / weeks, 2),
            "prevalence": round(prev, 5),
            "precision": round(prec, 5) if prec is not None else None,
            "precision_lift": round(lift, 3) if lift is not None else None,
            "recall": round(recall, 5) if recall is not None else None,
            "median_lead_min": round(med_lead_min, 2) if med_lead_min is not None else None,
            "median_lead_frac": round(med_lead_frac, 4) if med_lead_frac is not None else None,
            "passes_warning_gate": bool(
                n_tp >= MIN_REGIME_EVENTS
                and lift is not None
                and lift >= MIN_PRECISION_LIFT
                and med_lead_frac is not None
                and med_lead_frac >= MIN_MEDIAN_LEAD_FRAC
            ),
        }

    stride = max(1, int(horizon_min // step_min))
    return {
        "alert_threshold_median": round(float(np.median(th_arr)), 6),
        "all_windows": _calc(y, p, tf, th_arr, step_min),
        "non_overlapping": _calc(y[::stride], p[::stride], tf[::stride], th_arr[::stride], step_min * stride),
    }


def crps_from_quantiles(
    y_true: np.ndarray,
    q_preds: np.ndarray,
    quantile_levels: tuple[float, ...] = QUANTILE_GRID,
) -> float:
    """Compute Continuous Ranked Probability Score via exact pinball-loss quadrature."""
    y = np.asarray(y_true, dtype=np.float64)[:, None]
    q = np.asarray(q_preds, dtype=np.float64)
    taus = np.asarray(quantile_levels, dtype=np.float64)
    if q.shape != (y.shape[0], taus.size):
        raise ValueError(f"Expected q_preds shape {(y.shape[0], taus.size)}, got {q.shape}")

    diff = y - q
    pinball = np.maximum(taus[None, :] * diff, (taus[None, :] - 1.0) * diff)
    # Exact trapezoidal integration of 2 * pinball(tau) over [0, 1] using boundary padding
    mean_pb = np.mean(pinball, axis=0)
    # Equal-width or general grid weights normalized over [0, 1]
    edges = np.empty(taus.size + 1, dtype=np.float64)
    edges[0] = 0.0
    edges[-1] = 1.0
    edges[1:-1] = 0.5 * (taus[:-1] + taus[1:])
    weights = np.diff(edges)
    return float(2.0 * np.dot(mean_pb, weights))


def survival_checkpoints(horizon_min: int) -> tuple[int, ...]:
    """Return fixed survival evaluation checkpoints inside ``[1..horizon_min]``."""
    if horizon_min == 5:
        return (1, 2, 3, 4, 5)
    if horizon_min == 15:
        return (2, 4, 6, 8, 10, 12, 15)
    if horizon_min == 60:
        return (6, 12, 18, 24, 30, 36, 42, 48, 54, 60)
    if horizon_min == 240:
        return (24, 48, 72, 96, 120, 144, 168, 192, 216, 240)
    pts = np.unique(np.rint(np.linspace(1, horizon_min, min(10, horizon_min))).astype(int))
    return tuple(int(x) for x in pts)


def integrated_brier_score(
    event_any: np.ndarray,
    time_to_first_min: np.ndarray,
    surv_probs: np.ndarray,
    checkpoints: tuple[int, ...],
) -> float:
    """Compute exact Integrated Brier Score on fixed administrative censoring at H."""
    ev = np.asarray(event_any, dtype=bool)
    tf = np.asarray(time_to_first_min, dtype=np.float64)
    sp = np.clip(np.asarray(surv_probs, dtype=np.float64), 0.0, 1.0)
    t_arr = np.asarray(checkpoints, dtype=np.float64)
    if sp.shape != (ev.size, t_arr.size):
        raise ValueError(f"Expected surv_probs shape {(ev.size, t_arr.size)}, got {sp.shape}")

    bs_vals = np.empty(t_arr.size, dtype=np.float64)
    for j, t_val in enumerate(t_arr):
        survived = (~ev) | (tf > t_val)
        bs_vals[j] = float(np.mean((sp[:, j] - survived.astype(np.float64)) ** 2))

    if t_arr.size == 1:
        return float(bs_vals[0])
    dt = np.diff(t_arr)
    area = float(np.sum(0.5 * (bs_vals[1:] + bs_vals[:-1]) * dt))
    return area / float(t_arr[-1] - t_arr[0])


def evaluate_candidate_vs_baseline(
    cand_folds: list[dict[str, Any]],
    base_folds: list[dict[str, Any]],
    cand_regimes: dict[str, dict[str, Any]],
    cand_warning: dict[str, Any],
    cand_crps: float | None = None,
    base_crps: float | None = None,
    cand_ibs: float | None = None,
    base_ibs: float | None = None,
) -> dict[str, Any]:
    """Check a candidate model against every frozen Phase 4 acceptance criterion."""
    if len(cand_folds) != len(base_folds) or not cand_folds:
        raise ValueError("Candidate and baseline fold lists must be non-empty and equal length.")

    b_brier = float(np.mean([f["brier"] for f in base_folds]))
    c_brier = float(np.mean([f["brier"] for f in cand_folds]))
    b_ll = float(np.mean([f["log_loss"] for f in base_folds]))
    c_ll = float(np.mean([f["log_loss"] for f in cand_folds]))

    brier_rel = (b_brier - c_brier) / max(b_brier, 1e-12)
    ll_rel = (b_ll - c_ll) / max(b_ll, 1e-12)
    brier_wins = sum(1 for cf, bf in zip(cand_folds, base_folds) if cf["brier"] < bf["brier"])
    ll_wins = sum(1 for cf, bf in zip(cand_folds, base_folds) if cf["log_loss"] < bf["log_loss"])
    fold_win_rate = min(brier_wins, ll_wins) / len(cand_folds)

    def _gate_flag(regime_key: str, field: str) -> bool | None:
        return cand_regimes.get(regime_key, {}).get(field)

    cal_checks = {
        "count_overall": _gate_flag("overall", "count_within_25pct"),
        "count_calm": _gate_flag("calm", "count_within_25pct"),
        "count_wild": _gate_flag("wild", "count_within_25pct"),
        "ece_calm": _gate_flag("calm", "ece_pass"),
        "ece_wild": _gate_flag("wild", "ece_pass"),
    }
    cal_all_pass = all(v is True for v in cal_checks.values())
    warn_pass = bool(cand_warning.get("all_windows", {}).get("passes_warning_gate", False))

    event_prob_pass = (
        brier_rel >= MIN_BRIER_IMPROVEMENT
        and ll_rel >= MIN_LOGLOSS_IMPROVEMENT
        and fold_win_rate >= MIN_FOLD_WIN_RATE
        and cal_all_pass
    )

    crps_rel = (
        (base_crps - cand_crps) / max(base_crps, 1e-12)
        if (cand_crps is not None and base_crps is not None)
        else None
    )
    ibs_rel = (
        (base_ibs - cand_ibs) / max(base_ibs, 1e-12)
        if (cand_ibs is not None and base_ibs is not None)
        else None
    )

    return {
        "event_prob": {
            "brier_rel_improvement": round(brier_rel, 5),
            "log_loss_rel_improvement": round(ll_rel, 5),
            "brier_fold_wins": f"{brier_wins}/{len(cand_folds)}",
            "log_loss_fold_wins": f"{ll_wins}/{len(cand_folds)}",
            "fold_win_rate": round(fold_win_rate, 4),
            "calibration_checks": cal_checks,
            "pass": bool(event_prob_pass),
        },
        "warning_usefulness": {"pass": warn_pass},
        "magnitude_crps": {
            "rel_improvement": round(crps_rel, 5) if crps_rel is not None else None,
            "pass": bool(crps_rel >= MIN_CRPS_IMPROVEMENT) if crps_rel is not None else None,
        },
        "timing_ibs": {
            "rel_improvement": round(ibs_rel, 5) if ibs_rel is not None else None,
            "pass": bool(ibs_rel >= MIN_IBS_IMPROVEMENT) if ibs_rel is not None else None,
        },
    }