"""Primary validation score for prompt-policy comparison."""

from __future__ import annotations

import math
from collections.abc import Mapping

PRIMARY_SCORE_WEIGHTS = {
    "corr_top20": 0.50,
    "corr_top50": 0.30,
    "corr_top100": 0.20,
    "mae": -0.10,
}


def primary_score(metrics: Mapping[str, object]) -> float | None:
    """Compute the initial weighted score, skipping unavailable metrics.

    Available terms retain their stated weights; missing terms contribute zero.
    Returns `None` only when every score component is unavailable.
    """

    score = 0.0
    used = False
    for metric, weight in PRIMARY_SCORE_WEIGHTS.items():
        value = _finite_float(metrics.get(metric))
        if value is None:
            continue
        score += weight * value
        used = True
    return float(score) if used else None


def score_summary(metrics: Mapping[str, object]) -> dict[str, object]:
    score = primary_score(metrics)
    components = {
        metric: _finite_float(metrics.get(metric))
        for metric in PRIMARY_SCORE_WEIGHTS
    }
    return {
        "primary_score": score,
        "formula": (
            "0.50 * corr_top20 + 0.30 * corr_top50 + "
            "0.20 * corr_top100 - 0.10 * mae"
        ),
        "components": components,
        "missing_metrics": [
            metric for metric, value in components.items() if value is None
        ],
    }


def _finite_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None
