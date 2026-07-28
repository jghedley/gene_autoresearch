"""Perturbation prediction metrics adapted from the original LLMpert code."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from .perturbation_data import PerturbationDataset

METRIC_COLUMNS = (
    "corr",
    "corr_top20",
    "corr_top50",
    "corr_top100",
    "mae",
    "mse",
    "overlap_20",
    "overlap_100",
    "fraction_correct_direction",
    "effect_size",
    "z_score_top20",
)


def evaluate_predictions(
    predictions: Mapping[str, np.ndarray],
    dataset: PerturbationDataset,
    *,
    genes: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Calculate per-perturbation metrics relative to mean control expression."""

    selected_genes = list(genes) if genes is not None else list(predictions)
    rows: list[dict[str, float | str]] = []
    feature_names = np.asarray(dataset.feature_names)
    control = dataset.control_mean

    for gene in selected_genes:
        if gene not in predictions:
            raise ValueError(f"Missing prediction for held-out gene {gene!r}")
        if gene not in dataset.perturbation_means:
            raise ValueError(f"Missing observed response for gene {gene!r}")
        pred = np.asarray(predictions[gene], dtype=np.float64)
        obs = dataset.perturbation_means[gene]
        if pred.shape != obs.shape:
            raise ValueError(f"Prediction for {gene!r} has the wrong shape")

        obs_delta = obs - control
        pred_delta = pred - control
        ranked = dataset.ranked_genes.get(gene)
        if ranked:
            ranked_indices = _ranked_feature_indices(ranked, feature_names)
            if ranked_indices.size == 0:
                ranked_indices = np.argsort(-np.abs(obs_delta))
        else:
            ranked_indices = np.argsort(-np.abs(obs_delta))

        top20 = ranked_indices[:20]
        top50 = ranked_indices[:50]
        top100 = ranked_indices[:100]
        predicted_top20 = _top_effect_indices(pred_delta, 20)
        predicted_top100 = _top_effect_indices(pred_delta, 100)

        made_prediction = np.mean(np.abs(pred)) > 1e-6
        if made_prediction:
            row = {
                "gene": gene,
                "corr": _pearson(pred_delta, obs_delta),
                "corr_top20": _pearson(pred_delta[top20], obs_delta[top20]),
                "corr_top50": _pearson(pred_delta[top50], obs_delta[top50]),
                "corr_top100": _pearson(pred_delta[top100], obs_delta[top100]),
                "mae": float(np.mean(np.abs(pred - obs))),
                "mse": float(np.mean((pred - obs) ** 2)),
                "overlap_20": float(
                    len(np.intersect1d(predicted_top20, top20)) / 20.0
                ),
                "overlap_100": float(
                    len(np.intersect1d(predicted_top100, top100)) / 100.0
                ),
                "fraction_correct_direction": float(
                    np.mean(pred_delta * obs_delta > 0)
                ),
            }
        else:
            row = {
                "gene": gene,
                "corr": np.nan,
                "corr_top20": np.nan,
                "corr_top50": np.nan,
                "corr_top100": np.nan,
                "mae": 0.0,
                "mse": 0.0,
                "overlap_20": 0.0,
                "overlap_100": 0.0,
                "fraction_correct_direction": 0.0,
            }
        row["effect_size"] = float(np.mean(obs_delta**2))
        row["z_score_top20"] = dataset.z_score_top20.get(gene, np.nan)
        rows.append(row)

    return pd.DataFrame(rows, columns=("gene", *METRIC_COLUMNS))


def aggregate_metrics(metrics: pd.DataFrame) -> dict[str, float | None]:
    """Average per-gene metrics, ignoring unavailable values."""

    aggregated: dict[str, float | None] = {}
    for metric in METRIC_COLUMNS:
        if metric not in metrics:
            aggregated[metric] = None
            continue
        values = pd.to_numeric(metrics[metric], errors="coerce").to_numpy()
        finite = values[np.isfinite(values)]
        aggregated[metric] = float(finite.mean()) if finite.size else None
    aggregated["n_predictions"] = int(len(metrics))
    return aggregated


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    corr, _ = pearsonr(x, y)
    return 0.0 if not np.isfinite(corr) else float(corr)


def _top_effect_indices(delta: np.ndarray, n: int) -> np.ndarray:
    return np.argsort(np.abs(delta))[-n:]


def _ranked_feature_indices(
    ranked_genes: Sequence[str],
    feature_names: np.ndarray,
) -> np.ndarray:
    feature_index = {gene: index for index, gene in enumerate(feature_names)}
    indices = [
        feature_index[gene]
        for gene in ranked_genes
        if gene in feature_index
    ]
    return np.asarray(indices, dtype=int)
