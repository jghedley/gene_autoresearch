"""Simple embedding-to-perturbation response predictors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from sklearn.linear_model import LinearRegression

from .embedding_io import EmbeddingTable
from .perturbation_data import PerturbationDataset


def predict_responses(
    model: str,
    *,
    train_genes: Sequence[str],
    test_genes: Sequence[str],
    embeddings: EmbeddingTable,
    dataset: PerturbationDataset,
    seed: int = 0,
    k: int = 3,
) -> dict[str, np.ndarray]:
    model_name = model.lower()
    if model_name == "linear":
        return fit_predict_linear(
            train_genes, test_genes, embeddings, dataset
        )
    if model_name in {"knn", "k-nn"}:
        return fit_predict_knn(
            train_genes, test_genes, embeddings, dataset, k=k
        )
    if model_name == "mean":
        prediction = dataset.weighted_perturbation_mean(list(train_genes))
        return {gene: prediction.copy() for gene in test_genes}
    if model_name == "control":
        return {gene: dataset.control_mean.copy() for gene in test_genes}
    if model_name == "random":
        return _predict_random(train_genes, test_genes, dataset, seed)
    raise ValueError(
        f"Unsupported model {model!r}; choose linear, knn, mean, control, or random"
    )


def fit_predict_linear(
    train_genes: Sequence[str],
    test_genes: Sequence[str],
    embeddings: EmbeddingTable,
    dataset: PerturbationDataset,
) -> dict[str, np.ndarray]:
    embedding_map = embeddings.as_dict()
    selected = [gene for gene in train_genes if gene in embedding_map]
    if not selected:
        raise ValueError("No training perturbation genes have embeddings")

    x_train = np.vstack([embedding_map[gene] for gene in selected])
    y_train = np.vstack(
        [dataset.perturbation_means[gene] - dataset.control_mean for gene in selected]
    )
    model = LinearRegression()
    model.fit(x_train, y_train)

    predictions: dict[str, np.ndarray] = {}
    for gene in test_genes:
        if gene not in embedding_map:
            predictions[gene] = np.zeros(dataset.n_features, dtype=np.float64)
            continue
        delta = model.predict(embedding_map[gene].reshape(1, -1)).reshape(-1)
        predictions[gene] = delta + dataset.control_mean
    return predictions


def fit_predict_knn(
    train_genes: Sequence[str],
    test_genes: Sequence[str],
    embeddings: EmbeddingTable,
    dataset: PerturbationDataset,
    *,
    k: int = 3,
) -> dict[str, np.ndarray]:
    if k <= 0:
        raise ValueError("k must be positive")
    embedding_map = embeddings.as_dict()
    selected = [gene for gene in train_genes if gene in embedding_map]
    if not selected:
        raise ValueError("No training perturbation genes have embeddings")

    train_matrix = np.vstack([embedding_map[gene] for gene in selected])
    predictions: dict[str, np.ndarray] = {}
    for gene in test_genes:
        if gene not in embedding_map:
            predictions[gene] = np.zeros(dataset.n_features, dtype=np.float64)
            continue
        distances = np.linalg.norm(
            train_matrix - embedding_map[gene].reshape(1, -1),
            axis=1,
        )
        nearest = np.argsort(distances)[: min(k, len(selected))]
        nearest_genes = [selected[index] for index in nearest]
        predictions[gene] = dataset.weighted_perturbation_mean(nearest_genes)
    return predictions


def embedding_coverage(
    genes: Sequence[str],
    embeddings: EmbeddingTable,
) -> float:
    available = set(embeddings.genes)
    requested = list(genes)
    if not requested:
        return 0.0
    return sum(gene in available for gene in requested) / len(requested)


def _predict_random(
    train_genes: Sequence[str],
    test_genes: Sequence[str],
    dataset: PerturbationDataset,
    seed: int,
) -> dict[str, np.ndarray]:
    candidates = list(train_genes)
    if not candidates:
        raise ValueError("Random predictor requires training perturbations")
    rng = np.random.default_rng(seed)
    return {
        gene: dataset.perturbation_means[str(rng.choice(candidates))].copy()
        for gene in test_genes
    }
