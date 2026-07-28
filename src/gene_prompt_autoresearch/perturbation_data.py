"""Local perturbation-response data loading and gene-level fold splitting."""

from __future__ import annotations

from collections.abc import Mapping

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import KFold


@dataclass(frozen=True)
class PerturbationDataset:
    """Control and single-gene perturbation expression summaries."""

    name: str
    feature_names: tuple[str, ...]
    control_mean: np.ndarray
    perturbation_means: dict[str, np.ndarray]
    perturbation_counts: dict[str, int] = field(default_factory=dict)
    ranked_genes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    z_score_top20: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        control_mean = np.asarray(self.control_mean, dtype=np.float64)
        if control_mean.ndim != 1:
            raise ValueError("control_mean must be one-dimensional")
        if len(self.feature_names) != control_mean.shape[0]:
            raise ValueError("feature_names do not match control_mean")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique")
        if not self.perturbation_means:
            raise ValueError("At least one perturbation is required")

        means: dict[str, np.ndarray] = {}
        for gene, values in self.perturbation_means.items():
            vector = np.asarray(values, dtype=np.float64)
            if vector.shape != control_mean.shape:
                raise ValueError(f"Perturbation {gene!r} has the wrong shape")
            if not np.isfinite(vector).all():
                raise ValueError(f"Perturbation {gene!r} contains non-finite values")
            means[str(gene)] = vector
        if not np.isfinite(control_mean).all():
            raise ValueError("control_mean contains non-finite values")

        object.__setattr__(self, "control_mean", control_mean)
        object.__setattr__(self, "perturbation_means", means)

    @property
    def perturbation_genes(self) -> np.ndarray:
        return np.asarray(sorted(self.perturbation_means))

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def observed(self, genes: np.ndarray | list[str]) -> dict[str, np.ndarray]:
        return {gene: self.perturbation_means[gene] for gene in genes}

    def weighted_perturbation_mean(
        self,
        genes: np.ndarray | list[str],
    ) -> np.ndarray:
        selected = list(genes)
        if not selected:
            raise ValueError("At least one perturbation gene is required")
        vectors = np.vstack([self.perturbation_means[gene] for gene in selected])
        weights = np.asarray(
            [self.perturbation_counts.get(gene, 1) for gene in selected],
            dtype=np.float64,
        )
        return np.average(vectors, axis=0, weights=weights)


@dataclass(frozen=True)
class PerCellPerturbationData:
    """Per-cell expression and normalized perturbation labels."""

    name: str
    feature_names: tuple[str, ...]
    expression: Any
    perturbations: np.ndarray
    control_mask: np.ndarray
    control_selection_rule: str
    expression_matrix_source: str
    expression_representation: str = "adata.X or NPZ expression as loaded"

    @property
    def perturbation_genes(self) -> np.ndarray:
        return np.asarray(
            sorted(
                value
                for value in set(self.perturbations)
                if value not in {None, "ctrl"}
            )
        )


def split_perturbation_genes(
    genes: np.ndarray | list[str],
    *,
    n_folds: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return `(train_genes, test_genes)` folds matching the original KFold logic."""

    ordered = np.asarray(sorted(str(gene) for gene in genes))
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if n_folds > len(ordered):
        raise ValueError(
            f"n_folds={n_folds} exceeds {len(ordered)} perturbation genes"
        )
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [
        (ordered[train_index], ordered[test_index])
        for train_index, test_index in splitter.split(ordered)
    ]


def load_perturbation_data(
    dataset_name: str,
    data_dir: str | Path,
) -> PerturbationDataset:
    """Load a local h5ad dataset directory/file or a lightweight NPZ dataset."""

    path = _resolve_dataset_path(dataset_name, Path(data_dir))
    if path.suffix.lower() == ".npz":
        return _load_npz(path, dataset_name)
    return _load_h5ad(path, dataset_name)


def load_per_cell_perturbation_data(
    dataset_name: str,
    data_dir: str | Path,
) -> PerCellPerturbationData:
    """Load supported perturbation data with per-cell expression preserved."""

    path = _resolve_dataset_path(dataset_name, Path(data_dir))
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as payload:
            required = {"expression", "perturbations", "feature_names"}
            missing = required.difference(payload.files)
            if missing:
                raise ValueError(f"{path} is missing NPZ keys: {sorted(missing)}")
            expression = np.asarray(payload["expression"], dtype=np.float64)
            raw_perturbations = np.asarray(payload["perturbations"]).astype(str)
            feature_names = tuple(np.asarray(payload["feature_names"]).astype(str))
        source = f"npz:{path}:expression"
        representation = "NPZ expression as loaded"
    else:
        try:
            import anndata
        except ImportError as exc:
            raise RuntimeError(
                "Loading h5ad perturbation data requires the optional 'anndata' "
                "dependency. Install gene-prompt-autoresearch[data]."
            ) from exc

        adata = anndata.read_h5ad(path)
        expression = adata.X
        raw_perturbations = _extract_perturbations(adata.obs)
        feature_names = _extract_feature_names(adata)
        source = f"h5ad:{path}:X"
        representation = "AnnData.X as loaded"

    normalized = np.asarray(
        [_normalize_perturbation(value) for value in raw_perturbations],
        dtype=object,
    )
    if expression.shape[0] != normalized.shape[0]:
        raise ValueError("Expression rows do not match perturbation labels")
    if expression.shape[1] != len(feature_names):
        raise ValueError("Expression columns do not match feature names")
    control_mask = normalized == "ctrl"
    if not np.any(control_mask):
        raise ValueError("Dataset contains no control cells")

    return PerCellPerturbationData(
        name=dataset_name,
        feature_names=feature_names,
        expression=expression,
        perturbations=normalized,
        control_mask=control_mask,
        control_selection_rule=(
            "normalize perturbation/condition labels with project "
            "_normalize_perturbation; select normalized label == 'ctrl'"
        ),
        expression_matrix_source=source,
        expression_representation=representation,
    )


def make_mock_perturbation_data(
    *,
    seed: int = 0,
    n_perturbations: int = 12,
    n_features: int = 40,
    latent_dim: int = 8,
) -> tuple[PerturbationDataset, dict[str, np.ndarray]]:
    """Create a small learnable synthetic dataset and matching embeddings."""

    if n_perturbations < 2 or n_features < 1 or latent_dim < 1:
        raise ValueError("Mock dimensions must be positive")
    rng = np.random.default_rng(seed)
    genes = [f"GENE{index:03d}" for index in range(n_perturbations)]
    features = tuple(f"FEATURE{index:03d}" for index in range(n_features))
    embeddings = rng.normal(size=(n_perturbations, latent_dim))
    response_weights = rng.normal(scale=0.35, size=(latent_dim, n_features))
    control_mean = rng.normal(loc=1.0, scale=0.2, size=n_features)
    effects = embeddings @ response_weights
    effects += rng.normal(scale=0.02, size=effects.shape)
    perturbation_means = {
        gene: control_mean + effects[index]
        for index, gene in enumerate(genes)
    }
    ranked_genes = {
        gene: tuple(
            np.asarray(features)[np.argsort(-np.abs(effects[index]))]
        )
        for index, gene in enumerate(genes)
    }
    dataset = PerturbationDataset(
        name="mock",
        feature_names=features,
        control_mean=control_mean,
        perturbation_means=perturbation_means,
        perturbation_counts={gene: 4 for gene in genes},
        ranked_genes=ranked_genes,
        z_score_top20={
            gene: float(np.mean(np.abs(effects[index, : min(20, n_features)])))
            for index, gene in enumerate(genes)
        },
    )
    embedding_dict = {
        gene: embeddings[index].astype(np.float32)
        for index, gene in enumerate(genes)
    }
    return dataset, embedding_dict


def _resolve_dataset_path(dataset_name: str, data_dir: Path) -> Path:
    candidates = [
        data_dir / dataset_name / "perturb_processed.h5ad",
        data_dir / dataset_name / "perturbation_data.npz",
        data_dir / f"{dataset_name}.h5ad",
        data_dir / f"{dataset_name}.npz",
        data_dir / dataset_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = "\n".join(f"  - {candidate}" for candidate in candidates[:-1])
    raise FileNotFoundError(
        f"Could not find local dataset {dataset_name!r}. Expected one of:\n"
        f"{expected}"
    )


def _load_npz(path: Path, dataset_name: str) -> PerturbationDataset:
    with np.load(path, allow_pickle=False) as payload:
        required = {"expression", "perturbations", "feature_names"}
        missing = required.difference(payload.files)
        if missing:
            raise ValueError(f"{path} is missing NPZ keys: {sorted(missing)}")
        expression = np.asarray(payload["expression"], dtype=np.float64)
        perturbations = np.asarray(payload["perturbations"]).astype(str)
        feature_names = tuple(np.asarray(payload["feature_names"]).astype(str))
    return _aggregate_cell_data(
        name=dataset_name,
        expression=expression,
        perturbations=perturbations,
        feature_names=feature_names,
    )


def _load_h5ad(path: Path, dataset_name: str) -> PerturbationDataset:
    try:
        import anndata
    except ImportError as exc:
        raise RuntimeError(
            "Loading h5ad perturbation data requires the optional 'anndata' "
            "dependency. Install gene-prompt-autoresearch[data]."
        ) from exc

    adata = anndata.read_h5ad(path)
    perturbations = _extract_perturbations(adata.obs)
    feature_names = _extract_feature_names(adata)
    expression = adata.X

    dataset = _aggregate_cell_data(
        name=dataset_name,
        expression=expression,
        perturbations=perturbations,
        feature_names=feature_names,
    )
    ranked_genes, z_scores = _extract_optional_metrics(adata, dataset)
    return PerturbationDataset(
        name=dataset.name,
        feature_names=dataset.feature_names,
        control_mean=dataset.control_mean,
        perturbation_means=dataset.perturbation_means,
        perturbation_counts=dataset.perturbation_counts,
        ranked_genes=ranked_genes,
        z_score_top20=z_scores,
    )


def _aggregate_cell_data(
    *,
    name: str,
    expression: Any,
    perturbations: np.ndarray,
    feature_names: tuple[str, ...],
) -> PerturbationDataset:
    if expression.shape[0] != perturbations.shape[0]:
        raise ValueError("Expression rows do not match perturbation labels")
    if expression.shape[1] != len(feature_names):
        raise ValueError("Expression columns do not match feature names")

    normalized = np.asarray(
        [_normalize_perturbation(value) for value in perturbations],
        dtype=object,
    )
    control_mask = normalized == "ctrl"
    if not np.any(control_mask):
        raise ValueError("Dataset contains no control cells")
    control_mean = _row_mean(expression, control_mask)

    genes = sorted(
        value for value in set(normalized) if value not in {None, "ctrl"}
    )
    means: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for gene in genes:
        mask = normalized == gene
        means[gene] = _row_mean(expression, mask)
        counts[gene] = int(mask.sum())
    return PerturbationDataset(
        name=name,
        feature_names=feature_names,
        control_mean=control_mean,
        perturbation_means=means,
        perturbation_counts=counts,
    )


def _row_mean(expression: Any, mask: np.ndarray) -> np.ndarray:
    value = expression[mask].mean(axis=0)
    if hasattr(value, "A1"):
        return np.asarray(value.A1, dtype=np.float64)
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _extract_perturbations(obs: Any) -> np.ndarray:
    if "perturbation" in obs.columns:
        return obs["perturbation"].astype(str).to_numpy()
    if "condition" in obs.columns:
        return obs["condition"].astype(str).to_numpy()
    raise ValueError("h5ad obs must contain 'perturbation' or 'condition'")


def _extract_feature_names(adata: Any) -> tuple[str, ...]:
    for column in ("gene_name", "symbol"):
        if column in adata.var.columns:
            names = adata.var[column].astype(str).tolist()
            stable_ids = [str(value) for value in adata.var_names]
            return _make_feature_names_unique(names, stable_ids)
    return tuple(str(value) for value in adata.var_names)


def _make_feature_names_unique(
    names: list[str],
    stable_ids: list[str],
) -> tuple[str, ...]:
    if len(names) != len(stable_ids):
        raise ValueError("Feature names and stable IDs have different lengths")

    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1

    unique_names = [
        f"{name}|{stable_id}" if counts[name] > 1 else name
        for name, stable_id in zip(names, stable_ids)
    ]
    if len(set(unique_names)) != len(unique_names):
        raise ValueError(
            "Could not make feature names unique using stable feature IDs"
        )
    return tuple(unique_names)


def _normalize_perturbation(value: str) -> str | None:
    value = str(value).strip()
    parts = [
        part.strip()
        for part in value.split("+")
        if part.strip() and part.strip().lower() not in {"ctrl", "control"}
    ]
    if not parts:
        return "ctrl"
    if len(parts) == 1:
        return parts[0]
    return None


def _extract_optional_metrics(
    adata: Any,
    dataset: PerturbationDataset,
) -> tuple[dict[str, tuple[str, ...]], dict[str, float]]:
    ranked: dict[str, tuple[str, ...]] = {}
    z_scores: dict[str, float] = {}
    condition_names: dict[str, str] = {}
    if "condition" in adata.obs.columns and "condition_name" in adata.obs.columns:
        condition_names = dict(
            zip(
                adata.obs["condition"].astype(str),
                adata.obs["condition_name"].astype(str),
            )
        )

    ranked_payload = adata.uns.get("rank_genes_groups_cov_all")
    z_payload = adata.uns.get("z_score_top20")
    for gene in dataset.perturbation_genes:
        possible_conditions = (f"ctrl+{gene}", f"{gene}+ctrl", gene)
        full_id = next(
            (
                condition_names[condition]
                for condition in possible_conditions
                if condition in condition_names
            ),
            None,
        )
        if isinstance(ranked_payload, Mapping):
            key = full_id if full_id in ranked_payload else gene
            if key in ranked_payload:
                ranked[gene] = tuple(str(item) for item in ranked_payload[key])
        if isinstance(z_payload, Mapping):
            key = full_id if full_id in z_payload else gene
            if key in z_payload:
                z_scores[gene] = float(z_payload[key])
    return ranked, z_scores
