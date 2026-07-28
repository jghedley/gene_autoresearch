"""Validated description and embedding format IO."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class EmbeddingTable:
    """A deterministic gene order paired with a dense embedding matrix."""

    genes: tuple[str, ...]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        matrix = np.asarray(self.matrix)
        if matrix.ndim != 2:
            raise ValueError("Embedding matrix must be two-dimensional")
        if len(self.genes) != matrix.shape[0]:
            raise ValueError("Gene count does not match embedding row count")
        if not self.genes:
            raise ValueError("Embedding table must contain at least one gene")
        if len(set(self.genes)) != len(self.genes):
            raise ValueError("Embedding genes must be unique")
        if any(not isinstance(gene, str) or not gene.strip() for gene in self.genes):
            raise ValueError("Embedding genes must be non-empty strings")
        if not np.issubdtype(matrix.dtype, np.number):
            raise ValueError("Embedding matrix must be numeric")
        if not np.isfinite(matrix).all():
            raise ValueError("Embedding matrix contains non-finite values")
        object.__setattr__(self, "matrix", matrix)

    @classmethod
    def sorted(
        cls,
        genes: list[str] | tuple[str, ...],
        matrix: np.ndarray,
    ) -> EmbeddingTable:
        order = sorted(range(len(genes)), key=lambda index: genes[index])
        sorted_genes = tuple(genes[index] for index in order)
        sorted_matrix = np.asarray(matrix)[order]
        return cls(genes=sorted_genes, matrix=sorted_matrix)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            gene: np.asarray(self.matrix[index]).copy()
            for index, gene in enumerate(self.genes)
        }


def load_descriptions(path: str | Path) -> list[tuple[str, str]]:
    """Load canonical JSONL/JSON or a legacy `{gene: text}` JSON mapping."""

    input_path = Path(path)
    if input_path.suffix.lower() == ".jsonl":
        values: list[Any] = []
        with input_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    values.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {input_path} at line {line_number}"
                    ) from exc
    else:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if (
            isinstance(payload, dict)
            and isinstance(payload.get("gene"), str)
            and isinstance(payload.get("text"), str)
        ):
            values = [payload]
        elif isinstance(payload, dict) and isinstance(payload.get("records"), list):
            values = payload["records"]
        elif isinstance(payload, dict):
            values = [
                {"gene": gene, "text": text}
                for gene, text in payload.items()
            ]
        elif isinstance(payload, list):
            values = payload
        else:
            raise ValueError(
                f"{input_path} must contain records or a gene-to-text mapping"
            )

    descriptions: dict[str, str] = {}
    for index, value in enumerate(values):
        if not isinstance(value, dict):
            raise ValueError(f"Description record {index} must be a JSON object")
        gene = value.get("gene")
        text = value.get("text")
        if not isinstance(gene, str) or not gene.strip():
            raise ValueError(f"Description record {index} has no valid gene")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Description record for {gene!r} has no valid text"
            )
        gene = gene.strip()
        if gene in descriptions:
            raise ValueError(f"Duplicate description for gene {gene!r}")
        descriptions[gene] = text.strip()

    if not descriptions:
        raise ValueError(f"No descriptions found in {input_path}")
    return sorted(descriptions.items())


def save_feather(table: EmbeddingTable, path: str | Path) -> None:
    """Write legacy-compatible Feather with `gene` as the first column."""

    import pandas as pd

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        table.matrix,
        columns=[str(index) for index in range(table.matrix.shape[1])],
    )
    frame.insert(0, "gene", table.genes)
    frame.to_feather(output_path)


def load_feather(path: str | Path) -> EmbeddingTable:
    import pandas as pd

    input_path = Path(path)
    frame = pd.read_feather(input_path)
    if frame.empty:
        raise ValueError(f"No embeddings found in {input_path}")
    if len(frame.columns) < 2 or frame.columns[0] != "gene":
        raise ValueError(
            f"{input_path} must have 'gene' as its first column followed by "
            "numeric embedding columns"
        )
    numeric = frame.iloc[:, 1:]
    if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in numeric.dtypes):
        raise ValueError(f"{input_path} contains non-numeric embedding columns")
    return EmbeddingTable(
        genes=tuple(str(gene) for gene in frame["gene"].tolist()),
        matrix=numeric.to_numpy(),
    )


def save_pickle(table: EmbeddingTable, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as handle:
        pickle.dump(table.as_dict(), handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str | Path) -> EmbeddingTable:
    input_path = Path(path)
    with input_path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"{input_path} must contain a non-empty embedding dict")

    genes: list[str] = []
    vectors: list[np.ndarray] = []
    for gene, vector in payload.items():
        if not isinstance(gene, str) or not gene.strip():
            raise ValueError(f"{input_path} contains an invalid gene key")
        genes.append(gene.strip())
        vectors.append(np.asarray(vector))
    try:
        matrix = np.vstack(vectors)
    except ValueError as exc:
        raise ValueError(f"{input_path} contains inconsistent vector dimensions") from exc
    return EmbeddingTable.sorted(genes, matrix)


def save_npy(
    table: EmbeddingTable,
    matrix_path: str | Path,
    genes_path: str | Path,
) -> None:
    output_matrix = Path(matrix_path)
    output_genes = Path(genes_path)
    output_matrix.parent.mkdir(parents=True, exist_ok=True)
    output_genes.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_matrix, table.matrix, allow_pickle=False)
    output_genes.write_text("".join(f"{gene}\n" for gene in table.genes), encoding="utf-8")


def load_npy(
    matrix_path: str | Path,
    genes_path: str | Path,
) -> EmbeddingTable:
    input_matrix = Path(matrix_path)
    input_genes = Path(genes_path)
    matrix = np.load(input_matrix, allow_pickle=False)
    genes = tuple(
        line.strip()
        for line in input_genes.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    return EmbeddingTable(genes=genes, matrix=matrix)


def load_embeddings(
    path: str | Path,
    *,
    genes_path: str | Path | None = None,
) -> EmbeddingTable:
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    if suffix == ".feather":
        return load_feather(input_path)
    if suffix in {".pkl", ".pickle"}:
        return load_pickle(input_path)
    if suffix == ".npy":
        if genes_path is None:
            raise ValueError("--genes is required when loading an NPY matrix")
        return load_npy(input_path, genes_path)
    raise ValueError(f"Unsupported embedding input format: {input_path.suffix}")


def save_embedding_formats(
    table: EmbeddingTable,
    output_prefix: str | Path,
    formats: list[str] | tuple[str, ...],
    *,
    genes_path: str | Path | None = None,
) -> dict[str, Path]:
    prefix = _without_known_suffix(Path(output_prefix))
    requested = list(dict.fromkeys(formats))
    if not requested:
        raise ValueError("At least one output format is required")

    written: dict[str, Path] = {}
    for output_format in requested:
        if output_format == "feather":
            path = prefix.with_suffix(".feather")
            save_feather(table, path)
        elif output_format == "pickle":
            path = prefix.with_suffix(".pkl")
            save_pickle(table, path)
        elif output_format == "npy":
            path = prefix.with_suffix(".npy")
            resolved_genes_path = (
                Path(genes_path)
                if genes_path is not None
                else prefix.with_suffix(".genes.txt")
            )
            save_npy(table, path, resolved_genes_path)
            written["genes"] = resolved_genes_path
        else:
            raise ValueError(f"Unsupported output format: {output_format}")
        written[output_format] = path
    return written


def _without_known_suffix(path: Path) -> Path:
    if path.suffix.lower() in {
        ".feather",
        ".pkl",
        ".pickle",
        ".npy",
    }:
        return path.with_suffix("")
    return path
