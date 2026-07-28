#!/usr/bin/env python3
"""Fixed AutoResearch experiment harness.

During autonomous research this file is infrastructure and must not be edited.
The only editable research object is the selected workspace active_policy.md.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np

from gene_prompt_autoresearch.embedding_io import (
    load_descriptions,
    load_embeddings,
)
from gene_prompt_autoresearch.run_experiment import (
    load_experiment_config,
    run_experiment,
)

DEFAULT_CONFIG = Path("configs/autoresearch_replogle_k562_ncbi_v3.yaml")
GENERIC_MARKERS = (
    "no supplied ncbi functional summary",
    "important for cellular function",
    "plays an important role",
    "involved in various cellular processes",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run tiny synthetic data with deterministic fake embeddings.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_experiment_config(args.config)
    result = run_experiment(
        config,
        force_mock=args.mock,
        config_source=args.config,
    )
    aggregate = result.get("aggregate_metrics", {})
    score = result.get("score", {})
    diagnostics = _description_diagnostics(config.description_output_path)
    diagnostics["embedding_cosine"] = _embedding_cosine(
        config.embedding_output_path
    )

    print("---")
    _print_metric("primary_score", score.get("primary_score"), precision=6)
    _print_metric("corr_top20", aggregate.get("corr_top20"), precision=6)
    _print_metric("corr_top50", aggregate.get("corr_top50"), precision=6)
    _print_metric("corr_top100", aggregate.get("corr_top100"), precision=6)
    _print_metric("mae", aggregate.get("mae"), precision=6)
    _print_metric("num_genes", diagnostics.get("num_genes"), precision=0)
    _print_metric("mean_words", diagnostics.get("mean_words"), precision=1)
    _print_metric("generic_rate", diagnostics.get("generic_rate"), precision=4)
    _print_metric(
        "embedding_cosine",
        diagnostics.get("embedding_cosine"),
        precision=4,
    )


def _description_diagnostics(path: Path) -> dict[str, float | int]:
    try:
        descriptions = load_descriptions(path)
    except Exception:
        return {
            "num_genes": math.nan,
            "mean_words": math.nan,
            "generic_rate": math.nan,
        }
    word_counts = [_word_count(text) for _, text in descriptions]
    generic = [
        _is_generic_description(gene, text, words)
        for (gene, text), words in zip(descriptions, word_counts)
    ]
    return {
        "num_genes": len(descriptions),
        "mean_words": float(np.mean(word_counts)),
        "generic_rate": float(np.mean(generic)),
    }


def _embedding_cosine(path: Path) -> float:
    try:
        genes_path = path.with_suffix(".genes.txt")
        table = load_embeddings(path, genes_path=genes_path)
        matrix = np.asarray(table.matrix, dtype=np.float64)
        if matrix.shape[0] < 2:
            return math.nan
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        valid = norms[:, 0] > 0
        matrix = matrix[valid]
        norms = norms[valid]
        if matrix.shape[0] < 2:
            return math.nan
        normalized = matrix / norms
        similarities = normalized @ normalized.T
        upper = similarities[np.triu_indices(matrix.shape[0], k=1)]
        return float(np.mean(upper)) if upper.size else math.nan
    except Exception:
        return math.nan


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def _is_generic_description(gene: str, text: str, words: int) -> bool:
    normalized = text.lower()
    without_gene = normalized.replace(gene.lower(), "").strip(" .:")
    return (
        words < 20
        or len(without_gene) < 60
        or any(marker in normalized for marker in GENERIC_MARKERS)
    )


def _print_metric(name: str, value: object, *, precision: int) -> None:
    number = _finite_float(value)
    if number is None:
        rendered = "nan"
    elif precision == 0:
        rendered = str(int(round(number)))
    else:
        rendered = f"{number:.{precision}f}"
    print(f"{name + ':':<20}{rendered}")


def _finite_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


if __name__ == "__main__":
    main()
