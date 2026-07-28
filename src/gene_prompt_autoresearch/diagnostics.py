"""Outcome-blind text and embedding diagnostics for policy comparisons."""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .embedding_io import EmbeddingTable, load_descriptions, load_embeddings

TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]*\b")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
TERM_PATTERNS = {
    "mechanism_entity_rate": re.compile(
        r"\b(?:bind|binding|cataly|enzyme|kinase|phosphat|transcription|"
        r"transport|receptor|ligand|substrate|ubiquitin|hydroly|synthase|"
        r"polymerase|channel|GTPase|ATPase)\w*\b",
        re.I,
    ),
    "complex_partner_rate": re.compile(
        r"\b(?:complex|subunit|partner|interact|heterodimer|homodimer|binds)\w*\b",
        re.I,
    ),
    "pathway_rate": re.compile(r"\bpathway\b|\bsignall?ing\b", re.I),
    "localisation_rate": re.compile(
        r"\b(?:locali[sz]|nucleus|nuclear|cytoplasm|cytosol|membrane|"
        r"mitochond|endoplasmic|golgi|lysosom|extracellular)\w*\b",
        re.I,
    ),
    "alias_rate": re.compile(r"\b(?:alias|also known as|formerly|synonym)\b", re.I),
    "disease_rate": re.compile(
        r"\b(?:disease|syndrome|cancer|tumou?r|carcinoma|leukemia|myeloma|"
        r"pathogenic|disorder)\w*\b",
        re.I,
    ),
    "broad_phenotype_rate": re.compile(
        r"\b(?:phenotype|developmental delay|growth defect|lethal|mortality)\w*\b",
        re.I,
    ),
    "loss_reduction_consequence_rate": re.compile(
        r"\b(?:loss|reduc|deplet|disrupt|deficien|inhibit|knockdown)\w*\b",
        re.I,
    ),
}


def compare_artifacts(
    *,
    parent_descriptions: str | Path,
    candidate_descriptions: str | Path,
    parent_embeddings: str | Path,
    candidate_embeddings: str | Path,
) -> dict[str, Any]:
    parent_text = load_descriptions(parent_descriptions)
    candidate_text = load_descriptions(candidate_descriptions)
    parent_embedding = load_embeddings(
        parent_embeddings,
        genes_path=Path(parent_embeddings).with_suffix(".genes.txt"),
    )
    candidate_embedding = load_embeddings(
        candidate_embeddings,
        genes_path=Path(candidate_embeddings).with_suffix(".genes.txt"),
    )
    return {
        "schema_version": "autoresearch-diagnostics-v3",
        "parent_text": text_diagnostics(parent_text),
        "candidate_text": text_diagnostics(candidate_text),
        "text_delta": paired_text_delta(parent_text, candidate_text),
        "parent_embedding": embedding_diagnostics(parent_embedding),
        "candidate_embedding": embedding_diagnostics(candidate_embedding),
        "embedding_delta": compare_embeddings(parent_embedding, candidate_embedding),
    }


def text_diagnostics(records: list[tuple[str, str]]) -> dict[str, Any]:
    texts = [text for _, text in records]
    tokens = [[token.lower() for token in TOKEN_RE.findall(text)] for text in texts]
    word_counts = np.asarray([len(items) for items in tokens], dtype=float)
    sentence_counts = np.asarray(
        [len([part for part in SENTENCE_RE.split(text) if part.strip()]) for text in texts],
        dtype=float,
    )
    counts = Counter(token for items in tokens for token in items)
    total_tokens = sum(counts.values())
    diagnostics: dict[str, Any] = {
        "gene_count": len(records),
        "mean_words": _mean(word_counts),
        "median_words": _median(word_counts),
        "mean_sentences": _mean(sentence_counts),
        "vocabulary_size": len(counts),
        "type_token_ratio": len(counts) / total_tokens if total_tokens else 0.0,
        "hapax_rate": (
            sum(value == 1 for value in counts.values()) / len(counts) if counts else 0.0
        ),
        "mean_tfidf_cosine": _mean_tfidf_cosine(texts),
    }
    for name, pattern in TERM_PATTERNS.items():
        diagnostics[name] = sum(bool(pattern.search(text)) for text in texts) / max(
            len(texts), 1
        )
    return diagnostics


def paired_text_delta(
    parent: list[tuple[str, str]],
    candidate: list[tuple[str, str]],
) -> dict[str, Any]:
    parent_map = dict(parent)
    candidate_map = dict(candidate)
    if set(parent_map) != set(candidate_map):
        raise ValueError("Parent and candidate descriptions must contain the same genes")
    genes = sorted(parent_map)
    parent_words = np.asarray([len(TOKEN_RE.findall(parent_map[g])) for g in genes])
    candidate_words = np.asarray([len(TOKEN_RE.findall(candidate_map[g])) for g in genes])
    changed = np.asarray([parent_map[g] != candidate_map[g] for g in genes])
    return {
        "changed_gene_count": int(changed.sum()),
        "changed_gene_rate": float(changed.mean()),
        "mean_word_count_delta": float(np.mean(candidate_words - parent_words)),
    }


def embedding_diagnostics(table: EmbeddingTable) -> dict[str, Any]:
    matrix = np.asarray(table.matrix, dtype=np.float64)
    normalized = _normalize(matrix)
    n = matrix.shape[0]
    sum_vector = normalized.sum(axis=0)
    mean_pairwise = (
        (float(sum_vector @ sum_vector) - n) / (n * (n - 1)) if n > 1 else math.nan
    )
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    power = singular_values**2
    total = float(power.sum())
    probabilities = power / total if total else np.zeros_like(power)
    positive = probabilities[probabilities > 0]
    effective_rank = float(np.exp(-np.sum(positive * np.log(positive))))
    return {
        "gene_count": n,
        "dimension": int(matrix.shape[1]),
        "mean_pairwise_cosine": mean_pairwise,
        "global_variance": float(np.mean(np.sum(centered**2, axis=1))),
        "effective_rank": effective_rank,
        "top_1_spectral_share": float(probabilities[:1].sum()),
        "top_10_spectral_share": float(probabilities[:10].sum()),
        "top_50_spectral_share": float(probabilities[:50].sum()),
    }


def compare_embeddings(parent: EmbeddingTable, candidate: EmbeddingTable) -> dict[str, Any]:
    if set(parent.genes) != set(candidate.genes):
        raise ValueError("Parent and candidate embeddings must contain the same genes")
    parent_map = parent.as_dict()
    candidate_map = candidate.as_dict()
    genes = sorted(parent_map)
    left = _normalize(np.vstack([parent_map[gene] for gene in genes]))
    right = _normalize(np.vstack([candidate_map[gene] for gene in genes]))
    same_gene_cosine = np.sum(left * right, axis=1)
    parent_neighbors = _neighbor_indices(left, 10)
    candidate_neighbors = _neighbor_indices(right, 10)
    top1 = np.mean(parent_neighbors[:, 0] == candidate_neighbors[:, 0])
    jaccards = []
    for p_row, c_row in zip(parent_neighbors, candidate_neighbors, strict=True):
        p_set, c_set = set(p_row), set(c_row)
        jaccards.append(len(p_set & c_set) / len(p_set | c_set))
    return {
        "mean_same_gene_cosine": float(np.mean(same_gene_cosine)),
        "median_same_gene_cosine": float(np.median(same_gene_cosine)),
        "mean_same_gene_displacement": float(np.mean(1.0 - same_gene_cosine)),
        "max_same_gene_displacement": float(np.max(1.0 - same_gene_cosine)),
        "top1_neighbor_stability": float(top1),
        "top10_neighbor_jaccard": float(np.mean(jaccards)),
    }


def _neighbor_indices(matrix: np.ndarray, k: int) -> np.ndarray:
    similarities = matrix @ matrix.T
    np.fill_diagonal(similarities, -np.inf)
    k = min(k, max(matrix.shape[0] - 1, 1))
    candidates = np.argpartition(-similarities, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(matrix.shape[0])[:, None]
    order = np.argsort(-similarities[rows, candidates], axis=1)
    return candidates[rows, order]


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embedding matrix contains a zero vector")
    return matrix / norms


def _mean_tfidf_cosine(texts: list[str]) -> float:
    if len(texts) < 2:
        return math.nan
    matrix = TfidfVectorizer(
        lowercase=True, token_pattern=r"(?u)\b\w\w+\b"
    ).fit_transform(texts)
    summed = np.asarray(matrix.sum(axis=0)).ravel()
    n = matrix.shape[0]
    return float((summed @ summed - n) / (n * (n - 1)))


def _mean(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else math.nan


def _median(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else math.nan
