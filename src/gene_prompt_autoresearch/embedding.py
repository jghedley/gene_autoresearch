"""Sentence-transformers and deterministic mock embedding generation."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np


def embed_texts_mock(
    texts: Sequence[str],
    *,
    dimension: int = 32,
    normalize: bool = True,
    dtype: str | np.dtype[Any] = "float32",
) -> np.ndarray:
    """Create stable pseudo-random vectors derived from each text's SHA-256."""

    if dimension <= 0:
        raise ValueError("Mock embedding dimension must be positive")
    vectors: list[np.ndarray] = []
    for text in texts:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
        vector = np.random.default_rng(seed).standard_normal(dimension)
        vectors.append(vector)
    matrix = np.vstack(vectors)
    if normalize:
        matrix = _normalize_rows(matrix)
    return matrix.astype(dtype)


def embed_texts_sentence_transformers(
    texts: Sequence[str],
    *,
    model_id: str,
    batch_size: int = 4,
    normalize: bool = True,
    output_dtype: str | np.dtype[Any] = "float32",
    device: str | None = None,
    max_seq_length: int | None = None,
    trust_remote_code: bool = False,
    attention_implementation: str | None = None,
    torch_dtype: str | None = None,
    padding_side: str | None = None,
    revision: str | None = None,
) -> np.ndarray:
    """Embed texts in explicit batches with a sentence-transformers model."""

    if not texts:
        raise ValueError("At least one text is required")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers and torch are required for non-mock embedding"
        ) from exc

    model_kwargs: dict[str, Any] = {}
    if attention_implementation:
        model_kwargs["attn_implementation"] = attention_implementation
    if torch_dtype:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        try:
            model_kwargs["torch_dtype"] = dtype_map[torch_dtype]
        except KeyError as exc:
            raise ValueError(f"Unsupported torch dtype: {torch_dtype}") from exc

    constructor_kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
    }
    if revision:
        constructor_kwargs["revision"] = revision
    if device:
        constructor_kwargs["device"] = device
    if model_kwargs:
        constructor_kwargs["model_kwargs"] = model_kwargs
    if padding_side:
        constructor_kwargs["tokenizer_kwargs"] = {"padding_side": padding_side}

    model = SentenceTransformer(model_id, **constructor_kwargs)
    if max_seq_length is not None:
        if max_seq_length <= 0:
            raise ValueError("max_seq_length must be positive")
        model.max_seq_length = max_seq_length

    encode = getattr(model, "encode_document", model.encode)
    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch = list(texts[start : start + batch_size])
        chunk = encode(
            batch,
            batch_size=len(batch),
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        chunks.append(np.asarray(chunk))
        print(f"Embedded {min(start + len(batch), len(texts))}/{len(texts)} texts")

    matrix = np.vstack(chunks)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ValueError(
            f"Model returned shape {matrix.shape}; expected {len(texts)} rows"
        )
    if not np.isfinite(matrix).all():
        raise ValueError("Model returned non-finite embeddings")
    return matrix.astype(output_dtype)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cannot normalize zero-length embedding vectors")
    return matrix / norms
