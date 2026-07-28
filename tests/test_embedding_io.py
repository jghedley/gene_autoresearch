from __future__ import annotations

import json

import numpy as np

from gene_prompt_autoresearch.embedding import embed_texts_mock
from gene_prompt_autoresearch.embedding_io import (
    EmbeddingTable,
    load_descriptions,
    load_feather,
    load_npy,
    load_pickle,
    save_feather,
    save_npy,
    save_pickle,
)


def test_description_sorting_and_embedding_round_trips(tmp_path):
    descriptions_path = tmp_path / "descriptions.jsonl"
    records = [
        {"gene": "TP53", "text": "Tumor suppressor."},
        {"gene": "BRCA1", "text": "DNA repair factor."},
    ]
    descriptions_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    descriptions = load_descriptions(descriptions_path)
    assert descriptions == [
        ("BRCA1", "DNA repair factor."),
        ("TP53", "Tumor suppressor."),
    ]

    genes = tuple(gene for gene, _ in descriptions)
    texts = [text for _, text in descriptions]
    matrix = embed_texts_mock(texts, dimension=8)
    table = EmbeddingTable(genes=genes, matrix=matrix)

    feather_path = tmp_path / "embeddings.feather"
    pickle_path = tmp_path / "embeddings.pkl"
    npy_path = tmp_path / "embeddings.npy"
    genes_path = tmp_path / "genes.txt"
    save_feather(table, feather_path)
    save_pickle(table, pickle_path)
    save_npy(table, npy_path, genes_path)

    for loaded in (
        load_feather(feather_path),
        load_pickle(pickle_path),
        load_npy(npy_path, genes_path),
    ):
        assert loaded.genes == table.genes
        np.testing.assert_allclose(loaded.matrix, table.matrix)


def test_mock_embeddings_are_deterministic_and_normalized():
    first = embed_texts_mock(["TP53", "BRCA1"], dimension=16)
    second = embed_texts_mock(["TP53", "BRCA1"], dimension=16)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(np.linalg.norm(first, axis=1), np.ones(2))
