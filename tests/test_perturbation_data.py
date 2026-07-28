from __future__ import annotations

import numpy as np
import pandas as pd

from gene_prompt_autoresearch.perturbation_data import (
    _aggregate_cell_data,
    _extract_feature_names,
    _make_feature_names_unique,
    _normalize_perturbation,
)


def test_duplicate_gene_symbols_use_stable_feature_ids() -> None:
    names = ["TP53", "TBCE", "TBCE"]
    stable_ids = ["ENSG_TP53", "ENSG_TBCE_1", "ENSG_TBCE_2"]

    assert _make_feature_names_unique(names, stable_ids) == (
        "TP53",
        "TBCE|ENSG_TBCE_1",
        "TBCE|ENSG_TBCE_2",
    )


def test_extract_feature_names_preserves_unique_symbols() -> None:
    class FakeAnnData:
        var = pd.DataFrame(
            {"gene_name": ["TP53", "TBCE", "TBCE"]},
            index=["ENSG_TP53", "ENSG_TBCE_1", "ENSG_TBCE_2"],
        )
        var_names = var.index

    assert _extract_feature_names(FakeAnnData()) == (
        "TP53",
        "TBCE|ENSG_TBCE_1",
        "TBCE|ENSG_TBCE_2",
    )


def test_normalize_perturbation_filters_double_perturbations() -> None:
    assert _normalize_perturbation("ctrl") == "ctrl"
    assert _normalize_perturbation("control") == "ctrl"
    assert _normalize_perturbation("TP53+ctrl") == "TP53"
    assert _normalize_perturbation("ctrl+TP53") == "TP53"
    assert _normalize_perturbation("TP53+KRAS") is None


def test_aggregate_cell_data_excludes_double_perturbations() -> None:
    dataset = _aggregate_cell_data(
        name="test",
        expression=np.asarray(
            [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
                [100.0, 100.0],
            ]
        ),
        perturbations=np.asarray(
            ["ctrl", "GENE1+ctrl", "ctrl+GENE1", "GENE1+GENE2"]
        ),
        feature_names=("feature_1", "feature_2"),
    )

    assert dataset.perturbation_genes == ("GENE1",)
    np.testing.assert_allclose(dataset.control_mean, [1.0, 2.0])
    np.testing.assert_allclose(dataset.perturbation_means["GENE1"], [4.0, 5.0])
    assert dataset.perturbation_counts["GENE1"] == 2
