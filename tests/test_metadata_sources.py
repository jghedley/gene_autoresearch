from __future__ import annotations

import json

import pytest

from gene_prompt_autoresearch.metadata_sources import (
    MetadataSourceSpec,
    build_metadata_candidate_universe,
    build_source_provenance,
    hgnc_lookup_candidates,
    extract_markdown_sections,
    load_metadata_sources,
    parse_metadata_source_specs,
    truncate_to_word_budget,
)


def test_legacy_metadata_path_becomes_ncbi_source(tmp_path):
    path = tmp_path / "ncbi.json"
    path.write_text('{"TP53": "tumor suppressor"}', encoding="utf-8")

    specs = parse_metadata_source_specs(metadata_path=path)
    loaded = load_metadata_sources(specs)

    assert [spec.id for spec in specs] == ["ncbi"]
    assert loaded.texts == {"TP53": {"ncbi": "tumor suppressor"}}


def test_multi_source_loading_preserves_source_identity_and_provenance(tmp_path):
    ncbi = tmp_path / "ncbi.json"
    wiki = tmp_path / "wiki.json"
    provenance = tmp_path / "provenance.json"
    ncbi.write_text(
        json.dumps({"TP53": "NCBI fact", "BRCA1": "BRCA1 fact"}),
        encoding="utf-8",
    )
    wiki.write_text(
        json.dumps(
            {
                "TP53": (
                    "# TP53\n\n## Overview\nOverview fact.\n\n"
                    "## Function\nFunction fact.\n\n"
                    "## Clinical Significance\nClinical fact.\n\n"
                    "## References\nReference fact."
                )
            }
        ),
        encoding="utf-8",
    )
    provenance.write_text(
        json.dumps(
            {
                "TP53": {
                    "requested_gene": "TP53",
                    "wikicrow_gene_used": "P53",
                }
            }
        ),
        encoding="utf-8",
    )
    specs = parse_metadata_source_specs(
        metadata_sources=[
            {"id": "ncbi", "path": str(ncbi), "format": "gene_text_json"},
            {
                "id": "wikicrow_fallback",
                "path": str(wiki),
                "format": "gene_markdown_json",
                "extraction": {
                    "type": "markdown_sections",
                    "sections": [
                        "Function",
                        "Clinical Significance",
                        "References",
                    ],
                },
                "provenance_path": str(provenance),
            },
        ]
    )

    loaded = load_metadata_sources(specs)

    assert loaded.texts["TP53"]["ncbi"] == "NCBI fact"
    wikicrow = loaded.texts["TP53"]["wikicrow_fallback"]
    assert "Function fact." in wikicrow
    assert "Clinical fact." in wikicrow
    assert "Reference fact." in wikicrow
    assert "Overview fact." not in wikicrow
    assert "wikicrow_fallback" not in loaded.texts["BRCA1"]
    assert loaded.provenance["TP53"]["wikicrow_fallback"]["wikicrow_gene_used"] == "P53"

    summary = build_source_provenance(specs, loaded.texts, ["TP53", "BRCA1"])
    assert summary["sources"][0]["covered_gene_count"] == 2
    assert summary["sources"][1]["covered_gene_count"] == 1
    assert summary["sources"][1]["missing_gene_count"] == 1


def test_metadata_path_and_sources_are_mutually_exclusive():
    with pytest.raises(ValueError, match="either metadata_path or metadata_sources"):
        parse_metadata_source_specs(
            metadata_path="ncbi.json",
            metadata_sources=[{"id": "wiki", "path": "wiki.json"}],
        )


def test_markdown_extraction_is_case_insensitive_and_ordered():
    text = "## Function\nF\n\n## Overview\nO\n\n## References\nR"

    extracted = extract_markdown_sections(
        text,
        sections=["overview", "References"],
    )

    assert extracted == "## Overview\nO\n\n## References\nR"


def test_word_budget_prefers_complete_sentence():
    text = "One two three four. Five six seven eight nine ten."
    spec = MetadataSourceSpec(
        id="source",
        path="unused.json",
        max_words=7,
    )

    assert truncate_to_word_budget(text, spec.max_words or 0) == "One two three four."


def _write_hgnc(path, rows):
    path.write_text(
        "symbol\talias_symbol\tprev_symbol\n"
        + "\n".join(
            f"{symbol}\t{alias}\t{previous}" for symbol, alias, previous in rows
        )
        + "\n",
        encoding="utf-8",
    )


def test_hgnc_lookup_exact_alias_previous_missing_and_precedence(tmp_path):
    source = tmp_path / "source.json"
    hgnc = tmp_path / "hgnc.tsv"
    source.write_text(
        json.dumps(
            {
                "OLD": "exact old text",
                "APPROVED_ALIAS": "alias text",
                "APPROVED_PREV": "previous text",
                "ALIASEXACT": "exact alias-label text",
                "APPROVED_EXACT": "approved exact text",
            }
        ),
        encoding="utf-8",
    )
    _write_hgnc(
        hgnc,
        [
            ("APPROVED_ALIAS", "ALIAS1", ""),
            ("APPROVED_PREV", "", "PREV1"),
            ("APPROVED_EXACT", "ALIASEXACT", ""),
        ],
    )
    specs = parse_metadata_source_specs(
        metadata_sources=[{"id": "src", "path": str(source)}]
    )

    loaded = load_metadata_sources(
        specs,
        requested_genes=["OLD", "ALIAS1", "PREV1", "MISSING", "ALIASEXACT"],
        hgnc_path=hgnc,
    )

    assert loaded.texts["OLD"]["src"] == "exact old text"
    assert loaded.provenance["OLD"]["src"]["match_type"] == "exact"
    assert loaded.texts["ALIAS1"]["src"] == "alias text"
    assert loaded.provenance["ALIAS1"]["src"]["matched_gene"] == "APPROVED_ALIAS"
    assert loaded.provenance["ALIAS1"]["src"]["match_type"] == "alias"
    assert loaded.provenance["ALIAS1"]["src"]["source_file_hash"].startswith(
        "sha256:"
    )
    assert loaded.texts["PREV1"]["src"] == "previous text"
    assert loaded.provenance["PREV1"]["src"]["match_type"] == "previous"
    assert "MISSING" not in loaded.texts
    assert loaded.provenance["MISSING"]["src"]["match_type"] == "missing"
    assert loaded.texts["ALIASEXACT"]["src"] == "exact alias-label text"
    assert loaded.provenance["ALIASEXACT"]["src"]["match_type"] == "exact"


def test_hgnc_resolution_is_per_source_independent(tmp_path):
    exact_source = tmp_path / "exact.json"
    alias_source = tmp_path / "alias.json"
    hgnc = tmp_path / "hgnc.tsv"
    exact_source.write_text(json.dumps({"OLD": "exact text"}), encoding="utf-8")
    alias_source.write_text(json.dumps({"APPROVED": "alias text"}), encoding="utf-8")
    _write_hgnc(hgnc, [("APPROVED", "OLD", "")])
    specs = parse_metadata_source_specs(
        metadata_sources=[
            {"id": "exact_src", "path": str(exact_source)},
            {"id": "alias_src", "path": str(alias_source)},
        ]
    )

    loaded = load_metadata_sources(specs, requested_genes=["OLD"], hgnc_path=hgnc)

    assert loaded.texts["OLD"] == {
        "exact_src": "exact text",
        "alias_src": "alias text",
    }
    assert loaded.provenance["OLD"]["exact_src"]["match_type"] == "exact"
    assert loaded.provenance["OLD"]["alias_src"]["match_type"] == "alias"
    assert loaded.provenance["OLD"]["alias_src"]["matched_gene"] == "APPROVED"


def test_hgnc_double_perturbation_components_are_resolved(tmp_path):
    source = tmp_path / "source.json"
    hgnc = tmp_path / "hgnc.tsv"
    source.write_text(
        json.dumps({"APPROVEDA": "A text", "APPROVEDB": "B text"}),
        encoding="utf-8",
    )
    _write_hgnc(hgnc, [("APPROVEDA", "ALIASA", ""), ("APPROVEDB", "", "OLDB")])
    specs = parse_metadata_source_specs(
        metadata_sources=[{"id": "src", "path": str(source)}]
    )

    loaded = load_metadata_sources(
        specs, requested_genes=["ALIASA_OLDB"], hgnc_path=hgnc
    )

    assert "Component ALIASA matched as APPROVEDA" in loaded.texts["ALIASA_OLDB"]["src"]
    assert "Component OLDB matched as APPROVEDB" in loaded.texts["ALIASA_OLDB"]["src"]
    provenance = loaded.provenance["ALIASA_OLDB"]["src"]
    assert provenance["match_type"] == "previous"
    assert [component["match_type"] for component in provenance["components"]] == [
        "alias",
        "previous",
    ]


def test_source_provenance_counts_resolution_types(tmp_path):
    source = tmp_path / "source.json"
    hgnc = tmp_path / "hgnc.tsv"
    source.write_text(
        json.dumps({"EXACT": "exact", "APP_ALIAS": "alias", "APP_PREV": "prev"}),
        encoding="utf-8",
    )
    _write_hgnc(hgnc, [("APP_ALIAS", "ALIAS", ""), ("APP_PREV", "", "PREV")])
    specs = parse_metadata_source_specs(
        metadata_sources=[{"id": "src", "path": str(source)}]
    )
    genes = ["EXACT", "ALIAS", "PREV", "MISSING"]
    loaded = load_metadata_sources(specs, requested_genes=genes, hgnc_path=hgnc)

    summary = build_source_provenance(
        specs,
        loaded.texts,
        genes,
        metadata_provenance=loaded.provenance,
        resolver=loaded.resolver,
    )

    source_summary = summary["sources"][0]
    assert source_summary["covered_gene_count"] == 3
    assert source_summary["exact_gene_count"] == 1
    assert source_summary["alias_resolved_gene_count"] == 1
    assert source_summary["previous_resolved_gene_count"] == 1
    assert source_summary["missing_gene_count"] == 1
    assert source_summary["missing_genes"] == ["MISSING"]
    assert summary["resolver"]["hgnc_file_hash"].startswith("sha256:")



def test_hgnc_candidate_builder_uses_exact_tokens_not_substrings(tmp_path):
    hgnc = tmp_path / "hgnc.tsv"
    _write_hgnc(
        hgnc,
        [
            ("GARS1", "", "GARS"),
            ("GART", "GARS-AIRS-GART", ""),
        ],
    )

    universe = build_metadata_candidate_universe(["GARS"], hgnc_path=hgnc)
    assert [item["gene"] for item in universe["genes"]["GARS"]] == [
        "GARS",
        "GARS1",
    ]
    assert "GART" not in universe["candidate_genes"]


def test_gars_previous_symbol_resolves_to_gars1_not_gart(tmp_path):
    source = tmp_path / "source.json"
    hgnc = tmp_path / "hgnc.tsv"
    source.write_text(
        json.dumps({"GARS1": "glycyl-tRNA synthetase text", "GART": "GART text"}),
        encoding="utf-8",
    )
    _write_hgnc(
        hgnc,
        [
            ("GARS1", "", "GARS"),
            ("GART", "GARS-AIRS-GART", ""),
        ],
    )
    specs = parse_metadata_source_specs(
        metadata_sources=[{"id": "wikicrow", "path": str(source)}]
    )

    loaded = load_metadata_sources(specs, requested_genes=["GARS"], hgnc_path=hgnc)

    assert loaded.texts["GARS"]["wikicrow"] == "glycyl-tRNA synthetase text"
    provenance = loaded.provenance["GARS"]["wikicrow"]
    assert provenance["candidate_genes"] == ["GARS", "GARS1"]
    assert provenance["matched_gene"] == "GARS1"
    assert provenance["match_type"] == "previous"


def test_source_description_text_never_resolves_identity(tmp_path):
    source = tmp_path / "source.json"
    hgnc = tmp_path / "hgnc.tsv"
    source.write_text(
        json.dumps({"GART": "This prose mentions GARS, but is not GARS."}),
        encoding="utf-8",
    )
    _write_hgnc(
        hgnc,
        [
            ("GARS1", "", "GARS"),
            ("GART", "GARS-AIRS-GART", ""),
        ],
    )
    specs = parse_metadata_source_specs(
        metadata_sources=[{"id": "ncbi", "path": str(source)}]
    )

    loaded = load_metadata_sources(specs, requested_genes=["GARS"], hgnc_path=hgnc)

    assert "GARS" not in loaded.texts
    assert loaded.provenance["GARS"]["ncbi"]["match_type"] == "missing"
    assert loaded.provenance["GARS"]["ncbi"]["matched_gene"] is None


def test_hgnc_lookup_candidates_are_control_safe(tmp_path):
    hgnc = tmp_path / "hgnc.tsv"
    _write_hgnc(hgnc, [("CTRL1", "ctrl", "control")])
    resolver = build_metadata_candidate_universe(["ctrl", "control"], hgnc_path=hgnc)

    assert resolver["genes"]["ctrl"] == [{"gene": "ctrl", "match_type": "exact"}]
    assert resolver["genes"]["control"] == [
        {"gene": "control", "match_type": "exact"}
    ]


def test_hgnc_lookup_candidates_public_api(tmp_path):
    hgnc = tmp_path / "hgnc.tsv"
    _write_hgnc(hgnc, [("APPROVED", "ALIAS", "PREV")])
    from gene_prompt_autoresearch.metadata_sources import HGNCResolver

    resolver = HGNCResolver.from_path(hgnc)

    assert hgnc_lookup_candidates("ALIAS", resolver) == [
        {"gene": "ALIAS", "match_type": "exact"},
        {"gene": "APPROVED", "match_type": "alias"},
    ]
    assert hgnc_lookup_candidates("PREV", resolver) == [
        {"gene": "PREV", "match_type": "exact"},
        {"gene": "APPROVED", "match_type": "previous"},
    ]
