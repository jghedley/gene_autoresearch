from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import pandas as pd

from gene_prompt_autoresearch.metadata_sources import (
    load_metadata_sources,
    parse_metadata_source_specs,
)

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_ncbi_gene_summaries.py"
spec = importlib.util.spec_from_file_location("build_ncbi_gene_summaries", SCRIPT_PATH)
assert spec is not None and spec.loader is not None
ncbi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ncbi)


def _gene_info_row(
    *,
    tax_id: str = "9606",
    gene_id: str,
    symbol: str,
    description: str,
    gene_type: str = "protein-coding",
    hgnc_symbol: str | None = None,
) -> str:
    values = [
        tax_id,
        gene_id,
        symbol,
        "-",
        "-",
        "HGNC:1",
        "1",
        "1p",
        description,
        gene_type,
        hgnc_symbol if hgnc_symbol is not None else symbol,
        f"{symbol} full name",
        "O",
        "-",
        "20240101",
        "-",
    ]
    return "\t".join(values)


def _write_gene_info(path: Path, rows: list[str]) -> None:
    payload = "# header ignored\n" + "\n".join(rows) + "\n"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(payload)


def test_parse_tiny_gene_info_filters_hgnc_core_human_records(tmp_path):
    gene_info = tmp_path / "Homo_sapiens.gene_info.gz"
    _write_gene_info(
        gene_info,
        [
            _gene_info_row(gene_id="1", symbol="TP53", description="tumor protein"),
            _gene_info_row(gene_id="2", symbol="MOUSE", description="mouse", tax_id="10090"),
            _gene_info_row(gene_id="3", symbol="PSEUDO", description="pseudo", gene_type="pseudo"),
            _gene_info_row(gene_id="4", symbol="NOHGNC", description="no hgnc", hgnc_symbol="-"),
        ],
    )

    parsed = ncbi.load_hgnc_core_gene_info(gene_info)

    assert parsed[["gene_symbol", "gene_id", "gene_type", "description"]].to_dict(
        "records"
    ) == [
        {
            "gene_symbol": "TP53",
            "gene_id": "1",
            "gene_type": "protein-coding",
            "description": "tumor protein",
        }
    ]


def test_candidate_symbol_file_restricts_to_approved_hgnc_symbols(tmp_path):
    gene_info = tmp_path / "Homo_sapiens.gene_info.gz"
    candidates = tmp_path / "metadata_candidate_genes.txt"
    candidates.write_text("APPROVED1\n", encoding="utf-8")
    _write_gene_info(
        gene_info,
        [
            _gene_info_row(
                gene_id="1",
                symbol="OLD1",
                hgnc_symbol="APPROVED1",
                description="approved description",
            ),
            _gene_info_row(gene_id="2", symbol="OTHER", description="other"),
        ],
    )

    parsed = ncbi.load_hgnc_core_gene_info(
        gene_info,
        candidate_symbols=ncbi.load_candidate_symbols(candidates),
    )

    assert parsed["gene_symbol"].tolist() == ["APPROVED1"]
    assert parsed["gene_id"].tolist() == ["1"]


def test_candidate_filter_does_not_use_ncbi_description_prose_as_alias(tmp_path):
    gene_info = tmp_path / "Homo_sapiens.gene_info.gz"
    candidates = tmp_path / "metadata_candidate_genes.txt"
    candidates.write_text("GARS\n", encoding="utf-8")
    _write_gene_info(
        gene_info,
        [
            _gene_info_row(
                gene_id="10",
                symbol="GART",
                description="also known as GARS in prose but not identity",
            )
        ],
    )

    parsed = ncbi.load_hgnc_core_gene_info(
        gene_info,
        candidate_symbols=ncbi.load_candidate_symbols(candidates),
    )

    assert parsed.empty


def test_esummary_preferred_and_gene_info_fallback_used(tmp_path):
    genes = pd.DataFrame(
        [
            {
                "gene_symbol": "TP53",
                "gene_id": "1",
                "gene_type": "protein-coding",
                "description": "gene_info TP53",
            },
            {
                "gene_symbol": "BMF",
                "gene_id": "2",
                "gene_type": "protein-coding",
                "description": "BMF apoptosis regulator",
            },
            {
                "gene_symbol": "EMPTY",
                "gene_id": "3",
                "gene_type": "protein-coding",
                "description": "-",
            },
        ]
    )

    rows = ncbi.build_summary_rows(
        genes,
        fetcher=lambda gene_ids: {"1": "ESummary TP53", "2": "", "3": ""},
        checkpoint_path=tmp_path / "checkpoint.tsv",
        batch_size=3,
        checkpoint_every_batches=1,
    )

    by_gene = {row.gene_symbol: row for row in rows.itertuples(index=False)}
    assert by_gene["TP53"].summary == "ESummary TP53"
    assert by_gene["TP53"].summary_source == "ncbi_esummary"
    assert by_gene["BMF"].summary == "BMF: BMF apoptosis regulator."
    assert by_gene["BMF"].summary_source == "gene_info_description"
    assert by_gene["EMPTY"].summary == ""
    assert by_gene["EMPTY"].summary_source == "empty"


def test_json_and_tsv_outputs_are_correct(tmp_path):
    rows = pd.DataFrame(
        [
            {
                "gene_symbol": "BMF",
                "gene_id": "2",
                "summary": "BMF summary",
                "summary_source": "ncbi_esummary",
            },
            {
                "gene_symbol": "EMPTY",
                "gene_id": "3",
                "summary": "",
                "summary_source": "empty",
            },
        ]
    )

    tsv_path, json_path = ncbi.write_outputs(rows, output_dir=tmp_path / "out")

    tsv = pd.read_csv(tsv_path, sep="\t", dtype=str).fillna("")
    assert tsv.to_dict("records") == [
        {
            "gene_symbol": "BMF",
            "gene_id": "2",
            "summary": "BMF summary",
            "summary_source": "ncbi_esummary",
        },
        {
            "gene_symbol": "EMPTY",
            "gene_id": "3",
            "summary": "",
            "summary_source": "empty",
        },
    ]
    assert json.loads(json_path.read_text(encoding="utf-8")) == {"BMF": "BMF summary"}


def test_checkpoint_resume_skips_completed_gene_ids(tmp_path):
    checkpoint = tmp_path / "checkpoint.tsv"
    checkpoint.write_text(
        "gene_symbol\tgene_id\tsummary\tsummary_source\n"
        "DONE\t1\tDone summary\tncbi_esummary\n",
        encoding="utf-8",
    )
    genes = pd.DataFrame(
        [
            {"gene_symbol": "DONE", "gene_id": "1", "description": "done"},
            {"gene_symbol": "TODO", "gene_id": "2", "description": "todo"},
        ]
    )
    seen_batches: list[list[str]] = []

    def fetcher(gene_ids):
        seen_batches.append(list(gene_ids))
        return {"2": "Todo esummary"}

    rows = ncbi.build_summary_rows(
        genes,
        fetcher=fetcher,
        checkpoint_path=checkpoint,
        batch_size=10,
        checkpoint_every_batches=1,
    )

    assert seen_batches == [["2"]]
    assert rows["gene_symbol"].tolist() == ["DONE", "TODO"]


def test_runtime_lookup_uses_rebuilt_ncbi_approved_symbol(tmp_path):
    ncbi_json = tmp_path / "gene_to_ncbi_summary.json"
    hgnc = tmp_path / "hgnc.tsv"
    ncbi_json.write_text(json.dumps({"GARS1": "GARS1 summary"}), encoding="utf-8")
    hgnc.write_text(
        "symbol\talias_symbol\tprev_symbol\nGARS1\t\tGARS\nGART\tGARS-AIRS-GART\t\n",
        encoding="utf-8",
    )
    specs = parse_metadata_source_specs(
        metadata_sources=[{"id": "ncbi", "path": str(ncbi_json)}]
    )

    loaded = load_metadata_sources(specs, requested_genes=["GARS"], hgnc_path=hgnc)

    assert loaded.texts["GARS"]["ncbi"] == "GARS1 summary"
    assert loaded.provenance["GARS"]["ncbi"]["matched_gene"] == "GARS1"
    assert loaded.provenance["GARS"]["ncbi"]["match_type"] == "previous"
