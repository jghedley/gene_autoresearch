#!/usr/bin/env python3
"""Build HGNC-backed NCBI Gene summary metadata dictionaries.

Identity resolution for dataset labels belongs to HGNC. This script only builds
source metadata keyed by approved NCBI/HGNC gene symbols, optionally restricted
to a precomputed HGNC-expanded candidate-symbol file.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import requests

GENE_INFO_URL = (
    "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/"
    "Mammalia/Homo_sapiens.gene_info.gz"
)
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
DEFAULT_OUTPUT_DIR = Path("raw/gene_summaries/ncbi_hgnc_expanded")
DEFAULT_CACHE_DIR = Path("scratch/gene_summaries/ncbi_hgnc_expanded")
DEFAULT_GENE_INFO_NAME = "Homo_sapiens.gene_info.gz"
DEFAULT_TSV_NAME = "ncbi_gene_summaries.tsv"
DEFAULT_JSON_NAME = "gene_to_ncbi_summary.json"
DEFAULT_CHECKPOINT_NAME = "checkpoint.tsv"
NCBI_TOOL = "gene-prompt-autoresearch"

CORE_GENE_TYPES = {
    "protein-coding",
    "ncRNA",
    "tRNA",
    "snoRNA",
    "snRNA",
    "rRNA",
    "scRNA",
}

GENE_INFO_COLUMNS = [
    "tax_id",
    "GeneID",
    "Symbol",
    "LocusTag",
    "Synonyms",
    "dbXrefs",
    "chromosome",
    "map_location",
    "description",
    "type_of_gene",
    "Symbol_from_nomenclature_authority",
    "Full_name_from_nomenclature_authority",
    "Nomenclature_status",
    "Other_designations",
    "Modification_date",
    "Feature_type",
]

OUTPUT_COLUMNS = ["gene_symbol", "gene_id", "summary", "summary_source"]
SummaryFetcher = Callable[[Sequence[str]], dict[str, str]]


def ensure_gene_info_file(
    *,
    cache_dir: Path,
    gene_info_url: str = GENE_INFO_URL,
    gene_info_path: Path | None = None,
) -> Path:
    """Return a local Homo_sapiens.gene_info.gz path, downloading if needed."""

    if gene_info_path is not None:
        if not gene_info_path.exists():
            raise FileNotFoundError(gene_info_path)
        return gene_info_path

    cache_dir.mkdir(parents=True, exist_ok=True)
    destination = cache_dir / DEFAULT_GENE_INFO_NAME
    if destination.exists():
        return destination

    with requests.get(gene_info_url, timeout=(10, 60), stream=True) as response:
        response.raise_for_status()
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
        temporary.replace(destination)
    return destination


def load_candidate_symbols(path: str | Path | None) -> set[str] | None:
    """Load optional approved-symbol candidates from JSON, TSV/CSV, or text."""

    if path in (None, ""):
        return None
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("candidate_genes"), list):
            values = payload["candidate_genes"]
        elif isinstance(payload, list):
            values = payload
        else:
            raise ValueError(
                f"{input_path} JSON must be a list or contain candidate_genes"
            )
        return {str(value).strip() for value in values if str(value).strip()}

    if suffix in {".tsv", ".csv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        frame = pd.read_csv(input_path, sep=delimiter, dtype=str).fillna("")
        for column in ("candidate_gene", "gene_symbol", "gene", "symbol"):
            if column in frame.columns:
                return {
                    str(value).strip()
                    for value in frame[column].tolist()
                    if str(value).strip()
                }
        if len(frame.columns) == 1:
            column = frame.columns[0]
            return {
                str(value).strip()
                for value in frame[column].tolist()
                if str(value).strip()
            }
        raise ValueError(
            f"{input_path} must contain candidate_gene, gene_symbol, gene, or symbol"
        )

    return {
        line.strip()
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def load_hgnc_core_gene_info(
    gene_info_path: str | Path,
    *,
    candidate_symbols: set[str] | None = None,
) -> pd.DataFrame:
    """Parse NCBI gene_info and return HGNC-backed core human records."""

    frame = pd.read_csv(
        gene_info_path,
        sep="\t",
        comment="#",
        names=GENE_INFO_COLUMNS,
        dtype=str,
        compression="infer",
    ).fillna("")
    genes = frame[
        (frame["tax_id"] == "9606")
        & (frame["Symbol_from_nomenclature_authority"].str.strip() != "")
        & (frame["Symbol_from_nomenclature_authority"].str.strip() != "-")
        & (frame["type_of_gene"].isin(CORE_GENE_TYPES))
    ].copy()
    genes = genes.rename(
        columns={
            "GeneID": "gene_id",
            "Symbol_from_nomenclature_authority": "gene_symbol",
            "type_of_gene": "gene_type",
        }
    )
    genes["gene_symbol"] = genes["gene_symbol"].astype(str).str.strip()
    genes["gene_id"] = genes["gene_id"].astype(str).str.strip()
    genes["description"] = genes["description"].astype(str).str.strip()
    if candidate_symbols is not None:
        genes = genes[genes["gene_symbol"].isin(candidate_symbols)].copy()
    genes = genes[["gene_symbol", "gene_id", "gene_type", "description"]]
    genes = genes.drop_duplicates(subset=["gene_symbol", "gene_id"], keep="last")
    return genes.sort_values("gene_symbol").reset_index(drop=True)


def make_fallback_summary(gene_symbol: str, description: Any) -> str:
    """Build a compact fallback from the gene_info description field."""

    text = "" if description is None else str(description).strip()
    if text in {"", "-"}:
        return ""
    if text.endswith("."):
        return f"{gene_symbol}: {text}"
    return f"{gene_symbol}: {text}."


def fetch_gene_esummaries(
    gene_ids: Sequence[str],
    *,
    esummary_url: str = ESUMMARY_URL,
    tool: str = NCBI_TOOL,
    email: str | None = None,
) -> dict[str, str]:
    """Fetch NCBI Gene ESummary summaries for a batch of GeneIDs."""

    params = {
        "db": "gene",
        "id": ",".join(str(gene_id) for gene_id in gene_ids),
        "retmode": "json",
        "tool": tool,
    }
    if email:
        params["email"] = email
    response = requests.get(esummary_url, params=params, timeout=(10, 60))
    response.raise_for_status()
    payload = response.json()
    result = payload.get("result", {}) if isinstance(payload, dict) else {}
    summaries: dict[str, str] = {}
    for gene_id in gene_ids:
        record = result.get(str(gene_id), {})
        summary = record.get("summary", "") if isinstance(record, dict) else ""
        summaries[str(gene_id)] = "" if summary is None else str(summary).strip()
    return summaries


def batched(items: Sequence[dict[str, Any]], batch_size: int) -> Iterable[list[dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


def read_checkpoint(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    frame = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    for column in OUTPUT_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""
    return frame[OUTPUT_COLUMNS]


def write_checkpoint(rows: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=OUTPUT_COLUMNS).fillna("")
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False)
    temporary.replace(path)


def build_summary_rows(
    genes: pd.DataFrame,
    *,
    fetcher: SummaryFetcher,
    checkpoint_path: Path,
    batch_size: int,
    checkpoint_every_batches: int = 10,
    sleep_seconds: float = 0.0,
) -> pd.DataFrame:
    """Build summary rows with checkpoint/resume by GeneID."""

    checkpoint = read_checkpoint(checkpoint_path)
    done = set(checkpoint["gene_id"].astype(str))
    rows: list[dict[str, str]] = checkpoint.to_dict("records")
    remaining = genes[~genes["gene_id"].astype(str).isin(done)].copy()
    batch_count = 0

    for batch in batched(remaining.to_dict("records"), batch_size):
        batch_count += 1
        gene_ids = [str(row["gene_id"]) for row in batch]
        try:
            esummary_by_gene_id = fetcher(gene_ids)
        except requests.exceptions.RequestException:
            esummary_by_gene_id = {}

        for row in batch:
            gene_symbol = str(row["gene_symbol"])
            gene_id = str(row["gene_id"])
            summary = str(esummary_by_gene_id.get(gene_id, "")).strip()
            if summary:
                summary_source = "ncbi_esummary"
            else:
                summary = make_fallback_summary(gene_symbol, row.get("description", ""))
                summary_source = "gene_info_description" if summary else "empty"
            rows.append(
                {
                    "gene_symbol": gene_symbol,
                    "gene_id": gene_id,
                    "summary": summary,
                    "summary_source": summary_source,
                }
            )

        if checkpoint_every_batches > 0 and batch_count % checkpoint_every_batches == 0:
            write_checkpoint(rows, checkpoint_path)
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    output = pd.DataFrame(rows, columns=OUTPUT_COLUMNS).fillna("")
    output = output.drop_duplicates(subset=["gene_symbol", "gene_id"], keep="last")
    output = output.sort_values("gene_symbol").reset_index(drop=True)
    write_checkpoint(output.to_dict("records"), checkpoint_path)
    return output


def write_outputs(rows: pd.DataFrame, *, output_dir: Path) -> tuple[Path, Path]:
    """Write TSV with source labels and JSON dictionary of non-empty summaries."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output = rows[OUTPUT_COLUMNS].fillna("").sort_values("gene_symbol")
    tsv_path = output_dir / DEFAULT_TSV_NAME
    json_path = output_dir / DEFAULT_JSON_NAME
    output.to_csv(tsv_path, sep="\t", index=False)
    summary_dict = {
        str(row.gene_symbol): str(row.summary)
        for row in output.itertuples(index=False)
        if str(row.summary).strip()
    }
    json_path.write_text(json.dumps(summary_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    return tsv_path, json_path


def build_ncbi_summaries(args: argparse.Namespace) -> tuple[Path, Path]:
    candidate_symbols = load_candidate_symbols(args.candidate_symbols)
    gene_info_path = ensure_gene_info_file(
        cache_dir=args.cache_dir,
        gene_info_url=args.gene_info_url,
        gene_info_path=args.gene_info_path,
    )
    genes = load_hgnc_core_gene_info(
        gene_info_path,
        candidate_symbols=candidate_symbols,
    )

    def fetcher(gene_ids: Sequence[str]) -> dict[str, str]:
        return fetch_gene_esummaries(
            gene_ids,
            esummary_url=args.esummary_url,
            tool=args.ncbi_tool,
            email=args.ncbi_email,
        )

    checkpoint_path = args.checkpoint_path or (args.cache_dir / DEFAULT_CHECKPOINT_NAME)
    rows = build_summary_rows(
        genes,
        fetcher=fetcher,
        checkpoint_path=checkpoint_path,
        batch_size=args.batch_size,
        checkpoint_every_batches=args.checkpoint_every_batches,
        sleep_seconds=args.request_sleep_seconds,
    )
    return write_outputs(rows, output_dir=args.output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build HGNC-backed NCBI Gene summary metadata."
    )
    parser.add_argument("--candidate-symbols", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--gene-info-path", type=Path, default=None)
    parser.add_argument("--gene-info-url", default=GENE_INFO_URL)
    parser.add_argument("--esummary-url", default=ESUMMARY_URL)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--checkpoint-every-batches", type=int, default=10)
    parser.add_argument("--request-sleep-seconds", type=float, default=0.4)
    parser.add_argument("--ncbi-tool", default=NCBI_TOOL)
    parser.add_argument("--ncbi-email", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tsv_path, json_path = build_ncbi_summaries(args)
    print(f"TSV: {tsv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
