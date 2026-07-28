#!/usr/bin/env python3
"""Prepare the public Replogle K562 dataset and NCBI/HGNC metadata."""

from __future__ import annotations

import argparse
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]

from build_metadata_candidate_universe import write_outputs as write_candidates
from build_ncbi_gene_summaries import (
    ESUMMARY_URL,
    GENE_INFO_URL,
    NCBI_TOOL,
    build_ncbi_summaries,
)
from download_data import DATASETS, install_dataset

from gene_prompt_autoresearch.metadata_sources import (
    build_metadata_candidate_universe,
)
from gene_prompt_autoresearch.perturbation_data import load_perturbation_data

HGNC_COMPLETE_SET_URL = (
    "https://storage.googleapis.com/public-download-files/"
    "hgnc/tsv/tsv/hgnc_complete_set.txt"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--hgnc-path",
        type=Path,
        default=Path("data/metadata/hgnc_complete_set.txt"),
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=Path(
            "raw/gene_summaries/ncbi_hgnc_expanded/replogle_k562_candidates"
        ),
    )
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=Path("raw/gene_summaries/ncbi_hgnc_expanded/replogle_k562"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("scratch/gene_summaries/ncbi_hgnc_expanded"),
    )
    parser.add_argument("--ncbi-email", default=None)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--force-dataset", action="store_true")
    parser.add_argument("--force-hgnc", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    _require_repo_root()

    install_dataset(
        DATASETS["replogle_k562"],
        data_dir=args.data_dir,
        retries=args.retries,
        timeout=args.timeout,
        force=args.force_dataset,
    )
    _download_hgnc(
        args.hgnc_path,
        timeout=args.timeout,
        force=args.force_hgnc,
    )

    dataset = load_perturbation_data("replogle_k562", args.data_dir)
    genes = sorted(str(gene) for gene in dataset.perturbation_genes.tolist())
    universe = build_metadata_candidate_universe(
        genes,
        hgnc_path=args.hgnc_path,
    )
    write_candidates(universe, args.candidate_dir)

    metadata_args = SimpleNamespace(
        candidate_symbols=args.candidate_dir / "metadata_candidate_genes.txt",
        output_dir=args.summary_dir,
        cache_dir=args.cache_dir,
        checkpoint_path=None,
        gene_info_path=None,
        gene_info_url=GENE_INFO_URL,
        esummary_url=ESUMMARY_URL,
        batch_size=200,
        checkpoint_every_batches=10,
        request_sleep_seconds=0.4,
        ncbi_tool=NCBI_TOOL,
        ncbi_email=args.ncbi_email,
    )
    tsv_path, json_path = build_ncbi_summaries(metadata_args)
    print(f"NCBI TSV: {tsv_path}")
    print(f"NCBI JSON: {json_path}")
    print("Preparation complete.")


def _require_repo_root() -> None:
    expected = REPO_ROOT / "configs" / "autoresearch_replogle_k562_ncbi_v3.yaml"
    if Path.cwd().resolve() != REPO_ROOT or not expected.is_file():
        raise RuntimeError(f"Run this command from the repository root: {REPO_ROOT}")


def _download_hgnc(path: Path, *, timeout: float, force: bool) -> None:
    path = path.resolve()
    if path.is_file() and not force:
        _validate_hgnc(path)
        print(f"HGNC data already exists: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        HGNC_COMPLETE_SET_URL,
        headers={"User-Agent": "gene-prompt-autoresearch/0.1"},
    )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                while chunk := response.read(1024 * 1024):
                    temporary.write(chunk)
        _validate_hgnc(temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f"Downloaded HGNC data: {path}")


def _validate_hgnc(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as handle:
        columns = set(handle.readline().rstrip("\r\n").split("\t"))
    required = {"hgnc_id", "symbol", "alias_symbol", "prev_symbol"}
    missing = required.difference(columns)
    if missing:
        raise ValueError(f"{path} is missing HGNC columns: {sorted(missing)}")


if __name__ == "__main__":
    main()
