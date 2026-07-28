#!/usr/bin/env python3
"""Build HGNC-expanded metadata candidate lists for source metadata builders."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gene_prompt_autoresearch.metadata_sources import (  # noqa: E402
    DEFAULT_HGNC_RESOLVER_PATH,
    build_metadata_candidate_universe,
)
from gene_prompt_autoresearch.perturbation_data import load_perturbation_data  # noqa: E402
from gene_prompt_autoresearch.prompt_generation import read_gene_list  # noqa: E402


def load_requested_genes(args: argparse.Namespace) -> list[str]:
    if args.gene_list:
        return sorted(dict.fromkeys(read_gene_list(args.gene_list)))
    if args.dataset_name:
        dataset = load_perturbation_data(args.dataset_name, Path(args.data_dir))
        return sorted(str(gene) for gene in dataset.perturbation_genes.tolist())
    raise ValueError("Provide either --gene-list or --dataset-name")


def write_outputs(universe: dict[str, Any], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    json_path = outdir / "metadata_candidate_universe.json"
    tsv_path = outdir / "metadata_candidate_universe.tsv"
    candidates_path = outdir / "metadata_candidate_genes.txt"
    requested_path = outdir / "requested_genes.txt"

    json_path.write_text(json.dumps(universe, ensure_ascii=False, indent=2), encoding="utf-8")
    candidates_path.write_text(
        "\n".join(universe["candidate_genes"]) + "\n",
        encoding="utf-8",
    )
    requested_path.write_text(
        "\n".join(universe["genes"].keys()) + "\n",
        encoding="utf-8",
    )
    with tsv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["requested_gene", "candidate_gene", "match_type"],
            delimiter="\t",
        )
        writer.writeheader()
        for requested_gene, candidates in universe["genes"].items():
            for candidate in candidates:
                writer.writerow(
                    {
                        "requested_gene": requested_gene,
                        "candidate_gene": candidate["gene"],
                        "match_type": candidate["match_type"],
                    }
                )

    print(f"Requested genes: {len(universe['genes'])}")
    print(f"Expanded candidate genes: {len(universe['candidate_genes'])}")
    print(f"JSON: {json_path}")
    print(f"TSV: {tsv_path}")
    print(f"Candidate gene list: {candidates_path}")
    print(f"Requested gene list: {requested_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build raw plus HGNC-approved metadata candidate symbols for NCBI, "
            "WikiCrow, and other source metadata builders. Identity resolution "
            "uses only HGNC symbol/alias_symbol/prev_symbol tokens."
        )
    )
    parser.add_argument("--gene-list", type=Path, default=None)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--hgnc-tsv", type=Path, default=DEFAULT_HGNC_RESOLVER_PATH)
    parser.add_argument("--outdir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    genes = load_requested_genes(args)
    universe = build_metadata_candidate_universe(genes, hgnc_path=args.hgnc_tsv)
    write_outputs(universe, args.outdir)


if __name__ == "__main__":
    main()
