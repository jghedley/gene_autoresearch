#!/usr/bin/env python3
"""Run one configured description-to-perturbation-score experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

from gene_prompt_autoresearch.run_experiment import (
    load_experiment_config,
    run_experiment,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force mock generation, embeddings, and perturbation data.",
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
    summary = result["summary"]
    print(f"Run ID: {summary['run_id']}")
    print(f"Primary score: {summary['primary_score']}")
    print(
        "Cache hits: "
        f"descriptions={summary['description_cache_hit']}, "
        f"embeddings={summary['embedding_cache_hit']}, "
        f"evaluation={summary['evaluation_cache_hit']}"
    )
    print(f"Results written to {config.output_run_dir}")


if __name__ == "__main__":
    main()
