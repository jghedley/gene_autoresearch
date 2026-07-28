from __future__ import annotations

import csv
import json

import yaml

from gene_prompt_autoresearch.run_experiment import (
    load_experiment_config,
    run_experiment,
)


def test_mock_experiment_caches_and_logs_every_run(tmp_path):
    policy_path = tmp_path / "policy.md"
    policy_path.write_text(
        "Write one concise factual gene description.\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "experiment.yaml"
    payload = {
        "condition": "generated_policy",
        "gene_list_path": None,
        "metadata_path": None,
        "description_policy_path": str(policy_path),
        "description_output_path": str(tmp_path / "descriptions.jsonl"),
        "embedding_model_id": "mock-model",
        "embedding_output_path": str(tmp_path / "embeddings.feather"),
        "dataset_name": "mock",
        "data_dir": str(tmp_path / "raw"),
        "predictor_model": "linear",
        "n_folds": 3,
        "seed": 0,
        "output_run_dir": str(tmp_path / "run"),
        "mock_mode": True,
        "embedding_mock_dim": 12,
        "leaderboard_path": str(tmp_path / "leaderboard.csv"),
    }
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    config = load_experiment_config(config_path)

    first = run_experiment(config, config_source=config_path)
    second = run_experiment(config, config_source=config_path)

    assert first["score"]["primary_score"] is not None
    assert not first["summary"]["description_cache_hit"]
    assert not first["summary"]["embedding_cache_hit"]
    assert not first["summary"]["evaluation_cache_hit"]
    assert second["summary"]["description_cache_hit"]
    assert second["summary"]["embedding_cache_hit"]
    assert second["summary"]["evaluation_cache_hit"]

    with (tmp_path / "leaderboard.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2

    policy_path.write_text(
        "Write one compact mechanistic gene description.\n",
        encoding="utf-8",
    )
    third = run_experiment(config, config_source=config_path)
    assert not third["summary"]["description_cache_hit"]
    assert third["summary"]["policy_hash"] != first["summary"]["policy_hash"]
    assert third["summary"]["description_hash"] == first["summary"]["description_hash"]
    assert third["summary"]["embedding_cache_hit"]
    assert third["summary"]["evaluation_cache_hit"]


def test_local_generation_options_are_loaded(tmp_path):
    config_path = tmp_path / "experiment.yaml"
    payload = {
        "condition": "generated_policy",
        "description_policy_path": "policy.md",
        "description_output_path": "descriptions.jsonl",
        "embedding_model_id": "embedding-model",
        "embedding_output_path": "embeddings.feather",
        "dataset_name": "dataset",
        "data_dir": "data",
        "predictor_model": "linear",
        "n_folds": 3,
        "seed": 0,
        "output_run_dir": "run",
        "generation_model_id": "Qwen/Qwen3.5-27B",
        "generation_base_url": "http://127.0.0.1:8000/v1",
        "generation_api_key": "local",
        "generation_max_tokens": 256,
        "generation_concurrency": 8,
        "generation_extra_body": {
            "chat_template_kwargs": {"enable_thinking": False}
        },
    }
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    config = load_experiment_config(config_path)

    assert config.generation_base_url == "http://127.0.0.1:8000/v1"
    assert config.generation_api_key == "local"
    assert config.generation_max_tokens == 256
    assert config.generation_concurrency == 8
    assert config.generation_extra_body == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_multi_source_config_cache_and_provenance(tmp_path):
    policy_path = tmp_path / "policy.md"
    policy_path.write_text("Write one factual description.\n", encoding="utf-8")
    ncbi_path = tmp_path / "ncbi.json"
    wiki_path = tmp_path / "wiki.json"
    ncbi_path.write_text('{"GENE000": "NCBI fact"}', encoding="utf-8")
    wiki_path.write_text(
        json.dumps({"GENE000": "## Function\nWiki fact"}),
        encoding="utf-8",
    )
    config_path = tmp_path / "experiment.yaml"
    payload = {
        "condition": "generated_policy",
        "metadata_sources": [
            {
                "id": "ncbi",
                "path": str(ncbi_path),
                "format": "gene_text_json",
            },
            {
                "id": "wikicrow",
                "path": str(wiki_path),
                "format": "gene_markdown_json",
                "extraction": {
                    "type": "markdown_sections",
                    "sections": ["Function"],
                },
            },
        ],
        "description_policy_path": str(policy_path),
        "description_output_path": str(tmp_path / "descriptions.jsonl"),
        "embedding_model_id": "mock-model",
        "embedding_output_path": str(tmp_path / "embeddings.feather"),
        "dataset_name": "mock",
        "data_dir": str(tmp_path / "raw"),
        "predictor_model": "linear",
        "n_folds": 3,
        "seed": 0,
        "output_run_dir": str(tmp_path / "run"),
        "mock_mode": True,
        "embedding_mock_dim": 12,
        "leaderboard_path": str(tmp_path / "leaderboard.csv"),
    }
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    config = load_experiment_config(config_path)

    first = run_experiment(config, config_source=config_path)
    second = run_experiment(config, config_source=config_path)
    assert not first["summary"]["description_cache_hit"]
    assert second["summary"]["description_cache_hit"]
    assert [source.id for source in config.metadata_sources] == ["ncbi", "wikicrow"]

    summary = json.loads(
        (tmp_path / "run" / "run_summary.json").read_text(encoding="utf-8")
    )
    assert summary["metadata_sources"]["source_count"] == 2
    assert summary["metadata_sources"]["sources"][0]["id"] == "ncbi"
    assert summary["metadata_sources"]["sources"][0]["covered_gene_count"] == 1
    assert "missing_gene_count" in summary["metadata_sources"]["sources"][1]

    wiki_path.write_text(
        json.dumps({"GENE000": "## Function\nChanged Wiki fact"}),
        encoding="utf-8",
    )
    third = run_experiment(config, config_source=config_path)
    assert not third["summary"]["description_cache_hit"]


def test_hgnc_mapping_change_invalidates_description_cache(tmp_path):
    policy_path = tmp_path / "policy.md"
    policy_path.write_text("Write one factual description.\n", encoding="utf-8")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(
        json.dumps({"APPROVED_A": "alias A fact", "APPROVED_B": "alias B fact"}),
        encoding="utf-8",
    )
    hgnc_path = tmp_path / "hgnc.tsv"
    hgnc_path.write_text(
        "symbol\talias_symbol\tprev_symbol\nAPPROVED_A\tGENE000\t\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "experiment.yaml"
    payload = {
        "condition": "generated_policy",
        "metadata_sources": [
            {"id": "ncbi", "path": str(metadata_path), "format": "gene_text_json"}
        ],
        "hgnc_metadata_path": str(hgnc_path),
        "description_policy_path": str(policy_path),
        "description_output_path": str(tmp_path / "descriptions.jsonl"),
        "embedding_model_id": "mock-model",
        "embedding_output_path": str(tmp_path / "embeddings.feather"),
        "dataset_name": "mock",
        "data_dir": str(tmp_path / "raw"),
        "predictor_model": "linear",
        "n_folds": 3,
        "seed": 0,
        "output_run_dir": str(tmp_path / "run"),
        "mock_mode": True,
        "embedding_mock_dim": 12,
        "leaderboard_path": str(tmp_path / "leaderboard.csv"),
    }
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    config = load_experiment_config(config_path)

    first = run_experiment(config, config_source=config_path)
    second = run_experiment(config, config_source=config_path)
    assert not first["summary"]["description_cache_hit"]
    assert second["summary"]["description_cache_hit"]

    hgnc_path.write_text(
        "symbol\talias_symbol\tprev_symbol\nAPPROVED_B\tGENE000\t\n",
        encoding="utf-8",
    )
    third = run_experiment(config, config_source=config_path)
    assert not third["summary"]["description_cache_hit"]
    summary = json.loads(
        (tmp_path / "run" / "run_summary.json").read_text(encoding="utf-8")
    )
    source_summary = summary["metadata_sources"]["sources"][0]
    assert source_summary["alias_resolved_gene_count"] == 1
    assert summary["metadata_sources"]["resolver"]["hgnc_file_hash"].startswith(
        "sha256:"
    )
