"""One-command orchestration for prompt-policy perturbation experiments."""

from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .embedding import embed_texts_mock, embed_texts_sentence_transformers
from .embedding_io import (
    EmbeddingTable,
    load_descriptions,
    load_embeddings,
    save_feather,
    save_npy,
    save_pickle,
)
from .evaluation import aggregate_metrics, evaluate_predictions
from .llm_clients import MockChatClient, OpenAICompatibleChatClient
from .metadata_sources import (
    DEFAULT_HGNC_RESOLVER_PATH,
    SOURCE_GUIDANCE_VERSION,
    SOURCE_HANDLING_GUIDANCE,
    MetadataSourceSpec,
    build_source_provenance,
    load_metadata_sources,
    metadata_for_genes,
    parse_metadata_source_specs,
)
from .perturbation_data import (
    PerturbationDataset,
    load_perturbation_data,
    make_mock_perturbation_data,
    split_perturbation_genes,
)
from .predictors import embedding_coverage, predict_responses
from .prompt_generation import (
    GENERATED_CONDITION,
    GENE_NAME_ONLY_CONDITION,
    GENE_NAME_PLUS_NCBI_CONDITION,
    compute_policy_id,
    generate_baseline_records,
    generate_policy_descriptions,
    read_gene_list,
    read_policy,
    write_jsonl,
)
from .scoring import score_summary
from .reproducibility import (
    EMBEDDING_CODE_PATHS,
    EVALUATION_CODE_PATHS,
    GENERATION_CODE_PATHS,
    build_runtime_manifest,
    canonical_hash,
    code_hashes,
    file_hash,
    resolve_dataset_path,
    write_json_exclusive,
)

SUPPORTED_CONDITIONS = {
    GENERATED_CONDITION,
    GENE_NAME_ONLY_CONDITION,
    GENE_NAME_PLUS_NCBI_CONDITION,
}
LEADERBOARD_COLUMNS = (
    "run_id",
    "timestamp",
    "policy_hash",
    "config",
    "validation_score",
    "status",
)


@dataclass(frozen=True)
class ExperimentConfig:
    condition: str
    gene_list_path: Path | None
    metadata_path: Path | None
    metadata_sources: tuple[MetadataSourceSpec, ...]
    hgnc_metadata_path: Path | None
    description_policy_path: Path | None
    description_output_path: Path
    embedding_model_id: str
    embedding_output_path: Path
    dataset_name: str
    data_dir: Path
    predictor_model: str
    n_folds: int
    seed: int
    output_run_dir: Path
    fixed_description_input_path: Path | None = None
    max_genes: int | None = None
    mock_mode: bool = False
    leaderboard_path: Path = Path("experiments/leaderboard.csv")
    generation_model_id: str = "gpt-4o-mini"
    generation_temperature: float = 0.1
    generation_save_every: int = 10
    generation_concurrency: int = 1
    generation_base_url: str | None = None
    generation_api_key: str | None = None
    generation_timeout: float = 240.0
    generation_max_retries: int = 5
    generation_max_tokens: int | None = None
    generation_extra_body: dict[str, Any] | None = None
    generation_replicate_seed: int = 0
    generation_use_seed: bool = False
    generation_require_model_identity: bool = False
    generation_model_revision: str | None = None
    embedding_batch_size: int = 4
    embedding_normalize: bool = True
    embedding_output_dtype: str = "float32"
    embedding_mock_dim: int = 32
    embedding_device: str | None = None
    embedding_max_seq_length: int | None = None
    embedding_trust_remote_code: bool | None = None
    embedding_attention_implementation: str | None = None
    embedding_torch_dtype: str | None = None
    embedding_padding_side: str | None = None
    embedding_model_revision: str | None = None
    predictor_k: int = 3
    leaderboard_status: str = "evaluated"
    experiment_condition_id: str | None = None
    split_id: str | None = None
    runtime_manifest_enabled: bool = False
    runtime_archive_dir: Path | None = None
    runtime_critical_files: tuple[Path, ...] = ()

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> ExperimentConfig:
        required = (
            "condition",
            "description_output_path",
            "embedding_model_id",
            "embedding_output_path",
            "dataset_name",
            "data_dir",
            "predictor_model",
            "n_folds",
            "seed",
            "output_run_dir",
        )
        missing = [key for key in required if payload.get(key) is None]
        if missing:
            raise ValueError(f"Experiment config is missing: {', '.join(missing)}")

        condition = str(payload["condition"])
        if condition not in SUPPORTED_CONDITIONS:
            raise ValueError(
                f"Unsupported condition {condition!r}; choose one of "
                f"{sorted(SUPPORTED_CONDITIONS)}"
            )
        policy_path = _optional_path(payload.get("description_policy_path"))
        metadata_sources = parse_metadata_source_specs(
            metadata_path=payload.get("metadata_path"),
            metadata_sources=payload.get("metadata_sources"),
        )
        if condition == GENERATED_CONDITION and policy_path is None:
            raise ValueError(
                "description_policy_path is required for generated_policy"
            )

        return cls(
            condition=condition,
            gene_list_path=_optional_path(payload.get("gene_list_path")),
            metadata_path=_optional_path(payload.get("metadata_path")),
            metadata_sources=metadata_sources,
            hgnc_metadata_path=_optional_path(
                payload.get("hgnc_metadata_path", DEFAULT_HGNC_RESOLVER_PATH)
            ),
            description_policy_path=policy_path,
            description_output_path=Path(payload["description_output_path"]),
            embedding_model_id=str(payload["embedding_model_id"]),
            embedding_output_path=Path(payload["embedding_output_path"]),
            dataset_name=str(payload["dataset_name"]),
            data_dir=Path(payload["data_dir"]),
            predictor_model=str(payload["predictor_model"]),
            n_folds=int(payload["n_folds"]),
            seed=int(payload["seed"]),
            output_run_dir=Path(payload["output_run_dir"]),
            fixed_description_input_path=_optional_path(
                payload.get("fixed_description_input_path")
            ),
            max_genes=_optional_int(payload.get("max_genes")),
            mock_mode=bool(payload.get("mock_mode", False)),
            leaderboard_path=Path(
                payload.get("leaderboard_path", "experiments/leaderboard.csv")
            ),
            generation_model_id=str(
                payload.get("generation_model_id", "gpt-4o-mini")
            ),
            generation_temperature=float(
                payload.get("generation_temperature", 0.1)
            ),
            generation_save_every=int(
                payload.get("generation_save_every", 10)
            ),
            generation_concurrency=int(
                payload.get("generation_concurrency", 1)
            ),
            generation_base_url=payload.get("generation_base_url"),
            generation_api_key=payload.get("generation_api_key"),
            generation_timeout=float(payload.get("generation_timeout", 240.0)),
            generation_max_retries=int(
                payload.get("generation_max_retries", 5)
            ),
            generation_max_tokens=_optional_int(
                payload.get("generation_max_tokens")
            ),
            generation_extra_body=_optional_mapping(
                payload.get("generation_extra_body")
            ),
            generation_replicate_seed=int(
                payload.get("generation_replicate_seed", 0)
            ),
            generation_use_seed=bool(payload.get("generation_use_seed", False)),
            generation_require_model_identity=bool(
                payload.get("generation_require_model_identity", False)
            ),
            generation_model_revision=payload.get("generation_model_revision"),
            embedding_batch_size=int(payload.get("embedding_batch_size", 4)),
            embedding_normalize=bool(
                payload.get("embedding_normalize", True)
            ),
            embedding_output_dtype=str(
                payload.get("embedding_output_dtype", "float32")
            ),
            embedding_mock_dim=int(payload.get("embedding_mock_dim", 32)),
            embedding_device=payload.get("embedding_device"),
            embedding_max_seq_length=_optional_int(
                payload.get("embedding_max_seq_length")
            ),
            embedding_trust_remote_code=payload.get(
                "embedding_trust_remote_code"
            ),
            embedding_attention_implementation=payload.get(
                "embedding_attention_implementation"
            ),
            embedding_torch_dtype=payload.get("embedding_torch_dtype"),
            embedding_padding_side=payload.get("embedding_padding_side"),
            embedding_model_revision=payload.get("embedding_model_revision"),
            predictor_k=int(payload.get("predictor_k", 3)),
            leaderboard_status=str(
                payload.get("leaderboard_status", "evaluated")
            ),
            experiment_condition_id=payload.get("experiment_condition_id"),
            split_id=payload.get("split_id"),
            runtime_manifest_enabled=bool(
                payload.get("runtime_manifest_enabled", False)
            ),
            runtime_archive_dir=_optional_path(payload.get("runtime_archive_dir")),
            runtime_critical_files=tuple(
                Path(value) for value in payload.get("runtime_critical_files", [])
            ),
        )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{config_path} must contain a YAML object")
    return ExperimentConfig.from_mapping(payload)


def run_experiment(
    config: ExperimentConfig,
    *,
    force_mock: bool = False,
    config_source: str | Path | None = None,
) -> dict[str, Any]:
    """Run one repeatable description-to-score experiment."""

    mock_mode = config.mock_mode or force_mock
    project_root = Path.cwd().resolve()
    config.output_run_dir.mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now(timezone.utc)

    dataset = _load_dataset(config, mock_mode)
    genes = _determine_gene_set(config, dataset)
    evaluation_genes = sorted(
        set(genes).intersection(dataset.perturbation_genes.tolist())
    )
    if len(evaluation_genes) < config.n_folds:
        raise ValueError(
            f"Only {len(evaluation_genes)} configured genes have perturbation "
            f"data, fewer than n_folds={config.n_folds}"
        )

    loaded_metadata = load_metadata_sources(
        config.metadata_sources,
        requested_genes=genes,
        hgnc_path=config.hgnc_metadata_path,
    )
    metadata = loaded_metadata.texts
    source_provenance = build_source_provenance(
        config.metadata_sources,
        metadata,
        genes,
        metadata_provenance=loaded_metadata.provenance,
        resolver=loaded_metadata.resolver,
    )
    policy = (
        read_policy(config.description_policy_path)
        if config.description_policy_path is not None
        else None
    )
    policy_hash = compute_policy_id(policy) if policy is not None else None

    client = _generation_client(config, mock_mode)
    model_identity = _generation_model_identity(config, client, mock_mode)
    generation_code = code_hashes(project_root, GENERATION_CODE_PATHS)
    embedding_code = code_hashes(project_root, EMBEDDING_CODE_PATHS)
    evaluation_code = code_hashes(project_root, EVALUATION_CODE_PATHS)
    split_manifest = _split_manifest(config, evaluation_genes)
    dataset_hash = (
        canonical_hash({"mock_seed": config.seed, "dataset": "mock"})
        if mock_mode
        else file_hash(resolve_dataset_path(config.dataset_name, config.data_dir))
    )

    runtime_manifest: dict[str, Any] | None = None
    archive_dir: Path | None = None
    if config.runtime_manifest_enabled:
        if config_source is None:
            raise ValueError("runtime_manifest_enabled requires config_source")
        if mock_mode:
            raise ValueError("Immutable runtime manifests require a file-backed dataset")
        runtime_manifest = build_runtime_manifest(
            project_root=project_root,
            condition_id=(
                config.experiment_condition_id
                or f"{config.dataset_name}:{SOURCE_GUIDANCE_VERSION}"
            ),
            config_path=config_source,
            policy_path=config.description_policy_path,
            metadata_paths=_metadata_input_paths(config),
            resolver_path=config.hgnc_metadata_path,
            dataset_path=resolve_dataset_path(config.dataset_name, config.data_dir),
            generation_model_identity=model_identity,
            generation_parameters=_generation_parameters(config),
            embedding_parameters=_embedding_parameters(config),
            dataset_split=split_manifest,
            extra_critical_paths=config.runtime_critical_files,
        )
        runtime_manifest["effective_config"] = _effective_config_manifest(config)
        runtime_manifest.pop("manifest_hash", None)
        runtime_manifest["manifest_hash"] = canonical_hash(runtime_manifest)
        run_id = (
            run_timestamp.strftime("%Y%m%dT%H%M%S.%fZ")
            + "-"
            + runtime_manifest["manifest_hash"].removeprefix("sha256:")[:12]
        )
        archive_root = (
            config.runtime_archive_dir
            if config.runtime_archive_dir is not None
            else config.output_run_dir / "run_history"
        )
        archive_dir = archive_root / run_id
        archive_dir.mkdir(parents=True, exist_ok=False)
        write_json_exclusive(archive_dir / "runtime_manifest.json", runtime_manifest)
        write_json_exclusive(
            archive_dir / "effective_config.json",
            runtime_manifest["effective_config"],
        )
        _copy_exclusive(Path(config_source), archive_dir / "config_snapshot.yaml")
        if config.description_policy_path is not None:
            _copy_exclusive(
                config.description_policy_path, archive_dir / "policy_snapshot.md"
            )
    else:
        run_id = ""

    descriptions, description_hash, description_cache_hit = _prepare_descriptions(
        config=config,
        genes=genes,
        metadata=metadata,
        metadata_provenance=loaded_metadata.provenance,
        source_provenance=source_provenance,
        policy=policy,
        policy_hash=policy_hash,
        mock_mode=mock_mode,
        client=client,
        model_identity=model_identity,
        generation_code_hashes=generation_code,
    )
    embeddings, embedding_hash, embedding_cache_hit = _prepare_embeddings(
        config=config,
        descriptions=descriptions,
        description_hash=description_hash,
        mock_mode=mock_mode,
        embedding_code_hashes=embedding_code,
    )

    evaluation_config = {
        "dataset_name": "mock" if mock_mode else config.dataset_name,
        "dataset_hash": dataset_hash,
        "data_dir": str(config.data_dir),
        "predictor_model": config.predictor_model,
        "predictor_k": config.predictor_k,
        "n_folds": config.n_folds,
        "seed": config.seed,
        "split": split_manifest,
        "evaluation_genes": evaluation_genes,
        "embedding_hash": embedding_hash,
        "evaluation_code_hashes": evaluation_code,
    }
    evaluation_config_hash = _hash_json(evaluation_config)
    aggregate, score, evaluation_cache_hit = _run_or_load_evaluation(
        config=config,
        dataset=dataset,
        embeddings=embeddings,
        evaluation_genes=evaluation_genes,
        evaluation_config_hash=evaluation_config_hash,
        mock_mode=mock_mode,
    )

    if not run_id:
        run_id = (
            run_timestamp.strftime("%Y%m%dT%H%M%S.%fZ")
            + "-"
            + evaluation_config_hash.removeprefix("sha256:")[:12]
        )
    cache_info = {
        "description": {"hit": description_cache_hit},
        "embedding": {"hit": embedding_cache_hit},
        "evaluation": {"hit": evaluation_cache_hit},
    }
    summary = {
        "run_id": run_id,
        "timestamp": run_timestamp.isoformat(),
        "condition": config.condition,
        "experiment_condition_id": config.experiment_condition_id,
        "condition_hash": (
            None if runtime_manifest is None else runtime_manifest["condition_hash"]
        ),
        "runtime_manifest_hash": (
            None if runtime_manifest is None else runtime_manifest["manifest_hash"]
        ),
        "runtime_manifest_path": (
            None if archive_dir is None else str(archive_dir / "runtime_manifest.json")
        ),
        "policy_hash": policy_hash,
        "metadata_sources": source_provenance,
        "generation_model_identity": model_identity,
        "generation_replicate_seed": config.generation_replicate_seed,
        "description_hash": description_hash,
        "embedding_model_id": config.embedding_model_id,
        "embedding_model_revision": config.embedding_model_revision,
        "embedding_hash": embedding_hash,
        "evaluation_config_hash": evaluation_config_hash,
        "primary_score": score["primary_score"],
        "description_cache_hit": description_cache_hit,
        "embedding_cache_hit": embedding_cache_hit,
        "evaluation_cache_hit": evaluation_cache_hit,
        "config_source": str(config_source) if config_source is not None else None,
        "mock_mode": mock_mode,
    }
    _write_json(config.output_run_dir / "run_summary.json", summary)
    if archive_dir is not None:
        write_json_exclusive(archive_dir / "run_summary.json", summary)
        write_json_exclusive(archive_dir / "cache_info.json", cache_info)
        write_json_exclusive(archive_dir / "aggregate_metrics.json", aggregate)
        write_json_exclusive(archive_dir / "score.json", score)
    _append_leaderboard(
        config.leaderboard_path,
        {
            "run_id": run_id,
            "timestamp": run_timestamp.isoformat(),
            "policy_hash": policy_hash or "",
            "config": evaluation_config_hash,
            "validation_score": (
                "" if score["primary_score"] is None else score["primary_score"]
            ),
            "status": config.leaderboard_status,
        },
    )
    return {
        "summary": summary,
        "aggregate_metrics": aggregate,
        "score": score,
        "cache_info": cache_info,
    }


def _load_dataset(
    config: ExperimentConfig,
    mock_mode: bool,
) -> PerturbationDataset:
    if mock_mode:
        dataset, _ = make_mock_perturbation_data(seed=config.seed)
        return dataset
    return load_perturbation_data(config.dataset_name, config.data_dir)


def _determine_gene_set(
    config: ExperimentConfig,
    dataset: PerturbationDataset,
) -> list[str]:
    if config.gene_list_path is not None:
        genes = sorted(read_gene_list(config.gene_list_path))
    else:
        genes = dataset.perturbation_genes.tolist()
    if config.max_genes is None or len(genes) <= config.max_genes:
        return genes
    if config.max_genes < config.n_folds:
        raise ValueError("max_genes must be at least n_folds")
    rng = np.random.default_rng(config.seed)
    selected = rng.choice(genes, size=config.max_genes, replace=False)
    return sorted(str(gene) for gene in selected)


def _prepare_descriptions(
    *,
    config: ExperimentConfig,
    genes: list[str],
    metadata: dict[str, dict[str, str]],
    metadata_provenance: dict[str, dict[str, Any]],
    source_provenance: dict[str, Any],
    policy: str | None,
    policy_hash: str | None,
    mock_mode: bool,
    client: Any | None,
    model_identity: dict[str, Any] | None,
    generation_code_hashes: dict[str, str],
) -> tuple[list[tuple[str, str]], str, bool]:
    cache_path = _metadata_path(config.description_output_path)
    selected_metadata = metadata_for_genes(metadata, genes)
    selected_provenance = {
        gene: dict(metadata_provenance.get(gene, {})) for gene in genes
    }
    input_hash = _hash_json(
        {
            "condition": config.condition,
            "fixed_description_input_hash": (
                None
                if config.fixed_description_input_path is None
                else file_hash(config.fixed_description_input_path)
            ),
            "genes": genes,
            "metadata_sources": [
                spec.to_dict() for spec in config.metadata_sources
            ],
            "metadata": selected_metadata,
            "metadata_provenance": selected_provenance,
            "source_provenance": source_provenance,
            "source_guidance_version": SOURCE_GUIDANCE_VERSION,
            "source_guidance_hash": _hash_json(SOURCE_HANDLING_GUIDANCE),
            "policy_hash": policy_hash,
            "generation_model_id": config.generation_model_id,
            "generation_model_revision": config.generation_model_revision,
            "generation_model_identity": model_identity,
            "generation_temperature": config.generation_temperature,
            "generation_base_url": config.generation_base_url,
            "generation_max_tokens": config.generation_max_tokens,
            "generation_timeout_seconds": config.generation_timeout,
            "generation_max_retries": config.generation_max_retries,
            "generation_concurrency": config.generation_concurrency,
            "generation_extra_body": config.generation_extra_body,
            "generation_save_every": config.generation_save_every,
            "generation_replicate_seed": config.generation_replicate_seed,
            "generation_use_seed": config.generation_use_seed,
            "generation_code_hashes": generation_code_hashes,
            "mock_mode": mock_mode,
        }
    )
    cached = _read_json_if_exists(cache_path)
    if (
        config.description_output_path.exists()
        and cached is not None
        and cached.get("input_hash") == input_hash
    ):
        descriptions = load_descriptions(config.description_output_path)
        if [gene for gene, _ in descriptions] == genes:
            description_hash = _hash_descriptions(descriptions)
            if cached.get("description_hash") == description_hash:
                print(f"Description cache hit: {config.description_output_path}")
                return descriptions, description_hash, True

    if config.runtime_manifest_enabled and config.description_output_path.exists():
        raise FileExistsError(
            "Immutable v3 description path exists with a different cache key: "
            f"{config.description_output_path}"
        )

    if config.fixed_description_input_path is not None:
        fixed = load_descriptions(config.fixed_description_input_path)
        if [gene for gene, _ in fixed] != genes:
            raise ValueError("Fixed calibration descriptions do not match gene ordering")
        if config.fixed_description_input_path.resolve() != config.description_output_path.resolve():
            _copy_replace(
                config.fixed_description_input_path, config.description_output_path
            )
        description_hash = _hash_descriptions(fixed)
        _write_json(
            cache_path,
            {
                "input_hash": input_hash,
                "description_hash": description_hash,
                "fixed_description_input_path": str(
                    config.fixed_description_input_path
                ),
                "fixed_description_input_hash": file_hash(
                    config.fixed_description_input_path
                ),
                "gene_count": len(genes),
            },
        )
        return fixed, description_hash, False

    if config.condition == GENERATED_CONDITION:
        assert policy is not None
        temporary = config.description_output_path.with_suffix(
            config.description_output_path.suffix + ".tmp"
        )
        if temporary.exists():
            temporary.unlink()
        if client is None:
            raise RuntimeError("Generated-policy condition requires a chat client")
        generate_policy_descriptions(
            genes=genes,
            metadata=metadata,
            metadata_provenance=metadata_provenance,
            policy=policy,
            client=client,
            output_path=temporary,
            model=config.generation_model_id,
            temperature=config.generation_temperature,
            save_every=config.generation_save_every,
            concurrency=config.generation_concurrency,
            replicate_seed=config.generation_replicate_seed,
            use_request_seed=config.generation_use_seed,
        )
        config.description_output_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, config.description_output_path)
    else:
        ncbi_metadata = {
            gene: sources["ncbi"]
            for gene, sources in metadata.items()
            if "ncbi" in sources
        }
        name_only, name_plus_ncbi = generate_baseline_records(genes, ncbi_metadata)
        records = (
            name_only
            if config.condition == GENE_NAME_ONLY_CONDITION
            else name_plus_ncbi
        )
        write_jsonl(config.description_output_path, records)

    descriptions = load_descriptions(config.description_output_path)
    description_hash = _hash_descriptions(descriptions)
    _write_json(
        cache_path,
        {
            "input_hash": input_hash,
            "description_hash": description_hash,
            "policy_hash": policy_hash,
            "condition": config.condition,
            "gene_count": len(genes),
            "metadata_sources": source_provenance,
            "source_guidance_version": SOURCE_GUIDANCE_VERSION,
            "generation_model_identity": model_identity,
            "generation_code_hashes": generation_code_hashes,
        },
    )
    return descriptions, description_hash, False


def _prepare_embeddings(
    *,
    config: ExperimentConfig,
    descriptions: list[tuple[str, str]],
    description_hash: str,
    mock_mode: bool,
    embedding_code_hashes: dict[str, str],
) -> tuple[EmbeddingTable, str, bool]:
    cache_path = _metadata_path(config.embedding_output_path)
    input_hash = _hash_json(
        {
            "description_hash": description_hash,
            "embedding_model_id": config.embedding_model_id,
            "embedding_model_revision": config.embedding_model_revision,
            "embedding_code_hashes": embedding_code_hashes,
            "batch_size": config.embedding_batch_size,
            "normalize": config.embedding_normalize,
            "output_dtype": config.embedding_output_dtype,
            "mock_mode": mock_mode,
            "mock_dim": config.embedding_mock_dim,
            "device": config.embedding_device,
            "max_seq_length": config.embedding_max_seq_length,
            "trust_remote_code": config.embedding_trust_remote_code,
            "attention_implementation": (
                config.embedding_attention_implementation
            ),
            "torch_dtype": config.embedding_torch_dtype,
            "padding_side": config.embedding_padding_side,
        }
    )
    cached = _read_json_if_exists(cache_path)
    genes_path = _npy_genes_path(config.embedding_output_path)
    if (
        config.embedding_output_path.exists()
        and cached is not None
        and cached.get("input_hash") == input_hash
    ):
        table = load_embeddings(
            config.embedding_output_path,
            genes_path=genes_path,
        )
        embedding_hash = _hash_embedding_table(table)
        if cached.get("embedding_hash") == embedding_hash:
            print(f"Embedding cache hit: {config.embedding_output_path}")
            return table, embedding_hash, True

    if config.runtime_manifest_enabled and config.embedding_output_path.exists():
        raise FileExistsError(
            "Immutable v3 embedding path exists with a different cache key: "
            f"{config.embedding_output_path}"
        )

    genes = tuple(gene for gene, _ in descriptions)
    texts = [text for _, text in descriptions]
    if mock_mode:
        matrix = embed_texts_mock(
            texts,
            dimension=config.embedding_mock_dim,
            normalize=config.embedding_normalize,
            dtype=config.embedding_output_dtype,
        )
    else:
        trust_remote_code = config.embedding_trust_remote_code
        if trust_remote_code is None:
            trust_remote_code = config.embedding_model_id.lower().startswith(
                "nvidia/llama-embed-nemotron"
            )
        matrix = embed_texts_sentence_transformers(
            texts,
            model_id=config.embedding_model_id,
            batch_size=config.embedding_batch_size,
            normalize=config.embedding_normalize,
            output_dtype=config.embedding_output_dtype,
            device=config.embedding_device,
            max_seq_length=config.embedding_max_seq_length,
            trust_remote_code=trust_remote_code,
            attention_implementation=config.embedding_attention_implementation,
            torch_dtype=config.embedding_torch_dtype,
            padding_side=config.embedding_padding_side,
            revision=config.embedding_model_revision,
        )
    table = EmbeddingTable(genes=genes, matrix=matrix)
    _save_embedding(table, config.embedding_output_path)
    embedding_hash = _hash_embedding_table(table)
    _write_json(
        cache_path,
        {
            "input_hash": input_hash,
            "embedding_hash": embedding_hash,
            "description_hash": description_hash,
            "embedding_model_id": config.embedding_model_id,
            "gene_count": len(genes),
            "dimension": int(table.matrix.shape[1]),
        },
    )
    return table, embedding_hash, False


def _run_or_load_evaluation(
    *,
    config: ExperimentConfig,
    dataset: PerturbationDataset,
    embeddings: EmbeddingTable,
    evaluation_genes: list[str],
    evaluation_config_hash: str,
    mock_mode: bool,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    cache_path = config.output_run_dir / "evaluation_cache.json"
    aggregate_path = config.output_run_dir / "aggregate_metrics.json"
    score_path = config.output_run_dir / "score.json"
    per_fold_path = config.output_run_dir / "per_fold_metrics.csv"
    cached = _read_json_if_exists(cache_path)
    if (
        cached is not None
        and cached.get("evaluation_config_hash") == evaluation_config_hash
        and aggregate_path.exists()
        and score_path.exists()
        and per_fold_path.exists()
    ):
        print(f"Evaluation cache hit: {config.output_run_dir}")
        return _read_json(aggregate_path), _read_json(score_path), True

    if config.runtime_manifest_enabled and any(
        path.exists() for path in (aggregate_path, score_path, per_fold_path)
    ):
        raise FileExistsError(
            "Immutable v3 evaluation path exists with a different cache key: "
            f"{config.output_run_dir}"
        )

    for stale_fold in config.output_run_dir.glob("fold_*_metrics.csv"):
        stale_fold.unlink()

    folds = split_perturbation_genes(
        evaluation_genes,
        n_folds=config.n_folds,
        seed=config.seed,
    )
    all_metrics: list[pd.DataFrame] = []
    for fold_index, (train_genes, test_genes) in enumerate(folds):
        predictions = predict_responses(
            config.predictor_model,
            train_genes=train_genes,
            test_genes=test_genes,
            embeddings=embeddings,
            dataset=dataset,
            seed=config.seed + fold_index,
            k=config.predictor_k,
        )
        metrics = evaluate_predictions(predictions, dataset, genes=test_genes)
        metrics.insert(0, "fold", fold_index)
        metrics["dataset_name"] = "mock" if mock_mode else config.dataset_name
        metrics["condition"] = config.condition
        metrics["embedding_model_id"] = config.embedding_model_id
        metrics["predictor_model"] = config.predictor_model
        metrics["n_train_genes"] = len(train_genes)
        metrics["n_test_genes"] = len(test_genes)
        metrics["train_embedding_coverage"] = embedding_coverage(
            train_genes, embeddings
        )
        metrics["test_embedding_coverage"] = embedding_coverage(
            test_genes, embeddings
        )
        metrics.to_csv(
            config.output_run_dir / f"fold_{fold_index:02d}_metrics.csv",
            index=False,
        )
        all_metrics.append(metrics)
        print(
            f"Fold {fold_index + 1}/{len(folds)}: "
            f"train={len(train_genes)}, test={len(test_genes)}"
        )

    combined = pd.concat(all_metrics, ignore_index=True)
    combined.to_csv(per_fold_path, index=False)
    aggregate = aggregate_metrics(combined)
    aggregate.update(
        {
            "dataset_name": "mock" if mock_mode else config.dataset_name,
            "condition": config.condition,
            "embedding_model_id": config.embedding_model_id,
            "predictor_model": config.predictor_model,
            "n_folds": config.n_folds,
            "seed": config.seed,
            "embedding_dimension": int(embeddings.matrix.shape[1]),
            "overall_embedding_coverage": embedding_coverage(
                evaluation_genes, embeddings
            ),
            "evaluation_config_hash": evaluation_config_hash,
        }
    )
    score = score_summary(aggregate)
    score.update(
        {
            "dataset_name": aggregate["dataset_name"],
            "condition": config.condition,
            "embedding_model_id": config.embedding_model_id,
            "predictor_model": config.predictor_model,
            "evaluation_config_hash": evaluation_config_hash,
        }
    )
    _write_json(aggregate_path, aggregate)
    _write_json(score_path, score)
    _write_json(
        cache_path,
        {
            "evaluation_config_hash": evaluation_config_hash,
            "primary_score": score["primary_score"],
        },
    )
    return aggregate, score, False


def _generation_client(config: ExperimentConfig, mock_mode: bool) -> Any | None:
    if (
        config.condition != GENERATED_CONDITION
        or config.fixed_description_input_path is not None
    ):
        return None
    if mock_mode:
        return MockChatClient()
    return OpenAICompatibleChatClient(
        api_key=config.generation_api_key,
        base_url=config.generation_base_url,
        max_tokens=config.generation_max_tokens,
        extra_body=config.generation_extra_body,
        timeout=config.generation_timeout,
        max_retries=config.generation_max_retries,
    )


def _generation_model_identity(
    config: ExperimentConfig,
    client: Any | None,
    mock_mode: bool,
) -> dict[str, Any] | None:
    if client is None:
        return None
    should_query = mock_mode or config.generation_require_model_identity
    if should_query:
        try:
            identity = dict(client.model_identity(config.generation_model_id))
        except Exception as exc:
            if config.generation_require_model_identity:
                raise RuntimeError(
                    "The generation server did not return required model identity metadata"
                ) from exc
            identity = {
                "requested_model": config.generation_model_id,
                "lookup_error": f"{type(exc).__name__}: {exc}",
            }
    else:
        identity = {"requested_model": config.generation_model_id}
    identity["configured_revision"] = config.generation_model_revision
    identity["request_seed_mode"] = (
        "required" if config.generation_use_seed else "disabled"
    )
    return identity


def _metadata_input_paths(config: ExperimentConfig) -> tuple[Path, ...]:
    paths: list[Path] = []
    for spec in config.metadata_sources:
        paths.append(spec.path)
        if spec.provenance_path is not None:
            paths.append(spec.provenance_path)
    return tuple(paths)


def _split_manifest(
    config: ExperimentConfig,
    evaluation_genes: Sequence[str],
) -> dict[str, Any]:
    folds = split_perturbation_genes(
        list(evaluation_genes), n_folds=config.n_folds, seed=config.seed
    )
    assignments = [
        {
            "fold": index,
            "train_genes": [str(gene) for gene in train],
            "validation_genes": [str(gene) for gene in validation],
        }
        for index, (train, validation) in enumerate(folds)
    ]
    return {
        "split_id": (
            config.split_id
            or f"sorted-kfold-{config.n_folds}-shuffle-seed-{config.seed}"
        ),
        "dataset_name": config.dataset_name,
        "evaluation_gene_hash": canonical_hash(list(evaluation_genes)),
        "fold_assignment_hash": canonical_hash(assignments),
        "folds": assignments,
    }


def _effective_config_manifest(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "condition": config.condition,
        "gene_list_path": _path_string(config.gene_list_path),
        "metadata_sources": [spec.to_dict() for spec in config.metadata_sources],
        "hgnc_metadata_path": _path_string(config.hgnc_metadata_path),
        "description_policy_path": _path_string(config.description_policy_path),
        "fixed_description_input_path": _path_string(
            config.fixed_description_input_path
        ),
        "description_output_path": str(config.description_output_path),
        "embedding_output_path": str(config.embedding_output_path),
        "dataset_name": config.dataset_name,
        "data_dir": str(config.data_dir),
        "predictor_model": config.predictor_model,
        "predictor_k": config.predictor_k,
        "n_folds": config.n_folds,
        "evaluation_seed": config.seed,
        "generation": _generation_parameters(config),
        "embedding": _embedding_parameters(config),
        "experiment_condition_id": config.experiment_condition_id,
        "split_id": config.split_id,
        "output_run_dir": str(config.output_run_dir),
        "runtime_archive_dir": _path_string(config.runtime_archive_dir),
        "api_key_configured": bool(config.generation_api_key),
    }


def _path_string(value: Path | None) -> str | None:
    return None if value is None else str(value)


def _generation_parameters(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "model_id": config.generation_model_id,
        "configured_model_revision": config.generation_model_revision,
        "base_url": config.generation_base_url,
        "temperature": config.generation_temperature,
        "max_tokens": config.generation_max_tokens,
        "concurrency": config.generation_concurrency,
        "replicate_seed": config.generation_replicate_seed,
        "use_request_seed": config.generation_use_seed,
        "save_every": config.generation_save_every,
        "timeout_seconds": config.generation_timeout,
        "max_retries": config.generation_max_retries,
        "extra_body_and_chat_template": config.generation_extra_body,
    }


def _embedding_parameters(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "model_id": config.embedding_model_id,
        "revision": config.embedding_model_revision,
        "batch_size": config.embedding_batch_size,
        "normalize": config.embedding_normalize,
        "output_dtype": config.embedding_output_dtype,
        "device": config.embedding_device,
        "max_seq_length": config.embedding_max_seq_length,
        "trust_remote_code": config.embedding_trust_remote_code,
        "attention_implementation": config.embedding_attention_implementation,
        "torch_dtype": config.embedding_torch_dtype,
        "padding_side": config.embedding_padding_side,
    }


def _copy_replace(source: str | Path, destination: str | Path) -> None:
    source_path = Path(source)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_suffix(destination_path.suffix + ".tmp")
    with source_path.open("rb") as input_handle, temporary.open("wb") as output_handle:
        while chunk := input_handle.read(1024 * 1024):
            output_handle.write(chunk)
        output_handle.flush()
        os.fsync(output_handle.fileno())
    os.replace(temporary, destination_path)


def _copy_exclusive(source: str | Path, destination: str | Path) -> None:
    source_path = Path(source)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with source_path.open("rb") as input_handle, destination_path.open("xb") as output_handle:
        while chunk := input_handle.read(1024 * 1024):
            output_handle.write(chunk)
        output_handle.flush()
        os.fsync(output_handle.fileno())


def _save_embedding(table: EmbeddingTable, path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix == ".feather":
        save_feather(table, path)
    elif suffix in {".pkl", ".pickle"}:
        save_pickle(table, path)
    elif suffix == ".npy":
        save_npy(table, path, _npy_genes_path(path))
    else:
        raise ValueError(
            "embedding_output_path must end in .feather, .pkl, .pickle, or .npy"
        )


def _hash_descriptions(descriptions: list[tuple[str, str]]) -> str:
    return _hash_json(
        [{"gene": gene, "text": text} for gene, text in descriptions]
    )


def _hash_embedding_table(table: EmbeddingTable) -> str:
    digest = hashlib.sha256()
    for gene in table.genes:
        digest.update(gene.encode("utf-8"))
        digest.update(b"\0")
    matrix = np.ascontiguousarray(table.matrix)
    digest.update(str(matrix.dtype).encode("ascii"))
    digest.update(str(matrix.shape).encode("ascii"))
    digest.update(matrix.tobytes())
    return f"sha256:{digest.hexdigest()}"


def _hash_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".meta.json")


def _npy_genes_path(path: Path) -> Path:
    return path.with_suffix(".genes.txt")


def _optional_path(value: Any) -> Path | None:
    if value is None or value == "":
        return None
    return Path(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_mapping(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("generation_extra_body must be a mapping")
    return dict(value)


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return _read_json(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def _append_leaderboard(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        first_line = handle.readline().strip()
        expected_header = ",".join(LEADERBOARD_COLUMNS)
        if first_line and first_line != expected_header:
            raise ValueError(
                f"{path} has unexpected columns: {first_line!r}; expected "
                f"{expected_header!r}"
            )
        handle.seek(0, os.SEEK_END)
        writer = csv.DictWriter(handle, fieldnames=LEADERBOARD_COLUMNS)
        if not first_line:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
