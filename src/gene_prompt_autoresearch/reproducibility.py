"""Runtime provenance and deterministic identifiers for AutoResearch runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

RUNTIME_CODE_PATHS = (
    "experiment.py",
    "src/gene_prompt_autoresearch/run_experiment.py",
    "src/gene_prompt_autoresearch/prompt_generation.py",
    "src/gene_prompt_autoresearch/llm_clients.py",
    "src/gene_prompt_autoresearch/metadata_sources.py",
    "src/gene_prompt_autoresearch/embedding.py",
    "src/gene_prompt_autoresearch/embedding_io.py",
    "src/gene_prompt_autoresearch/perturbation_data.py",
    "src/gene_prompt_autoresearch/predictors.py",
    "src/gene_prompt_autoresearch/evaluation.py",
    "src/gene_prompt_autoresearch/scoring.py",
    "src/gene_prompt_autoresearch/reproducibility.py",
    "src/gene_prompt_autoresearch/diagnostics.py",
    "src/gene_prompt_autoresearch/autoresearch_v3.py",
)
GENERATION_CODE_PATHS = (
    "src/gene_prompt_autoresearch/run_experiment.py",
    "src/gene_prompt_autoresearch/reproducibility.py",
    "src/gene_prompt_autoresearch/prompt_generation.py",
    "src/gene_prompt_autoresearch/llm_clients.py",
    "src/gene_prompt_autoresearch/metadata_sources.py",
)
EMBEDDING_CODE_PATHS = (
    "src/gene_prompt_autoresearch/run_experiment.py",
    "src/gene_prompt_autoresearch/embedding.py",
    "src/gene_prompt_autoresearch/embedding_io.py",
)
EVALUATION_CODE_PATHS = (
    "src/gene_prompt_autoresearch/run_experiment.py",
    "src/gene_prompt_autoresearch/perturbation_data.py",
    "src/gene_prompt_autoresearch/predictors.py",
    "src/gene_prompt_autoresearch/evaluation.py",
    "src/gene_prompt_autoresearch/scoring.py",
)


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def text_hash(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_hash(path: str | Path) -> str:
    """Hash a file, memoizing unchanged files within the current process."""

    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _file_hash_cached(str(resolved), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=256)
def _file_hash_cached(path: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def stable_gene_seed(
    gene: str,
    replicate_seed: int,
    *,
    namespace: str = "gene-description-v1",
) -> int:
    """Derive a policy-independent request seed for one gene and replicate."""

    payload = f"{namespace}\0{int(replicate_seed)}\0{gene}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return value % (2**31 - 1)


def file_inventory(
    paths: Iterable[str | Path],
    *,
    project_root: str | Path,
    require_all: bool = True,
) -> list[dict[str, Any]]:
    """Record paths, sizes, and hashes without requiring a clean worktree."""

    root = Path(project_root).resolve()
    values = dict.fromkeys(str(path) for path in paths if path not in (None, ""))
    records: list[dict[str, Any]] = []
    for value in values:
        resolved = _resolve(value, root)
        if not resolved.is_file():
            if require_all:
                raise FileNotFoundError(resolved)
            records.append({"path": _display_path(resolved, root), "missing": True})
            continue
        records.append(
            {
                "path": _display_path(resolved, root),
                "bytes": resolved.stat().st_size,
                "sha256": file_hash(resolved),
            }
        )
    return sorted(records, key=lambda item: str(item["path"]))


def code_hashes(
    project_root: str | Path,
    paths: Iterable[str | Path],
) -> dict[str, str]:
    return {
        record["path"]: record["sha256"]
        for record in file_inventory(
            paths, project_root=project_root, require_all=False
        )
        if not record.get("missing")
    }


def resolve_dataset_path(dataset_name: str, data_dir: str | Path) -> Path:
    root = Path(data_dir)
    candidates = (
        root / dataset_name / "perturb_processed.h5ad",
        root / dataset_name / "perturbation_data.npz",
        root / f"{dataset_name}.h5ad",
        root / f"{dataset_name}.npz",
        root / dataset_name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not resolve dataset file for {dataset_name!r}")


def capture_environment(project_root: str | Path) -> dict[str, Any]:
    """Capture software and accelerator identity without mutating the runtime."""

    root = Path(project_root).resolve()
    package_names = (
        "gene-prompt-autoresearch",
        "numpy",
        "openai",
        "pandas",
        "pyarrow",
        "PyYAML",
        "scikit-learn",
        "scipy",
        "sentence-transformers",
        "torch",
        "transformers",
    )
    packages: dict[str, str | None] = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    environment: dict[str, Any] = {
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "implementation": platform.python_implementation(),
        },
        "platform": platform.platform(),
        "packages": packages,
        "package_locks": file_inventory(
            ("pyproject.toml", "uv.lock"),
            project_root=root,
            require_all=False,
        ),
    }
    try:
        import torch

        accelerator: dict[str, Any] = {
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "cudnn_version": torch.backends.cudnn.version(),
            "gpus": [],
        }
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                accelerator["gpus"].append(
                    {
                        "index": index,
                        "name": props.name,
                        "total_memory": props.total_memory,
                        "compute_capability": f"{props.major}.{props.minor}",
                    }
                )
        environment["accelerator"] = accelerator
    except Exception as exc:
        environment["accelerator"] = {"error": f"{type(exc).__name__}: {exc}"}
    return environment


def git_commit(project_root: str | Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def build_runtime_manifest(
    *,
    project_root: str | Path,
    condition_id: str,
    config_path: str | Path,
    policy_path: str | Path | None,
    metadata_paths: Iterable[str | Path],
    resolver_path: str | Path | None,
    dataset_path: str | Path,
    generation_model_identity: dict[str, Any] | None,
    generation_parameters: dict[str, Any],
    embedding_parameters: dict[str, Any],
    dataset_split: dict[str, Any],
    extra_critical_paths: Iterable[str | Path] = (),
) -> dict[str, Any]:
    """Build a content-addressed manifest for one replicate run."""

    root = Path(project_root).resolve()
    metadata_values = tuple(metadata_paths)
    input_paths: list[str | Path] = [config_path, dataset_path, *metadata_values]
    if policy_path is not None:
        input_paths.append(policy_path)
    if resolver_path is not None:
        input_paths.append(resolver_path)
    critical = file_inventory(
        (*RUNTIME_CODE_PATHS, *extra_critical_paths),
        project_root=root,
        require_all=False,
    )
    inputs = file_inventory(input_paths, project_root=root, require_all=True)
    condition_spec = {
        "condition_id": condition_id,
        "config_sha256": file_hash(_resolve(config_path, root)),
        "metadata_sha256": [file_hash(_resolve(path, root)) for path in metadata_values],
        "resolver_sha256": (
            None if resolver_path is None else file_hash(_resolve(resolver_path, root))
        ),
        "dataset_sha256": file_hash(_resolve(dataset_path, root)),
        "generation_model_identity": generation_model_identity,
        "generation_parameters": {
            key: value
            for key, value in generation_parameters.items()
            if key != "replicate_seed"
        },
        "embedding_parameters": embedding_parameters,
        "dataset_split": dataset_split,
        "runtime_critical_files": critical,
    }
    manifest: dict[str, Any] = {
        "schema_version": "autoresearch-runtime-manifest-v3",
        "condition_id": condition_id,
        "condition_hash": canonical_hash(condition_spec),
        "git_commit": git_commit(root),
        "inputs": inputs,
        "runtime_critical_files": critical,
        "generation_model_identity": generation_model_identity,
        "generation_parameters": generation_parameters,
        "embedding_parameters": embedding_parameters,
        "dataset_split": dataset_split,
        "environment": capture_environment(root),
    }
    manifest["manifest_hash"] = canonical_hash(manifest)
    return manifest


def write_json_exclusive(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _resolve(path: str | Path, root: Path) -> Path:
    value = Path(path)
    return (value if value.is_absolute() else root / value).resolve()


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
