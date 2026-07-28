#!/usr/bin/env python3
"""Run one isolated baseline-plus-candidate-budget AutoResearch experiment."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from gene_prompt_autoresearch.autoresearch_v3 import (
    CANDIDATE_BUDGET,
    REQUIRED_BASELINE_IDS,
    CandidatePlan,
    V3Workspace,
    decide_candidate,
    proposal_directive,
    result_row,
    validate_candidate_plan,
)
from gene_prompt_autoresearch.diagnostics import compare_artifacts
from gene_prompt_autoresearch.reproducibility import file_hash, write_json_exclusive
from gene_prompt_autoresearch.run_experiment import (
    ExperimentConfig,
    load_experiment_config,
    run_experiment,
)

BASELINE_SETTING_KEYS = (
    ("baseline-gene-name-only", "gene_name_only_config"),
    ("baseline-gene-name-ncbi-hgnc", "gene_name_ncbi_hgnc_config"),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/autoresearch_replogle_k562_ncbi_v3.yaml"),
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        help="Override the config workspace with a unique path for this experiment",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser(
        "init", help="Copy the canonical policy and initialize immutable state"
    )
    subparsers.add_parser(
        "baselines",
        help="Run and archive the two non-policy baselines and generated trial-000",
    )
    evaluate = subparsers.add_parser(
        "evaluate-candidate",
        help="Evaluate one candidate and keep it only on a strict score improvement",
    )
    evaluate.add_argument("--plan", type=Path, required=True)
    evaluate.add_argument("--policy", type=Path, required=True)
    evaluate.add_argument(
        "--implementation-check",
        choices=("auto", "occurred", "failed"),
        default="auto",
    )
    subparsers.add_parser("status", help="Show baseline, incumbent, and move status")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload, settings, base = _load(args.config, workspace_override=args.workspace)
    workspace = V3Workspace(settings["workspace"])
    if args.command == "init":
        _initialize(args.config, payload, settings, workspace)
    elif args.command == "baselines":
        _run_required_baselines(
            args.config,
            payload,
            settings,
            base,
            workspace,
        )
    elif args.command == "evaluate-candidate":
        try:
            _evaluate_candidate(
                args.config,
                payload,
                settings,
                base,
                workspace,
                plan_path=args.plan,
                policy_path=args.policy,
                implementation_check=args.implementation_check,
            )
        except Exception as exc:
            _record_candidate_crash(workspace, args.plan, exc)
            raise
    elif args.command == "status":
        _initialize(args.config, payload, settings, workspace)
        _status(workspace, settings["candidate_budget"])


def _load(
    path: Path,
    *,
    workspace_override: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], ExperimentConfig]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("autoresearch_v3"), dict):
        raise ValueError(f"{path} must contain an autoresearch_v3 mapping")
    settings = dict(payload["autoresearch_v3"])
    settings["workspace"] = (
        workspace_override
        if workspace_override is not None
        else Path(settings["workspace"])
    )
    settings["canonical_policy_path"] = Path(settings["canonical_policy_path"])
    for _, key in BASELINE_SETTING_KEYS:
        settings[key] = Path(settings[key])
    budget = int(settings.get("candidate_budget", CANDIDATE_BUDGET))
    if budget < 3:
        raise ValueError("autoresearch_v3.candidate_budget must be at least 3")
    settings["candidate_budget"] = budget
    return payload, settings, load_experiment_config(path)


def _initialize(
    config_path: Path,
    payload: dict[str, Any],
    settings: dict[str, Any],
    workspace: V3Workspace,
) -> None:
    del payload
    workspace.initialize()
    base = load_experiment_config(config_path)
    if not bool(base.runtime_manifest_enabled):
        raise ValueError("The v3 config must enable runtime manifests")

    canonical = settings["canonical_policy_path"]
    if not canonical.is_file() or not canonical.read_text(encoding="utf-8").strip():
        raise ValueError(f"Canonical policy is missing or empty: {canonical}")

    trial_zero_snapshot = workspace.root / "policies" / "trial-000.md"
    if trial_zero_snapshot.exists():
        if file_hash(trial_zero_snapshot) != file_hash(canonical):
            raise ValueError(
                "trial-000 snapshot differs from the canonical starting policy"
            )
    else:
        trial_zero_snapshot, _ = workspace.archive_policy(canonical, "trial-000")

    baseline_configs = {
        baseline_id: {
            "path": str(settings[key]),
            "hash": file_hash(settings[key]),
        }
        for baseline_id, key in BASELINE_SETTING_KEYS
    }
    validation = {
        "schema_version": "autoresearch-simple-v3-workspace-v2",
        "config_path": str(config_path),
        "config_hash": file_hash(config_path),
        "workspace": str(workspace.root),
        "canonical_policy": {
            "source_path": str(canonical),
            "source_hash": file_hash(canonical),
            "snapshot_path": str(trial_zero_snapshot),
            "snapshot_hash": file_hash(trial_zero_snapshot),
        },
        "required_baseline_configs": baseline_configs,
        "required_baseline_ids": list(REQUIRED_BASELINE_IDS),
        "candidate_budget": settings["candidate_budget"],
        "acceptance_rule": "candidate_primary_score > incumbent_primary_score",
    }
    destination = workspace.root / "workspace_manifest.json"
    if destination.exists():
        current = json.loads(destination.read_text(encoding="utf-8"))
        if current != validation:
            raise ValueError("Existing workspace manifest differs from current inputs")
    else:
        write_json_exclusive(destination, validation)

    if not workspace.rows():
        workspace.restore_active_policy(
            trial_zero_snapshot,
            expected_hash=file_hash(trial_zero_snapshot),
        )
    elif not workspace.active_policy.exists():
        parent = workspace.best_accepted()
        snapshot = (
            Path(parent["policy_file"])
            if parent is not None
            else trial_zero_snapshot
        )
        expected_hash = (
            parent["policy_hash"]
            if parent is not None
            else file_hash(trial_zero_snapshot)
        )
        workspace.restore_active_policy(snapshot, expected_hash=expected_hash)
    print(f"Initialized: {workspace.root}")


def _run_required_baselines(
    config_path: Path,
    payload: dict[str, Any],
    settings: dict[str, Any],
    base: ExperimentConfig,
    workspace: V3Workspace,
) -> None:
    _initialize(config_path, payload, settings, workspace)
    if workspace.candidate_count():
        raise ValueError("Required baselines cannot run after candidate search begins")

    existing = workspace.baseline_rows()
    existing_ids = [row["candidate_id"] for row in existing]
    expected_prefix = list(REQUIRED_BASELINE_IDS[: len(existing_ids)])
    if existing_ids != expected_prefix:
        raise ValueError(
            "Baseline ledger is not a valid prefix of the required baseline sequence"
        )
    if workspace.required_baselines_complete():
        raise ValueError("All three required baselines are already recorded")

    for baseline_id, key in BASELINE_SETTING_KEYS:
        if baseline_id in existing_ids:
            continue
        definition_path = settings[key]
        definition = load_experiment_config(definition_path)
        _validate_baseline_compatibility(
            baseline_id=baseline_id,
            baseline=definition,
            main=base,
        )
        run = _run_nonpolicy_baseline(
            main_config_path=config_path,
            definition_path=definition_path,
            definition=definition,
            main=base,
            workspace=workspace,
            baseline_id=baseline_id,
        )
        workspace.append_result(
            result_row(
                record_type="baseline",
                candidate_id=baseline_id,
                trial_index=0,
                baseline_config=definition_path,
                policy_hash="NA",
                policy_file="NA",
                status="baseline",
                primary_score=run["score"],
                consecutive_failures=0,
                **_run_fields(run),
            )
        )
        existing_ids.append(baseline_id)
        print(f"Baseline: {baseline_id}")
        print(f"Primary score: {float(run['score']):.6f}")

    if "trial-000" not in existing_ids:
        snapshot = workspace.root / "policies" / "trial-000.md"
        policy_hash = file_hash(snapshot)
        workspace.restore_active_policy(snapshot, expected_hash=policy_hash)
        run = _run_policy(
            config_path=config_path,
            base=base,
            workspace=workspace,
            stage="baselines",
            run_key="trial-000",
        )
        workspace.append_result(
            result_row(
                record_type="baseline",
                candidate_id="trial-000",
                trial_index=0,
                baseline_config=config_path,
                policy_hash=policy_hash,
                policy_file=snapshot,
                status="accepted",
                primary_score=run["score"],
                consecutive_failures=0,
                **_run_fields(run),
            )
        )
        print("Baseline: trial-000")
        print(f"Primary score: {float(run['score']):.6f}")

    if not workspace.required_baselines_complete():
        raise RuntimeError("Required baseline sequence did not complete")
    workspace.restore_active_policy(
        workspace.root / "policies" / "trial-000.md",
        expected_hash=file_hash(workspace.root / "policies" / "trial-000.md"),
    )
    print("All required baselines are recorded; candidate trial 1 is enabled")


def _validate_baseline_compatibility(
    *,
    baseline_id: str,
    baseline: ExperimentConfig,
    main: ExperimentConfig,
) -> None:
    expected_conditions = {
        "baseline-gene-name-only": "gene_name_only",
        "baseline-gene-name-ncbi-hgnc": "gene_name_plus_ncbi",
    }
    if baseline.condition != expected_conditions[baseline_id]:
        raise ValueError(
            f"{baseline_id} has unexpected condition {baseline.condition!r}"
        )
    comparable_fields = (
        "dataset_name",
        "predictor_model",
        "predictor_k",
        "n_folds",
        "seed",
        "embedding_model_id",
    )
    mismatches = [
        field
        for field in comparable_fields
        if getattr(baseline, field) != getattr(main, field)
    ]
    if baseline.data_dir.resolve() != main.data_dir.resolve():
        mismatches.append("data_dir")
    if mismatches:
        raise ValueError(
            f"{baseline_id} differs from the main condition in: "
            + ", ".join(sorted(mismatches))
        )


def _run_nonpolicy_baseline(
    *,
    main_config_path: Path,
    definition_path: Path,
    definition: ExperimentConfig,
    main: ExperimentConfig,
    workspace: V3Workspace,
    baseline_id: str,
) -> dict[str, Any]:
    leaf = Path("baselines") / baseline_id
    config = replace(
        definition,
        description_policy_path=None,
        fixed_description_input_path=None,
        description_output_path=workspace.root / "generated" / leaf.with_suffix(".jsonl"),
        embedding_output_path=workspace.root / "embeddings" / leaf.with_suffix(".feather"),
        output_run_dir=workspace.root / "runs" / leaf,
        leaderboard_path=workspace.root / "harness_results.csv",
        leaderboard_status="baseline",
        split_id=main.split_id,
        experiment_condition_id=(
            f"{main.experiment_condition_id or main.dataset_name}:{baseline_id}"
        ),
        runtime_manifest_enabled=True,
        runtime_archive_dir=workspace.root / "manifests" / leaf,
        runtime_critical_files=tuple(
            dict.fromkeys(
                (
                    *definition.runtime_critical_files,
                    *main.runtime_critical_files,
                    main_config_path,
                )
            )
        ),
    )
    return _execute_config(
        config=config,
        config_source=definition_path,
    )


def _evaluate_candidate(
    config_path: Path,
    payload: dict[str, Any],
    settings: dict[str, Any],
    base: ExperimentConfig,
    workspace: V3Workspace,
    *,
    plan_path: Path,
    policy_path: Path,
    implementation_check: str,
) -> None:
    _initialize(config_path, payload, settings, workspace)
    if not workspace.required_baselines_complete():
        raise ValueError("Run all three required baselines before candidate trial 1")
    parent = workspace.best_accepted()
    if parent is None or parent["policy_file"] in {"", "NA"}:
        raise ValueError("The generated-policy trial-000 incumbent is missing")
    candidate_budget = settings["candidate_budget"]
    if workspace.candidate_count() >= candidate_budget:
        raise ValueError(f"The {candidate_budget}-candidate budget is exhausted")

    plan_payload = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    if not isinstance(plan_payload, dict):
        raise ValueError("Plan must be a YAML mapping")
    plan = CandidatePlan.from_mapping(plan_payload)
    trial_index = workspace.candidate_count() + 1
    prior_rows = workspace.rows()
    failures_before = workspace.consecutive_failures()
    directive = validate_candidate_plan(
        plan,
        trial_index=trial_index,
        prior_rows=prior_rows,
        consecutive_failures=failures_before,
        candidate_budget=candidate_budget,
    )
    if (
        Path(plan.current_best_parent_snapshot).resolve()
        != Path(parent["policy_file"]).resolve()
    ):
        raise ValueError(
            "Plan current_best_parent_snapshot is not the global best ledger snapshot"
        )
    if file_hash(parent["policy_file"]) != parent["policy_hash"]:
        raise ValueError("Global best policy snapshot no longer matches its ledger hash")

    stored_plan = workspace.root / "iterations" / f"{plan.candidate_id}-plan.yaml"
    if plan_path.resolve() != stored_plan.resolve():
        _copy_exclusive(plan_path, stored_plan)
    elif not stored_plan.is_file():
        raise FileNotFoundError(stored_plan)

    snapshot, policy_hash = workspace.archive_policy(policy_path, plan.candidate_id)
    workspace.restore_active_policy(snapshot, expected_hash=policy_hash)
    run = _run_policy(
        config_path=config_path,
        base=base,
        workspace=workspace,
        stage="candidates",
        run_key=plan.candidate_id,
    )

    diagnostics = compare_artifacts(
        parent_descriptions=parent["description_path"],
        candidate_descriptions=run["description_path"],
        parent_embeddings=parent["embedding_path"],
        candidate_embeddings=run["embedding_path"],
    )
    diagnostic_path = workspace.root / "diagnostics" / f"{plan.candidate_id}.json"
    write_json_exclusive(diagnostic_path, diagnostics)
    changed_rate = float(diagnostics["text_delta"]["changed_gene_rate"])
    if implementation_check == "occurred":
        intended_change_occurred = True
    elif implementation_check == "failed":
        intended_change_occurred = False
    else:
        intended_change_occurred = changed_rate >= float(
            settings.get("minimum_changed_gene_rate", 0.10)
        )

    decision = decide_candidate(float(run["score"]), float(parent["primary_score"]))
    failures_after = 0 if decision.status == "kept" else failures_before + 1
    learning = _outcome_learning(
        decision.status,
        intended_change_occurred,
        plan.coherent_hypothesis,
    )
    outcome_path = workspace.root / "iterations" / f"{plan.candidate_id}-outcome.yaml"
    write_json_exclusive(
        outcome_path,
        {
            "candidate_id": plan.candidate_id,
            "trial_index": trial_index,
            "score": decision.candidate_score,
            "parent_score": decision.parent_score,
            "delta": decision.delta,
            "decision": decision.status,
            "intended_text_change_occurred": intended_change_occurred,
            "changed_gene_rate": changed_rate,
            "what_was_learned_for_next_proposal": learning,
            "current_consecutive_failure_count": failures_after,
            "proposal_directive_applied": {
                "required_move_type": directive.required_move_type,
                "reason": directive.reason,
            },
            "diagnostics_path": str(diagnostic_path),
        },
    )
    workspace.append_result(
        result_row(
            record_type="candidate",
            candidate_id=plan.candidate_id,
            trial_index=trial_index,
            parent_candidate_id=parent["candidate_id"],
            move_type=plan.move_type,
            hypothesis_family_id=plan.hypothesis_family_id,
            formulation_id=plan.formulation_id,
            baseline_config=config_path,
            policy_hash=policy_hash,
            policy_file=snapshot,
            plan_path=stored_plan,
            outcome_path=outcome_path,
            status=decision.status,
            primary_score=decision.candidate_score,
            parent_score=decision.parent_score,
            delta=decision.delta,
            intended_change_occurred=intended_change_occurred,
            consecutive_failures=failures_after,
            diagnostics_path=diagnostic_path,
            **_run_fields(run),
        )
    )

    accepted_snapshot = (
        snapshot if decision.status == "kept" else Path(parent["policy_file"])
    )
    accepted_hash = (
        policy_hash if decision.status == "kept" else parent["policy_hash"]
    )
    workspace.restore_active_policy(accepted_snapshot, expected_hash=accepted_hash)
    print(f"Candidate: {plan.candidate_id} ({trial_index}/{candidate_budget})")
    print(f"Move type: {plan.move_type}")
    print(f"Primary score: {decision.candidate_score:.6f}")
    print(f"Parent score: {decision.parent_score:.6f}")
    print(f"Delta: {decision.delta:+.6f}")
    print(f"Decision: {decision.status}")
    if trial_index < candidate_budget:
        _print_directive(workspace, candidate_budget)


def _record_candidate_crash(
    workspace: V3Workspace,
    plan_path: Path,
    error: Exception,
) -> None:
    try:
        value = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            return
        plan = CandidatePlan.from_mapping(value)
    except Exception:
        return
    snapshot = workspace.root / "policies" / f"{plan.candidate_id}.md"
    stored_plan = workspace.root / "iterations" / f"{plan.candidate_id}-plan.yaml"
    if not snapshot.exists() or not stored_plan.exists():
        return
    if any(row.get("candidate_id") == plan.candidate_id for row in workspace.rows()):
        return
    parent = workspace.best_accepted()
    if parent is None:
        return

    trial_index = workspace.candidate_count() + 1
    failures = workspace.consecutive_failures()
    outcome = workspace.root / "iterations" / f"{plan.candidate_id}-outcome.yaml"
    if not outcome.exists():
        write_json_exclusive(
            outcome,
            {
                "candidate_id": plan.candidate_id,
                "trial_index": trial_index,
                "decision": "crashed",
                "score": None,
                "intended_text_change_occurred": False,
                "what_was_learned_for_next_proposal": (
                    "The evaluation crashed; do not infer scientific evidence from it."
                ),
                "current_consecutive_failure_count": failures,
                "reason": f"{type(error).__name__}: {error}",
            },
        )
    workspace.append_result(
        result_row(
            record_type="candidate",
            candidate_id=plan.candidate_id,
            trial_index=trial_index,
            parent_candidate_id=parent["candidate_id"],
            move_type=plan.move_type,
            hypothesis_family_id=plan.hypothesis_family_id,
            formulation_id=plan.formulation_id,
            policy_hash=file_hash(snapshot),
            policy_file=snapshot,
            plan_path=stored_plan,
            outcome_path=outcome,
            status="crashed",
            consecutive_failures=failures,
        )
    )
    workspace.restore_active_policy(
        parent["policy_file"], expected_hash=parent["policy_hash"]
    )


def _run_policy(
    *,
    config_path: Path,
    base: ExperimentConfig,
    workspace: V3Workspace,
    stage: str,
    run_key: str,
) -> dict[str, Any]:
    leaf = Path(stage) / run_key
    config = replace(
        base,
        description_policy_path=workspace.active_policy,
        fixed_description_input_path=None,
        description_output_path=workspace.root / "generated" / leaf.with_suffix(".jsonl"),
        embedding_output_path=workspace.root / "embeddings" / leaf.with_suffix(".feather"),
        output_run_dir=workspace.root / "runs" / leaf,
        runtime_archive_dir=workspace.root / "manifests" / leaf,
        leaderboard_path=workspace.root / "harness_results.csv",
        leaderboard_status="evaluated",
    )
    return _execute_config(config=config, config_source=config_path)


def _execute_config(
    *,
    config: ExperimentConfig,
    config_source: Path,
) -> dict[str, Any]:
    result = run_experiment(config, config_source=config_source)
    summary = result["summary"]
    manifest_path = Path(summary["runtime_manifest_path"])
    archive_dir = manifest_path.parent
    return {
        "run_id": summary["run_id"],
        "score": result["score"]["primary_score"],
        "policy_hash": summary["policy_hash"],
        "description_path": str(config.description_output_path),
        "description_hash": summary["description_hash"],
        "embedding_path": str(config.embedding_output_path),
        "embedding_hash": summary["embedding_hash"],
        "run_summary_path": str(archive_dir / "run_summary.json"),
        "metrics_path": str(archive_dir / "aggregate_metrics.json"),
        "score_path": str(archive_dir / "score.json"),
        "cache_info_path": str(archive_dir / "cache_info.json"),
        "runtime_manifest_path": str(manifest_path),
        "runtime_manifest_hash": summary["runtime_manifest_hash"],
        "condition_hash": summary["condition_hash"],
        "cache_info": result["cache_info"],
    }


def _run_fields(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "description_path": run["description_path"],
        "description_hash": run["description_hash"],
        "embedding_path": run["embedding_path"],
        "embedding_hash": run["embedding_hash"],
        "run_id": run["run_id"],
        "run_summary_path": run["run_summary_path"],
        "metrics_path": run["metrics_path"],
        "score_path": run["score_path"],
        "cache_info_path": run["cache_info_path"],
        "runtime_manifest_path": run["runtime_manifest_path"],
        "runtime_manifest_hash": run["runtime_manifest_hash"],
        "condition_hash": run["condition_hash"],
        "cache_info": json.dumps(run["cache_info"], sort_keys=True),
    }


def _outcome_learning(
    status: str,
    intended_change_occurred: bool,
    hypothesis: str,
) -> str:
    if status == "kept":
        return (
            f"Supported under this condition: {hypothesis} The candidate is the "
            "new global incumbent; retain only principles relevant to the next "
            "hypothesis."
        )
    if intended_change_occurred:
        return (
            f"Not supported under this formulation: {hypothesis} The intended "
            "aggregate text change occurred but did not improve validation "
            "primary_score; change axis or formulation as scheduled."
        )
    return (
        f"Not tested successfully: {hypothesis} The intended aggregate text change "
        "did not occur, so this is an implementation failure rather than evidence "
        "against the hypothesis."
    )


def _status(workspace: V3Workspace, candidate_budget: int) -> None:
    baselines = workspace.baseline_rows()
    total = workspace.candidate_count()
    parent = workspace.best_accepted()
    failures = workspace.consecutive_failures()
    print(f"Required baselines: {len(baselines)}/{len(REQUIRED_BASELINE_IDS)}")
    for row in baselines:
        print(
            f"  {row['candidate_id']}: {row['status']} "
            f"score={float(row['primary_score']):.6f}"
        )
    print(f"Candidate trials: {total}/{candidate_budget}")
    print(
        "Global best: "
        + ("not established" if parent is None else parent["candidate_id"])
    )
    if parent is not None:
        print(f"Best primary score: {float(parent['primary_score']):.6f}")
        print(f"Best snapshot: {parent['policy_file']}")
    print(f"Consecutive failures: {failures}")
    if not workspace.required_baselines_complete():
        print("Next action: run the required baselines")
    elif total < candidate_budget:
        _print_directive(workspace, candidate_budget)
    else:
        print(
            "Search complete: exactly "
            f"{candidate_budget} candidate trials are recorded"
        )


def _print_directive(workspace: V3Workspace, candidate_budget: int) -> None:
    directive = proposal_directive(
        trial_index=workspace.candidate_count() + 1,
        prior_move_types=[row["move_type"] for row in workspace.candidate_rows()],
        consecutive_failures=workspace.consecutive_failures(),
        candidate_budget=candidate_budget,
    )
    required = directive.required_move_type or "free choice"
    print(f"Next move: {required} ({directive.reason})")


def _copy_exclusive(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_handle, destination.open("xb") as output_handle:
        while chunk := input_handle.read(1024 * 1024):
            output_handle.write(chunk)
        output_handle.flush()
        os.fsync(output_handle.fileno())


if __name__ == "__main__":
    main()
