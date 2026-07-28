from __future__ import annotations

import csv
import json
import runpy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from gene_prompt_autoresearch.autoresearch_v3 import (
    REQUIRED_BASELINE_IDS,
    RESULT_COLUMNS,
    SUMMARY_COLUMNS,
    CandidatePlan,
    V3Workspace,
    decide_candidate,
    proposal_directive,
    result_row,
    validate_candidate_plan,
)
from gene_prompt_autoresearch.reproducibility import (
    build_runtime_manifest,
    canonical_hash,
    file_hash,
    stable_gene_seed,
)
from gene_prompt_autoresearch.run_experiment import ExperimentConfig, run_experiment


def _plan(**overrides: object) -> CandidatePlan:
    values: dict[str, object] = {
        "candidate_id": "candidate-001",
        "move_type": "local",
        "current_best_parent_snapshot": "policies/trial-000.md",
        "coherent_hypothesis": "More selective mechanism wording improves distinction.",
        "representation_dimensions": ["mechanistic specificity"],
        "intended_description_effect": "Replace broad functions with direct mechanisms.",
        "main_risk": "Useful process context may be omitted.",
        "hypothesis_family_id": "mechanism-selection",
        "formulation_id": "a",
    }
    values.update(overrides)
    return CandidatePlan.from_mapping(values)


def test_hashes_are_content_addressed_and_canonical(tmp_path: Path) -> None:
    path = tmp_path / "value.txt"
    path.write_text("first\n", encoding="utf-8")
    first = file_hash(path)
    path.write_text("second\n", encoding="utf-8")
    assert file_hash(path) != first
    assert canonical_hash({"b": 2, "a": 1}) == canonical_hash({"a": 1, "b": 2})


def test_runtime_manifest_hashes_critical_inputs_not_unrelated_files(
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.yaml"
    policy = tmp_path / "policy.md"
    metadata = tmp_path / "metadata.json"
    resolver = tmp_path / "resolver.tsv"
    dataset = tmp_path / "dataset.npz"
    config.write_text("condition: test\n", encoding="utf-8")
    policy.write_text("Policy.\n", encoding="utf-8")
    metadata.write_text("{}\n", encoding="utf-8")
    resolver.write_text("symbol\n", encoding="utf-8")
    dataset.write_bytes(b"dataset")
    arguments = {
        "project_root": tmp_path,
        "condition_id": "condition",
        "config_path": config,
        "policy_path": policy,
        "metadata_paths": [metadata],
        "resolver_path": resolver,
        "dataset_path": dataset,
        "generation_model_identity": {"returned": {"id": "model", "revision": "r1"}},
        "generation_parameters": {"replicate_seed": 0, "temperature": 0.0},
        "embedding_parameters": {"batch_size": 4},
        "dataset_split": {"split_id": "split"},
    }
    first = build_runtime_manifest(**arguments)
    (tmp_path / "unrelated.txt").write_text("dirty work\n", encoding="utf-8")
    second = build_runtime_manifest(**arguments)
    assert first["manifest_hash"] == second["manifest_hash"]
    assert first["condition_hash"] == second["condition_hash"]


def test_stable_gene_seed_depends_only_on_gene_and_replicate() -> None:
    assert stable_gene_seed("TP53", 0) == stable_gene_seed("TP53", 0)
    assert stable_gene_seed("TP53", 0) != stable_gene_seed("TP53", 1)
    assert stable_gene_seed("TP53", 0) != stable_gene_seed("BRCA1", 0)


def test_snapshot_restore_only_changes_active_policy(tmp_path: Path) -> None:
    workspace = V3Workspace(tmp_path / "v3")
    workspace.initialize()
    parent = tmp_path / "parent.md"
    parent.write_text("Parent policy.\n", encoding="utf-8")
    snapshot, digest = workspace.archive_policy(parent, "parent")
    active = workspace.initialize_active_policy(snapshot)
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("do not touch\n", encoding="utf-8")
    active.write_text("Failed candidate.\n", encoding="utf-8")

    workspace.restore_active_policy(snapshot, expected_hash=digest)

    assert active.read_text(encoding="utf-8") == "Parent policy.\n"
    assert unrelated.read_text(encoding="utf-8") == "do not touch\n"


def test_candidate_move_dimensions_are_validated() -> None:
    assert _plan().move_type == "local"
    with pytest.raises(ValueError, match="exactly one"):
        _plan(representation_dimensions=["length", "ordering"])
    assert (
        _plan(
            move_type="multi_axis",
            representation_dimensions=["length", "ordering", "consequence"],
        ).move_type
        == "multi_axis"
    )
    with pytest.raises(ValueError, match="two or three"):
        _plan(move_type="multi_axis", representation_dimensions=["length"])


def test_acceptance_is_a_strict_primary_score_improvement() -> None:
    assert decide_candidate(0.501, 0.500).status == "kept"
    assert decide_candidate(0.500, 0.500).status == "discarded"
    assert decide_candidate(0.499, 0.500).status == "discarded"


def test_early_schedule_forces_large_moves_before_trial_five() -> None:
    second = proposal_directive(
        trial_index=2,
        prior_move_types=["local"],
        consecutive_failures=1,
    )
    assert second.required_move_type == "multi_axis"

    third = proposal_directive(
        trial_index=3,
        prior_move_types=["local", "multi_axis"],
        consecutive_failures=2,
    )
    assert third.required_move_type == "structural"


def test_failure_schedule_requires_multi_axis_then_structural() -> None:
    prior = ["local", "multi_axis", "structural", "local"]
    assert (
        proposal_directive(
            trial_index=5,
            prior_move_types=prior,
            consecutive_failures=3,
        ).required_move_type
        == "multi_axis"
    )
    assert (
        proposal_directive(
            trial_index=8,
            prior_move_types=prior,
            consecutive_failures=5,
        ).required_move_type
        == "structural"
    )


def test_proposal_schedule_respects_a_configured_candidate_budget() -> None:
    directive = proposal_directive(
        trial_index=30,
        prior_move_types=["local", "multi_axis", "structural"],
        consecutive_failures=0,
        candidate_budget=30,
    )
    assert directive.required_move_type is None

    with pytest.raises(ValueError, match="between 1 and 30"):
        proposal_directive(
            trial_index=31,
            prior_move_types=["local", "multi_axis", "structural"],
            consecutive_failures=0,
            candidate_budget=30,
        )

    with pytest.raises(ValueError, match="at least 3"):
        proposal_directive(
            trial_index=1,
            prior_move_types=[],
            consecutive_failures=0,
            candidate_budget=2,
        )


def test_plan_validation_accepts_trials_beyond_the_default_budget() -> None:
    directive = validate_candidate_plan(
        _plan(candidate_id="candidate-021"),
        trial_index=21,
        prior_rows=[],
        consecutive_failures=0,
        candidate_budget=30,
    )
    assert directive.trial_index == 21


def test_plan_validation_enforces_directive_and_two_formulation_limit() -> None:
    prior_rows = [
        {
            "record_type": "candidate",
            "candidate_id": "old-a",
            "move_type": "multi_axis",
            "hypothesis_family_id": "failed-family",
            "formulation_id": "a",
            "status": "discarded",
        },
        {
            "record_type": "candidate",
            "candidate_id": "old-b",
            "move_type": "structural",
            "hypothesis_family_id": "failed-family",
            "formulation_id": "b",
            "status": "discarded",
        },
        {
            "record_type": "candidate",
            "candidate_id": "old-c",
            "move_type": "local",
            "status": "kept",
        },
    ]
    with pytest.raises(ValueError, match="requires move_type 'multi_axis'"):
        validate_candidate_plan(
            _plan(candidate_id="candidate-004"),
            trial_index=4,
            prior_rows=prior_rows,
            consecutive_failures=3,
        )

    with pytest.raises(ValueError, match="two failed formulations"):
        validate_candidate_plan(
            _plan(
                candidate_id="candidate-004",
                move_type="multi_axis",
                representation_dimensions=["length", "ordering"],
                hypothesis_family_id="failed-family",
                formulation_id="c",
            ),
            trial_index=4,
            prior_rows=prior_rows,
            consecutive_failures=3,
        )


def test_config_uses_canonical_policy_and_required_baselines() -> None:
    config = Path("configs/autoresearch_replogle_k562_ncbi_v3.yaml")
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings = payload["autoresearch_v3"]
    assert settings["canonical_policy_path"] == (
        "prompts/original_description_policy.md"
    )
    assert settings["gene_name_only_config"] == "configs/baseline_gene_name.yaml"
    assert settings["gene_name_ncbi_hgnc_config"] == (
        "configs/baseline_ncbi_replogle_hgnc.yaml"
    )
    assert "initial_policy_path" not in settings


def test_controller_initializes_and_freezes_a_variable_budget(
    tmp_path: Path,
) -> None:
    controller = runpy.run_path("scripts/autoresearch_v3.py")
    payload = yaml.safe_load(
        Path("configs/autoresearch_replogle_k562_ncbi_v3.yaml").read_text(
            encoding="utf-8"
        )
    )
    workspace_path = tmp_path / "variable-budget-workspace"
    payload["autoresearch_v3"]["workspace"] = str(workspace_path)
    payload["autoresearch_v3"]["candidate_budget"] = 10
    config_path = tmp_path / "variable-budget.yaml"
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    loaded_payload, settings, base = controller["_load"](config_path)
    assert base.runtime_manifest_enabled
    assert settings["candidate_budget"] == 10

    workspace = V3Workspace(workspace_path)
    controller["_initialize"](
        config_path,
        loaded_payload,
        settings,
        workspace,
    )
    manifest = json.loads(
        (workspace_path / "workspace_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["candidate_budget"] == 10

    payload["autoresearch_v3"]["candidate_budget"] = 11
    config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    changed_payload, changed_settings, _ = controller["_load"](config_path)
    with pytest.raises(ValueError, match="workspace manifest differs"):
        controller["_initialize"](
            config_path,
            changed_payload,
            changed_settings,
            workspace,
        )


def test_workspace_tracks_baselines_global_best_and_failures(tmp_path: Path) -> None:
    workspace = V3Workspace(tmp_path / "v3")
    workspace.initialize()
    assert not workspace.required_baselines_complete()

    for baseline_id, score in zip(REQUIRED_BASELINE_IDS[:2], (0.40, 0.45)):
        workspace.append_result(
            result_row(
                record_type="baseline",
                candidate_id=baseline_id,
                status="baseline",
                policy_hash="NA",
                policy_file="NA",
                primary_score=score,
            )
        )
    assert not workspace.required_baselines_complete()

    workspace.append_result(
        result_row(
            record_type="baseline",
            candidate_id="trial-000",
            status="accepted",
            primary_score=0.50,
            policy_hash="sha256:canonical",
            policy_file="trial-000.md",
        )
    )
    assert workspace.required_baselines_complete()
    assert [row["policy_file"] for row in workspace.baseline_rows()[:2]] == [
        "NA",
        "NA",
    ]
    assert workspace.best_accepted()["candidate_id"] == "trial-000"

    workspace.append_result(
        result_row(
            record_type="candidate",
            candidate_id="candidate-001",
            move_type="local",
            status="discarded",
            primary_score=0.49,
        )
    )
    workspace.append_result(
        result_row(
            record_type="candidate",
            candidate_id="candidate-002",
            move_type="multi_axis",
            status="kept",
            primary_score=0.51,
            policy_file="candidate-002.md",
        )
    )
    workspace.append_result(
        result_row(
            record_type="candidate",
            candidate_id="candidate-003",
            move_type="structural",
            status="discarded",
            primary_score=0.50,
        )
    )
    assert workspace.best_accepted()["candidate_id"] == "candidate-002"
    assert workspace.candidate_count() == 3
    assert workspace.consecutive_failures() == 1


def test_workspace_writes_compact_results_and_detailed_ledger(tmp_path: Path) -> None:
    root = tmp_path / "compact"
    workspace = V3Workspace(root)
    workspace.initialize()

    metrics = root / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "corr_top20": 0.61234567,
                "corr_top50": 0.59876543,
                "corr_top100": 0.57654321,
                "mae": 0.07123456,
            }
        ),
        encoding="utf-8",
    )
    manifest = root / "runtime_manifest.json"
    manifest.write_text(
        json.dumps({"git_commit": "abcdef0123456789"}),
        encoding="utf-8",
    )

    workspace.append_result(
        result_row(
            record_type="candidate",
            candidate_id="candidate-001",
            trial_index=1,
            hypothesis_family_id="mechanism-first",
            status="kept",
            primary_score=0.563414993,
            metrics_path=metrics,
            runtime_manifest_path=manifest,
        )
    )

    with workspace.results_summary.open(encoding="utf-8", newline="") as handle:
        summary_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert tuple(summary_rows[0]) == SUMMARY_COLUMNS
    assert len(summary_rows) == 1
    assert summary_rows[0]["commit"] == "abcdef0"
    assert summary_rows[0]["primary_score"] == "0.563415"
    assert summary_rows[0]["corr_top20"] == "0.612346"
    assert summary_rows[0]["corr_top50"] == "0.598765"
    assert summary_rows[0]["corr_top100"] == "0.576543"
    assert summary_rows[0]["mae"] == "0.071235"
    assert summary_rows[0]["status"] == "keep"
    assert summary_rows[0]["description"] == "trial-1 mechanism first"
    assert tuple(workspace.rows()[0]) == RESULT_COLUMNS


def test_workspace_migrates_old_detailed_results_tsv(tmp_path: Path) -> None:
    root = tmp_path / "legacy"
    root.mkdir()
    legacy = root / "results.tsv"
    row = result_row(
        record_type="baseline", candidate_id="trial-000", status="accepted"
    )
    with legacy.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerow(row)

    workspace = V3Workspace(root)
    workspace.initialize()

    assert workspace.results_ledger.read_bytes() != b""
    assert workspace.rows()[0]["candidate_id"] == "trial-000"
    with workspace.results_summary.open(encoding="utf-8", newline="") as handle:
        summary_rows = list(csv.DictReader(handle, delimiter="\t"))
    assert tuple(summary_rows[0]) == SUMMARY_COLUMNS
    assert summary_rows[0]["status"] == "keep"
    assert (
        summary_rows[0]["description"]
        == "trial-000 canonical generated-policy baseline"
    )


def test_replicate_seed_is_part_of_description_cache_key(tmp_path: Path) -> None:
    policy = tmp_path / "policy.md"
    policy.write_text("Write one factual description.\n", encoding="utf-8")
    common = dict(
        condition="generated_policy",
        gene_list_path=None,
        metadata_path=None,
        metadata_sources=(),
        hgnc_metadata_path=None,
        description_policy_path=policy,
        description_output_path=tmp_path / "descriptions.jsonl",
        embedding_model_id="mock-model",
        embedding_output_path=tmp_path / "embeddings.feather",
        dataset_name="mock",
        data_dir=tmp_path / "raw",
        predictor_model="linear",
        n_folds=3,
        seed=0,
        output_run_dir=tmp_path / "run",
        mock_mode=True,
        embedding_mock_dim=12,
        leaderboard_path=tmp_path / "leaderboard.csv",
        generation_use_seed=True,
    )
    seed_zero = ExperimentConfig(**common, generation_replicate_seed=0)
    first = run_experiment(seed_zero)
    second = run_experiment(seed_zero)
    assert not first["summary"]["description_cache_hit"]
    assert second["summary"]["description_cache_hit"]

    seed_one = replace(seed_zero, generation_replicate_seed=1)
    third = run_experiment(seed_one)
    assert not third["summary"]["description_cache_hit"]
    meta = json.loads(
        (tmp_path / "descriptions.jsonl.meta.json").read_text(encoding="utf-8")
    )
    assert meta["input_hash"]
