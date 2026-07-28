"""Snapshot-based state and decisions for the simple AutoResearch loop."""

from __future__ import annotations

import csv
import fcntl
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .reproducibility import file_hash

CANDIDATE_BUDGET = 20
REQUIRED_BASELINE_IDS = (
    "baseline-gene-name-only",
    "baseline-gene-name-ncbi-hgnc",
    "trial-000",
)
MOVE_TYPES = {"local", "multi_axis", "structural"}
RESULT_COLUMNS = (
    "record_type",
    "candidate_id",
    "trial_index",
    "parent_candidate_id",
    "move_type",
    "hypothesis_family_id",
    "formulation_id",
    "baseline_config",
    "policy_hash",
    "policy_file",
    "plan_path",
    "outcome_path",
    "status",
    "primary_score",
    "parent_score",
    "delta",
    "intended_change_occurred",
    "consecutive_failures",
    "description_path",
    "description_hash",
    "embedding_path",
    "embedding_hash",
    "run_id",
    "run_summary_path",
    "metrics_path",
    "score_path",
    "cache_info_path",
    "runtime_manifest_path",
    "runtime_manifest_hash",
    "condition_hash",
    "cache_info",
    "diagnostics_path",
)
SUMMARY_COLUMNS = (
    "commit",
    "primary_score",
    "corr_top20",
    "corr_top50",
    "corr_top100",
    "mae",
    "status",
    "description",
)


@dataclass(frozen=True)
class CandidatePlan:
    candidate_id: str
    move_type: str
    current_best_parent_snapshot: str
    coherent_hypothesis: str
    representation_dimensions: tuple[str, ...]
    intended_description_effect: str
    main_risk: str
    hypothesis_family_id: str
    formulation_id: str

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CandidatePlan":
        required = (
            "candidate_id",
            "move_type",
            "current_best_parent_snapshot",
            "coherent_hypothesis",
            "representation_dimensions",
            "intended_description_effect",
            "main_risk",
            "hypothesis_family_id",
            "formulation_id",
        )
        missing = [key for key in required if value.get(key) in (None, "", [])]
        if missing:
            raise ValueError("Candidate plan is missing: " + ", ".join(missing))
        move_type = str(value["move_type"])
        if move_type not in MOVE_TYPES:
            raise ValueError(
                f"Unsupported move_type {move_type!r}; use local, multi_axis, or structural"
            )
        dimensions = _string_tuple(
            value["representation_dimensions"], "representation_dimensions"
        )
        if move_type == "local" and len(dimensions) != 1:
            raise ValueError(
                "A local candidate must change exactly one representation dimension"
            )
        if move_type == "multi_axis" and not 2 <= len(dimensions) <= 3:
            raise ValueError(
                "A multi_axis candidate must change two or three related dimensions"
            )
        return cls(
            candidate_id=str(value["candidate_id"]),
            move_type=move_type,
            current_best_parent_snapshot=str(value["current_best_parent_snapshot"]),
            coherent_hypothesis=str(value["coherent_hypothesis"]),
            representation_dimensions=dimensions,
            intended_description_effect=str(value["intended_description_effect"]),
            main_risk=str(value["main_risk"]),
            hypothesis_family_id=str(value["hypothesis_family_id"]),
            formulation_id=str(value["formulation_id"]),
        )


@dataclass(frozen=True)
class ProposalDirective:
    trial_index: int
    required_move_type: str | None
    reason: str

    @property
    def allowed_move_types(self) -> tuple[str, ...]:
        if self.required_move_type is not None:
            return (self.required_move_type,)
        return ("local", "multi_axis", "structural")


@dataclass(frozen=True)
class ScoreDecision:
    status: str
    candidate_score: float
    parent_score: float
    delta: float


def decide_candidate(candidate_score: float, parent_score: float) -> ScoreDecision:
    """Keep a candidate if and only if validation primary_score strictly improves."""

    if not _finite(candidate_score) or not _finite(parent_score):
        raise ValueError("Candidate and parent scores must be finite")
    delta = float(candidate_score) - float(parent_score)
    return ScoreDecision(
        status="kept" if delta > 0 else "discarded",
        candidate_score=float(candidate_score),
        parent_score=float(parent_score),
        delta=delta,
    )


def proposal_directive(
    *,
    trial_index: int,
    prior_move_types: Sequence[str],
    consecutive_failures: int,
    candidate_budget: int = CANDIDATE_BUDGET,
) -> ProposalDirective:
    """Return the move required before the next expensive candidate evaluation."""

    if candidate_budget < 3:
        raise ValueError("candidate_budget must be at least 3")
    if not 1 <= trial_index <= candidate_budget:
        raise ValueError(f"trial_index must be between 1 and {candidate_budget}")
    if consecutive_failures < 0:
        raise ValueError("consecutive_failures must be non-negative")
    invalid = set(prior_move_types) - MOVE_TYPES
    if invalid:
        raise ValueError(f"Unsupported prior move types: {sorted(invalid)}")

    # Reserve early deadlines before failure-triggered rules can conflict with them.
    if trial_index == 2 and "multi_axis" not in prior_move_types:
        return ProposalDirective(
            trial_index,
            "multi_axis",
            "early_diversity_deadline: include a coordinated perturbation by trial 2",
        )
    if trial_index == 3 and "structural" not in prior_move_types:
        return ProposalDirective(
            trial_index,
            "structural",
            "early_diversity_deadline: include a structural rewrite by trial 3",
        )
    if consecutive_failures >= 5:
        return ProposalDirective(
            trial_index,
            "structural",
            "five_or_more_consecutive_failures_require_a_structural_rewrite",
        )
    if consecutive_failures >= 3:
        return ProposalDirective(
            trial_index,
            "multi_axis",
            "three_or_more_consecutive_failures_require_a_multi_axis_perturbation",
        )
    return ProposalDirective(trial_index, None, "free_choice")


def validate_candidate_plan(
    plan: CandidatePlan,
    *,
    trial_index: int,
    prior_rows: Sequence[Mapping[str, str]],
    consecutive_failures: int,
    candidate_budget: int = CANDIDATE_BUDGET,
) -> ProposalDirective:
    directive = proposal_directive(
        trial_index=trial_index,
        prior_move_types=[
            row.get("move_type", "")
            for row in prior_rows
            if row.get("record_type") == "candidate"
        ],
        consecutive_failures=consecutive_failures,
        candidate_budget=candidate_budget,
    )
    if (
        directive.required_move_type is not None
        and plan.move_type != directive.required_move_type
    ):
        raise ValueError(
            f"Trial {trial_index} requires move_type "
            f"{directive.required_move_type!r}: {directive.reason}"
        )

    if any(row.get("candidate_id") == plan.candidate_id for row in prior_rows):
        raise ValueError(f"Candidate ID already exists: {plan.candidate_id}")

    family = plan.hypothesis_family_id
    if family:
        failed_formulations = [
            row
            for row in prior_rows
            if row.get("record_type") == "candidate"
            and row.get("hypothesis_family_id") == family
            and row.get("status") == "discarded"
        ]
        if len(failed_formulations) >= 2:
            raise ValueError(
                f"Hypothesis family {family!r} already has two failed formulations"
            )
        if plan.formulation_id and any(
            row.get("hypothesis_family_id") == family
            and row.get("formulation_id") == plan.formulation_id
            for row in prior_rows
        ):
            raise ValueError(
                f"Formulation {plan.formulation_id!r} already exists in family {family!r}"
            )
    return directive


class V3Workspace:
    """One active policy, an authoritative ledger, and a compact result view."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.results_ledger = self.root / "results_detailed.tsv"
        self.results_summary = self.root / "results.tsv"
        self.active_policy = self.root / "active_policy.md"

    def initialize(self) -> None:
        for name in (
            "policies",
            "iterations",
            "generated",
            "embeddings",
            "diagnostics",
            "manifests",
            "cache",
            "runs",
        ):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self._migrate_legacy_detailed_ledger()
        _ensure_ledger(self.results_ledger, RESULT_COLUMNS)
        self.refresh_results_summary()

    def _migrate_legacy_detailed_ledger(self) -> None:
        if self.results_ledger.exists() or not self.results_summary.exists():
            return
        columns = _read_tsv_columns(self.results_summary)
        if columns == RESULT_COLUMNS:
            _atomic_copy(self.results_summary, self.results_ledger)
            return
        if columns == SUMMARY_COLUMNS:
            raise ValueError(
                f"{self.results_summary} exists without the authoritative "
                f"{self.results_ledger.name} ledger"
            )
        raise ValueError(f"{self.results_summary} has unexpected columns")

    def archive_policy(self, source: str | Path, candidate_id: str) -> tuple[Path, str]:
        content = Path(source).read_bytes()
        if not content.strip():
            raise ValueError("Policy snapshot must not be empty")
        destination = self.root / "policies" / f"{candidate_id}.md"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        return destination, file_hash(destination)

    def initialize_active_policy(self, accepted_snapshot: str | Path) -> Path:
        snapshot = Path(accepted_snapshot)
        if self.active_policy.exists():
            if file_hash(self.active_policy) != file_hash(snapshot):
                raise ValueError(
                    "Existing active policy differs from the configured initial snapshot"
                )
            return self.active_policy
        self.active_policy.parent.mkdir(parents=True, exist_ok=True)
        _atomic_copy(snapshot, self.active_policy)
        return self.active_policy

    def restore_active_policy(
        self,
        accepted_snapshot: str | Path,
        *,
        expected_hash: str,
    ) -> Path:
        snapshot = Path(accepted_snapshot)
        if file_hash(snapshot) != expected_hash:
            raise ValueError("Accepted snapshot hash does not match the ledger")
        self.active_policy.parent.mkdir(parents=True, exist_ok=True)
        _atomic_copy(snapshot, self.active_policy)
        if file_hash(self.active_policy) != expected_hash:
            raise RuntimeError("Restored active policy hash mismatch")
        return self.active_policy

    def append_result(self, row: Mapping[str, Any]) -> None:
        _append_tsv(self.results_ledger, RESULT_COLUMNS, row)
        self.refresh_results_summary()

    def refresh_results_summary(self) -> None:
        rows = self.rows()
        _atomic_write_tsv(
            self.results_summary,
            SUMMARY_COLUMNS,
            [_summary_result_row(row) for row in rows],
        )

    def rows(self) -> list[dict[str, str]]:
        if not self.results_ledger.exists():
            return []
        with self.results_ledger.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter="	"))

    def candidate_rows(self) -> list[dict[str, str]]:
        return [row for row in self.rows() if row.get("record_type") == "candidate"]

    def baseline_rows(self) -> list[dict[str, str]]:
        return [row for row in self.rows() if row.get("record_type") == "baseline"]

    def required_baselines_complete(self) -> bool:
        rows = self.baseline_rows()
        by_id = {row.get("candidate_id"): row for row in rows}
        return len(rows) == len(REQUIRED_BASELINE_IDS) and all(
            candidate_id in by_id
            and by_id[candidate_id].get("status") in {"baseline", "accepted"}
            for candidate_id in REQUIRED_BASELINE_IDS
        )

    def candidate_count(self) -> int:
        return len(self.candidate_rows())

    def best_accepted(self) -> dict[str, str] | None:
        accepted = [
            row for row in self.rows() if row.get("status") in {"accepted", "kept"}
        ]
        return accepted[-1] if accepted else None

    def consecutive_failures(self) -> int:
        count = 0
        for row in reversed(self.candidate_rows()):
            status = row.get("status")
            if status == "kept":
                break
            if status == "discarded":
                count += 1
        return count


def read_compatible_results(path: str | Path) -> list[dict[str, str]]:
    """Read simple-v3 and historical comma/tab-separated result files."""

    input_path = Path(path)
    if not input_path.exists():
        return []
    lines = input_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return []
    delimiter = "	" if "	" in lines[0] else ","
    with input_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter=delimiter))
    for row in rows:
        legacy = row.get("status")
        if legacy in {"keep", "accepted"}:
            row["normalized_status"] = "kept"
        elif legacy in {"discard", "rejected"}:
            row["normalized_status"] = "discarded"
        elif legacy in {"crash", "crashed"}:
            row["normalized_status"] = "crashed"
        else:
            row["normalized_status"] = legacy or "unknown"
    return rows


def result_row(**values: Any) -> dict[str, Any]:
    return {column: values.get(column, "") for column in RESULT_COLUMNS}


def _ensure_ledger(path: Path, columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)

        first = handle.readline().rstrip("\r\n")
        expected = "\t".join(columns)
        if first and first != expected:
            raise ValueError(f"{path} has unexpected columns")
        if not first:
            handle.seek(0, os.SEEK_END)
            handle.write(expected + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _summary_result_row(row: Mapping[str, str]) -> dict[str, str]:
    metrics = _read_json_mapping(row.get("metrics_path", ""))
    manifest = _read_json_mapping(row.get("runtime_manifest_path", ""))
    commit = str(manifest.get("git_commit") or "NA")
    if commit != "NA":
        commit = commit[:7]

    status = {
        "accepted": "keep",
        "baseline": "keep",
        "kept": "keep",
        "discarded": "discard",
        "crashed": "crash",
    }.get(row.get("status", ""), row.get("status", "") or "NA")

    candidate_id = row.get("candidate_id", "")
    descriptions = {
        "baseline-gene-name-only": "baseline-1 gene name only",
        "baseline-gene-name-ncbi-hgnc": (
            "baseline-2 gene name plus NCBI/HGNC metadata"
        ),
        "trial-000": "trial-000 canonical generated-policy baseline",
    }
    description = descriptions.get(candidate_id)
    if description is None:
        trial_index = row.get("trial_index", "")
        family = row.get("hypothesis_family_id", "").replace("_", " ").replace("-", " ")
        description = f"trial-{trial_index} {family}".strip()

    return {
        "commit": commit,
        "primary_score": _format_summary_metric(row.get("primary_score")),
        "corr_top20": _format_summary_metric(metrics.get("corr_top20")),
        "corr_top50": _format_summary_metric(metrics.get("corr_top50")),
        "corr_top100": _format_summary_metric(metrics.get("corr_top100")),
        "mae": _format_summary_metric(metrics.get("mae")),
        "status": status,
        "description": description,
    }


def _read_json_mapping(path: str) -> Mapping[str, Any]:
    if not path or path == "NA":
        return {}
    input_path = Path(path)
    if not input_path.is_file():
        return {}
    value = json.loads(input_path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def _format_summary_metric(value: Any) -> str:
    if value in (None, "", "NA"):
        return "NA"
    return f"{float(value):.6f}"


def _read_tsv_columns(path: Path) -> tuple[str, ...]:
    with path.open(encoding="utf-8", newline="") as handle:
        first = handle.readline().rstrip("\r\n")
    return tuple(first.split("\t")) if first else ()


def _append_tsv(path: Path, columns: Sequence[str], row: Mapping[str, Any]) -> None:
    _ensure_ledger(path, columns)
    extras = set(row) - set(columns)
    if extras:
        raise ValueError(f"Unexpected ledger columns: {sorted(extras)}")
    with path.open("a+", encoding="utf-8", newline="") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0, os.SEEK_END)
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writerow({key: _tsv_value(row.get(key)) for key in columns})
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _atomic_write_tsv(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            delimiter="\t",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _tsv_value(row.get(key)) for key in columns})
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _atomic_copy(source: Path, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    with source.open("rb") as input_handle, temporary.open("wb") as output_handle:
        shutil.copyfileobj(input_handle, output_handle)
        output_handle.flush()
        os.fsync(output_handle.fileno())
    os.replace(temporary, destination)


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a list")
    values = tuple(str(item).strip() for item in value if str(item).strip())
    if not values:
        raise ValueError(f"{field} must not be empty")
    return values


def _finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def _tsv_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)
