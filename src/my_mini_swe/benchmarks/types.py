from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

BenchmarkStatus = Literal["completed", "failed", "skipped"]

BugsInPyStatus = Literal[
    "resolved",
    "not_reproducible",
    "environment_error",
    "test_timeout_initial",
    "test_timeout_after_patch",
    "agent_timeout",
    "agent_error",
    "syntax_error_patch",
    "wrong_patch",
    "skipped",
]


class BenchmarkTask(BaseModel):
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    gold_patch: str = ""
    test_patch: str = ""
    fail_to_pass: list[str] = Field(default_factory=list)
    pass_to_pass: list[str] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)


class BenchmarkResult(BaseModel):
    instance_id: str
    status: BenchmarkStatus
    exit_status: str = ""
    duration_seconds: float = 0.0
    model_calls: int = 0
    cost: float = 0.0
    tool_failures: int = 0
    patch_generated: bool = False
    patch_path: Path | None = None
    trajectory_path: Path | None = None
    result_path: Path | None = None
    error_type: str | None = None
    error_message: str | None = None
    resolved: bool = False
    # BugsInPy / detailed diagnostics
    resolve_status: BugsInPyStatus | None = None
    attempts: int = 0
    changed_files: list[str] = Field(default_factory=list)
    changed_lines: int = 0
    tests_modified: bool = False
    initial_test_passed: bool | None = None
    test_command: str = ""
    workdir: str = ""


class RunSummary(BaseModel):
    total_tasks: int
    completed_tasks: int
    submitted_tasks: int
    patch_generated_tasks: int
    empty_patch_tasks: int
    failed_tasks: int
    failure_type_counts: dict[str, int]
    avg_duration_seconds: float
    avg_model_calls: float
    avg_cost: float
    avg_tool_failures: float
    exit_status_counts: dict[str, int]
    runner_completion_rate: float
    submission_rate: float
    patch_generation_rate: float
    resolved_tasks: int = 0
    resolved_rate: float = 0.0
    local_observed_exit_status: dict[str, int]
    # BugsInPy / detailed breakdown
    not_reproducible: int = 0
    environment_error: int = 0
    test_timeout_initial: int = 0
    test_timeout_after_patch: int = 0
    agent_timeout: int = 0
    agent_error: int = 0
    syntax_error_patch: int = 0
    wrong_patch: int = 0
    avg_attempts: float = 0.0
    avg_runtime_sec: float = 0.0


def _average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def summarize_results(results: list[BenchmarkResult]) -> RunSummary:
    total = len(results)
    completed = sum(1 for r in results if r.status == "completed")
    submitted = sum(1 for r in results if r.exit_status == "Submitted")
    patch_generated = sum(1 for r in results if r.patch_generated)
    failed = sum(1 for r in results if r.status == "failed")
    resolved = sum(1 for r in results if r.resolved)
    failure_types = Counter(r.error_type for r in results if r.error_type)
    exit_statuses = Counter(r.exit_status for r in results)

    # Detailed breakdown from resolve_status
    resolve_status_counts = Counter(
        r.resolve_status for r in results if r.resolve_status
    )

    return RunSummary(
        total_tasks=total,
        completed_tasks=completed,
        submitted_tasks=submitted,
        patch_generated_tasks=patch_generated,
        empty_patch_tasks=total - patch_generated,
        failed_tasks=failed,
        failure_type_counts=dict(failure_types),
        avg_duration_seconds=_average([r.duration_seconds for r in results]),
        avg_model_calls=_average([r.model_calls for r in results]),
        avg_cost=_average([r.cost for r in results]),
        avg_tool_failures=_average([r.tool_failures for r in results]),
        exit_status_counts=dict(exit_statuses),
        runner_completion_rate=(completed / total) if total else 0.0,
        submission_rate=(submitted / total) if total else 0.0,
        patch_generation_rate=(patch_generated / total) if total else 0.0,
        resolved_tasks=resolved,
        resolved_rate=(resolved / total) if total else 0.0,
        local_observed_exit_status=dict(exit_statuses),
        not_reproducible=resolve_status_counts.get("not_reproducible", 0),
        environment_error=resolve_status_counts.get("environment_error", 0),
        test_timeout_initial=resolve_status_counts.get("test_timeout_initial", 0),
        test_timeout_after_patch=resolve_status_counts.get("test_timeout_after_patch", 0),
        agent_timeout=resolve_status_counts.get("agent_timeout", 0),
        agent_error=resolve_status_counts.get("agent_error", 0),
        syntax_error_patch=resolve_status_counts.get("syntax_error_patch", 0),
        wrong_patch=resolve_status_counts.get("wrong_patch", 0),
        avg_attempts=_average([float(r.attempts) for r in results]),
        avg_runtime_sec=_average([r.duration_seconds for r in results]),
    )
