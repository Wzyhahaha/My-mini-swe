from pathlib import Path

from my_mini_swe.benchmarks.types import BenchmarkResult, BenchmarkTask, RunSummary, summarize_results


def test_benchmark_task_serializes_required_fields():
    task = BenchmarkTask(
        instance_id="django__django-10097",
        repo="django/django",
        base_commit="abc123",
        problem_statement="Fix the failing behavior.",
        gold_patch="diff --git a/a.py b/a.py",
        test_patch="diff --git a/tests.py b/tests.py",
        fail_to_pass=["tests.test_bug"],
        pass_to_pass=["tests.test_existing"],
        raw={"instance_id": "django__django-10097"},
    )

    data = task.model_dump(mode="json")

    assert data["instance_id"] == "django__django-10097"
    assert data["repo"] == "django/django"
    assert data["fail_to_pass"] == ["tests.test_bug"]
    assert data["raw"]["instance_id"] == "django__django-10097"


def test_benchmark_result_serializes_paths_as_strings():
    result = BenchmarkResult(
        instance_id="django__django-10097",
        status="completed",
        exit_status="Submitted",
        duration_seconds=12.5,
        model_calls=3,
        cost=0.14,
        tool_failures=1,
        patch_path=Path(".bench/runs/run/django__django-10097/patch.diff"),
        trajectory_path=Path(".bench/runs/run/django__django-10097/trajectory.json"),
        result_path=Path(".bench/runs/run/django__django-10097/result.json"),
    )

    data = result.model_dump(mode="json")

    assert data["patch_path"].endswith("patch.diff")
    assert data["trajectory_path"].endswith("trajectory.json")
    assert data["error_type"] is None
    assert data["error_message"] is None


def test_summarize_results_counts_rates_and_averages():
    results = [
        BenchmarkResult(
            instance_id="one",
            status="completed",
            exit_status="Submitted",
            duration_seconds=10.0,
            model_calls=2,
            cost=0.5,
            tool_failures=0,
            patch_generated=True,
        ),
        BenchmarkResult(
            instance_id="two",
            status="failed",
            exit_status="",
            duration_seconds=30.0,
            model_calls=4,
            cost=1.5,
            tool_failures=2,
            patch_generated=False,
            error_type="repo_error",
            error_message="dirty repo",
        ),
    ]

    summary = summarize_results(results)

    assert isinstance(summary, RunSummary)
    assert summary.total_tasks == 2
    assert summary.completed_tasks == 1
    assert summary.submitted_tasks == 1
    assert summary.patch_generated_tasks == 1
    assert summary.empty_patch_tasks == 1
    assert summary.failed_tasks == 1
    assert summary.failure_type_counts == {"repo_error": 1}
    assert summary.exit_status_counts == {"Submitted": 1, "": 1}
    assert summary.avg_duration_seconds == 20.0
    assert summary.avg_model_calls == 3.0
    assert summary.avg_cost == 1.0
    assert summary.avg_tool_failures == 1.0
    assert summary.runner_completion_rate == 0.5
    assert summary.submission_rate == 0.5
    assert summary.patch_generation_rate == 0.5
