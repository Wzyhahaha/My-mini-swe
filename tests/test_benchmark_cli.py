from typer.testing import CliRunner

from my_mini_swe.benchmarks.types import BenchmarkResult, BenchmarkTask
from my_mini_swe.run.benchmark import app


def make_task():
    return BenchmarkTask(
        instance_id="django__django-10097",
        repo="django/django",
        base_commit="abc123",
        problem_statement="Fix it.",
    )


def test_swebench_cli_runs_lite_limit(monkeypatch, tmp_path):
    calls = {}

    def fake_load_tasks(*, split, instance_id=None, limit=None):
        calls["load"] = {"split": split, "instance_id": instance_id, "limit": limit}
        return [make_task()]

    class FakeRunner:
        def __init__(self, **kwargs):
            calls["runner_kwargs"] = kwargs

        def run_tasks(self, tasks):
            calls["tasks"] = tasks
            return [
                BenchmarkResult(
                    instance_id=tasks[0].instance_id,
                    status="completed",
                    exit_status="Submitted",
                    patch_generated=True,
                )
            ]

    monkeypatch.setattr("my_mini_swe.run.benchmark.load_swebench_tasks", fake_load_tasks)
    monkeypatch.setattr("my_mini_swe.run.benchmark.BenchmarkRunner", FakeRunner)

    result = CliRunner().invoke(
        app,
        [
            "swebench",
            "--split",
            "lite",
            "--limit",
            "1",
            "--model",
            "fake-model",
            "--work-dir",
            str(tmp_path / ".bench"),
            "--run-id",
            "run-1",
        ],
    )

    assert result.exit_code == 0
    assert calls["load"] == {"split": "lite", "instance_id": None, "limit": 1}
    assert calls["runner_kwargs"]["model_name"] == "fake-model"
    assert calls["runner_kwargs"]["run_id"] == "run-1"
    assert calls["runner_kwargs"]["timeout_seconds"] == 1800
    assert calls["tasks"][0].instance_id == "django__django-10097"
    assert "completed=1" in result.stdout


def test_swebench_cli_rejects_too_many_tasks_without_explicit_limit(tmp_path):
    result = CliRunner().invoke(
        app,
        [
            "swebench",
            "--split",
            "verified",
            "--work-dir",
            str(tmp_path / ".bench"),
            "--max-tasks-per-run",
            "10",
        ],
    )

    assert result.exit_code != 0
    assert "Use --limit or --instance-id" in result.stdout
