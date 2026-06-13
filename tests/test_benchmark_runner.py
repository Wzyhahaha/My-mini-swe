import json
from pathlib import Path

from my_mini_swe.benchmarks.repo_manager import RepoError
from my_mini_swe.benchmarks.runner import BenchmarkRunner
from my_mini_swe.benchmarks.types import BenchmarkTask


class FakeRepoManager:
    def __init__(self, repo_dir: Path, fail_instance_id: str | None = None):
        self.repo_dir = repo_dir
        self.fail_instance_id = fail_instance_id

    def prepare_repo(self, task, *, fresh=False):
        if task.instance_id == self.fail_instance_id:
            raise RepoError("clone failed")
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        return self.repo_dir

    def export_diff(self, repo_dir, patch_path):
        patch_text = "diff --git a/app.py b/app.py\n+value = 2\n"
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        patch_path.write_text(patch_text, encoding="utf-8")
        return patch_text


class FakeAgent:
    def __init__(self, output_path):
        self.output_path = output_path
        self.cost = 0.25
        self.n_calls = 2
        self.messages = [
            {"role": "assistant", "extra": {"exit_status": "Submitted"}},
            {"role": "exit", "extra": {"exit_status": "Submitted", "submission": "done"}},
        ]

    def run(self, task):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(json.dumps({"messages": self.messages}), encoding="utf-8")
        return {"exit_status": "Submitted", "submission": "done"}


def make_task(instance_id="one"):
    return BenchmarkTask(
        instance_id=instance_id,
        repo="owner/project",
        base_commit="abc123",
        problem_statement="Fix the issue.",
    )


def test_runner_writes_task_result_patch_trajectory_and_summary(tmp_path):
    repo_dir = tmp_path / "repo"

    def agent_factory(repo_dir, output_path, model_name, timeout_seconds):
        assert model_name == "fake-model"
        assert timeout_seconds == 60
        return FakeAgent(output_path)

    runner = BenchmarkRunner(
        work_dir=tmp_path / ".bench",
        run_id="run-1",
        repo_manager=FakeRepoManager(repo_dir),
        agent_factory=agent_factory,
        model_name="fake-model",
        timeout_seconds=60,
    )

    results = runner.run_tasks([make_task()])

    task_dir = tmp_path / ".bench" / "runs" / "run-1" / "one"
    assert results[0].status == "completed"
    assert results[0].exit_status == "Submitted"
    assert results[0].patch_generated is True
    assert (task_dir / "task.json").exists()
    assert (task_dir / "result.json").exists()
    assert (task_dir / "trajectory.json").exists()
    assert (task_dir / "patch.diff").exists()
    assert (tmp_path / ".bench" / "runs" / "run-1" / "summary.jsonl").exists()
    summary = json.loads((tmp_path / ".bench" / "runs" / "run-1" / "summary.json").read_text(encoding="utf-8"))
    assert summary["total_tasks"] == 1
    assert summary["submitted_tasks"] == 1
    assert "resolved_rate" not in summary


def test_runner_records_repo_failure_and_continues(tmp_path):
    repo_dir = tmp_path / "repo"
    runner = BenchmarkRunner(
        work_dir=tmp_path / ".bench",
        run_id="run-1",
        repo_manager=FakeRepoManager(repo_dir, fail_instance_id="bad"),
        agent_factory=lambda repo_dir, output_path, model_name, timeout_seconds: FakeAgent(output_path),
        model_name="fake-model",
        timeout_seconds=60,
    )

    results = runner.run_tasks([make_task("bad"), make_task("good")])

    assert [result.instance_id for result in results] == ["bad", "good"]
    assert results[0].status == "failed"
    assert results[0].error_type == "repo_error"
    assert results[1].status == "completed"
    summary_lines = (tmp_path / ".bench" / "runs" / "run-1" / "summary.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(summary_lines) == 2
