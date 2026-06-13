import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer

from my_mini_swe.agents.default import DefaultAgent
from my_mini_swe.benchmarks.repo_manager import RepoError, RepoManager
from my_mini_swe.benchmarks.types import BenchmarkResult, BenchmarkTask, summarize_results
from my_mini_swe.config import get_config_from_spec
from my_mini_swe.environments.local import LocalEnvironment
from my_mini_swe.models.litellm_model import LitellmModel

AgentFactory = Callable[[Path, Path, str, int], Any]


def default_agent_factory(repo_dir: Path, output_path: Path, model_name: str, timeout_seconds: int) -> DefaultAgent:
    config = get_config_from_spec("default")
    agent_config = dict(config["agent"])
    agent_config["output_path"] = output_path
    agent_config["wall_time_limit_seconds"] = timeout_seconds
    return DefaultAgent(
        LitellmModel(model_name=model_name),
        LocalEnvironment(cwd=str(repo_dir), **config.get("environment", {})),
        **agent_config,
    )


class BenchmarkRunner:
    def __init__(
        self,
        *,
        work_dir: Path,
        run_id: str,
        repo_manager: RepoManager,
        agent_factory: AgentFactory = default_agent_factory,
        model_name: str,
        timeout_seconds: int,
        fresh: bool = False,
        rerun: bool = False,
    ):
        self.work_dir = Path(work_dir)
        self.run_id = run_id
        self.repo_manager = repo_manager
        self.agent_factory = agent_factory
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.fresh = fresh
        self.rerun = rerun

    @property
    def run_dir(self) -> Path:
        return self.work_dir / "runs" / self.run_id

    def run_tasks(self, tasks: list[BenchmarkTask]) -> list[BenchmarkResult]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        summary_jsonl = self.run_dir / "summary.jsonl"
        if self.rerun and summary_jsonl.exists():
            summary_jsonl.unlink()

        results: list[BenchmarkResult] = []
        for i, task in enumerate(tasks):
            typer.echo(f"Running task {i+1}/{len(tasks)}: {task.instance_id}")
            result = self.run_task(task)
            results.append(result)
            self._append_jsonl(summary_jsonl, result.model_dump(mode="json"))

        summary = summarize_results(results)
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return results

    def run_task(self, task: BenchmarkTask) -> BenchmarkResult:
        task_dir = self.run_dir / task.instance_id
        task_dir.mkdir(parents=True, exist_ok=True)
        task_path = task_dir / "task.json"
        result_path = task_dir / "result.json"
        trajectory_path = task_dir / "trajectory.json"
        patch_path = task_dir / "patch.diff"

        task_path.write_text(json.dumps(task.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")

        if result_path.exists() and not self.rerun:
            existing = BenchmarkResult.model_validate_json(result_path.read_text(encoding="utf-8"))
            return existing

        started_at = time.time()
        try:
            typer.echo(f"  Cloning repo {task.repo} @ {task.base_commit[:8]}...")
            repo_dir = self.repo_manager.prepare_repo(task, fresh=self.fresh)
            typer.echo(f"  Repo ready. Starting agent...")
            agent = self.agent_factory(repo_dir, trajectory_path, self.model_name, self.timeout_seconds)
            run_extra = agent.run(task=self._format_agent_task(task))
            exit_status = str(run_extra.get("exit_status") or self._last_exit_status(agent))

            if exit_status in ("TimeExceeded", "LimitsExceeded"):
                result = BenchmarkResult(
                    instance_id=task.instance_id,
                    status="failed",
                    exit_status=exit_status,
                    duration_seconds=time.time() - started_at,
                    model_calls=int(getattr(agent, "n_calls", 0)),
                    cost=float(getattr(agent, "cost", 0.0)),
                    tool_failures=self._count_tool_failures(agent),
                    patch_path=patch_path,
                    trajectory_path=trajectory_path,
                    result_path=result_path,
                    error_type="timeout",
                    error_message=f"Agent exceeded time limit: {exit_status}",
                )
            else:
                try:
                    patch_text = self.repo_manager.export_diff(repo_dir, patch_path)
                except (RepoError, Exception) as e:
                    result = self._failed_result(task, started_at, "patch_error", e)
                else:
                    resolved = False
                    if patch_text.strip():
                        resolved = self._evaluate(task, repo_dir, patch_path)
                        typer.echo(f"  Resolved: {resolved}")
                    result = BenchmarkResult(
                        instance_id=task.instance_id,
                        status="completed",
                        exit_status=exit_status,
                        duration_seconds=time.time() - started_at,
                        model_calls=int(getattr(agent, "n_calls", 0)),
                        cost=float(getattr(agent, "cost", 0.0)),
                        tool_failures=self._count_tool_failures(agent),
                        patch_generated=bool(patch_text.strip()),
                        patch_path=patch_path,
                        trajectory_path=trajectory_path,
                        result_path=result_path,
                        resolved=resolved,
                    )
        except RepoError as e:
            result = self._failed_result(task, started_at, "repo_error", e)
        except TimeoutError as e:
            result = self._failed_result(task, started_at, "timeout", e)
        except Exception as e:
            result = self._failed_result(task, started_at, "agent_error", e)

        result_path.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return result

    def _format_agent_task(self, task: BenchmarkTask) -> str:
        return (
            f"SWE-bench instance: {task.instance_id}\n"
            f"Repository: {task.repo}\n"
            f"Base commit: {task.base_commit}\n\n"
            f"{task.problem_statement}"
        )

    def _failed_result(
        self,
        task: BenchmarkTask,
        started_at: float,
        error_type: str,
        error: Exception,
    ) -> BenchmarkResult:
        task_dir = self.run_dir / task.instance_id
        return BenchmarkResult(
            instance_id=task.instance_id,
            status="failed",
            duration_seconds=time.time() - started_at,
            patch_path=task_dir / "patch.diff",
            trajectory_path=task_dir / "trajectory.json",
            result_path=task_dir / "result.json",
            error_type=error_type,
            error_message=str(error),
        )

    def _last_exit_status(self, agent: Any) -> str:
        messages = getattr(agent, "messages", [])
        if not messages:
            return ""
        return str(messages[-1].get("extra", {}).get("exit_status", ""))

    def _count_tool_failures(self, agent: Any) -> int:
        count = 0
        for message in getattr(agent, "messages", []):
            extra = message.get("extra", {})
            if "returncode" in extra and extra.get("returncode") not in (0, None):
                count += 1
        return count

    def _evaluate(self, task: BenchmarkTask, repo_dir: Path, patch_path: Path) -> bool:
        try:
            typer.echo(f"  Evaluating: resetting repo...")
            self.repo_manager.reset_repo(repo_dir, task.base_commit)

            typer.echo(f"  Installing repo...")
            self.repo_manager.install_repo(repo_dir)

            typer.echo(f"  Applying agent patch...")
            self.repo_manager.apply_patch(repo_dir, patch_path.read_text(encoding="utf-8"))

            typer.echo(f"  Applying test patch...")
            self.repo_manager.apply_patch(repo_dir, task.test_patch)

            if task.fail_to_pass:
                typer.echo(f"  Running fail_to_pass ({len(task.fail_to_pass)} tests)...")
                passed, output = self.repo_manager.run_tests(repo_dir, task.fail_to_pass)
                if not passed:
                    typer.echo(f"  FAIL: fail_to_pass tests did not all pass")
                    return False

            if task.pass_to_pass:
                typer.echo(f"  Running pass_to_pass ({len(task.pass_to_pass)} tests)...")
                passed, output = self.repo_manager.run_tests(repo_dir, task.pass_to_pass)
                if not passed:
                    typer.echo(f"  FAIL: pass_to_pass regression detected")
                    return False

            return True
        except Exception as e:
            typer.echo(f"  Eval error: {e}")
            return False

    def _append_jsonl(self, path: Path, data: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
