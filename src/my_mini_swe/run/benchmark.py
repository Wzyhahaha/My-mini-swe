import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import typer

from my_mini_swe.benchmarks.bugsinpy import load_bugsinpy_tasks
from my_mini_swe.benchmarks.bugsinpy_runner import BugsInPyRunner
from my_mini_swe.benchmarks.quixbugs import QuixBugsWorkspace, load_quixbugs_tasks
from my_mini_swe.benchmarks.repo_manager import RepoManager
from my_mini_swe.benchmarks.runner import BenchmarkRunner, default_agent_factory
from my_mini_swe.benchmarks.swebench import load_swebench_tasks
from my_mini_swe.benchmarks.types import BenchmarkResult, summarize_results

app = typer.Typer()


@app.callback()
def callback():
    pass


def _default_run_id(split: str) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    return f"{timestamp}-swebench-{split}"


@app.command()
def swebench(
    split: str = typer.Option("lite", "--split", help="SWE-bench split: lite or verified."),
    limit: int | None = typer.Option(None, "--limit", help="Maximum number of tasks to run."),
    instance_id: str | None = typer.Option(None, "--instance-id", help="Run one SWE-bench instance."),
    model: str = typer.Option("deepseek/deepseek-v4-flash", "--model", help="Model name with provider prefix."),
    work_dir: Path = typer.Option(Path(".bench"), "--work-dir", help="Benchmark work directory."),
    run_id: str | None = typer.Option(None, "--run-id", help="Run id. Defaults to timestamp."),
    timeout_seconds: int = typer.Option(1800, "--timeout-seconds", help="Per-task wall time limit."),
    fresh: bool = typer.Option(False, "--fresh", help="Recreate existing task repositories."),
    rerun: bool = typer.Option(False, "--rerun", help="Run tasks even when result.json exists."),
    max_tasks_per_run: int = typer.Option(20, "--max-tasks-per-run", help="Safety cap for one benchmark run."),
    parallel: int = typer.Option(1, "--parallel", "-p", help="Number of tasks to run in parallel."),
):
    if limit is None and instance_id is None:
        typer.echo("Use --limit or --instance-id to avoid accidentally running a large benchmark.")
        raise typer.Exit(code=2)
    if limit is not None and limit > max_tasks_per_run:
        typer.echo(f"--limit {limit} exceeds --max-tasks-per-run {max_tasks_per_run}.")
        raise typer.Exit(code=2)

    typer.echo(f"Loading SWE-bench/{split} dataset...")
    tasks = load_swebench_tasks(split=split, instance_id=instance_id, limit=limit)
    typer.echo(f"Loaded {len(tasks)} task(s).")
    effective_run_id = run_id or _default_run_id(split)
    typer.echo(f"Run ID: {effective_run_id}, Parallel: {parallel}")

    # Each worker gets its own RepoManager and Runner to avoid thread-safety issues
    def _run_one(task):
        repo_manager = RepoManager(work_dir=work_dir)
        runner = BenchmarkRunner(
            work_dir=work_dir,
            run_id=effective_run_id,
            repo_manager=repo_manager,
            model_name=model,
            timeout_seconds=timeout_seconds,
            fresh=fresh,
            rerun=rerun,
        )
        return runner.run_task(task)

    if parallel <= 1:
        repo_manager = RepoManager(work_dir=work_dir)
        runner = BenchmarkRunner(
            work_dir=work_dir,
            run_id=effective_run_id,
            repo_manager=repo_manager,
            model_name=model,
            timeout_seconds=timeout_seconds,
            fresh=fresh,
            rerun=rerun,
        )
        results = runner.run_tasks(tasks)
    else:
        results = []
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = {executor.submit(_run_one, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    typer.echo(f"  [{task.instance_id}] worker error: {e}")
                else:
                    results.append(result)
                    typer.echo(
                        f"  [{task.instance_id}] status={result.status} "
                        f"exit={result.exit_status or 'N/A'} calls={result.model_calls}"
                    )

        # Re-sort and write summary
        results = sorted(results, key=lambda r: tasks.index(
            next(t for t in tasks if t.instance_id == r.instance_id)
        )) if results else results
        _write_summary(effective_run_id, work_dir, results)

    completed = sum(1 for result in results if result.status == "completed")
    failed = sum(1 for result in results if result.status == "failed")
    submitted = sum(1 for result in results if result.exit_status == "Submitted")
    typer.echo(
        f"run_id={effective_run_id} total={len(results)} completed={completed} failed={failed} submitted={submitted}"
    )


def _write_summary(run_id: str, work_dir: Path, results):
    from my_mini_swe.benchmarks.types import summarize_results
    import json

    summary = summarize_results(results)
    run_dir = work_dir / "runs" / run_id
    (run_dir / "summary.json").write_text(
        json.dumps(summary.model_dump(mode="json"), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


@app.command()
def quixbugs(
    model: str = typer.Option("deepseek/deepseek-v4-flash", "--model", help="Model name with provider prefix."),
    limit: int | None = typer.Option(None, "--limit", help="Maximum number of tasks to run."),
    timeout_seconds: int = typer.Option(600, "--timeout-seconds", help="Per-task wall time limit."),
    parallel: int = typer.Option(1, "--parallel", "-p", help="Number of tasks to run in parallel."),
):
    typer.echo(f"Loading QuixBugs dataset...")
    tasks = load_quixbugs_tasks(limit=limit)
    typer.echo(f"Loaded {len(tasks)} task(s).")

    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    run_id = f"{timestamp}-quixbugs"
    run_dir = Path(".bench") / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    typer.echo(f"Run ID: {run_id}, Parallel: {parallel}")

    def _run_one(task):
        ws = QuixBugsWorkspace()
        try:
            repo_dir = ws.setup(task)
            started = time.time()

            agent = default_agent_factory(repo_dir, run_dir / task.instance_id / "trajectory.json", model, timeout_seconds)
            run_extra = agent.run(task=task.problem_statement)
            exit_status = str(run_extra.get("exit_status", ""))
            if not exit_status:
                messages = getattr(agent, "messages", [])
                exit_status = str(messages[-1].get("extra", {}).get("exit_status", "")) if messages else ""

            passed, output = ws.evaluate(task, repo_dir)
            typer.echo(f"  [{task.instance_id}] resolved={passed} calls={agent.n_calls}")

            return BenchmarkResult(
                instance_id=task.instance_id,
                status="completed" if exit_status else "failed",
                exit_status=exit_status,
                duration_seconds=time.time() - started,
                model_calls=int(getattr(agent, "n_calls", 0)),
                cost=float(getattr(agent, "cost", 0.0)),
                tool_failures=0,
                patch_generated=True,
                patch_path=None,
                trajectory_path=None,
                result_path=None,
                resolved=passed,
            )
        except Exception as e:
            return BenchmarkResult(
                instance_id=task.instance_id,
                status="failed",
                duration_seconds=0,
                error_type="agent_error",
                error_message=str(e),
            )
        finally:
            ws.cleanup()

    results = []
    for i, task in enumerate(tasks):
        typer.echo(f"Running task {i+1}/{len(tasks)}: {task.instance_id}")
        result = _run_one(task)
        results.append(result)

    s = summarize_results(results)
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(s.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
    typer.echo(f"\nrun_id={run_id} total={s.total_tasks} resolved={s.resolved_tasks}/{s.total_tasks} "
               f"rate={s.resolved_rate:.1%} avg_calls={s.avg_model_calls:.0f}")
    typer.echo(f"Summary: {summary_path}")


@app.command()
def bugsinpy(
    model: str = typer.Option("deepseek/deepseek-v4-flash", "--model", help="Model name with provider prefix."),
    project: str | None = typer.Option(None, "--project", help="Project name (e.g. cookiecutter)."),
    limit: int | None = typer.Option(None, "--limit", help="Maximum number of bugs to run."),
    task_id: str | None = typer.Option(None, "--task-id", help="Run a specific BugsInPy task."),
    max_attempts: int = typer.Option(3, "--max-attempts", help="Max repair attempts per task."),
    max_calls_per_attempt: int = typer.Option(12, "--max-calls-per-attempt", help="Max agent calls per attempt."),
    test_timeout: int = typer.Option(180, "--test-timeout", help="Timeout for test command execution."),
    agent_timeout: int = typer.Option(900, "--agent-timeout", help="Timeout for agent invocation."),
    cache_dir: Path = typer.Option(Path(".bench/cache/repos"), "--cache-dir", help="Repository cache directory."),
    clean_cache: bool = typer.Option(False, "--clean-cache", help="Remove cached repositories before run."),
    keep_workdir: bool = typer.Option(False, "--keep-workdir", help="Preserve task work directories."),
    skip_non_reproducible: bool = typer.Option(True, "--skip-non-reproducible/--no-skip-non-reproducible",
                                                  help="Skip bugs whose failing test passes on the buggy commit."),
    parallel: int = typer.Option(1, "--parallel", "-p", help="Number of tasks to run in parallel."),
):
    if limit is None and task_id is None:
        typer.echo("Use --limit or --task-id to avoid accidentally running all bugs.")
        raise typer.Exit(code=2)

    typer.echo("Loading BugsInPy bugs...")
    tasks = load_bugsinpy_tasks(project=project, limit=limit)

    if task_id:
        tasks = [t for t in tasks if t.instance_id == task_id]
        if not tasks:
            typer.echo(f"Task {task_id} not found.")
            raise typer.Exit(code=1)

    typer.echo(f"Loaded {len(tasks)} task(s).")

    if clean_cache:
        import shutil as _shutil
        cdir = Path(cache_dir)
        if cdir.exists():
            _shutil.rmtree(str(cdir), ignore_errors=True)
            typer.echo(f"Cleaned cache dir: {cache_dir}")

    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    run_id = f"{timestamp}-bugsinpy"
    work_dir = Path(".bench")
    typer.echo(f"Run ID: {run_id}, Parallel: {parallel}, Max Attempts: {max_attempts}")

    def _run_one(task):
        repo_manager = RepoManager(work_dir=work_dir, cache_dir=cache_dir)
        runner = BugsInPyRunner(
            run_id=run_id,
            work_dir=work_dir,
            repo_manager=repo_manager,
            model_name=model,
            max_attempts=max_attempts,
            max_calls_per_attempt=max_calls_per_attempt,
            test_timeout=test_timeout,
            agent_timeout=agent_timeout,
            keep_workdir=keep_workdir,
            skip_non_reproducible=skip_non_reproducible,
        )
        return runner.run_task(task)

    results: list[BenchmarkResult] = []

    if parallel <= 1:
        for i, task in enumerate(tasks):
            typer.echo(f"Running task {i+1}/{len(tasks)}: {task.instance_id}")
            result = _run_one(task)
            results.append(result)
            typer.echo(
                f"  [{task.instance_id}] status={result.resolve_status or result.status} "
                f"attempts={result.attempts} calls={result.model_calls}"
            )
    else:
        with ThreadPoolExecutor(max_workers=parallel) as executor:
            futures = {executor.submit(_run_one, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    typer.echo(
                        f"  [{task.instance_id}] status={result.resolve_status or result.status} "
                        f"attempts={result.attempts} calls={result.model_calls}"
                    )
                except Exception as e:
                    typer.echo(f"  [{task.instance_id}] worker error: {e}")

        results = sorted(results, key=lambda r: next(
            (i for i, t in enumerate(tasks) if t.instance_id == r.instance_id), 0
        ))

    # Write per-task results
    run_dir = work_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for result in results:
        task_rundir = run_dir / result.instance_id
        task_rundir.mkdir(parents=True, exist_ok=True)
        (task_rundir / "result.json").write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    s = summarize_results(results)
    (run_dir / "summary.json").write_text(
        json.dumps(s.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    typer.echo(f"\n{'='*60}")
    typer.echo(f"BugsInPy Run: {run_id}")
    typer.echo(f"Total: {s.total_tasks}")
    typer.echo(f"  Resolved:       {s.resolved_tasks}")
    typer.echo(f"  Not reproducible: {s.not_reproducible}")
    typer.echo(f"  Environment error: {s.environment_error}")
    typer.echo(f"  Test timeout (initial): {s.test_timeout_initial}")
    typer.echo(f"  Test timeout (after patch): {s.test_timeout_after_patch}")
    typer.echo(f"  Agent timeout:  {s.agent_timeout}")
    typer.echo(f"  Agent error:    {s.agent_error}")
    typer.echo(f"  Syntax error:   {s.syntax_error_patch}")
    typer.echo(f"  Wrong patch:    {s.wrong_patch}")
    typer.echo(f"Resolved rate: {s.resolved_rate:.1%}")
    typer.echo(f"Avg attempts: {s.avg_attempts:.1f}")
    typer.echo(f"Summary: {run_dir / 'summary.json'}")


if __name__ == "__main__":
    app()
