"""BugsInPy benchmark runner with diagnostics, retry, and detailed failure classification."""

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from my_mini_swe.agents.default import DefaultAgent
from my_mini_swe.benchmarks.repo_manager import RepoManager
from my_mini_swe.benchmarks.types import BenchmarkResult, BenchmarkTask, BugsInPyStatus
from my_mini_swe.config import get_config_from_spec
from my_mini_swe.environments.local import LocalEnvironment
from my_mini_swe.models.litellm_model import LitellmModel

# ── defaults ──────────────────────────────────────────────────────

DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_MAX_CALLS_PER_ATTEMPT = 12
DEFAULT_TEST_TIMEOUT = 180
DEFAULT_AGENT_TIMEOUT = 900
DEFAULT_MAX_RELEVANT_FILES = 12
DEFAULT_MAX_CHARS_PER_FILE = 12000
DEFAULT_MAX_TOTAL_CONTEXT = 60000
TRACEBACK_WINDOW = 120

EXCLUDE_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
    "build", "dist", "site-packages", ".tox", ".eggs",
}


def _now_ts() -> str:
    return time.strftime("%Y-%m-%d-%H%M%S", time.localtime())


# ── prompt templates ──────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert Python developer fixing a real bug in the {project_name} project.

Your goal is to make the provided failing test(s) pass.

Rules:
- Make the smallest correct production-code change.
- Do NOT modify test files.
- Do NOT perform broad refactors or style changes.
- Do NOT add new third-party dependencies or import new packages.
- Do NOT clone external repositories.
- Do NOT authenticate to GitHub, GitLab, or any remote service.
- Do NOT use network access.
- Work only inside the provided repository directory.
- Use the traceback and failing test output as primary evidence.
- Preserve public APIs unless the bug fix requires changing behavior.
- After making your change, run the exact test command to verify."""

INITIAL_USER_PROMPT = """## Project
{project_name}

## Bug ID
{bug_id}

## Repository path
{repo_dir}

## Test command
```bash
{test_command}
```

## Initial failing test output
```
{test_output}
```

{failing_output_section}

## Relevant source files
{files_section}

## Instructions
Fix the bug so that the test command passes.
1. Read the failing test output and traceback carefully.
2. Only modify production code (NOT test files).
3. Run the exact test command after your change:
   ```bash
   {test_command}
   ```
4. When the test passes, call submit."""

RETRY_PROMPT = """## Your previous patch did NOT fix the bug.

## Latest test output (still failing)
```
{test_output}
```

## Your current changes (git diff)
```diff
{git_diff}
```

## Reminder
- Revise your patch minimally.
- Do NOT modify test files.
- The bug is in the production code, not in the tests.
- Run the exact test command again:
  ```bash
  {test_command}
  ```
- When the test passes, call submit."""


# ── helper: traceback parsing ─────────────────────────────────────

_TRACEBACK_FILE_RE = re.compile(
    r'File\s+"([^"]+)"\,\s*line\s+(\d+)',
)


def _parse_traceback_lines(text: str, repo_dir: Path) -> list[tuple[str, int]]:
    """Extract (file_path, line_number) pairs from a Python traceback."""
    hits: list[tuple[str, int]] = []
    for match in _TRACEBACK_FILE_RE.finditer(text):
        file_path = match.group(1)
        line_no = int(match.group(2))
        try:
            abs_path = Path(file_path)
            if abs_path.is_absolute():
                hits.append((str(abs_path), line_no))
            else:
                hits.append((str(repo_dir / file_path), line_no))
        except (ValueError, OSError):
            continue
    return hits


def _get_relative_path(abs_path: str, repo_dir: Path) -> str | None:
    try:
        return str(Path(abs_path).relative_to(repo_dir))
    except (ValueError, OSError):
        return None


def _should_exclude(rel_path: str) -> bool:
    parts = Path(rel_path).parts
    if not parts:
        return True
    return parts[0] in EXCLUDE_DIRS


def _is_test_file(rel_path: str) -> bool:
    return "test" in Path(rel_path).name.lower()


def _collect_relevant_files(
    repo_dir: Path,
    test_output: str,
    test_file: str = "",
    max_files: int = DEFAULT_MAX_RELEVANT_FILES,
    max_chars: int = DEFAULT_MAX_CHARS_PER_FILE,
    max_total: int = DEFAULT_MAX_TOTAL_CONTEXT,
) -> str:
    """Build a context string of relevant source files extracted from traceback."""
    hits = _parse_traceback_lines(test_output, repo_dir)

    # Separate production and test files, preserving order
    prod_files: list[str] = []
    test_files: list[str] = []
    seen_prod = set()
    seen_test = set()

    for abs_path, line_no in hits:
        rel = _get_relative_path(abs_path, repo_dir)
        if not rel or _should_exclude(rel):
            continue
        if _is_test_file(rel):
            if rel not in seen_test:
                seen_test.add(rel)
                test_files.append(rel)
        else:
            if rel not in seen_prod:
                seen_prod.add(rel)
                prod_files.append(rel)

    # Add explicit test_file from metadata if not already included
    if test_file and test_file not in seen_test:
        abs_tf = repo_dir / test_file
        if abs_tf.exists():
            test_files.append(test_file)

    # Order: production files first, then test files
    ordered = prod_files + test_files

    # Limit
    selected = ordered[:max_files]

    sections: list[str] = []
    total_chars = 0
    for rel in selected:
        abs_path = repo_dir / rel
        try:
            content = abs_path.read_text(encoding="utf-8", errors="replace")
        except (OSError, PermissionError):
            continue

        # For traceback-hit files, window around the error line
        line_hit = next((ln for f, ln in hits if _get_relative_path(f, repo_dir) == rel), None)
        if line_hit is not None and len(content) > max_chars:
            lines = content.split("\n")
            start = max(0, line_hit - TRACEBACK_WINDOW)
            end = min(len(lines), line_hit + TRACEBACK_WINDOW)
            content = "\n".join(lines[start:end])
            rel_label = f"{rel}:{line_hit}"
        else:
            content = content[:max_chars]
            rel_label = rel

        sections.append(f"### {rel_label}\n```python\n{content}\n```")
        total_chars += len(content)
        if total_chars >= max_total:
            break

    return "\n\n".join(sections)


def _classify_failure(
    test_output: str,
    exit_code: int | None,
    timed_out: bool,
    error: str | None,
) -> tuple[bool, str]:
    """Return (should_stop, failure_reason)."""
    if timed_out:
        return True, "Test timed out"
    if error:
        if "not found" in error.lower() or "no such file" in error.lower():
            return True, "Test command not found or missing dependency"
        return True, error
    if exit_code is not None and exit_code != 0:
        return False, ""  # Expected: test fails on buggy code
    return False, ""


# ── runner ────────────────────────────────────────────────────────


class BugsInPyRunner:
    def __init__(
        self,
        *,
        run_id: str,
        work_dir: Path,
        repo_manager: RepoManager,
        model_name: str,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        max_calls_per_attempt: int = DEFAULT_MAX_CALLS_PER_ATTEMPT,
        test_timeout: int = DEFAULT_TEST_TIMEOUT,
        agent_timeout: int = DEFAULT_AGENT_TIMEOUT,
        keep_workdir: bool = False,
        skip_non_reproducible: bool = True,
    ):
        self.run_id = run_id
        self.work_dir = Path(work_dir).resolve()
        self.repo_manager = repo_manager
        self.model_name = model_name
        self.max_attempts = max_attempts
        self.max_calls_per_attempt = max_calls_per_attempt
        self.test_timeout = test_timeout
        self.agent_timeout = agent_timeout
        self.keep_workdir = keep_workdir
        self.skip_non_reproducible = skip_non_reproducible

    @property
    def run_dir(self) -> Path:
        return self.work_dir / "runs" / self.run_id

    @property
    def workdirs_dir(self) -> Path:
        return self.work_dir / "workdirs" / self.run_id

    def run_task(self, task: BenchmarkTask) -> BenchmarkResult:
        task_id = task.instance_id
        project = task.raw.get("project", task.repo.split("/")[-1])
        bug_id = task.raw.get("bug_id", "")
        test_command = task.raw.get("run_test", "")
        test_file = task.raw.get("test_file", "")
        setup_script = task.raw.get("setup", "")

        task_workdir = self.workdirs_dir / task_id
        task_rundir = self.run_dir / task_id
        task_workdir.mkdir(parents=True, exist_ok=True)
        task_rundir.mkdir(parents=True, exist_ok=True)

        started_at = time.time()
        attempts = 0
        changed_files: list[str] = []
        tests_modified = False

        # ── 1. prepare isolated workdir from cache ─────────────────
        try:
            self.repo_manager.ensure_cached(task)
            repo_dir = self.repo_manager.create_workdir(task, task_workdir)
        except Exception as e:
            return self._result(task, "failed", "environment_error", started_at,
                                attempts, error_message=f"Repo setup failed: {e}")

        # ── 2. run setup script ───────────────────────────────────
        if setup_script:
            try:
                subprocess.run(
                    setup_script,
                    shell=True, cwd=str(repo_dir),
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=600,
                )
            except subprocess.TimeoutExpired:
                return self._result(task, "failed", "environment_error", started_at,
                                    attempts, error_message="Setup script timed out")
            except Exception as e:
                return self._result(task, "failed", "environment_error", started_at,
                                    attempts, error_message=f"Setup script error: {e}")

        # ── 3. initial reproducibility check ──────────────────────
        initial = self._run_test(repo_dir, test_command)
        (task_rundir / "initial_test_output.txt").write_text(
            initial["output"], encoding="utf-8", errors="replace"
        )

        if initial["passed"]:
            self._cleanup_workdir(task_workdir)
            return self._result(task, "completed", "not_reproducible", started_at,
                                attempts, initial_test_passed=True,
                                test_command=test_command)

        if initial["timed_out"]:
            self._cleanup_workdir(task_workdir)
            return self._result(task, "failed", "test_timeout_initial", started_at,
                                attempts, error_message=f"Initial test timed out after {self.test_timeout}s",
                                test_command=test_command)

        if initial["error"]:
            self._cleanup_workdir(task_workdir)
            return self._result(task, "failed", "environment_error", started_at,
                                attempts, error_message=initial["error"],
                                test_command=test_command)

        # Detect test-file-not-found errors (not the same as bug-induced import errors)
        output_lower = initial["output"].lower()
        if "file or directory not found" in output_lower and "::" in initial["output"]:
            self._cleanup_workdir(task_workdir)
            return self._result(task, "failed", "environment_error", started_at,
                                attempts, error_message=f"Test file not found: {initial['output'][:500]}",
                                test_command=test_command)

        # ── 4. relevant file collection ───────────────────────────
        files_section = _collect_relevant_files(repo_dir, initial["output"], test_file)
        task_rundir.mkdir(parents=True, exist_ok=True)

        # ── 5. repair loop ────────────────────────────────────────
        current_test_output = initial["output"]
        current_patch = ""
        resolve_status: BugsInPyStatus = "wrong_patch"
        total_model_calls = 0

        for attempt in range(1, self.max_attempts + 1):
            attempts = attempt
            is_retry = attempt > 1

            # Build prompt
            if is_retry:
                failing_section = ""
                task_prompt = RETRY_PROMPT.format(
                    test_output=current_test_output[-8000:],
                    git_diff=current_patch[-12000:],
                    test_command=test_command,
                )
            else:
                failing_section = ""
                failing_section = f"## What the test should do\n\nThe test `{test_command}` is currently failing on the buggy code. Your fix should make it pass."
                task_prompt = INITIAL_USER_PROMPT.format(
                    project_name=project,
                    bug_id=bug_id,
                    repo_dir=str(repo_dir),
                    test_command=test_command,
                    test_output=initial["output"][-8000:],
                    files_section=files_section or "(no source files identified from traceback)",
                    failing_output_section=failing_section,
                )

            prompt = f"{SYSTEM_PROMPT.format(project_name=project)}\n\n{task_prompt}"

            # Save prompt
            (task_rundir / f"attempt_{attempt}_prompt.md").write_text(
                prompt, encoding="utf-8", errors="replace"
            )

            # Create agent
            trajectory_path = task_rundir / f"attempt_{attempt}_trajectory.json"
            agent = self._create_agent(repo_dir, trajectory_path)

            # Run agent
            try:
                run_extra = agent.run(task=prompt)
                exit_status = str(run_extra.get("exit_status") or self._last_exit_status(agent))
                attempt_calls = int(getattr(agent, "n_calls", 0))
                total_model_calls += attempt_calls
            except Exception as e:
                self._save_attempt_artifacts(task_rundir, attempt, repo_dir, test_command, current_test_output)
                return self._result(task, "failed", "agent_error", started_at, attempts,
                                    error_message=str(e), changed_files=changed_files,
                                    tests_modified=tests_modified, test_command=test_command,
                                    workdir=str(task_workdir))

            # Export patch (even if agent timed out — it may still have useful changes)
            patch_path = task_rundir / f"attempt_{attempt}_patch.diff"
            try:
                current_patch = self.repo_manager.export_diff(repo_dir, patch_path)
            except Exception as e:
                self._save_attempt_artifacts(task_rundir, attempt, repo_dir, test_command, current_test_output)
                if exit_status in ("TimeExceeded", "LimitsExceeded"):
                    return self._result(task, "completed", "agent_timeout", started_at, attempts,
                                        exit_status=exit_status, error_message=f"Agent exceeded limit and patch export failed: {e}",
                                        test_command=test_command, workdir=str(task_workdir))
                return self._result(task, "failed", "agent_error", started_at, attempts,
                                    error_message=f"Patch export error: {e}",
                                    test_command=test_command, workdir=str(task_workdir))

            if not current_patch.strip():
                if exit_status in ("TimeExceeded", "LimitsExceeded"):
                    self._save_attempt_artifacts(task_rundir, attempt, repo_dir, test_command, "(empty patch)")
                    return self._result(task, "completed", "agent_timeout", started_at, attempts,
                                        exit_status=exit_status, error_message=f"Agent exceeded limit with no changes",
                                        test_command=test_command, workdir=str(task_workdir))
                resolve_status = "wrong_patch"
                current_test_output = "(empty patch — agent submitted no changes)"
                self._save_attempt_artifacts(task_rundir, attempt, repo_dir, test_command, current_test_output)
                continue

            was_truncated = exit_status in ("TimeExceeded", "LimitsExceeded")

            # Collect changed files info
            changed_files = self._changed_files(repo_dir)
            changed_lines = len([l for l in current_patch.split("\n") if l.startswith("+") or l.startswith("-")])
            tests_modified = any(_is_test_file(f) for f in changed_files)

            # Static validation (py_compile)
            syntax_ok, syntax_error = self._py_compile_check(repo_dir)
            if not syntax_ok:
                if attempt < self.max_attempts and not was_truncated:
                    current_test_output = f"Syntax error in your patch:\n{syntax_error}\n\nFix the syntax error and retry."
                    self._save_attempt_artifacts(task_rundir, attempt, repo_dir, test_command, current_test_output)
                    continue
                resolve_status = "syntax_error_patch"
                break

            # Warn on suspicious patches
            if changed_lines > 200 or len(changed_files) > 5 or tests_modified:
                if tests_modified and attempt < self.max_attempts and not was_truncated:
                    current_test_output = (
                        "WARNING: Your patch modifies test files. "
                        "Tests must NOT be modified. Revert test changes and keep only production code fixes.\n"
                    )
                    self._save_attempt_artifacts(task_rundir, attempt, repo_dir, test_command, current_test_output)
                    continue
                if changed_lines > 200 and attempt < self.max_attempts and not was_truncated:
                    current_test_output += (
                        f"\nWARNING: Your patch is large ({changed_lines} lines changed). "
                        "Consider a smaller, more focused fix.\n"
                    )

            # Reset repo and apply patch for clean evaluation
            self.repo_manager.reset_repo(repo_dir, task.base_commit)
            try:
                self.repo_manager.apply_patch(repo_dir, current_patch)
            except Exception as e:
                if attempt < self.max_attempts and not was_truncated:
                    current_test_output = f"Your patch could not be applied:\n{e}\n\nFix and retry."
                    self._save_attempt_artifacts(task_rundir, attempt, repo_dir, test_command, current_test_output)
                    continue
                resolve_status = "syntax_error_patch"
                break

            # Run test
            test_result = self._run_test(repo_dir, test_command)
            current_test_output = test_result["output"]
            self._save_attempt_artifacts(task_rundir, attempt, repo_dir, test_command, current_test_output)

            if test_result["passed"]:
                resolve_status = "resolved"
                break

            if test_result["timed_out"]:
                resolve_status = "test_timeout_after_patch"
                break

            if was_truncated:
                resolve_status = "agent_timeout"
                break

            resolve_status = "wrong_patch"

        # ── 6. save final artifacts ───────────────────────────────
        final_patch_path = task_rundir / "final_patch.diff"
        try:
            self.repo_manager.export_diff(repo_dir, final_patch_path)
        except Exception:
            pass
        (task_rundir / "final_test_output.txt").write_text(
            current_test_output, encoding="utf-8", errors="replace"
        )
        metadata = {
            "task_id": task_id,
            "project": project,
            "bug_id": bug_id,
            "test_command": test_command,
            "attempts": attempts,
            "resolve_status": resolve_status,
            "changed_files": changed_files,
            "tests_modified": tests_modified,
            "initial_test_passed": bool(initial["passed"]),
            "workdir": str(task_workdir),
        }
        (task_rundir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8", errors="replace"
        )

        # ── 7. cleanup ────────────────────────────────────────────
        if not self.keep_workdir:
            self._cleanup_workdir(task_workdir)

        return self._result(
            task, "completed", resolve_status, started_at, attempts,
            model_calls=total_model_calls,
            changed_files=changed_files, changed_lines=changed_lines,
            tests_modified=tests_modified, initial_test_passed=bool(initial["passed"]),
            test_command=test_command, workdir=str(task_workdir),
        )

    # ── internal helpers ──────────────────────────────────────────

    def _run_test(self, repo_dir: Path, test_command: str) -> dict:
        if not test_command:
            return {"passed": True, "exit_code": 0, "output": "", "error": "No test command", "timed_out": False}
        try:
            result = subprocess.run(
                test_command,
                shell=True, cwd=str(repo_dir),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=self.test_timeout,
            )
            return {
                "passed": result.returncode == 0,
                "exit_code": result.returncode,
                "output": result.stdout + "\n" + result.stderr,
                "error": None,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired:
            return {"passed": False, "exit_code": None, "output": "", "error": f"Timeout after {self.test_timeout}s", "timed_out": True}
        except FileNotFoundError:
            return {"passed": False, "exit_code": None, "output": "", "error": "Test command not found", "timed_out": False}
        except Exception as e:
            return {"passed": False, "exit_code": None, "output": "", "error": str(e), "timed_out": False}

    def _py_compile_check(self, repo_dir: Path) -> tuple[bool, str]:
        """Check only changed Python files for syntax errors."""
        result = self._run_git(["diff", "--name-only", "HEAD"], cwd=repo_dir)
        changed = [f for f in result.stdout.split("\n") if f.endswith(".py")]
        errors: list[str] = []
        for f in changed[:20]:
            filepath = repo_dir / f
            if not filepath.exists():
                continue
            try:
                r = subprocess.run(
                    ["python", "-m", "py_compile", str(filepath)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=30,
                )
                if r.returncode != 0:
                    errors.append(f"{f}: {r.stderr.strip() or r.stdout.strip()}")
            except Exception as e:
                errors.append(f"{f}: {e}")
        if errors:
            return False, "\n".join(errors)
        return True, ""

    def _create_agent(self, repo_dir: Path, trajectory_path: Path) -> DefaultAgent:
        config = get_config_from_spec("default")
        agent_config = dict(config["agent"])
        agent_config["output_path"] = trajectory_path
        agent_config["wall_time_limit_seconds"] = self.agent_timeout
        agent_config["max_calls"] = self.max_calls_per_attempt
        return DefaultAgent(
            LitellmModel(model_name=self.model_name),
            LocalEnvironment(cwd=str(repo_dir), **config.get("environment", {})),
            **agent_config,
        )

    def _save_attempt_artifacts(self, task_rundir: Path, attempt: int, repo_dir: Path, test_command: str, test_output: str):
        """Persist current test output and diff after each attempt."""
        task_rundir.mkdir(parents=True, exist_ok=True)
        (task_rundir / f"attempt_{attempt}_test_output.txt").write_text(
            test_output, encoding="utf-8", errors="replace"
        )
        try:
            self.repo_manager.export_diff(repo_dir, task_rundir / f"attempt_{attempt}_patch.diff")
        except Exception:
            pass

    def _changed_files(self, repo_dir: Path) -> list[str]:
        result = self._run_git(["diff", "--name-only", "HEAD"], cwd=repo_dir)
        return [f for f in result.stdout.split("\n") if f]

    def _last_exit_status(self, agent: Any) -> str:
        messages = getattr(agent, "messages", [])
        if not messages:
            return ""
        return str(messages[-1].get("extra", {}).get("exit_status", ""))

    def _run_git(self, command: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git"] + command,
            cwd=str(cwd),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=60,
        )

    def _result(
        self,
        task: BenchmarkTask,
        status: str,
        resolve_status: BugsInPyStatus,
        started_at: float,
        attempts: int,
        exit_status: str = "",
        model_calls: int = 0,
        changed_files: list[str] | None = None,
        changed_lines: int = 0,
        tests_modified: bool = False,
        initial_test_passed: bool = False,
        error_message: str | None = None,
        test_command: str = "",
        workdir: str = "",
    ) -> BenchmarkResult:
        task_rundir = self.run_dir / task.instance_id
        resolved = resolve_status == "resolved"
        return BenchmarkResult(
            instance_id=task.instance_id,
            status="failed" if resolve_status in ("environment_error", "agent_error", "test_timeout_initial") else "completed",
            exit_status=exit_status,
            duration_seconds=time.time() - started_at,
            model_calls=model_calls,
            patch_path=task_rundir / "final_patch.diff",
            trajectory_path=None,
            result_path=task_rundir / "result.json",
            resolved=resolved,
            patch_generated=bool(changed_files),
            resolve_status=resolve_status,
            attempts=attempts,
            changed_files=changed_files or [],
            changed_lines=changed_lines,
            tests_modified=tests_modified,
            initial_test_passed=initial_test_passed,
            error_message=error_message,
            test_command=test_command,
            workdir=workdir,
        )

    def _cleanup_workdir(self, task_workdir: Path) -> None:
        import shutil as _shutil
        if task_workdir.exists():
            try:
                _shutil.rmtree(str(task_workdir), ignore_errors=True)
            except Exception:
                pass
