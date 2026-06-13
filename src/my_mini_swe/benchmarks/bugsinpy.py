"""BugsInPy benchmark — real bugs from 17 Python projects with git-based checkout."""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from my_mini_swe.benchmarks.types import BenchmarkTask

FRAMEWORK_DIR = Path(".bench/bugsinpy-framework")


def _read_text(path: Path) -> str:
    """Read a file with encoding fallback for Windows compatibility."""
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-16", "utf-16-le", "utf-16-be", "latin-1"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return raw.decode("utf-8", errors="replace")


class BugsInPyError(Exception):
    pass


def _load_project_info(project: str) -> dict[str, str]:
    info_file = FRAMEWORK_DIR / "projects" / project / "project.info"
    if not info_file.exists():
        raise BugsInPyError(f"Project {project} not found in BugsInPy framework")
    info = {}
    for line in _read_text(info_file).strip().split("\n"):
        if "=" in line:
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip().strip('"')
    return info


def _load_bug_meta(project: str, bug_id: str) -> dict[str, Any]:
    bug_dir = FRAMEWORK_DIR / "projects" / project / "bugs" / bug_id
    if not bug_dir.exists():
        raise BugsInPyError(f"Bug {project}/{bug_id} not found")

    info_file = bug_dir / "bug.info"
    bug_info = {}
    if info_file.exists():
        for line in _read_text(info_file).strip().split("\n"):
            if "=" in line:
                key, value = line.split("=", 1)
                bug_info[key.strip()] = value.strip().strip('"')

    def _read_optional(path: Path) -> str:
        if path.exists():
            return _read_text(path).strip()
        return ""

    run_test = _read_optional(bug_dir / "run_test.sh")
    setup = _read_optional(bug_dir / "setup.sh")
    requirements = _read_optional(bug_dir / "requirements.txt")
    bug_patch = _read_optional(bug_dir / "bug_patch.txt")

    return {
        "buggy_commit": bug_info.get("buggy_commit_id", ""),
        "fixed_commit": bug_info.get("fixed_commit_id", ""),
        "test_file": bug_info.get("test_file", ""),
        "run_test": run_test,
        "setup": setup,
        "requirements": requirements,
        "bug_patch": bug_patch,
    }


def load_bugsinpy_tasks(*, project: str | None = None, limit: int | None = None) -> list[BenchmarkTask]:
    tasks: list[BenchmarkTask] = []

    projects_dir = FRAMEWORK_DIR / "projects"
    project_names = [project] if project else sorted(
        p.name for p in projects_dir.iterdir() if p.is_dir() and (p / "bugs").exists()
    )

    for proj in project_names:
        proj_info = _load_project_info(proj)
        if proj_info.get("status") != "OK":
            continue

        bug_ids = sorted(
            d.name for d in (projects_dir / proj / "bugs").iterdir() if d.is_dir()
        )

        for bug_id in bug_ids:
            meta = _load_bug_meta(proj, bug_id)
            github_url = proj_info.get("github_url", f"https://github.com/{proj}")
            repo = "/".join(github_url.rstrip("/").rstrip(".git").split("/")[-2:])
            tasks.append(
                BenchmarkTask(
                    instance_id=f"bugsinpy__{proj}__{bug_id}",
                    repo=repo,
                    base_commit=meta["buggy_commit"],
                    problem_statement=_build_problem_statement(proj, bug_id, meta),
                    gold_patch=meta["bug_patch"],
                    fail_to_pass=[meta["run_test"]],
                    pass_to_pass=[],
                    raw={"project": proj, "bug_id": bug_id, "github_url": github_url, **meta},
                )
            )
            if limit and len(tasks) >= limit:
                break
        if limit and len(tasks) >= limit:
            break

    return tasks


def _build_problem_statement(project: str, bug_id: str, meta: dict) -> str:
    return (
        f"Fix bug {bug_id} in {project}.\n\n"
        f"The project is checked out at the buggy commit ({meta['buggy_commit'][:8]}).\n"
        f"Test file: {meta['test_file']}\n\n"
        f"## Setup\n```bash\n{meta['setup']}\n```\n\n"
        f"## Test Command\n```bash\n{meta['run_test']}\n```\n\n"
        f"Fix the bug, then run the test command to verify. When done, call submit."
    )


class BugsInPyWorkspace:
    """Manages git-based workspaces for BugsInPy tasks."""

    def __init__(self, work_dir: Path):
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def setup(self, task: BenchmarkTask) -> Path:
        project = task.raw["project"]
        bug_id = task.raw["bug_id"]
        meta = task.raw
        repo_dir = self.work_dir / f"{project}__{bug_id}"

        if not repo_dir.exists():
            url = meta.get("github_url") or f"https://github.com/{task.repo}"
            subprocess.run(
                ["git", "clone", url, str(repo_dir)],
                capture_output=True, text=True, encoding="utf-8",
                timeout=300,
            )

        # Checkout buggy commit
        subprocess.run(
            ["git", "checkout", "--force", task.base_commit],
            cwd=str(repo_dir),
            capture_output=True, text=True, encoding="utf-8",
        )
        subprocess.run(["git", "clean", "-fd"], cwd=str(repo_dir), capture_output=True)

        # Install project in dev mode (repo already cloned locally, avoid git+https auth prompts)
        subprocess.run(
            ["pip", "install", "-e", ".", "--no-build-isolation"],
            cwd=str(repo_dir),
            capture_output=True, text=True, encoding="utf-8",
            timeout=300,
        )

        # Run setup
        setup_script = meta.get("setup", "")
        if setup_script:
            subprocess.run(
                setup_script,
                shell=True, cwd=str(repo_dir),
                capture_output=True, text=True, encoding="utf-8",
                timeout=120,
            )

        return repo_dir

    def evaluate(self, task: BenchmarkTask, repo_dir: Path) -> tuple[bool, str]:
        run_test = task.raw.get("run_test", "")
        if not run_test:
            return False, "No test command specified"

        try:
            result = subprocess.run(
                run_test,
                shell=True, cwd=str(repo_dir),
                capture_output=True, text=True, encoding="utf-8",
                timeout=120,
            )
            output = result.stdout + "\n" + result.stderr
            return result.returncode == 0, output
        except subprocess.TimeoutExpired:
            return False, "Test timeout after 120s"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def run_initial_test(task: BenchmarkTask, repo_dir: Path, timeout: int = 180) -> dict:
        """Run the failing test before any agent modification. Returns structured result."""
        run_test = task.raw.get("run_test", "")
        if not run_test:
            return {"passed": True, "exit_code": 0, "output": "", "error": "No test command", "timed_out": False}

        try:
            result = subprocess.run(
                run_test,
                shell=True, cwd=str(repo_dir),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=timeout,
            )
            return {
                "passed": result.returncode == 0,
                "exit_code": result.returncode,
                "output": result.stdout + "\n" + result.stderr,
                "error": None,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired:
            return {"passed": False, "exit_code": None, "output": "", "error": f"Timeout after {timeout}s", "timed_out": True}
        except FileNotFoundError:
            return {"passed": False, "exit_code": None, "output": "", "error": "Test command not found", "timed_out": False}
        except Exception as e:
            return {"passed": False, "exit_code": None, "output": "", "error": str(e), "timed_out": False}
