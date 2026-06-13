"""QuixBugs benchmark — 40 single-line Python bugs, no repo cloning required."""

import json
import os
import subprocess
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from my_mini_swe.benchmarks.types import BenchmarkTask

QUIXBUGS_DATASET = "Muennighoff/quixbugs"


class QuixBugsError(Exception):
    pass


def _load_dataset():
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise QuixBugsError("The 'datasets' package is required. Install with: pip install datasets") from e
    return load_dataset(QUIXBUGS_DATASET)


def load_quixbugs_tasks(*, limit: int | None = None) -> list[BenchmarkTask]:
    ds = _load_dataset()
    tasks: list[BenchmarkTask] = []

    rows = ds["train"] if isinstance(ds, dict) and "train" in ds else ds
    for row in rows:
        name = row["name"]
        tasks.append(
            BenchmarkTask(
                instance_id=f"quixbugs__{name}",
                repo="quixbugs",
                base_commit="",
                problem_statement=_build_problem_statement(row),
                gold_patch="",
                fail_to_pass=[],
                pass_to_pass=[],
                raw=dict(row),
            )
        )
        if limit and len(tasks) >= limit:
            break

    return tasks


def _build_problem_statement(row: dict) -> str:
    doc = row.get("docstring", "")
    buggy = row.get("buggy_program", "")
    return (
        f"Fix the bug in this Python program.\n\n"
        f"## Problem\n{doc}\n\n"
        f"## Buggy Program\n```python\n{buggy}\n```\n\n"
        f"Save your fixed version to `program.py`, then verify with `pytest test_program.py`.\n"
        f"When done, call submit with a summary of your fix."
    )


class QuixBugsWorkspace:
    """Creates a temp workspace with buggy program and tests, no git needed."""

    def __init__(self):
        self.temp_dir: Path | None = None

    def setup(self, task: BenchmarkTask) -> Path:
        self.temp_dir = Path(tempfile.mkdtemp(prefix="quixbugs_"))
        row = task.raw

        # Write buggy program
        buggy = row.get("buggy_program", "")
        (self.temp_dir / "program.py").write_text(buggy, encoding="utf-8")

        # Write tests using the buggy function
        tests = row.get("tests", "")
        name = row.get("name", "program")
        test_file = (
            f"from program import {name}\n\n"
            + tests.replace(f"assert {name}(", f"assert {name}(")
        )
        (self.temp_dir / "test_program.py").write_text(test_file, encoding="utf-8")

        return self.temp_dir

    def evaluate(self, task: BenchmarkTask, repo_dir: Path) -> tuple[bool, str]:
        """Run tests against the agent's modified program. Returns (passed, output)."""
        test_file = repo_dir / "test_program.py"
        if not test_file.exists():
            return False, "test_program.py not found"

        # QuixBugs tests are bare asserts, run with plain Python
        try:
            result = subprocess.run(
                ["python", str(test_file)],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=60,
            )
            output = result.stdout + "\n" + result.stderr
            return result.returncode == 0, output
        except subprocess.TimeoutExpired:
            return False, "Test timeout after 60s"
        except Exception as e:
            return False, str(e)

    def cleanup(self):
        if self.temp_dir and self.temp_dir.exists():
            import shutil
            shutil.rmtree(str(self.temp_dir), ignore_errors=True)
