from collections.abc import Iterable
from typing import Any

from my_mini_swe.benchmarks.types import BenchmarkTask

SWE_BENCH_DATASETS = {
    "lite": "SWE-bench/SWE-bench_Lite",
    "verified": "SWE-bench/SWE-bench_Verified",
}

REQUIRED_FIELDS = (
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
    "patch",
    "test_patch",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
)


class SweBenchDatasetError(Exception):
    pass


def _load_dataset(dataset_name: str):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SweBenchDatasetError(
            "The 'datasets' package is required for SWE-bench loading. "
            "Install the benchmark extra with: pip install -e .[benchmark]"
        ) from e
    return load_dataset(dataset_name)


def _as_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, tuple):
        return [str(item) for item in value]
    return [str(value)]


def row_to_task(row: dict[str, Any]) -> BenchmarkTask:
    missing = [field for field in REQUIRED_FIELDS if field not in row]
    if missing:
        raise SweBenchDatasetError(f"Missing required SWE-bench field(s): {', '.join(missing)}")

    return BenchmarkTask(
        instance_id=str(row["instance_id"]),
        repo=str(row["repo"]),
        base_commit=str(row["base_commit"]),
        problem_statement=str(row["problem_statement"]),
        gold_patch=str(row["patch"]),
        test_patch=str(row["test_patch"]),
        fail_to_pass=_as_string_list(row["FAIL_TO_PASS"]),
        pass_to_pass=_as_string_list(row["PASS_TO_PASS"]),
        raw=dict(row),
    )


def _iter_rows(dataset: Any) -> Iterable[dict[str, Any]]:
    if isinstance(dataset, dict):
        if "test" in dataset:
            return dataset["test"]
        if "dev" in dataset:
            return dataset["dev"]
        raise SweBenchDatasetError(
            f"Dataset dict has unexpected splits: {list(dataset.keys())}. Expected 'test' or 'dev'."
        )
    return dataset


def load_swebench_tasks(
    *,
    split: str,
    instance_id: str | None = None,
    limit: int | None = None,
) -> list[BenchmarkTask]:
    if split not in SWE_BENCH_DATASETS:
        known = ", ".join(sorted(SWE_BENCH_DATASETS))
        raise SweBenchDatasetError(f"Unknown SWE-bench split '{split}'. Expected one of: {known}")

    dataset = _load_dataset(SWE_BENCH_DATASETS[split])
    tasks: list[BenchmarkTask] = []

    for row in _iter_rows(dataset):
        task = row_to_task(dict(row))
        if instance_id and task.instance_id != instance_id:
            continue
        tasks.append(task)
        if limit is not None and len(tasks) >= limit:
            break

    return tasks
