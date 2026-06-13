import pytest

from my_mini_swe.benchmarks.swebench import (
    SWE_BENCH_DATASETS,
    SweBenchDatasetError,
    load_swebench_tasks,
    row_to_task,
)


def sample_row():
    return {
        "instance_id": "django__django-10097",
        "repo": "django/django",
        "base_commit": "abc123",
        "problem_statement": "Fix the issue.",
        "patch": "diff --git a/a.py b/a.py",
        "test_patch": "diff --git a/tests.py b/tests.py",
        "FAIL_TO_PASS": ["tests.test_bug"],
        "PASS_TO_PASS": ["tests.test_existing"],
    }


def test_dataset_name_mapping_contains_lite_and_verified():
    assert SWE_BENCH_DATASETS["lite"] == "SWE-bench/SWE-bench_Lite"
    assert SWE_BENCH_DATASETS["verified"] == "SWE-bench/SWE-bench_Verified"


def test_row_to_task_maps_swebench_fields():
    task = row_to_task(sample_row())

    assert task.instance_id == "django__django-10097"
    assert task.repo == "django/django"
    assert task.base_commit == "abc123"
    assert task.problem_statement == "Fix the issue."
    assert task.gold_patch.startswith("diff --git")
    assert task.test_patch.startswith("diff --git")
    assert task.fail_to_pass == ["tests.test_bug"]
    assert task.pass_to_pass == ["tests.test_existing"]
    assert task.raw["instance_id"] == "django__django-10097"


def test_row_to_task_rejects_missing_required_field():
    row = sample_row()
    del row["base_commit"]

    with pytest.raises(SweBenchDatasetError, match="base_commit"):
        row_to_task(row)


def test_load_swebench_tasks_filters_instance_and_limit(monkeypatch):
    rows = [
        sample_row(),
        sample_row() | {"instance_id": "psf__requests-1", "repo": "psf/requests"},
    ]

    def fake_loader(dataset_name):
        assert dataset_name == "SWE-bench/SWE-bench_Lite"
        return {"test": rows}

    monkeypatch.setattr("my_mini_swe.benchmarks.swebench._load_dataset", fake_loader)

    tasks = load_swebench_tasks(split="lite", instance_id="psf__requests-1", limit=10)

    assert len(tasks) == 1
    assert tasks[0].instance_id == "psf__requests-1"


def test_load_swebench_tasks_applies_limit(monkeypatch):
    rows = [
        sample_row(),
        sample_row() | {"instance_id": "psf__requests-1", "repo": "psf/requests"},
    ]

    monkeypatch.setattr("my_mini_swe.benchmarks.swebench._load_dataset", lambda dataset_name: {"test": rows})

    tasks = load_swebench_tasks(split="lite", limit=1)

    assert len(tasks) == 1
    assert tasks[0].instance_id == "django__django-10097"


def test_load_swebench_tasks_rejects_unknown_split():
    with pytest.raises(SweBenchDatasetError, match="Unknown SWE-bench split"):
        load_swebench_tasks(split="full")
