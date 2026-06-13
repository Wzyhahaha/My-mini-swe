import subprocess
from pathlib import Path

import pytest

from my_mini_swe.benchmarks.repo_manager import RepoError, RepoManager
from my_mini_swe.benchmarks.types import BenchmarkTask


def task(instance_id="local__repo-1", repo="owner/project", base_commit="HEAD"):
    return BenchmarkTask(
        instance_id=instance_id,
        repo=repo,
        base_commit=base_commit,
        problem_statement="Fix it.",
    )


def run_git(args, cwd):
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def init_source_repo(path: Path) -> str:
    path.mkdir(parents=True)
    run_git(["init"], path)
    run_git(["config", "user.email", "test@example.com"], path)
    run_git(["config", "user.name", "Test User"], path)
    (path / "app.py").write_text("value = 1\n", encoding="utf-8")
    run_git(["add", "app.py"], path)
    run_git(["commit", "-m", "initial"], path)
    return run_git(["rev-parse", "HEAD"], path).stdout.strip()


def test_repo_dir_uses_instance_id(tmp_path):
    manager = RepoManager(work_dir=tmp_path / ".bench")

    repo_dir = manager.repo_dir(task(instance_id="django__django-10097"))

    assert repo_dir == tmp_path / ".bench" / "repos" / "django__django-10097" / "repo"


def test_prepare_repo_clones_local_override_and_checks_out_commit(tmp_path):
    source = tmp_path / "source"
    commit = init_source_repo(source)
    manager = RepoManager(
        work_dir=tmp_path / ".bench",
        repo_url_overrides={"owner/project": str(source)},
    )

    repo_dir = manager.prepare_repo(task(base_commit=commit))

    assert (repo_dir / "app.py").read_text(encoding="utf-8") == "value = 1\n"
    assert run_git(["rev-parse", "HEAD"], repo_dir).stdout.strip() == commit


def test_prepare_repo_reuses_clean_existing_repo(tmp_path):
    source = tmp_path / "source"
    commit = init_source_repo(source)
    manager = RepoManager(
        work_dir=tmp_path / ".bench",
        repo_url_overrides={"owner/project": str(source)},
    )

    first = manager.prepare_repo(task(base_commit=commit))
    second = manager.prepare_repo(task(base_commit=commit))

    assert first == second
    assert run_git(["status", "--porcelain"], second).stdout == ""


def test_prepare_repo_fresh_recreates_dirty_repo(tmp_path):
    source = tmp_path / "source"
    commit = init_source_repo(source)
    manager = RepoManager(
        work_dir=tmp_path / ".bench",
        repo_url_overrides={"owner/project": str(source)},
    )

    repo_dir = manager.prepare_repo(task(base_commit=commit))
    (repo_dir / "app.py").write_text("value = 2\n", encoding="utf-8")

    fresh_repo_dir = manager.prepare_repo(task(base_commit=commit), fresh=True)

    assert fresh_repo_dir == repo_dir
    assert (fresh_repo_dir / "app.py").read_text(encoding="utf-8") == "value = 1\n"
    assert run_git(["status", "--porcelain"], fresh_repo_dir).stdout == ""


def test_prepare_repo_raises_on_dirty_repo_without_fresh(tmp_path):
    source = tmp_path / "source"
    commit = init_source_repo(source)
    manager = RepoManager(
        work_dir=tmp_path / ".bench",
        repo_url_overrides={"owner/project": str(source)},
    )

    repo_dir = manager.prepare_repo(task(base_commit=commit))
    (repo_dir / "app.py").write_text("value = 2\n", encoding="utf-8")

    with pytest.raises(RepoError, match="not clean"):
        manager.prepare_repo(task(base_commit=commit))


def test_export_diff_writes_patch(tmp_path):
    source = tmp_path / "source"
    commit = init_source_repo(source)
    manager = RepoManager(
        work_dir=tmp_path / ".bench",
        repo_url_overrides={"owner/project": str(source)},
    )
    repo_dir = manager.prepare_repo(task(base_commit=commit))
    (repo_dir / "app.py").write_text("value = 3\n", encoding="utf-8")

    patch_path = tmp_path / "patch.diff"
    patch_text = manager.export_diff(repo_dir, patch_path)

    assert patch_path.read_text(encoding="utf-8") == patch_text
    assert "-value = 1" in patch_text
    assert "+value = 3" in patch_text
