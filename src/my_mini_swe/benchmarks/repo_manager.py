import os
import shutil
import stat
import subprocess
from pathlib import Path

from my_mini_swe.benchmarks.types import BenchmarkTask


class RepoError(Exception):
    pass


def _rmtree(path: Path) -> None:
    """Remove a directory tree, handling read-only files (Windows)."""

    def on_error(func, path_str, exc_info):
        os.chmod(path_str, stat.S_IWRITE)
        func(path_str)

    shutil.rmtree(str(path), onerror=on_error)


class RepoManager:
    def __init__(
        self,
        *,
        work_dir: Path,
        repo_url_overrides: dict[str, str] | None = None,
        cache_dir: Path | None = None,
    ):
        self.work_dir = Path(work_dir).resolve()
        self.repo_url_overrides = repo_url_overrides or {}
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else self.work_dir / "cache" / "repos"

    def repo_dir(self, task: BenchmarkTask) -> Path:
        return self.work_dir / "repos" / task.instance_id / "repo"

    def cache_repo_path(self, project: str) -> Path:
        return self.cache_dir / project

    def prepare_repo(self, task: BenchmarkTask, *, fresh: bool = False) -> Path:
        repo_dir = self.repo_dir(task).resolve()

        if not fresh and repo_dir.exists():
            if self._is_at_commit(repo_dir, task.base_commit) and self._is_clean(repo_dir):
                return repo_dir
            raise RepoError(
                f"Existing repo for {task.instance_id} is not clean at expected commit {task.base_commit}. "
                "Use fresh=True to recreate it."
            )

        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        # Clone to temp dir first, then swap — avoids destroying existing repo on failure
        tmp_dir = repo_dir.with_name(repo_dir.name + ".tmp")
        if tmp_dir.exists():
            _rmtree(tmp_dir)
        self._run(["git", "clone", self._clone_url(task.repo), str(tmp_dir)], cwd=repo_dir.parent, timeout=600)
        self._run(["git", "checkout", task.base_commit], cwd=tmp_dir)
        if not self._is_clean(tmp_dir):
            _rmtree(tmp_dir)
            raise RepoError(f"Repo {task.instance_id} is dirty immediately after checkout")
        if repo_dir.exists():
            _rmtree(repo_dir)
        tmp_dir.rename(repo_dir)
        return repo_dir

    # ── cache layer ──────────────────────────────────────────────

    def ensure_cached(self, task: BenchmarkTask) -> Path:
        """Clone into cache once; subsequent calls return the cached path."""
        project = task.raw.get("project") or task.repo.split("/")[-1]
        cache_path = self.cache_repo_path(project)

        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if cache_path.exists():
            # Fetch to keep cache up-to-date without re-cloning
            try:
                self._run(["git", "fetch", "--all", "--prune"], cwd=cache_path, timeout=120)
            except RepoError:
                pass
            return cache_path

        # Clone into temp then rename (atomic)
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        if tmp.exists():
            _rmtree(tmp)
        url = task.raw.get("github_url") or self._clone_url(task.repo)
        self._run(["git", "clone", "--mirror", url, str(tmp)], cwd=self.cache_dir, timeout=600)
        tmp.rename(cache_path)
        return cache_path

    def create_workdir(self, task: BenchmarkTask, workdir: Path) -> Path:
        """Create an isolated working directory for a single task from cache."""
        project = task.raw.get("project") or task.repo.split("/")[-1]
        cache_path = self.cache_repo_path(project)

        repo_dir = workdir / "repo"
        repo_dir.parent.mkdir(parents=True, exist_ok=True)

        if repo_dir.exists():
            _rmtree(repo_dir)

        if cache_path.exists():
            # Clone from local cache (fast, no network)
            self._run(
                ["git", "clone", str(cache_path), str(repo_dir)],
                cwd=workdir, timeout=300,
            )
            # Switch from mirror to normal repo
            self._run(
                ["git", "remote", "set-url", "origin", self._clone_url(task.repo)],
                cwd=repo_dir,
            )
        else:
            # Fallback to network clone
            url = task.raw.get("github_url") or self._clone_url(task.repo)
            self._run(["git", "clone", url, str(repo_dir)], cwd=workdir, timeout=600)

        # Checkout the buggy commit
        self._run(["git", "checkout", "--force", task.base_commit], cwd=repo_dir)
        self._run(["git", "clean", "-fd"], cwd=repo_dir)

        return repo_dir

    def clean_cache(self) -> None:
        """Remove all cached repositories."""
        if self.cache_dir.exists():
            _rmtree(self.cache_dir)

    # ── patch / reset / install / test ───────────────────────────

    def export_diff(self, repo_dir: Path, patch_path: Path) -> str:
        result = self._run(["git", "diff", "--binary"], cwd=repo_dir)
        patch_path.parent.mkdir(parents=True, exist_ok=True)
        patch_path.write_text(result.stdout, encoding="utf-8")
        return result.stdout

    def reset_repo(self, repo_dir: Path, base_commit: str) -> None:
        self._run(["git", "checkout", "--force", base_commit], cwd=repo_dir)
        self._run(["git", "clean", "-fd"], cwd=repo_dir)

    def install_repo(self, repo_dir: Path) -> None:
        self._run(["pip", "install", "-e", ".", "--no-build-isolation"], cwd=repo_dir, timeout=600)

    def apply_patch(self, repo_dir: Path, patch_text: str) -> None:
        patch_file = repo_dir / ".my_mini_swe_eval.patch"
        try:
            patch_file.write_text(patch_text, encoding="utf-8")
            self._run(["git", "apply", "--whitespace=nowarn", str(patch_file.name)], cwd=repo_dir)
        finally:
            try:
                patch_file.unlink()
            except FileNotFoundError:
                pass

    def run_tests(self, repo_dir: Path, test_names: list[str], timeout: int = 120) -> tuple[bool, str]:
        if not test_names:
            return True, ""
        cmd = ["python", "-m", "pytest", "-x", "--no-header", "-q"] + test_names
        try:
            result = subprocess.run(
                cmd,
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
            )
            output = result.stdout + result.stderr
            return result.returncode == 0, output
        except subprocess.TimeoutExpired:
            return False, f"Test timeout after {timeout}s"

    def _clone_url(self, repo: str) -> str:
        if repo in self.repo_url_overrides:
            return self.repo_url_overrides[repo]
        return f"https://github.com/{repo}.git"

    def _is_at_commit(self, repo_dir: Path, commit: str) -> bool:
        result = self._run(["git", "rev-parse", "HEAD"], cwd=repo_dir)
        return result.stdout.strip() == commit

    def _is_clean(self, repo_dir: Path) -> bool:
        result = self._run(["git", "status", "--porcelain"], cwd=repo_dir)
        return result.stdout == ""

    def _run(self, command: list[str], *, cwd: Path, timeout: int = 120) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                command,
                cwd=str(cwd),
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout,
            )
        except subprocess.CalledProcessError as e:
            message = e.stderr.strip() or e.stdout.strip() or str(e)
            raise RepoError(message) from e
        except OSError as e:
            raise RepoError(f"[{type(e).__name__}] {e}") from e
