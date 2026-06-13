"""Local filesystem, search, patch, test, and submit tools."""

import os
from pathlib import Path

from my_mini_swe.exceptions import Submitted
from my_mini_swe.tools.base import Tool, ToolResult


class LocalTool(Tool):
    def __init__(self, env):
        self.env = env

    def _path(self, path: str) -> Path:
        return Path(self.env.resolve_path(path))


class BashTool(LocalTool):
    name = "bash"
    description = "Execute a shell command. Use this as a fallback when structured tools do not fit."
    parameters = {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "Shell command to execute"}},
        "required": ["command"],
    }

    def execute(self, *, command: str):
        return ToolResult(**self.env.execute_command(command))


class ReadFileTool(LocalTool):
    name = "read_file"
    description = "Read a local text file, optionally limited to a 1-based inclusive line range."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
            "end_line": {"type": "integer"},
        },
        "required": ["path"],
    }

    def execute(self, *, path: str, start_line: int | None = None, end_line: int | None = None):
        file_path = self._path(path)
        if not file_path.exists():
            return ToolResult(output="", returncode=1, exception_info=f"File not found: {path}")

        lines = file_path.read_text(encoding="utf-8").splitlines(keepends=True)
        start = max(1, start_line or 1)
        end = min(len(lines), end_line or len(lines))
        selected = lines[start - 1 : end] if lines else []
        return ToolResult(
            output="".join(selected),
            returncode=0,
            extra={"path": path, "start_line": start, "end_line": end, "line_count": len(lines)},
        )


class EditFileTool(LocalTool):
    name = "edit_file"
    description = "Replace exact text in a local file."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
            "replace_all": {"type": "boolean", "default": False},
        },
        "required": ["path", "old_text", "new_text"],
    }

    def execute(self, *, path: str, old_text: str, new_text: str, replace_all: bool = False):
        file_path = self._path(path)
        if not file_path.exists():
            return ToolResult(output="", returncode=1, exception_info=f"File not found: {path}")
        if old_text == "":
            return ToolResult(output="", returncode=1, exception_info="old_text must not be empty")

        text = file_path.read_text(encoding="utf-8")
        count = text.count(old_text)
        if count == 0:
            return ToolResult(output="", returncode=1, exception_info="old_text matched 0 times")
        if count > 1 and not replace_all:
            return ToolResult(output="", returncode=1, exception_info=f"old_text matched {count} times")

        limit = -1 if replace_all else 1
        file_path.write_text(text.replace(old_text, new_text, limit), encoding="utf-8")
        replaced = count if replace_all else 1
        return ToolResult(output=f"replaced {replaced} occurrence(s)", returncode=0, extra={"replacements": replaced})


class GrepTool(LocalTool):
    name = "grep"
    description = "Search text files for a pattern and return path:line:match results."
    parameters = {
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string", "default": "."},
            "case_sensitive": {"type": "boolean", "default": False},
            "max_results": {"type": "integer", "default": 100},
        },
        "required": ["pattern"],
    }
    skip_dirs = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", "node_modules"}

    def execute(self, *, pattern: str, path: str = ".", case_sensitive: bool = False, max_results: int = 100):
        root = self._path(path)
        if not root.exists():
            return ToolResult(output="", returncode=1, exception_info=f"Path not found: {path}")

        needle = pattern if case_sensitive else pattern.lower()
        files = [root] if root.is_file() else self._iter_files(root)
        matches: list[str] = []

        for file_path in files:
            try:
                lines = file_path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            except OSError:
                continue
            for index, line in enumerate(lines, start=1):
                haystack = line if case_sensitive else line.lower()
                if needle in haystack:
                    rel = os.path.relpath(file_path, self.env.config.cwd or os.getcwd())
                    matches.append(f"{rel}:{index}:{line}")
                    if len(matches) >= max_results:
                        return ToolResult(output="\n".join(matches), returncode=0, extra={"truncated": True})

        return ToolResult(output="\n".join(matches), returncode=0, extra={"truncated": False})

    def _iter_files(self, root: Path):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if name not in self.skip_dirs]
            for filename in filenames:
                yield Path(dirpath) / filename


class RunTestsTool(LocalTool):
    name = "run_tests"
    description = "Run the project test command."
    parameters = {
        "type": "object",
        "properties": {"command": {"type": "string", "default": "pytest"}},
    }

    def execute(self, *, command: str = "pytest"):
        return ToolResult(**self.env.execute_command(command))


class ApplyPatchTool(LocalTool):
    name = "apply_patch"
    description = "Apply a unified diff patch with git apply."
    parameters = {
        "type": "object",
        "properties": {"patch": {"type": "string"}},
        "required": ["patch"],
    }

    def execute(self, *, patch: str):
        temp_path = self._path(".my_mini_swe_apply.patch")
        try:
            temp_path.write_text(patch, encoding="utf-8")
            result = self.env.execute_command(f"git apply --whitespace=nowarn {temp_path.name}")
            return ToolResult(**result)
        finally:
            try:
                temp_path.unlink()
            except FileNotFoundError:
                pass


class SubmitTool(LocalTool):
    name = "submit"
    description = "Submit the final result and stop the agent."
    parameters = {
        "type": "object",
        "properties": {"result": {"type": "string"}},
        "required": ["result"],
    }

    def execute(self, *, result: str):
        raise Submitted(
            {
                "role": "exit",
                "content": result,
                "extra": {"exit_status": "Submitted", "submission": result},
            }
        )


def create_default_tools(env):
    return [
        BashTool(env),
        ReadFileTool(env),
        EditFileTool(env),
        GrepTool(env),
        RunTestsTool(env),
        ApplyPatchTool(env),
        SubmitTool(env),
    ]
