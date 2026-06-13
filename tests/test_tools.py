import pytest

from my_mini_swe.environments.local import LocalEnvironment
from my_mini_swe.exceptions import Submitted
from my_mini_swe.tools.local_tools import (
    ApplyPatchTool,
    BashTool,
    EditFileTool,
    GrepTool,
    ReadFileTool,
    RunTestsTool,
    SubmitTool,
    create_default_tools,
)


def test_read_file_with_line_range(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("one\ntwo\nthree\n", encoding="utf-8")
    tool = ReadFileTool(LocalEnvironment(cwd=str(tmp_path)))

    result = tool.execute(path="sample.txt", start_line=2, end_line=3).model_dump()

    assert result["returncode"] == 0
    assert result["output"] == "two\nthree\n"
    assert result["extra"]["start_line"] == 2
    assert result["extra"]["end_line"] == 3


def test_edit_file_replaces_single_match(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("hello world\n", encoding="utf-8")
    tool = EditFileTool(LocalEnvironment(cwd=str(tmp_path)))

    result = tool.execute(path="sample.txt", old_text="world", new_text="agent").model_dump()

    assert result["returncode"] == 0
    assert "replaced 1 occurrence" in result["output"]
    assert path.read_text(encoding="utf-8") == "hello agent\n"


def test_edit_file_rejects_multiple_matches_without_replace_all(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("x x x", encoding="utf-8")
    tool = EditFileTool(LocalEnvironment(cwd=str(tmp_path)))

    result = tool.execute(path="sample.txt", old_text="x", new_text="y").model_dump()

    assert result["returncode"] == 1
    assert "matched 3 times" in result["exception_info"]
    assert path.read_text(encoding="utf-8") == "x x x"


def test_edit_file_replace_all(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("x x", encoding="utf-8")
    tool = EditFileTool(LocalEnvironment(cwd=str(tmp_path)))

    result = tool.execute(path="sample.txt", old_text="x", new_text="y", replace_all=True).model_dump()

    assert result["returncode"] == 0
    assert path.read_text(encoding="utf-8") == "y y"


def test_grep_finds_matches(tmp_path):
    (tmp_path / "a.py").write_text("class DefaultAgent:\n    pass\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("nothing\n", encoding="utf-8")
    tool = GrepTool(LocalEnvironment(cwd=str(tmp_path)))

    result = tool.execute(pattern="defaultagent", path=".", case_sensitive=False).model_dump()

    assert result["returncode"] == 0
    assert "a.py:1:class DefaultAgent:" in result["output"]


def test_run_tests_executes_command(tmp_path):
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    tool = RunTestsTool(LocalEnvironment(cwd=str(tmp_path)))

    result = tool.execute(command="pytest -q").model_dump()

    assert result["returncode"] == 0
    assert "1 passed" in result["output"]


def test_apply_patch_applies_unified_diff(tmp_path):
    import subprocess

    target = tmp_path / "sample.txt"
    target.write_text("old\n", encoding="utf-8")

    # Initialize a git repo so that git apply works
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "add", "sample.txt"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    patch = """diff --git a/sample.txt b/sample.txt
--- a/sample.txt
+++ b/sample.txt
@@ -1 +1 @@
-old
+new
"""
    tool = ApplyPatchTool(LocalEnvironment(cwd=str(tmp_path)))

    result = tool.execute(patch=patch).model_dump()

    assert result["returncode"] == 0
    assert target.read_text(encoding="utf-8") == "new\n"


def test_bash_tool_keeps_submit_signal():
    tool = BashTool(LocalEnvironment())

    with pytest.raises(Submitted):
        tool.execute(command="echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")


def test_submit_tool_raises_submitted():
    tool = SubmitTool(LocalEnvironment())

    with pytest.raises(Submitted) as exc:
        tool.execute(result="done")

    assert exc.value.messages[0]["extra"]["submission"] == "done"


def test_create_default_tools_contains_required_names():
    names = {tool.name for tool in create_default_tools(LocalEnvironment())}

    assert {"bash", "read_file", "edit_file", "grep", "run_tests", "apply_patch", "submit"} <= names
