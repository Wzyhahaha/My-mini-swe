"""测试 LocalEnvironment（真实 subprocess，不烧钱）"""

import pytest

from my_mini_swe.environments.local import LocalEnvironment
from my_mini_swe.exceptions import Submitted


def test_simple_command():
    env = LocalEnvironment()
    r = env.execute({"command": "echo hello"})
    assert r["returncode"] == 0
    assert "hello" in r["output"]


def test_failed_command():
    env = LocalEnvironment()
    r = env.execute({"command": "exit 1"})
    assert r["returncode"] == 1


def test_nonexistent_command():
    env = LocalEnvironment()
    r = env.execute({"command": "xyz_nonexistent_cmd_123"})
    assert r["returncode"] != 0


def test_submitted_signal():
    env = LocalEnvironment()
    with pytest.raises(Submitted):
        env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})


def test_multiline_output():
    env = LocalEnvironment()
    r = env.execute({"command": "echo line1 && echo line2"})
    lines = r["output"].strip().split("\n")
    assert len(lines) == 2


def test_get_template_vars():
    env = LocalEnvironment()
    v = env.get_template_vars()
    assert "system" in v
    assert "machine" in v


def test_serialize():
    env = LocalEnvironment()
    s = env.serialize()
    assert "info" in s
    assert "environment" in s["info"]["config"]


def test_execute_command_helper_keeps_old_behavior():
    env = LocalEnvironment()
    result = env.execute_command("echo helper")
    assert result["returncode"] == 0
    assert "helper" in result["output"]
