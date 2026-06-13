"""Tests for tool base, registry, and executor."""

from my_mini_swe.tools.base import Tool, ToolExecutor, ToolResult
from my_mini_swe.tools.registry import ToolRegistry


class EchoTool(Tool):
    name = "echo"
    description = "Echo text"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def execute(self, *, text: str):
        return ToolResult(output=text, returncode=0)


class BrokenTool(Tool):
    name = "broken"
    description = "Raise an exception"
    parameters = {"type": "object", "properties": {}}

    def execute(self):
        raise RuntimeError("boom")


def test_registry_exports_litellm_schemas():
    registry = ToolRegistry([EchoTool()])

    assert registry.names() == {"echo"}
    assert registry.schemas() == [
        {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "Echo text",
                "parameters": EchoTool.parameters,
            },
        }
    ]


def test_registry_get_unknown_tool_raises_key_error():
    registry = ToolRegistry([EchoTool()])

    try:
        registry.get("missing")
    except KeyError as exc:
        assert "Unknown tool 'missing'" in str(exc)
    else:
        raise AssertionError("expected KeyError")


def test_executor_runs_registered_tool():
    executor = ToolExecutor(ToolRegistry([EchoTool()]))

    outputs = executor.execute_actions(
        [{"tool_name": "echo", "arguments": {"text": "hello"}, "tool_call_id": "call_1"}]
    )

    assert outputs[0]["tool_name"] == "echo"
    assert outputs[0]["output"] == "hello"
    assert outputs[0]["returncode"] == 0
    assert outputs[0]["tool_call_id"] == "call_1"


def test_executor_coerces_legacy_bash_action():
    class BashTool(Tool):
        name = "bash"
        description = "Run command"
        parameters = {"type": "object", "properties": {"command": {"type": "string"}}}

        def execute(self, *, command: str):
            return ToolResult(output=command, returncode=0)

    executor = ToolExecutor(ToolRegistry([BashTool()]))

    outputs = executor.execute_actions([{"command": "echo old"}])

    assert outputs[0]["tool_name"] == "bash"
    assert outputs[0]["output"] == "echo old"


def test_executor_records_tool_exception():
    executor = ToolExecutor(ToolRegistry([BrokenTool()]))

    outputs = executor.execute_actions([{"tool_name": "broken", "arguments": {}}])

    assert outputs[0]["tool_name"] == "broken"
    assert outputs[0]["returncode"] == -1
    assert "boom" in outputs[0]["exception_info"]
