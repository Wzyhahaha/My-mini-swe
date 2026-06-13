import json
from types import SimpleNamespace

import pytest

from my_mini_swe.exceptions import FormatError
from my_mini_swe.models.utils.actions_toolcall import (
    coerce_legacy_action,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)


def make_tool_call(name: str, arguments: dict | str, call_id: str = "call_1"):
    if isinstance(arguments, dict):
        arguments = json.dumps(arguments)
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_parse_multiple_registered_tools():
    tool_calls = [
        make_tool_call("grep", {"pattern": "DefaultAgent", "path": "src"}, "call_grep"),
        make_tool_call("run_tests", {"command": "pytest"}, "call_test"),
    ]

    actions = parse_toolcall_actions(
        tool_calls,
        format_error_template="error: {{error}}",
        allowed_tool_names={"grep", "run_tests"},
    )

    assert actions == [
        {
            "tool_name": "grep",
            "arguments": {"pattern": "DefaultAgent", "path": "src"},
            "tool_call_id": "call_grep",
        },
        {
            "tool_name": "run_tests",
            "arguments": {"command": "pytest"},
            "tool_call_id": "call_test",
        },
    ]


def test_parse_rejects_unknown_tool():
    tool_calls = [make_tool_call("unknown", {}, "call_bad")]

    with pytest.raises(FormatError) as exc:
        parse_toolcall_actions(
            tool_calls,
            format_error_template="error: {{error}}",
            allowed_tool_names={"bash"},
        )

    assert "Unknown tool 'unknown'" in exc.value.messages[0]["content"]


def test_parse_rejects_invalid_json_arguments():
    tool_calls = [make_tool_call("bash", "{not-json", "call_bad")]

    with pytest.raises(FormatError) as exc:
        parse_toolcall_actions(
            tool_calls,
            format_error_template="error: {{error}}",
            allowed_tool_names={"bash"},
        )

    assert "Error parsing tool call arguments" in exc.value.messages[0]["content"]


def test_parse_rejects_non_object_arguments():
    tool_calls = [make_tool_call("bash", "[]", "call_bad")]

    with pytest.raises(FormatError) as exc:
        parse_toolcall_actions(
            tool_calls,
            format_error_template="error: {{error}}",
            allowed_tool_names={"bash"},
        )

    assert "Tool arguments must be a JSON object" in exc.value.messages[0]["content"]


def test_parse_requires_at_least_one_tool_call():
    with pytest.raises(FormatError) as exc:
        parse_toolcall_actions(
            [],
            format_error_template="error: {{error}}",
            allowed_tool_names={"bash"},
        )

    assert "No tool calls in the response" in exc.value.messages[0]["content"]


def test_coerce_legacy_bash_action():
    action = coerce_legacy_action({"command": "echo hello", "tool_call_id": "call_bash"})

    assert action == {
        "tool_name": "bash",
        "arguments": {"command": "echo hello"},
        "tool_call_id": "call_bash",
    }


def test_format_observation_messages_uses_tool_call_ids():
    actions = [
        {"tool_name": "grep", "arguments": {}, "tool_call_id": "call_grep"},
    ]
    outputs = [
        {"output": "hit", "returncode": 0, "exception_info": ""},
    ]

    messages = format_toolcall_observation_messages(
        actions=actions,
        outputs=outputs,
        observation_template="{{output.output}}",
        template_vars={},
    )

    assert messages[0]["role"] == "tool"
    assert messages[0]["tool_call_id"] == "call_grep"
    assert "hit" in messages[0]["content"]
    assert messages[0]["extra"]["tool_name"] == "grep"


def test_litellm_model_parse_actions_uses_allowed_tool_names():
    from my_mini_swe.models.litellm_model import LitellmModel

    response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(tool_calls=[make_tool_call("grep", {"pattern": "x"}, "call_1")]))
        ]
    )
    model = LitellmModel(model_name="fake/model")

    actions = model._parse_actions(response, allowed_tool_names={"grep"})

    assert actions[0]["tool_name"] == "grep"
