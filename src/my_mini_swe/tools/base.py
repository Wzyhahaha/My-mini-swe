"""Base abstractions for structured agent tools."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from my_mini_swe.exceptions import InterruptAgentFlow
from my_mini_swe.models.utils.actions_toolcall import coerce_legacy_action


@dataclass
class ToolResult:
    output: str
    returncode: int = 0
    exception_info: str = ""
    extra: dict[str, Any] | None = None

    def model_dump(self) -> dict[str, Any]:
        data = {
            "output": self.output,
            "returncode": self.returncode,
            "exception_info": self.exception_info,
        }
        if self.extra:
            data["extra"] = self.extra
        return data


class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @abstractmethod
    def execute(self, **kwargs) -> ToolResult | dict[str, Any]:
        raise NotImplementedError


class ToolExecutor:
    def __init__(self, registry):
        self.registry = registry

    def execute_actions(self, actions: list[dict]) -> list[dict]:
        return [self.execute_action(action) for action in actions]

    def execute_action(self, raw_action: dict) -> dict:
        action = coerce_legacy_action(raw_action)
        tool_name = action.get("tool_name", "")
        arguments = action.get("arguments", {})
        started_at = time.time()

        try:
            tool = self.registry.get(tool_name)
            result = tool.execute(**arguments)
            output = result.model_dump() if isinstance(result, ToolResult) else dict(result)
        except InterruptAgentFlow:
            raise
        except Exception as e:
            output = {
                "output": "",
                "returncode": -1,
                "exception_info": str(e),
                "extra": {"exception_type": type(e).__name__},
            }

        output.setdefault("output", "")
        output.setdefault("returncode", 0)
        output.setdefault("exception_info", "")
        output["tool_name"] = tool_name
        output["arguments"] = arguments
        output["timestamp"] = time.time()
        output["duration_seconds"] = output["timestamp"] - started_at
        if "tool_call_id" in action:
            output["tool_call_id"] = action["tool_call_id"]
        return output
