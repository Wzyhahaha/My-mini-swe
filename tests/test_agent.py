"""测试 DefaultAgent（Mock Model + Mock Env，不烧钱）"""

from my_mini_swe.agents.default import DefaultAgent
from my_mini_swe.exceptions import Submitted


class FakeConfig:
    def model_dump(self, mode=None):
        return {}


class FakeModel:
    config = FakeConfig()
    call_count = 0

    def query(self, messages, *, tools=None, **kwargs):
        self.call_count += 1
        if self.call_count >= 3:
            return {
                "role": "assistant",
                "content": None,
                "extra": {
                    "actions": [{"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "tool_call_id": "f"}],
                    "cost": 0.001,
                },
            }
        return {
            "role": "assistant",
            "content": None,
            "extra": {
                "actions": [{"command": "echo step", "tool_call_id": "c1"}],
                "cost": 0.001,
            },
        }

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, msg, outputs, template_vars=None):
        return [
            {
                "role": "tool",
                "tool_call_id": output.get("tool_call_id", "fake"),
                "content": output.get("output", ""),
                "extra": output,
            }
            for output in outputs
        ]

    def get_template_vars(self, **kwargs):
        return {}

    def serialize(self):
        return {}


class FakeEnv:
    config = FakeConfig()

    def resolve_path(self, path: str = "") -> str:
        return path

    def execute_command(self, command: str, cwd: str = "", *, timeout: int | None = None) -> dict:
        if not command:
            return {"output": "", "returncode": 0, "exception_info": "empty command"}
        if "COMPLETE_TASK" in command:
            raise Submitted(
                {"role": "exit", "content": "done", "extra": {"exit_status": "Submitted", "submission": "done"}}
            )
        return {"output": f"ran: {command}", "returncode": 0, "exception_info": ""}

    def execute(self, action, cwd="", *, timeout=None):
        cmd = action.get("command", "")
        if "COMPLETE_TASK" in cmd:
            raise Submitted(
                {"role": "exit", "content": "done", "extra": {"exit_status": "Submitted", "submission": "done"}}
            )
        return {"output": f"ran: {cmd}", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return {"system": "Test"}

    def serialize(self):
        return {}


def test_agent_completes():
    agent = DefaultAgent(FakeModel(), FakeEnv(), system_template="You are helpful.", instance_template="Task: {{task}}")
    result = agent.run(task="test")
    data = agent.serialize()
    assert data["trajectory_format"] == "mini-swe-agent-1.2"
    assert "steps" in data
    assert data["steps"]
    assert data["steps"][0]["actions"]
    assert data["steps"][0]["observations"]
    assert result["exit_status"] == "Submitted"
    assert agent.n_calls <= 3


def test_step_limit():
    agent = DefaultAgent(FakeModel(), FakeEnv(), system_template="S", instance_template="T", step_limit=1)
    result = agent.run(task="test")
    assert result["exit_status"] == "LimitsExceeded"
