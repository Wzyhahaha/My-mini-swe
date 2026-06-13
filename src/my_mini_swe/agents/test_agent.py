"""用 Mock 对象测试 Agent 循环（不烧钱）。"""

from my_mini_swe.agents.default import DefaultAgent
from my_mini_swe.exceptions import Submitted


class MockConfig:
    def model_dump(self, mode=None):
        return {}


class MockModel:
    def __init__(self):
        self.config = MockConfig()
        self.call_count = 0

    def query(self, messages, *, tools=None, **kwargs):
        self.call_count += 1
        if self.call_count >= 2:
            return {
                "role": "assistant",
                "content": None,
                "extra": {
                    "actions": [
                        {
                            "command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                            "tool_call_id": "final",
                        }
                    ],
                    "cost": 0.001,
                },
            }
        return {
            "role": "assistant",
            "content": "Let me check the directory.",
            "extra": {
                "actions": [{"command": "ls", "tool_call_id": "c1"}],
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


class MockEnv:
    def __init__(self):
        self.config = MockConfig()

    def resolve_path(self, path: str = "") -> str:
        return path

    def execute_command(self, command: str, cwd: str = "", *, timeout: int | None = None) -> dict:
        if not command:
            return {"output": "", "returncode": 0, "exception_info": "empty command"}
        if "COMPLETE_TASK" in command:
            raise Submitted(
                {
                    "role": "exit",
                    "content": "Task done",
                    "extra": {"exit_status": "Submitted", "submission": "Task done"},
                }
            )
        return {"output": f"executed: {command}", "returncode": 0, "exception_info": ""}

    def execute(self, action, cwd="", *, timeout=None):
        cmd = action.get("command", "")
        if "COMPLETE_TASK" in cmd:
            raise Submitted(
                {
                    "role": "exit",
                    "content": "Task done",
                    "extra": {"exit_status": "Submitted", "submission": "Task done"},
                }
            )
        return {"output": f"executed: {cmd}", "returncode": 0, "exception_info": ""}

    def get_template_vars(self, **kwargs):
        return {"system": "TestOS"}

    def serialize(self):
        return {}


def test_agent_run():
    model = MockModel()
    env = MockEnv()
    agent = DefaultAgent(
        model,
        env,
        system_template="You are a helpful assistant.",
        instance_template="Solve: {{task}}",
    )

    result = agent.run(task="test task")

    assert result["exit_status"] == "Submitted", f"Wrong exit status: {result}"
    assert agent.n_calls == 2, f"Expected 2 calls, got {agent.n_calls}"
    assert len(agent.messages) > 2, f"Expected >2 messages, got {len(agent.messages)}"
    print("Test 1 OK - Agent completed successfully")
    print(f"  Steps: {agent.n_calls}, Cost: {agent.cost}")
    print(f"  Exit: {result['exit_status']}")


def test_step_limit():
    model = MockModel()
    env = MockEnv()
    agent = DefaultAgent(
        model,
        env,
        system_template="You are helpful.",
        instance_template="Task: {{task}}",
        step_limit=1,
    )

    result = agent.run(task="test")
    assert result["exit_status"] == "LimitsExceeded"
    assert agent.n_calls == 1
    print("Test 2 OK - step_limit works")


if __name__ == "__main__":
    test_agent_run()
    test_step_limit()
    print("\nAll Agent tests passed!")
