import time

from my_mini_swe.agents.state_machine import AgentStateMachine
from my_mini_swe.exceptions import Submitted
from my_mini_swe.tools.base import Tool, ToolExecutor, ToolResult
from my_mini_swe.tools.registry import ToolRegistry
from my_mini_swe.trajectory import TrajectoryLogger


class FakeAgent:
    def __init__(self):
        self.messages = []
        self.n_calls = 0
        self.cost = 0.0
        self.verbose = False
        self._start_time = time.time()

        class Config:
            step_limit = 0
            cost_limit = 3.0
            wall_time_limit_seconds = 0

        self.config = Config()

    def add_messages(self, *messages):
        self.messages.extend(messages)
        return list(messages)

    def get_template_vars(self):
        return {}

    def handle_uncaught_exception(self, e):
        return self.add_messages({"role": "exit", "content": str(e), "extra": {"exit_status": type(e).__name__}})


class FakeModel:
    def __init__(self):
        self.queries = 0

    def query(self, messages, *, tools=None):
        self.queries += 1
        return {
            "role": "assistant",
            "content": None,
            "extra": {
                "actions": [{"tool_name": "echo", "arguments": {"text": "hello"}, "tool_call_id": "call_1"}],
                "cost": 0.5,
            },
        }

    def format_observation_messages(self, message, outputs, template_vars=None):
        return [{"role": "tool", "tool_call_id": "call_1", "content": outputs[0]["output"], "extra": outputs[0]}]


class EchoTool(Tool):
    name = "echo"
    description = "Echo text"
    parameters = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}

    def execute(self, *, text: str):
        return ToolResult(output=text, returncode=0)


def test_state_machine_runs_plan_act_observe_reflect():
    agent = FakeAgent()
    model = FakeModel()
    registry = ToolRegistry([EchoTool()])
    logger = TrajectoryLogger()
    machine = AgentStateMachine(
        agent=agent,
        model=model,
        tool_registry=registry,
        tool_executor=ToolExecutor(registry),
        trajectory_logger=logger,
    )

    machine.step()

    assert model.queries == 1
    assert agent.cost == 0.5
    assert agent.n_calls == 1
    assert agent.messages[-1]["role"] == "tool"
    step = logger.serialize()["steps"][0]
    assert [event["state"] for event in step["states"]] == ["plan", "act", "observe", "reflect"]
    assert step["actions"][0]["tool_name"] == "echo"
    assert step["observations"][0]["output"] == "hello"
    assert step["reflection"]["success_count"] == 1


def test_state_machine_records_submit_exit():
    class SubmitTool(Tool):
        name = "submit"
        description = "Submit"
        parameters = {"type": "object", "properties": {"result": {"type": "string"}}, "required": ["result"]}

        def execute(self, *, result: str):
            raise Submitted(
                {"role": "exit", "content": result, "extra": {"exit_status": "Submitted", "submission": result}}
            )

    class SubmitModel(FakeModel):
        def query(self, messages, *, tools=None):
            return {
                "role": "assistant",
                "content": None,
                "extra": {
                    "actions": [
                        {"tool_name": "submit", "arguments": {"result": "done"}, "tool_call_id": "call_submit"}
                    ],
                    "cost": 0.0,
                },
            }

    agent = FakeAgent()
    model = SubmitModel()
    registry = ToolRegistry([SubmitTool()])
    logger = TrajectoryLogger()
    machine = AgentStateMachine(
        agent=agent,
        model=model,
        tool_registry=registry,
        tool_executor=ToolExecutor(registry),
        trajectory_logger=logger,
    )

    machine.step()

    assert agent.messages[-1]["role"] == "exit"
    assert agent.messages[-1]["extra"]["exit_status"] == "Submitted"
    assert logger.serialize()["steps"][0]["reflection"]["exit_status"] == "Submitted"
