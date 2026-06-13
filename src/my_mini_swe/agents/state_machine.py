"""Internal plan/act/observe/reflect state machine."""

import time

from my_mini_swe.exceptions import InterruptAgentFlow, LimitsExceeded, TimeExceeded


class AgentStateMachine:
    def __init__(self, *, agent, model, tool_registry, tool_executor, trajectory_logger):
        self.agent = agent
        self.model = model
        self.tool_registry = tool_registry
        self.tool_executor = tool_executor
        self.trajectory_logger = trajectory_logger

    def step(self) -> list[dict]:
        step_id = self.agent.n_calls + 1
        self.trajectory_logger.start_step(step_id)
        message = None
        actions: list[dict] = []
        outputs: list[dict] = []
        exit_status = ""

        try:
            self._plan()
            message = self._act()
            actions = message.get("extra", {}).get("actions", [])
            outputs = self._observe(message, actions)
        except InterruptAgentFlow as e:
            self.agent.add_messages(*e.messages)
            exit_status = self.agent.messages[-1].get("extra", {}).get("exit_status", type(e).__name__)
        except Exception as e:
            self.trajectory_logger.record_exception(e)
            self.agent.handle_uncaught_exception(e)
            exit_status = type(e).__name__
            raise
        finally:
            self._reflect(outputs, exit_status)
            self.trajectory_logger.end_step()

        return self.agent.messages[-1:] if self.agent.messages else []

    def _plan(self) -> None:
        self.trajectory_logger.record_state("plan", "enter")
        if 0 < self.agent.config.step_limit <= self.agent.n_calls:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.agent.config.cost_limit <= self.agent.cost:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.agent.config.wall_time_limit_seconds <= int(time.time() - self.agent._start_time):
            raise TimeExceeded(
                {
                    "role": "exit",
                    "content": "TimeExceeded",
                    "extra": {"exit_status": "TimeExceeded", "submission": ""},
                }
            )

    def _act(self) -> dict:
        self.trajectory_logger.record_state("act", "model_query")
        self.agent.n_calls += 1
        message = self.model.query(self.agent.messages, tools=self.tool_registry.schemas())
        self.agent.cost += message.get("extra", {}).get("cost", 0.0)
        self.agent.add_messages(message)
        self.trajectory_logger.record_model_message(message)
        self.trajectory_logger.record_actions(message.get("extra", {}).get("actions", []))
        return message

    def _observe(self, message: dict, actions: list[dict]) -> list[dict]:
        self.trajectory_logger.record_state("observe", "tool_result")
        outputs = self.tool_executor.execute_actions(actions)
        self.trajectory_logger.record_observations(outputs)
        self.agent.add_messages(
            *self.model.format_observation_messages(
                message,
                outputs,
                self.agent.get_template_vars(),
            )
        )
        return outputs

    def _reflect(self, outputs: list[dict], exit_status: str) -> None:
        self.trajectory_logger.record_state("reflect", "summary")
        success_count = sum(1 for output in outputs if output.get("returncode") == 0)
        failure_count = len(outputs) - success_count
        if not exit_status and self.agent.messages:
            exit_status = self.agent.messages[-1].get("extra", {}).get("exit_status", "")
        self.trajectory_logger.record_reflection(
            {
                "tool_count": len(outputs),
                "success_count": success_count,
                "failure_count": failure_count,
                "exit_status": exit_status,
                "model_cost": self.agent.cost,
                "n_model_calls": self.agent.n_calls,
            }
        )
