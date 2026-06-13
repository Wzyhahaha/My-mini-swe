"""
DefaultAgent — 核心控制循环。

把 Model 和 Environment 串联起来：
初始化对话 → while True: step() → 检测退出 → 保存轨迹
"""

import json
import logging
import time
import traceback
from pathlib import Path

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel

from my_mini_swe import __version__
from my_mini_swe.agents.state_machine import AgentStateMachine
from my_mini_swe.exceptions import InterruptAgentFlow, LimitsExceeded, TimeExceeded
from my_mini_swe.tools import ToolExecutor, ToolRegistry, create_default_tools
from my_mini_swe.trajectory import TrajectoryLogger
from my_mini_swe.utils.serialize import recursive_merge


# ---------- 配置 ----------
class AgentConfig(BaseModel):
    system_template: str

    instance_template: str

    step_limit: int = 0

    cost_limit: float = 3.0

    wall_time_limit_seconds: int = 0

    output_path: Path | None = None


# ---------- Agent ----------
class DefaultAgent:
    def __init__(self, model, env, *, config_class: type = AgentConfig, verbose: bool = True, **kwargs):
        self.config = config_class(**kwargs)
        self.model = model
        self.env = env
        self.messages: list[dict] = []
        self.cost = 0.0
        self.n_calls = 0
        self.extra_template_vars = {}
        self._start_time = time.time()
        self.logger = logging.getLogger("agent")
        self.verbose = verbose
        self.tool_registry = ToolRegistry(create_default_tools(self.env))
        self.tool_executor = ToolExecutor(self.tool_registry)
        self.trajectory_logger = TrajectoryLogger()
        self.state_machine = AgentStateMachine(
            agent=self,
            model=self.model,
            tool_registry=self.tool_registry,
            tool_executor=self.tool_executor,
            trajectory_logger=self.trajectory_logger,
        )

    # ---------- 模板 ----------

    def get_template_vars(self, **kwargs) -> dict:
        return recursive_merge(
            self.config.model_dump(),
            self.env.get_template_vars(),
            self.model.get_template_vars(),
            {
                "n_model_calls": self.n_calls,
                "model_cost": self.cost,
                "elapsed_seconds": int(time.time() - self._start_time),
            },
            self.extra_template_vars,
            kwargs,
        )

    def _render_template(self, template: str) -> str:
        return Template(template, undefined=StrictUndefined).render(**self.get_template_vars())

    # ---------- 消息管理 ----------
    def add_messages(self, *messages: dict) -> list[dict]:
        self.messages.extend(messages)
        return list(messages)

    # ---------- 核心循环 ----------
    def run(self, task: str = "", **kwargs) -> dict:
        self.extra_template_vars |= {"task": task, **kwargs}
        self.messages = []
        self.add_messages(
            self.model.format_message(
                role="system",
                content=self._render_template(self.config.system_template),
            ),
            self.model.format_message(
                role="user",
                content=self._render_template(self.config.instance_template),
            ),
        )
        # 主循环
        while True:
            try:
                self.step()
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except Exception:
                raise
            finally:
                self.save(self.config.output_path)
            if self.messages[-1].get("role") == "exit":
                break
        return self.messages[-1].get("extra", {})

    def step(self) -> list[dict]:
        return self.state_machine.step()

    def query(self) -> dict:
        # 限制检查
        if 0 < self.config.step_limit <= self.n_calls:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded(
                {
                    "role": "exit",
                    "content": "TimeExceeded",
                    "extra": {"exit_status": "TimeExceeded", "submission": ""},
                }
            )
        # 调 LLM
        self.n_calls += 1
        message = self.model.query(self.messages, tools=self.tool_registry.schemas())
        self.cost += message.get("extra", {}).get("cost", 0.0)
        self.add_messages(message)
        return message

    def execute_actions(self, message: dict) -> list[dict]:
        actions = message.get("extra", {}).get("actions", [])
        outputs = self.tool_executor.execute_actions(actions)
        return self.add_messages(
            *self.model.format_observation_messages(
                message,
                outputs,
                self.get_template_vars(),
            )
        )

    # ---------- 异常处理 ----------
    def handle_uncaught_exception(self, e: Exception) -> list[dict]:
        return self.add_messages(
            self.model.format_message(
                role="exit",
                content=str(e),
                extra={
                    "exit_status": type(e).__name__,
                    "submission": "",
                    "exception_str": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
        )

    # ---------- 序列化 ----------
    def serialize(self, *extra_dicts) -> dict:
        last_message = self.messages[-1] if self.messages else {}
        last_extra = last_message.get("extra", {})
        agent_data = {
            "info": {
                "model_stats": {
                    "instance_cost": self.cost,
                    "api_calls": self.n_calls,
                },
                "config": {
                    "agent": self.config.model_dump(mode="json"),
                    "agent_type": (f"{self.__class__.__module__}.{self.__class__.__name__}"),
                },
                "mini_version": __version__,
                "exit_status": last_extra.get("exit_status", ""),
                "submission": last_extra.get("submission", ""),
            },
            "messages": self.messages,
            "trajectory_format": "mini-swe-agent-1.2",
        }
        return recursive_merge(
            agent_data,
            self.model.serialize(),
            self.env.serialize(),
            self.trajectory_logger.serialize(),
            *extra_dicts,
        )

    def save(self, path: Path | None, *extra_dicts) -> dict:
        data = self.serialize(*extra_dicts)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return data
