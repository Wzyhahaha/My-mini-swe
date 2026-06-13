"""
LocalEnvironment — 在本地机器上执行 bash 命令。

用 subprocess.run() 在子进程中执行命令，收集 stdout/stderr/returncode。
当输出第一行匹配 COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT 时，
抛出 Submitted 异常通知 Agent 任务完成。
"""

import locale
import os
import platform
import subprocess
from typing import Any

from pydantic import BaseModel

from my_mini_swe.exceptions import Submitted
from my_mini_swe.utils.serialize import recursive_merge


def _decode_output(raw: bytes) -> str:
    """智能解码：先试 UTF-8，失败则用系统编码。"""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode(locale.getpreferredencoding(), errors="replace")


class LocalEnvironmentConfig(BaseModel):
    """LocalEnvironment 的配置"""

    cwd: str = ""
    """工作目录，空字符串表示用当前目录"""
    env: dict[str, str] = {}
    """额外环境变量，会覆盖系统环境变量中的同名项。"""
    timeout: int = 30
    """每个命令的超时秒数。"""


class LocalEnvironment:
    """在本地机器上执行bash命令的Environment实现"""

    def __init__(self, *, config_class: type = LocalEnvironmentConfig, **kwargs):
        self.config = config_class(**kwargs)

    # ------------路径解析-------------
    def resolve_path(self, path: str = "") -> str:
        base = self.config.cwd or os.getcwd()
        if not path:
            return base
        return path if os.path.isabs(path) else os.path.join(base, path)

    # ------------核心：执行命令-------------
    def execute_command(self, command: str, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        if not command:
            return {"output": "", "returncode": 0, "exception_info": "empty command"}
        cwd = cwd or self.config.cwd or os.getcwd()

        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=cwd,
                env=os.environ | self.config.env,
                timeout=timeout or self.config.timeout,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            output = {
                "output": _decode_output(result.stdout),
                "returncode": result.returncode,
                "exception_info": "",
            }
        except Exception as e:
            raw_output = getattr(e, "output", None)
            if isinstance(raw_output, bytes):
                raw_output = _decode_output(raw_output)
            output = {
                "output": raw_output or "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }

        self._check_finished(output)
        return output

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = action.get("command", "")
        return self.execute_command(command, cwd=cwd, timeout=timeout)

    # ------------完成信号检测-------------

    def _check_finished(self, output: dict):
        """
        如果输出第一行是完成标记且 returncode 为 0，抛出 Submitted。

        这是整个 Agent 循环的退出机制：
        LLM 执行 echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT
        → Environment 检测到 → raise Submitted
        → Agent 捕获 → 保存轨迹 → 优雅退出
        """
        text = output.get("output", "").lstrip()
        lines = text.splitlines(keepends=True) if text else []

        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            # 标记行之后的内容是最终提交
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    # ------------模板变量-------------

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        """
        提供模板变量：配置 + 系统信息 + 环境变量。

        合并过程：
        1. self.config.model_dump()  — cwd, env, timeout
        2. platform.uname()._asdict() — system, release, version, machine
        3. os.environ                  — 所有系统环境变量
        4. kwargs                      — 调用者额外传入的变量
        """
        return recursive_merge(
            self.config.model_dump(),
            platform.uname()._asdict(),
            os.environ,
            kwargs,
        )

    # ------------序列化-------------

    def serialize(self) -> dict:
        """序列化环境配置，供轨迹保存"""
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }
