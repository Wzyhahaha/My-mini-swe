"""
mini-swe-agent的包入口

提供：
- 版本号
- 全局路径（配置目录、配置文件）
- 核心组件的Protocol接口定义
"""

__version__ = "0.1.0"

import os
from pathlib import Path
from typing import Any, Protocol

import dotenv
from platformdirs import user_config_dir
from rich.console import Console

# ===================全局路径======================
package_dir = Path(__file__).resolve().parent

global_config_dir = Path(
    os.getenv("MSWEA_GLOBAL_CONFIG_DIR") or user_config_dir("mini-swe-agent")
)
global_config_dir.mkdir(parents=True, exist_ok=True)
global_config_file = Path(global_config_dir) / ".env"

# ===================启动提示======================
if not os.getenv("MSWEA_SILENT_STARTUP"):
    try:
        Console().print(
            f"This is [bold green]my-mini-swe[/bold green] "
            f"version [bold green]{__version__}[/bold green].\n"
            f"Loading global config from [bold green]'{global_config_file}'[/bold green]",
        )
    except UnicodeEncodeError:
        pass  # 某些终端（如 Windows GBK）不支持 emoji

# ===================加载 .env======================
dotenv.load_dotenv(dotenv_path=global_config_file)

# ===================接口定义======================
class Model(Protocol):
    """语言模型的接口契约"""
    config: Any
    def query(self, messages:list[dict[str, str]], **kwargs) -> dict: ...

    def format_messages(self, **kwargs) -> dict: ...

    def format_observation_messages(
            self, messages:dict, outputs:list[dict], template_vars:dict | None = None
    ) -> list[dict]: ...

    def get_template_vars(self, **kwargs) -> dict[str, Any]: ...

    def serialize(self) -> dict: ...

class Environment(Protocol):
    """执行环境的接口契约"""
    config: Any
    def execute(self, action: dict, cwd: str = "") -> dict[str, Any]: ...

    def get_template_vars(self, **kwargs) -> dict[str, Any]: ...

    def serialize(self) -> dict: ...

class Agent(Protocol):
    """Agent控制循环的接口契约"""
    config: Any
    def run(self, task: str, **kwargs) -> dict: ...

    def save(self, path: Path | None, *extra_dicts) -> dict: ...

# ===================公开API======================
__all__ = [
    "Agent",
    "Model",
    "Environment",
    "package_dir",
    "__version__",
    "global_config_file",
    "global_config_dir",
]