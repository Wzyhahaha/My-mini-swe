"""最简单的启动方式 — 串联 Model + Environment + Agent 跑一个任务。

用法：
    python -m my_mini_swe.run.hello_world -t "your task" -m "deepseek/deepseek-chat"
    python -m my_mini_swe.run.hello_world hello      # 简单 hello world
"""
import logging
from pathlib import Path

import typer
import yaml

from my_mini_swe import package_dir
from my_mini_swe.agents.default import DefaultAgent
from my_mini_swe.config import get_config_from_spec
from my_mini_swe.environments.local import LocalEnvironment
from my_mini_swe.models.litellm_model import LitellmModel

app = typer.Typer()

@app.command()
def hello(
    name: str = typer.Argument("World", help="Name to greet"),
):
    """打印经典的 Hello World 信息。"""
    print(f"Hello, {name}!")

@app.command()
def main(
    task: str = typer.Option(
        ..., "-t", "--task", help="Task/problem statement", prompt=True
    ),
    model_name: str = typer.Option(
        "deepseek/deepseek-v4-flash",
        "-m",
        "--model",
        help="Model name with provider prefix",
    ),
):
    config = get_config_from_spec("default")

    agent = DefaultAgent(
        LitellmModel(model_name=model_name),
        LocalEnvironment(),
        output_path=Path("trajectory.json"),
        **config["agent"],
    )

    logging.basicConfig(level=logging.INFO)
    print("Agent starting, calling LLM API...", flush=True)
    agent.run(task=task)
    print("Done.", flush=True)
    return agent

if __name__ == "__main__":
    app()