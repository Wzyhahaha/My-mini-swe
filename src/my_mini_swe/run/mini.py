"""
mini-swe-agent CLI — 完整命令行入口。

用法：
    mini -t "your task" -m "deepseek/deepseek-chat"
    mini -c default.yaml -c model.model_kwargs.temperature=0.5
"""
import os 
from pathlib import Path

import typer
from rich.console import Console

from my_mini_swe.agents import get_agent
from my_mini_swe.config import builtin_config_dir, get_config_from_spec
from my_mini_swe.environments import get_environment
from my_mini_swe.models import get_model
from my_mini_swe.utils.serialize import UNSET, recursive_merge

console = Console(highlight=False)
app = typer.Typer()

@app.command()
def main(
    model_name: str | None = typer.Option(None, "-m", "--model", help="Model to use"),
    task: str | None = typer.Option(None, "-t", "--task", help="Task/problem statement"),
    cost_limit: float | None = typer.Option(None, "-l", "--cost-limit", help="Cost limit (0=unlimited)"),
    config_spec: list[str] = typer.Option(["default"], "-c", "--config", help="Config files or key=value pairs"),
    output: Path | None = typer.Option(None, "-o", "--output", help="Output trajectory file"),
):
    configs = [get_config_from_spec(spec) for spec in config_spec]

    configs.append({
        "agent": {
            "cost_limit": cost_limit if cost_limit is not None else UNSET,
            "output_path": output or UNSET,
        },
        "model": {
            "model_name": model_name or UNSET,
        },
    })

    config = recursive_merge(*configs)

    run_task = config.get("agent", {}).get("task") or task
    if not run_task:
        run_task = typer.prompt("What do you want to do?")
    
    model = get_model(config=config.get("model", {}))
    env = get_environment(config.get("environment", {}))
    agent = get_agent(model, env, config.get("agent", {}))

    agent.run(run_task)

    if output_path := config.get("agent", {}).get("output_path"):
        console.print(f"Saved trajectory to [bold green]'{output_path}'[/bold green]")
    
    return agent

if __name__ == "__main__":
    app()