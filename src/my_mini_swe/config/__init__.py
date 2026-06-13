"""
配置文件的查找、加载和解析
提供三种方式读取配置：
1. 文件路径：get_config_path()多路径查找
2. key=value：命令行风格的键值覆盖
3. 统一入口：get_config_from_spec()自动判断
"""

import json
import os
from pathlib import Path

import yaml

# 内置配置目录 = 当前文件所在目录

builtin_config_dir = Path(__file__).parent

def get_config_path(config_spec: str | Path) -> Path:
    """
    从多个候选路径中查找配置文件。
    查找优先级（从高到低）：
    1. 当前目录
    2. $MSWEA_CONFIG_DIR 环境变量
    3. 内置 config/目录
    4. 内置 config/extra/
    5. 内置 config/benchmarks/
    """
    config_spec = Path(config_spec)
    # 自动补全 .yaml后缀
    if config_spec.suffix != ".yaml":
        config_spec = config_spec.with_suffix(".yaml")
    
    candidates = [
        Path(config_spec),
        Path(os.getenv("MSWEA_CONFIG_DIR", ".")) / config_spec,
        builtin_config_dir / config_spec,
        builtin_config_dir / "extra" / config_spec,
        builtin_config_dir / "benchmarks" / config_spec,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate
    
    raise FileNotFoundError(
        f"Could not find config file for '{config_spec}'"
        f"tried: {[str(c) for c in candidates]}"
    )

def _key_value_spec_to_nested_dict(config_spec: str) -> dict:
    """
    将key=value格式的字符串解析为嵌套字典。
    示例:
    "model.model_kwargs.temperature=0.5"
    → {"model": {"model_kwargs": {"temperature": 0.5}}}

    value 会尝试用 json.loads 解析类型：
    - "3" → int 3
    - "true" → bool True
    - "hello" → str "hello"（解析失败，保留字符串）
    """
    key, value = config_spec.split("=", 1)

    # 尝试解析 value 的类型
    try:
        value = json.loads(value)
    except json.JSONDecodeError:
        pass

    # 按 . 分割key，逐级嵌套
    keys = key.split(".")
    result = {}
    current = result
    for k in keys[:-1]:
        current[k] = {}
        current = current[k]
    current[keys[-1]] = value

    return result

def get_config_from_spec(config_spec: str | Path) -> dict:
    """
    从配置描述加载配置
    两种输入格式：
    1. key=value -> 解析为嵌套字典
    2. 文件路径 -> YAML加载
    """

    if isinstance(config_spec, str) and "=" in config_spec:
        return _key_value_spec_to_nested_dict(config_spec)

    path = get_config_path(config_spec)
    return yaml.safe_load(path.read_text())