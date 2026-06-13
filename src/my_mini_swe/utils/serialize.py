"""
字典递归合并工具
提供UNEST哨兵值和recursive_merge函数，
用于合并多层级的配置字典
"""
from typing import Any

UNSET = object()

def recursive_merge(*dictionaries: dict | None) -> dict:
    """
    递归合并多个字典
    后面的字典覆盖前面的字典，嵌套字典会被递归合并（不是直接覆盖）。
    UNSET值会被直接跳过（保留旧值）
    """
    if not dictionaries:
        return {}
    
    result: dict[str, Any] = {}
    for d in dictionaries:
        if d is None:
            continue
        for key, value in d.items():
            # 哨兵值，跳过，保留旧值
            if value is UNSET:
                continue
            # 新旧值都是dict -> 递归合并
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = recursive_merge(result[key], value)
            # 新值是dict（但key不存在） -> 递归处理以过滤内部 UNSET
            elif isinstance(value, dict):
                result[key] = recursive_merge(value)
            # 普通值 -> 直接覆盖
            else:
                result[key] = value
        
    return result