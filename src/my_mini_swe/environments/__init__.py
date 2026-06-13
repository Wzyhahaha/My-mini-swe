"""Environment implementations for my_mini_swe."""

def get_environment(config: dict | None = None):
    """创建 LocalEnvironment 实例的工厂函数（简化版）"""

    from my_mini_swe.environments.local import LocalEnvironment

    if config is None:
        config = {}
    return LocalEnvironment(**config)