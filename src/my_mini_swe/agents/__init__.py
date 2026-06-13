"""Agent implementations for my_mini_swe."""
def get_agent(model, env, config:  dict | None = None):
    """创建 DefaultAgent 实例函数"""
    from my_mini_swe.agents.default import DefaultAgent
    if config is None:
        config = {}
    return DefaultAgent(model, env, **config)