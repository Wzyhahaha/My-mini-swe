"""
mini-swe-agent的异常体系
所有异常都继承自 InterruptAgentFlow，表示“需要中断当前的Agent流程”。
"""

class InterruptAgentFlow(Exception):
    """
    中断Agent控制流的基类异常
    携带messages列表，可以在被捕获后追加到对话历史中
    """

    def __init__(self, *messages:dict):
        self.messages = messages
        super().__init__()

class Submitted(InterruptAgentFlow):
    """
    Agent认为自己完成了任务，提交结果
    """

class LimitsExceeded(InterruptAgentFlow):
    """
    Agent超过了开销或者步数限制
    """

class TimeExceeded(LimitsExceeded):
    """
    Agent超过了挂钟时间限制
    """

class UserInterruption(InterruptAgentFlow):
    """
    用户手动中断了Agent
    """

class FormatError(InterruptAgentFlow):
    """
    LLM的输出格式不符合预期
    """