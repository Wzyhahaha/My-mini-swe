"""测试异常体系"""
from my_mini_swe.exceptions import (
    InterruptAgentFlow, Submitted, LimitsExceeded,
    FormatError, UserInterruption,
)


def test_interrupt_carries_messages():
    msg = {"role": "exit", "content": "done"}
    exc = InterruptAgentFlow(msg)
    assert exc.messages == (msg,)
    assert exc.messages[0]["role"] == "exit"


def test_submitted_is_interrupt():
    assert issubclass(Submitted, InterruptAgentFlow)


def test_limits_exceeded():
    msg = {"role": "exit", "content": "too many steps"}
    exc = LimitsExceeded(msg)
    assert isinstance(exc, InterruptAgentFlow)


def test_format_error():
    msg = {"role": "user", "content": "bad format"}
    exc = FormatError(msg)
    assert isinstance(exc, InterruptAgentFlow)


def test_user_interruption():
    msg = {"role": "exit", "content": "stopped"}
    exc = UserInterruption(msg)
    assert isinstance(exc, InterruptAgentFlow)