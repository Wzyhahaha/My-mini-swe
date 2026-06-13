from my_mini_swe.trajectory import TrajectoryLogger


def test_logger_records_step_actions_observations_and_reflection():
    logger = TrajectoryLogger()

    logger.start_step(1)
    logger.record_state("plan", "enter")
    logger.record_model_message({"role": "assistant", "content": None})
    logger.record_actions([{"tool_name": "grep", "arguments": {"pattern": "x"}}])
    logger.record_observations([{"tool_name": "grep", "output": "hit", "returncode": 0}])
    logger.record_reflection({"tool_count": 1, "success_count": 1, "failure_count": 0, "exit_status": ""})
    logger.end_step()

    data = logger.serialize()

    assert len(data["steps"]) == 1
    step = data["steps"][0]
    assert step["step_id"] == 1
    assert step["states"][0]["state"] == "plan"
    assert step["actions"][0]["tool_name"] == "grep"
    assert step["observations"][0]["output"] == "hit"
    assert step["reflection"]["success_count"] == 1
    assert step["ended_at"] >= step["started_at"]


def test_logger_allows_recording_exception():
    logger = TrajectoryLogger()

    logger.start_step(2)
    logger.record_exception(ValueError("bad"))
    logger.end_step()

    step = logger.serialize()["steps"][0]
    assert step["exception"]["type"] == "ValueError"
    assert step["exception"]["message"] == "bad"
