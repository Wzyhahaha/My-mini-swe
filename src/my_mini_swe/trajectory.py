"""Step-level trajectory logging."""

import time
import traceback
from copy import deepcopy
from typing import Any


class TrajectoryLogger:
    def __init__(self):
        self.steps: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None

    def start_step(self, step_id: int) -> None:
        self._current = {
            "step_id": step_id,
            "started_at": time.time(),
            "ended_at": None,
            "states": [],
            "model_message": None,
            "actions": [],
            "observations": [],
            "reflection": {},
        }

    def end_step(self) -> None:
        if self._current is None:
            return
        self._current["ended_at"] = time.time()
        self.steps.append(self._current)
        self._current = None

    def record_state(self, state: str, event: str, **extra: Any) -> None:
        step = self._require_current()
        item = {"state": state, "event": event, "timestamp": time.time()}
        item.update(extra)
        step["states"].append(item)

    def record_model_message(self, message: dict) -> None:
        self._require_current()["model_message"] = deepcopy(message)

    def record_actions(self, actions: list[dict]) -> None:
        self._require_current()["actions"] = deepcopy(actions)

    def record_observations(self, observations: list[dict]) -> None:
        self._require_current()["observations"] = deepcopy(observations)

    def record_reflection(self, reflection: dict) -> None:
        self._require_current()["reflection"] = deepcopy(reflection)

    def record_exception(self, exc: Exception) -> None:
        self._require_current()["exception"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "timestamp": time.time(),
        }

    def serialize(self) -> dict:
        steps = deepcopy(self.steps)
        if self._current is not None:
            current = deepcopy(self._current)
            current["ended_at"] = time.time()
            steps.append(current)
        return {"steps": steps}

    def _require_current(self) -> dict[str, Any]:
        if self._current is None:
            self.start_step(len(self.steps) + 1)
        assert self._current is not None
        return self._current
