"""
Потокобезпечний singleton JSON-логер траєкторії виконання агента Task_001.

Єдиний екземпляр на процес (get_trajectory_logger()) спільно
використовують і головний Plan-and-Execute граф, і всі внутрішні
ReAct-підграфи в executor - усі події потрапляють в один
trajectory.json.

Структура артефакту trajectory.json:
{
  "project": "Task_001 Financial Agent",
  "events": [
    {
      "event_id": 1,
      "timestamp": "2026-12-08T12:00:00Z",
      "thread_id": "pand_exec_full_step_0",
      "agent": "react",
      "parent_step": 1,
      "step": 1,
      "type": "llm_call",
      "data": {}
    }
  ]
}

Файл перезаписується на диск після кожної події
(ensure_ascii=False, indent=2); потокобезпека - threading.Lock.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import config

PROJECT_NAME = "Task_001 Financial Agent"
TRAJECTORY_PATH = config.SRC_DIR / "trajectory.json"

# Допустимі типи подій траєкторії
EVENT_TYPES: tuple[str, ...] = (
    "planner",
    "llm_call",
    "tool_call",
    "tool_result",
    "replanner",
    "interrupt",
    "approval",
    "rejection",
    "guard_stop",
    "end",
    "error",
)


class TrajectoryLogger:
    """JSON-логер траєкторії з потоковим записом на диск."""

    def __init__(self, path: Optional[Path] = None, project: str = PROJECT_NAME) -> None:
        self._path = Path(path) if path is not None else TRAJECTORY_PATH
        self._project = project
        self._lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._reset_locked()

    def reset(self) -> None:
        """Очистити події та перезаписати файл порожньою структурою."""
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._events = []
        self._write_locked()

    def _write_locked(self) -> None:
        payload = {"project": self._project, "events": self._events}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def log_event(
        self,
        *,
        thread_id: str,
        agent: str,
        step: int,
        type: str,
        data: Optional[dict[str, Any]] = None,
        parent_step: Optional[int] = None,
    ) -> dict[str, Any]:
        """Додати подію в журнал і одразу записати файл на диск.

        thread_id - ідентифікатор поточного потоку стану графа;
        agent - назва агента (react / planner / replanner / pe);
        parent_step - номер кроку плану P&E, для якого виконується
        внутрішній ReAct-підграф (None - подія зовнішнього графа);
        step - номер кроку в межах поточного ReAct-циклу.
        """
        if type not in EVENT_TYPES:
            raise ValueError(f"Невідомий тип події траєкторії: {type!r}")
        with self._lock:
            event = {
                "event_id": len(self._events) + 1,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "thread_id": thread_id,
                "agent": agent,
                "parent_step": parent_step,
                "step": step,
                "type": type,
                "data": data or {},
            }
            self._events.append(event)
            self._write_locked()
        return event

    @property
    def events(self) -> list[dict[str, Any]]:
        """Копія поточного списку подій."""
        with self._lock:
            return list(self._events)

    @property
    def count(self) -> int:
        """Кількість подій у журналі."""
        with self._lock:
            return len(self._events)


# --- Singleton на процес -----------------------------------------------------

_logger: Optional[TrajectoryLogger] = None
_logger_lock = threading.Lock()


def get_trajectory_logger() -> TrajectoryLogger:
    """Повернути єдиний екземпляр логера для процесу."""
    global _logger
    with _logger_lock:
        if _logger is None:
            _logger = TrajectoryLogger()
        return _logger


def set_trajectory_logger(logger: Optional[TrajectoryLogger]) -> None:
    """Замінити singleton логера (для тестів: переадресація запису в tmp-файл,
    щоб тести НЕ торкались здавального артефакту trajectory.json).

    logger=None - повернення до лінивого створення за замовчуванням.
    """
    global _logger
    with _logger_lock:
        _logger = logger
