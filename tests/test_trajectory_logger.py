"""
Тести singleton JSON-логера траєкторії (test_trajectory_logger.py).

Перевіряють:
- структуру подій (усі поля) та інкремент event_id;
- що файл trajectory.json на диску містить валідний JSON із подією;
- що reset() очищує події і перезаписує файл порожньою структурою;
- потокобезпеку: паралельний запис кількох потоків не втрачає події.
"""
from __future__ import annotations

import json
import threading

import pytest

from trajectory_logger import EVENT_TYPES, TrajectoryLogger


def _make_logger(tmp_path):
    return TrajectoryLogger(path=tmp_path / "trajectory.json")


def test_log_event_fields_and_increment(tmp_path):
    """log_event додає подію зі всіма полями структури та інкрементує event_id."""
    logger = _make_logger(tmp_path)
    e1 = logger.log_event(thread_id="t1", agent="react", step=1, type="llm_call", data={"x": 1})
    e2 = logger.log_event(thread_id="t1", agent="react", step=2, type="tool_call",
                          data={"tool": "compound_interest"}, parent_step=1)
    assert e1["event_id"] == 1
    assert e2["event_id"] == 2
    for e in (e1, e2):
        assert e["thread_id"] == "t1"
        assert e["agent"] == "react"
        assert "timestamp" in e and e["timestamp"].endswith("Z")
        assert "step" in e
        assert e["type"] in EVENT_TYPES
        assert isinstance(e["data"], dict)
    assert e2["parent_step"] == 1
    assert e1["parent_step"] is None


def test_file_contains_valid_json(tmp_path):
    """Файл на диску містить валідний JSON із записаною подією."""
    logger = _make_logger(tmp_path)
    logger.log_event(thread_id="t1", agent="react", step=1, type="end", data={"final_message": "готово"})
    payload = json.loads((tmp_path / "trajectory.json").read_text(encoding="utf-8"))
    assert payload["project"] == "Task_001 Financial Agent"
    assert len(payload["events"]) == 1
    assert payload["events"][0]["type"] == "end"
    assert payload["events"][0]["data"]["final_message"] == "готово"


def test_reset_clears_events_and_file(tmp_path):
    """reset() очищує події і перезаписує файл порожньою структурою."""
    logger = _make_logger(tmp_path)
    logger.log_event(thread_id="t1", agent="react", step=1, type="llm_call")
    logger.log_event(thread_id="t1", agent="react", step=2, type="end")
    assert logger.count == 2
    logger.reset()
    assert logger.count == 0
    payload = json.loads((tmp_path / "trajectory.json").read_text(encoding="utf-8"))
    assert payload["events"] == []
    # event_id після reset знову починається з 1
    e = logger.log_event(thread_id="t2", agent="react", step=1, type="llm_call")
    assert e["event_id"] == 1


def test_invalid_event_type_raises(tmp_path):
    """Невідомий тип події не приймається."""
    logger = _make_logger(tmp_path)
    with pytest.raises(ValueError):
        logger.log_event(thread_id="t1", agent="react", step=1, type="bogus_type")


def test_thread_safety_no_lost_events(tmp_path):
    """Паралельний запис з кількох потоків не втрачає події (N подій → N записів)."""
    logger = _make_logger(tmp_path)
    n_threads, n_each = 4, 25

    def worker(tid: int):
        for i in range(n_each):
            logger.log_event(thread_id=f"t{tid}", agent="react", step=i, type="llm_call",
                             data={"thread": tid, "i": i})

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert logger.count == n_threads * n_each
    payload = json.loads((tmp_path / "trajectory.json").read_text(encoding="utf-8"))
    assert len(payload["events"]) == n_threads * n_each
    # event_id - унікальні, послідовні від 1
    ids = [e["event_id"] for e in payload["events"]]
    assert ids == list(range(1, n_threads * n_each + 1))
