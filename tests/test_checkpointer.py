"""
Тести SqliteSaver-чекпоінтера Task_001 (test_checkpointer.py).

Перевіряють обов’язкові вимоги завдання щодо checkpointer:
- збереження стану між запитами (два "процеси": два графі з новими
  з’єднаннями з одного task_001-файла, один thread_id);
- відновлення після переривання: граф зупиняється на interrupt
  (HITL), "процес" завершується, новий граф відновлює стан через
  get_state() і продовжує виконання до транзакції;
- отримання знімка стану через get_state().

Усі тести - без зовнішніх API-викликів (MockFinancialLLM)).
"""
from __future__ import annotations

import sqlite3

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver

import trajectory_logger as _trajectory_logger
from mock_llm import MockFinancialLLM
from react_agent import build_react_agent
from tools import DOMAIN_TOOLS, transfer_funds
from trajectory_logger import TrajectoryLogger, set_trajectory_logger


@pytest.fixture(autouse=True)
def _isolated_trajectory(tmp_path):
    """Ізоляція: тести пишуть події в tmp-файл, а НЕ в здавальний
    trajectory.json."""
    previous = _trajectory_logger._logger
    set_trajectory_logger(TrajectoryLogger(path=tmp_path / "trajectory_test.json"))
    yield
    set_trajectory_logger(previous)


def _saver(db_path):
    """Нове з’єднання SqliteSaver на файлі (імітація "процесу")."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


def test_sqlite_persist_state_between_requests(tmp_path):
    """Стан між запитами зберігається в SqliteSaver: другий "процес"
    (нове з’єднання + новий граф) бачить історію першого запиту."""
    db = tmp_path / "persist_test.db"
    config = {"configurable": {"thread_id": "t-sqlite-persist"}}

    # "Процес 1": перший запит
    script1 = [
        AIMessage(content="", tool_calls=[{
            "name": "compound_interest",
            "args": {"principal": 100000, "rate": 12, "years": 2, "frequency": 1},
            "id": "p1",
        }]),
        AIMessage(content="Через 2 роки: 125 440.00 грн (дохід 25 440.00 грн)."),
    ]
    saver1 = _saver(db)
    graph1 = build_react_agent(
        DOMAIN_TOOLS, llm=MockFinancialLLM(tool_script=script1),
        checkpointer=saver1, enable_hitl=False,
    )
    state1 = graph1.invoke(
        {"messages": [HumanMessage(content="Розрахуй 100 000 грн на 2 роки під 12%.")]},
        config,
    )
    assert state1["step_count"] == 2
    # знімок стану через get_state()
    snap1 = graph1.get_state(config)
    assert snap1.values["step_count"] == 2
    assert any("125 440.00" in str(m.content) for m in snap1.values["messages"])
    # "процес 1" завершується: з’єднання закривається
    saver1.conn.close()

    # "Процес 2": другий запит у той самий thread - нове з’єднання, новий граф
    script2 = [
        AIMessage(content="", tool_calls=[{
            "name": "compound_interest",
            "args": {"principal": 100000, "rate": 12, "years": 3, "frequency": 1},
            "id": "p2",
        }]),
        AIMessage(content="Через 3 роки: 140 492.80 грн."),
    ]
    saver2 = _saver(db)
    graph2 = build_react_agent(
        DOMAIN_TOOLS, llm=MockFinancialLLM(tool_script=script2),
        checkpointer=saver2, enable_hitl=False,
    )
    # агент "знає" контекст: історія відновлена з бази, а не втрачена
    state2 = graph2.invoke(
        {"messages": [HumanMessage(content="А на 3 роки?")]},
        config,
    )
    contents = [str(m.content) for m in state2["messages"]]
    assert any("125 440.00" in c for c in contents), "Контекст першого запиту втрачено"
    assert any("140 492.80" in c for c in contents)
    # лічильник кроків накопичився з першого запиту (2) і додав 2 нові
    assert state2["step_count"] == 4
    # знімок стану другого "процесу"
    snap2 = graph2.get_state(config)
    assert len(snap2.values["messages"]) == len(state2["messages"])


def test_sqlite_restore_after_interrupt(tmp_path):
    """Відновлення після переривання: "процес 1" завершується на
    точці interrupt (HITL перед risky_tools); "процес 2" відновлює
    стан через get_state() і після затвердження виконує переказ."""
    db = tmp_path / "hitl_test.db"
    config = {"configurable": {"thread_id": "t-sqlite-restore"}}
    tools = DOMAIN_TOOLS + [transfer_funds]

    # "Процес 1": граф зупиняється перед risky_tools, потім "крахне"
    script1 = [
        AIMessage(content="", tool_calls=[{
            "name": "transfer_funds",
            "args": {"from_account": "ACC_A", "to_account": "ACC_B", "amount": 1000},
            "id": "h1",
        }]),
        AIMessage(content="Переказ виконано (після відновлення)."),
    ]
    saver1 = _saver(db)
    graph1 = build_react_agent(
        tools, llm=MockFinancialLLM(tool_script=script1),
        checkpointer=saver1, enable_hitl=True,
    )
    graph1.invoke({"messages": [HumanMessage(content="Перекажи 1000 з ACC_A на ACC_B.")]}, config)
    snap1 = graph1.get_state(config)
    assert snap1.next == ("risky_tools",), f"Очікувалось перервання, отримано: {snap1.next}"
    # до затвердження транзакції немає
    assert not any("TXN-" in str(m.content) for m in snap1.values["messages"])
    # "процес 1" завершується (імітація краху/переривання)
    saver1.conn.close()

    # "Процес 2": нове з’єднання + новий граф - відновлення через get_state()
    script2 = [AIMessage(content="Переказ виконано (після відновлення).")]
    saver2 = _saver(db)
    graph2 = build_react_agent(
        tools, llm=MockFinancialLLM(tool_script=script2),
        checkpointer=saver2, enable_hitl=True,
    )
    snap2 = graph2.get_state(config)
    assert snap2.next == ("risky_tools",), "Стан переривання не відновлено з SqliteSaver"
    # затвердження у новому "процесі"
    final = graph2.invoke(None, config)
    tool_msgs = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs and "TXN-ACC_A-ACC_B-1000" in tool_msgs[0].content