"""
Тести ReAct-циклу, захисних механізмів, HITL та RAG-вибору (test_react.py).

Усі тести виконуються БЕЗ зовнішніх API-викликів - через MockFinancialLLM
(mock/fake chat model із bind_tools), 5 доменними інструментами,
transfer_funds та стабом search_knowledge_base (детермінований локальний
пошук без мережі).
"""
from __future__ import annotations

import json
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from mock_llm import MockFinancialLLM
from rag import deterministic_search_knowledge_base
from react_agent import SYSTEM_PROMPT, build_react_agent, hitl_rejection_message, invoke_with_timeout, log_hitl_event
from tools import DOMAIN_TOOLS, transfer_funds
import trajectory_logger as _trajectory_logger
from trajectory_logger import TrajectoryLogger, get_trajectory_logger, set_trajectory_logger

# Стаб RAG: детермінований локальний пошук (без embeddings/мережі)
RAG_STUB = deterministic_search_knowledge_base


@pytest.fixture(autouse=True)
def _isolated_trajectory(tmp_path):
    """Ізоляція: тести пишуть події в tmp-файл, а НЕ в здавальний
    trajectory.json (singleton-логер за замовчуванням пише в BASE_DIR)."""
    previous = _trajectory_logger._logger
    set_trajectory_logger(TrajectoryLogger(path=tmp_path / "trajectory_test.json"))
    yield
    set_trajectory_logger(previous)


def _final(state) -> AIMessage:
    return state["messages"][-1]


# ---------------------------------------------------------------------------
# 1. Передача SYSTEM_PROMPT у виклик LLM
# ---------------------------------------------------------------------------

def test_system_prompt_passed_to_llm():
    """У першому виклику LLM першим повідомленням є SystemMessage з SYSTEM_PROMPT."""
    llm = MockFinancialLLM(tool_script=[AIMessage(content="Готово.")])
    graph = build_react_agent(
        DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False,
    )
    graph.invoke({"messages": [HumanMessage(content="Привіт")]},
                 {"configurable": {"thread_id": "t-sp"}})
    assert llm.invoked_messages, "LLM не була викликана"
    first = llm.invoked_messages[0][0]
    assert isinstance(first, SystemMessage)
    assert SYSTEM_PROMPT in first.content


# ---------------------------------------------------------------------------
# 2. Успішний ReAct-цикл
# ---------------------------------------------------------------------------

def test_successful_react_cycle():
    """LLM → tool_call compound_interest → ToolMessage → фінальна відповідь."""
    llm = MockFinancialLLM(tool_script=[
        AIMessage(content="", tool_calls=[{
            "name": "compound_interest",
            "args": {"principal": 100000, "rate": 12, "years": 5, "frequency": 1},
            "id": "call-1",
        }]),
        AIMessage(content="Через 5 років сума складе 176 234.17 грн."),
    ])
    graph = build_react_agent(
        DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False,
    )
    state = graph.invoke(
        {"messages": [HumanMessage(content="Розрахуй складний відсоток")]},
        {"configurable": {"thread_id": "t-cycle"}},
    )
    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    parsed = json.loads(tool_msgs[0].content)
    assert parsed["status"] == "success"
    assert parsed["data"]["final_amount"] == 176234.17
    assert state["step_count"] == 2
    assert _final(state).content == "Через 5 років сума складе 176 234.17 грн."


# ---------------------------------------------------------------------------
# 3. Рішення щодо RAG: агент самостійно звертається до KB
# ---------------------------------------------------------------------------

def test_rag_decision_tool_call():
    """На доменне запитання про ОВДП mock-LLM ініціює tool_call до
    search_knowledge_base, отримує результат і формує відповідь."""
    llm = MockFinancialLLM(tool_script=[
        AIMessage(content="", tool_calls=[{
            "name": "search_knowledge_base",
            "args": {"query": "яка дохідність ОВДП закладена для базового сценарію"},
            "id": "call-rag-1",
        }]),
        AIMessage(content="За базою знань, для базового сценарію закладено 13.5% річних."),
    ])
    graph = build_react_agent(
        [RAG_STUB] + DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False,
    )
    state = graph.invoke(
        {"messages": [HumanMessage(content="Яка дохідність ОВДП закладена для базового сценарію?")]},
        {"configurable": {"thread_id": "t-rag"}},
    )
    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    parsed = json.loads(tool_msgs[0].content)
    assert parsed["status"] == "success"
    sources = [r["source"] for r in parsed["data"]["results"]]
    assert "03_ovdp.md" in sources
    assert "13.5" in _final(state).content


# ---------------------------------------------------------------------------
# 4. Захисний механізм max_steps
# ---------------------------------------------------------------------------

def test_max_steps_guard():
    """Mock-LLM нескінченно викликає різні інструменти → граф зупиняється
    на max_steps і встановлює stop_reason."""
    tickers = ["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN"]
    llm = MockFinancialLLM(tool_script=[
        AIMessage(content="", tool_calls=[{
            "name": "stock_price", "args": {"ticker": tickers[i % 5]}, "id": f"m{i}",
        }])
        for i in range(30)
    ])
    graph = build_react_agent(
        DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False, max_steps=5,
    )
    state = graph.invoke(
        {"messages": [HumanMessage(content="Ціни")]},
        {"configurable": {"thread_id": "t-max"}},
    )
    assert state["stop_reason"] == "max_steps"
    assert state["step_count"] == 5
    assert "максимальну кількість кроків" in _final(state).content


# ---------------------------------------------------------------------------
# 5. Захисний механізм детекції повторів
# ---------------------------------------------------------------------------

def test_repeat_detection_guard():
    """Mock-LLM 3 рази поспіль викликає stock_price(ticker='AAPL') → граф
    перериває цикл із повідомленням про повторний виклик."""
    llm = MockFinancialLLM(tool_script=[
        AIMessage(content="", tool_calls=[{
            "name": "stock_price", "args": {"ticker": "AAPL"}, "id": f"r{i}",
        }])
        for i in range(5)
    ])
    graph = build_react_agent(
        DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False,
    )
    state = graph.invoke(
        {"messages": [HumanMessage(content="Ціна AAPL")]},
        {"configurable": {"thread_id": "t-repeat"}},
    )
    assert state["stop_reason"] == "repeat_detected"
    assert "ідентичні виклики" in _final(state).content


# ---------------------------------------------------------------------------
# 6. HITL: interrupt_before=["risky_tools"]
# ---------------------------------------------------------------------------

def test_hitl_interrupt_approve_and_reject():
    """При виклику transfer_funds граф зупиняється перед risky_tools;
    тестується затвердження (invoke(None)) та відхилення (update_state +
    ToolMessage-відхилення з tool_call_id - інакше OpenAI-сумісні API
    повертають 400 на наступному виклику LLM)."""
    tools = DOMAIN_TOOLS + [transfer_funds]

    # --- Затвердження ---
    llm_approve = MockFinancialLLM(tool_script=[
        AIMessage(content="", tool_calls=[{
            "name": "transfer_funds",
            "args": {"from_account": "ACC_001", "to_account": "ACC_002", "amount": 5000},
            "id": "h1",
        }]),
        AIMessage(content="Переказ виконано."),
    ])
    graph = build_react_agent(tools, llm=llm_approve, checkpointer=MemorySaver(), enable_hitl=True)
    config = {"configurable": {"thread_id": "t-hitl-approve"}}
    graph.invoke({"messages": [HumanMessage(content="Перекажи 5000 з ACC_001 на ACC_002")]}, config)
    snapshot = graph.get_state(config)
    assert snapshot.next == ("risky_tools",), f"Очікувалося переривання, отримано: {snapshot.next}"
    # до затвердження transfer_funds НЕ виконано
    assert not any(isinstance(m, ToolMessage) for m in snapshot.values["messages"])
    # затвердження
    final = graph.invoke(None, config)
    tool_msgs = [m for m in final["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs and "TXN-ACC_001-ACC_002-5000" in tool_msgs[0].content
    assert _final(final).content == "Переказ виконано."

    # --- Відхилення ---
    llm_reject = MockFinancialLLM(tool_script=[
        AIMessage(content="", tool_calls=[{
            "name": "transfer_funds",
            "args": {"from_account": "ACC_001", "to_account": "ACC_002", "amount": 5000},
            "id": "h2",
        }]),
        AIMessage(content="Переказ скасовано за відхиленням користувача."),
    ])
    graph2 = build_react_agent(tools, llm=llm_reject, checkpointer=MemorySaver(), enable_hitl=True)
    config2 = {"configurable": {"thread_id": "t-hitl-reject"}}
    graph2.invoke({"messages": [HumanMessage(content="Перекажи 5000 з ACC_001 на ACC_002")]}, config2)
    snapshot2 = graph2.get_state(config2)
    assert snapshot2.next == ("risky_tools",)
    last_ai = next(
        m for m in reversed(snapshot2.values["messages"])
        if isinstance(m, AIMessage) and m.tool_calls
    )
    graph2.update_state(
        config2,
        {"messages": [hitl_rejection_message(last_ai.tool_calls[0], "Користувач відхилив переказ коштів.")]},
        as_node="risky_tools",
    )
    final2 = graph2.invoke(None, config2)
    # transfer_funds НЕ виконано - жодного ToolMessage з TXN
    assert not any(isinstance(m, ToolMessage) and "TXN-" in m.content for m in final2["messages"])
    # Відхилення - ToolMessage type="rejected" з відповідним tool_call_id
    rejection = [
        m for m in final2["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == last_ai.tool_calls[0]["id"]
    ]
    assert rejection, "Відсутня ToolMessage-відповідь на tool_call відхиленої операції"
    assert json.loads(rejection[0].content)["error"]["type"] == "rejected"
    assert "скасовано" in _final(final2).content.lower()


# ---------------------------------------------------------------------------
# 7. HITL-події траєкторії (interrupt / approval / rejection)
# ---------------------------------------------------------------------------

def test_hitl_events_logged_to_trajectory():
    """log_hitl_event записує в JSON-лог події interrupt/approval/rejection
    з прив'язкою до thread_id (аудиторський ланцюг ризикової операції)."""
    config = {"configurable": {"thread_id": "t-hitl-audit"}}
    log_hitl_event(config, "interrupt", "граф зупинено перед risky_tools")
    log_hitl_event(config, "approval", "користувач затвердив переказ")
    # відновлений логер з фікстури _isolated_trajectory
    logger = _trajectory_logger._logger
    events = [e for e in logger.events if e["thread_id"] == "t-hitl-audit"]
    assert [e["type"] for e in events] == ["interrupt", "approval"]
    assert events[0]["agent"] == "react"
    assert events[0]["data"]["detail"] == "граф зупинено перед risky_tools"


def test_hitl_event_invalid_kind_raises():
    """Невідомий тип події HITL не приймається."""
    with pytest.raises(ValueError):
        log_hitl_event({"configurable": {"thread_id": "x"}}, "bogus_kind", "деталь")


# ---------------------------------------------------------------------------
# 8. Поведінка гілки після зупинки захисним механізмом (stop_reason)
# ---------------------------------------------------------------------------

def test_guard_stop_stays_stopped_without_new_message():
    """Після зупинки max_steps виклик invoke(None) БЕЗ нового запиту
    завершує граф одразу: LLM не викликається, stop_reason зберігається."""
    # Різні тікери - щоб спрацював саме max_steps, а не детекція повторів
    llm = MockFinancialLLM(tool_script=[
        AIMessage(content="", tool_calls=[{
            "name": "stock_price",
            "args": {"ticker": ["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN"][i % 5]},
            "id": f"g{i}",
        }])
        for i in range(10)
    ])
    graph = build_react_agent(
        DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False, max_steps=5,
    )
    config = {"configurable": {"thread_id": "t-stuck"}}
    graph.invoke({"messages": [HumanMessage(content="Ціни")]}, config)
    state = graph.invoke(None, config)
    assert state["stop_reason"] == "max_steps"
    assert state["step_count"] == 5
    # LLM не викликано: з 10 записів скрипта вичерпано лише 5
    assert len(llm._tool_script) == 5


def test_new_user_message_resumes_after_guard_stop():
    """НОВИЙ запит користувача після зупинки max_steps знімає stop_reason
    і скидає лічильник кроків - розмова продовжується."""
    llm = MockFinancialLLM(tool_script=[
        AIMessage(content="", tool_calls=[{
            "name": "stock_price",
            "args": {"ticker": ["AAPL", "MSFT"][i % 2]}, "id": "r0",
        }])
        for i in range(5)
    ] + [AIMessage(content="Оновлена відповідь після відновлення розмови.")])
    graph = build_react_agent(
        DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False, max_steps=5,
    )
    config = {"configurable": {"thread_id": "t-resume"}}
    graph.invoke({"messages": [HumanMessage(content="Ціни")]}, config)
    assert graph.get_state(config).values.get("stop_reason") == "max_steps"
    state = graph.invoke(
        {"messages": [HumanMessage(content="Продовж: поясни результат")]}, config,
    )
    assert state.get("stop_reason") is None, "stop_reason має бути знято новим запитом"
    assert state["step_count"] == 1
    assert _final(state).content == "Оновлена відповідь після відновлення розмови."


# ---------------------------------------------------------------------------
# 9. Бюджет детекції повторів скидається при відновленні розмови
# ---------------------------------------------------------------------------

def test_repeat_budget_reset_on_resume():
    """Після зупинки repeat_detected НОВИЙ запит користувача повторює
    той самий виклик інструмента - граф НЕ зупиняє його одразу:
    recent_calls скинуто разом зі stop_reason (повний новий бюджет)."""
    llm = MockFinancialLLM(tool_script=[
        # Перший хід: 3 ідентичні виклики → зупинка на 3-му (repeat_limit=3),
        # виконаються лише 2 (ToolMessages).
        AIMessage(content="", tool_calls=[{
            "name": "stock_price",
            "args": {"ticker": "AAPL"}, "id": f"rr{i}",
        }])
        for i in range(3)
    ] + [
        # Новий хід: 1 виклик (повний новий бюджет детекції) + фінал.
        AIMessage(content="", tool_calls=[{
            "name": "stock_price",
            "args": {"ticker": "AAPL"}, "id": "rr-resume",
        }]),
        AIMessage(content="Готово після відновлення."),
    ])
    graph = build_react_agent(
        DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False, max_steps=20,
    )
    config = {"configurable": {"thread_id": "t-resume-repeat"}}
    graph.invoke({"messages": [HumanMessage(content="Ціна AAPL")]}, config)
    assert graph.get_state(config).values.get("stop_reason") == "repeat_detected"
    state = graph.invoke(
        {"messages": [HumanMessage(content="Повторно: ціна AAPL")]}, config,
    )
    assert state.get("stop_reason") is None, "Новий хід зупинено старими сигнатурами"
    assert _final(state).content == "Готово після відновлення."
    # 2 виклики у першому ході + 1 у новому
    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 3


# ---------------------------------------------------------------------------
# 10. Зовнішній таймаут ReAct-графу (invoke_with_timeout, stop_node="llm")
# ---------------------------------------------------------------------------

class _SlowReActLLM(MockFinancialLLM):
    """ReAct-LLM, що «зависає» - імітує повільний зовнішній виклик."""

    def __init__(self, script, delay: float) -> None:
        super().__init__(name="react-slow", tool_script=script)
        self._delay = delay

    def invoke(self, messages, config=None):
        out = super().invoke(messages, config)
        time.sleep(self._delay)
        return out


def test_react_outer_timeout():
    """Зовнішній таймаут ReAct-графу (stop_node='llm', agent='react')
    спрацьовує: TimeoutError кидається, у логі траєкторії - подія
    error (type='timeout'). Персистентний запис stop_reason - best-effort
    (race з фоновим потоком задокументовано в invoke_with_timeout)."""
    llm = _SlowReActLLM([AIMessage(content="Готово.")], delay=1.0)
    graph = build_react_agent(
        DOMAIN_TOOLS, llm=llm, checkpointer=MemorySaver(), enable_hitl=False,
    )
    config = {"configurable": {"thread_id": "t-react-timeout"}}
    with pytest.raises(Exception) as exc_info:
        invoke_with_timeout(
            graph, {"messages": [HumanMessage(content="Привіт")]}, config,
            timeout=0.2, stop_node="llm", agent="react",
        )
    assert "Timeout" in type(exc_info.value).__name__
    # Фоновий потік має дожити (llm-крок завершиться, граф піде в END):
    # очікуємо подію 'end' замість фіксованого sleep.
    logger = get_trajectory_logger()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if any(e["thread_id"] == "t-react-timeout" and e["type"] == "end"
               for e in logger.events):
            break
        time.sleep(0.1)
    timeout_events = [
        e for e in logger.events
        if e["thread_id"] == "t-react-timeout" and e["type"] == "error"
        and e["data"].get("type") == "timeout"
    ]
    assert timeout_events, "Не записано подію error (type='timeout') в лог траєкторії"
    assert timeout_events[0]["agent"] == "react"
