"""
Тести Plan-and-Execute агента (test_plan_execute.py). Усі тести - mock-LLM.

Перевіряють:
- успішне проходження плану з 2 кроків і формування фінального тексту в replanner;
- валідність Plan (tool_hint непорожнє, 1 <= len(steps) <= MAX_PLAN_STEPS,
  монотонні step_number; ValidationError для плану на 9 кроків і нетипових номерів);
- фолбек ok=False, якщо підграф завершився без ToolMessage або через stop_reason;
- адаптацію плану в replanner, коли executor повертає ok=False (невідомий тікер),
  та зупинку при досягненні max_replans=3;
- адаптацію плану БЕЗ помилки (крок ok=True, модель додає кроки);
- ізоляцію thread_id: два послідовні запуски ПЕ-графу (різні run_id)
  не ділять стан підграфів - другий запуск стартує зі step_count == 0.
"""
from __future__ import annotations

import time

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from config import AGENTS_LIMITS
from mock_llm import MockFinancialLLM
from plan_execute_agent import build_plan_execute_agent
from react_agent import invoke_with_timeout
from rag import deterministic_search_knowledge_base
from schemas import Plan, PlanStep, ReplanDecision
from tools import DOMAIN_TOOLS
import trajectory_logger as _trajectory_logger
from trajectory_logger import TrajectoryLogger, get_trajectory_logger, set_trajectory_logger

TOOLS = DOMAIN_TOOLS + [deterministic_search_knowledge_base]


@pytest.fixture(autouse=True)
def _isolated_trajectory(tmp_path):
    """Ізоляція: тести пишуть події в tmp-файл, а НЕ в здавальний
    trajectory.json (singleton-логер за замовчуванням пише в BASE_DIR)."""
    previous = _trajectory_logger._logger
    set_trajectory_logger(TrajectoryLogger(path=tmp_path / "trajectory_test.json"))
    yield
    set_trajectory_logger(previous)


def _build_pe(planner_script, replanner_script, executor_script, thread="pe-test"):
    """Зібрати ПЕ-граф з mock-LLM для трьох ролей."""
    planner_llm = MockFinancialLLM(name="planner", structured_script=list(planner_script))
    replanner_llm = MockFinancialLLM(name="replanner", structured_script=list(replanner_script))
    executor_llm = MockFinancialLLM(name="executor", tool_script=list(executor_script))
    graph = build_plan_execute_agent(
        tools=TOOLS,
        planner_llm=planner_llm,
        replanner_llm=replanner_llm,
        executor_llm=executor_llm,
        checkpointer=MemorySaver(),
    )
    return graph, {"configurable": {"thread_id": thread}}


def _tool_call_msg(name, args, cid):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid}])


# ---------------------------------------------------------------------------
# 1. Успішне проходження плану з 2 кроків
# ---------------------------------------------------------------------------

def test_two_step_plan_completes():
    graph, config = _build_pe(
        planner_script=[Plan(goal="Розрахунок депозиту та інфляції", steps=[
            PlanStep(step_number=1, description="Розрахунок складного відсотка депозиту",
                     tool_hint="compound_interest", expected_output="Сума через 5 років"),
            PlanStep(step_number=2, description="Коригування суми на інфляцію",
                     tool_hint="inflation_adjust", expected_output="Сума з урахуванням інфляції"),
        ])],
        replanner_script=[ReplanDecision(
            should_continue=True, reason="Залишився один крок - коригування на інфляцію.",
            updated_steps=[PlanStep(step_number=1, description="Коригування суми на інфляцію",
                                    tool_hint="inflation_adjust", expected_output="Сума з урахуванням інфляції")],
        )],
        executor_script=[
            _tool_call_msg("compound_interest",
                           {"principal": 100000, "rate": 12, "years": 5, "frequency": 1}, "e1"),
            AIMessage(content="Депозит: 176 234.17 грн (дохід 76 234.17 грн)."),
            _tool_call_msg("inflation_adjust", {"amount": 100000, "years": 3, "rate": 9}, "e2"),
            AIMessage(content="Інфляція: 129 502.90 грн."),
        ],
    )
    state = graph.invoke({"goal": "Розрахуй дохід по депозиту та коригуй на інфляцію"}, config)
    assert state.get("final_answer"), "Фінальна відповідь не сформована"
    assert state.get("executed_counter") == 2
    assert "176 234.17" in state["final_answer"]
    assert "129 502.90" in state["final_answer"]
    # replanner подія з'явилася в логері
    logger = get_trajectory_logger()
    assert any(e["type"] == "replanner" for e in logger.events)
    assert any(e["type"] == "planner" for e in logger.events)


# ---------------------------------------------------------------------------
# 2. Валідність Plan (Pydantic-рівень + правила плану)
# ---------------------------------------------------------------------------

def test_plan_valid_structure():
    """Кожний крок містить step_number, description, tool_hint (непорожнє),
    expected_output; 1 <= len(steps) <= MAX_PLAN_STEPS."""
    plan = Plan(goal="Тест", steps=[
        PlanStep(step_number=1, description="Крок 1", tool_hint="compound_interest",
                 expected_output="Результат 1"),
        PlanStep(step_number=2, description="Крок 2", tool_hint="stock_price",
                 expected_output="Результат 2"),
    ])
    assert 1 <= len(plan.steps) <= AGENTS_LIMITS.MAX_PLAN_STEPS
    for s in plan.steps:
        assert s.step_number and s.description and s.tool_hint and s.expected_output


def test_plan_too_many_steps_invalid():
    """ValidationError для плану на 9 кроків (MAX_PLAN_STEPS = 8)."""
    with pytest.raises(ValidationError):
        Plan(goal="Тест", steps=[
            PlanStep(step_number=i + 1, description=f"Крок {i + 1}",
                     tool_hint="compound_interest", expected_output="...")
            for i in range(9)
        ])


def test_plan_bad_step_numbers_invalid():
    """Нетипові step_number (не послідовні від 1) - ValidationError."""
    with pytest.raises(ValidationError):
        Plan(goal="Тест", steps=[
            PlanStep(step_number=1, description="А", tool_hint="a", expected_output="x"),
            PlanStep(step_number=3, description="Б", tool_hint="b", expected_output="y"),
        ])
    with pytest.raises(ValidationError):
        Plan(goal="Тест", steps=[
            PlanStep(step_number=2, description="А", tool_hint="a", expected_output="x"),
            PlanStep(step_number=3, description="Б", tool_hint="b", expected_output="y"),
        ])


def test_plan_empty_tool_hint_invalid():
    """tool_hint - обов'язкове ненульове поле (кожен крок - інструмент)."""
    with pytest.raises(ValidationError):
        Plan(goal="Тест", steps=[
            PlanStep(step_number=1, description="Крок без інструмента",
                     tool_hint="", expected_output="..."),
        ])


def test_replan_decision_requires_steps_when_continue():
    with pytest.raises(ValidationError):
        ReplanDecision(should_continue=True, reason="Продовжуємо", updated_steps=None)
    with pytest.raises(ValidationError):
        ReplanDecision(should_continue=True, reason="Продовжуємо", updated_steps=[])


# ---------------------------------------------------------------------------
# 3. Фолбек ok=False: без ToolMessage / через stop_reason
# ---------------------------------------------------------------------------

def test_executor_fallback_no_tool_message():
    """Підграф завершився без ToolMessage → ok=False (no_tool_call)."""
    graph, config = _build_pe(
        planner_script=[Plan(goal="Розрахунок", steps=[
            PlanStep(step_number=1, description="Розрахунок депозиту",
                     tool_hint="compound_interest", expected_output="Сума"),
        ])],
        replanner_script=[ReplanDecision(
            should_continue=False,
            reason="Крок не виконано (жодного виклику інструментів) - припиняю роботу.",
        )],
        executor_script=[AIMessage(content="Мені бракує даних, не викликаю інструментів.")],
    )
    state = graph.invoke({"goal": "Розрахуй депозит"}, config)
    values = graph.get_state(config).values
    item = values["executed_results"]["step_0"]
    assert item["ok"] is False
    assert "no_tool_call" in item["output"]
    assert "ПОМИЛКА" in state["final_answer"]


def test_executor_fallback_stop_reason():
    """Підграф зупинений через max_steps → ok=False (stop_reason)."""
    llm_loop = [
        _tool_call_msg("stock_price", {"ticker": ["AAPL", "MSFT"][i % 2]}, f"l{i}")
        for i in range(20)
    ]
    graph, config = _build_pe(
        planner_script=[Plan(goal="Ціни", steps=[
            PlanStep(step_number=1, description="Отримання ціни",
                     tool_hint="stock_price", expected_output="Ціна"),
        ])],
        replanner_script=[ReplanDecision(
            should_continue=False, reason="Підграф вийшов за ліміт кроків - припиняю.",
        )],
        executor_script=llm_loop,
        thread="pe-stopreason",
    )
    state = graph.invoke({"goal": "Отримай ціну"}, config)
    values = graph.get_state(config).values
    item = values["executed_results"]["step_0"]
    assert item["ok"] is False
    assert "max_steps" in item["output"]


# ---------------------------------------------------------------------------
# 4. Адаптація плану при помилці + зупинка при max_replans
# ---------------------------------------------------------------------------

def test_replanner_adapts_on_error():
    """executor повертає ok=False (невідомий тікер XYZ) → replanner
    перебудовує план на пошук середньоринкової дохідності через RAG."""
    graph, config = _build_pe(
        planner_script=[Plan(goal="Оцінити дохідність XYZ", steps=[
            PlanStep(step_number=1, description="Поточна ціна акції XYZ",
                     tool_hint="stock_price", expected_output="Ціна XYZ"),
        ])],
        replanner_script=[
            ReplanDecision(
                should_continue=True,
                reason="Тікер XYZ невідомий - використовую середньоринкову дохідність із бази знань.",
                updated_steps=[
                    PlanStep(step_number=1, description="Пошук середньоринкової дохідності акцій у KB",
                             tool_hint="search_knowledge_base", expected_output="Середня дохідність"),
                    PlanStep(step_number=2, description="Розрахунок за середньою дохідністю 9%",
                             tool_hint="compound_interest", expected_output="Очікувана сума"),
                ],
            ),
            ReplanDecision(
                should_continue=True, reason="Залишився розрахунковий крок.",
                updated_steps=[PlanStep(step_number=1, description="Розрахунок за середньою дохідністю 9%",
                                        tool_hint="compound_interest", expected_output="Очікувана сума")],
            ),
            ReplanDecision(
                should_continue=False,
                reason="Усі доступні кроки виконано; невідомий тікер XYZ компенсовано середньоринковою дохідністю.",
            ),
        ],
        executor_script=[
            _tool_call_msg("stock_price", {"ticker": "XYZ"}, "x1"),
            AIMessage(content="Тікер XYZ не знайдено в ринкових даних."),
            _tool_call_msg("search_knowledge_base",
                           {"query": "середньоринкова дохідність акцій"}, "x2"),
            AIMessage(content="Середня очікувана дохідність акцій - 9% річних."),
            _tool_call_msg("compound_interest",
                           {"principal": 100000, "rate": 9, "years": 5, "frequency": 1}, "x3"),
            AIMessage(content="Очікувана сума через 5 років: 153 862.40 грн."),
        ],
    )
    state = graph.invoke({"goal": "Оціни дохідність акцій XYZ на 5 років"}, config)
    values = graph.get_state(config).values
    assert values["executed_results"]["step_0"]["ok"] is False
    assert "not_found" in values["executed_results"]["step_0"]["output"]
    assert values["executed_counter"] == 3
    # replanner збільшив кількість адаптацій (план змістився)
    assert values["replan_count"] >= 1
    # фінальна відповідь містить результат адаптованого плану
    assert "153 862.40" in state["final_answer"]


def test_max_replans_stop():
    """Повторні адаптації плану зупиняються при досягненні MAX_REPLANS."""
    # Різні адаптовані плани (щоб детектор дублів не спрацював раніше)
    def adapt(desc, hint):
        return ReplanDecision(
            should_continue=True, reason=f"Адаптація: {desc}",
            updated_steps=[PlanStep(step_number=1, description=desc,
                                    tool_hint=hint, expected_output="Результат")],
        )
    llm_fail: list = []
    for i in range(8):
        llm_fail.append(_tool_call_msg("stock_price", {"ticker": "XYZ"}, f"m{i}"))
        llm_fail.append(AIMessage(content="Тікер XYZ не знайдено."))
    graph, config = _build_pe(
        planner_script=[Plan(goal="Дохідність XYZ", steps=[
            PlanStep(step_number=1, description="Ціна XYZ",
                     tool_hint="stock_price", expected_output="Ціна"),
        ])],
        replanner_script=[
            adapt("Розрахунок за 5%", "compound_interest"),
            adapt("Коригування на інфляцію", "inflation_adjust"),
            adapt("Кредитний розрахунок", "loan_payment"),
        ],
        executor_script=llm_fail,
    )
    state = graph.invoke({"goal": "Дохідність XYZ"}, config)
    values = graph.get_state(config).values
    assert values["replan_count"] == AGENTS_LIMITS.MAX_REPLANS
    assert "ліміт адаптацій" in state["final_answer"]


# ---------------------------------------------------------------------------
# 5. Адаптація плану БЕЗ помилки
# ---------------------------------------------------------------------------

def test_replanner_adapts_without_error():
    """Крок повертає ok=True, але модель вирішує замінити решту плану
    (додати кроки) - updated_steps змінюється (перевірка вимоги «оцінює
    прогрес для кожного кроку», а не лише при ok=False)."""
    graph, config = _build_pe(
        planner_script=[Plan(goal="Депозит + контекст", steps=[
            PlanStep(step_number=1, description="Розрахунок депозиту",
                     tool_hint="compound_interest", expected_output="Сума"),
            PlanStep(step_number=2, description="Відповідний крок за замовчуванням",
                     tool_hint="inflation_adjust", expected_output="Сума"),
        ])],
        replanner_script=[
            ReplanDecision(
                should_continue=True,
                reason="Крок виконано успішно, додаю пошук в KB та ціну акції для порівняння.",
                updated_steps=[
                    PlanStep(step_number=1, description="Пошук умов ОВДП у KB",
                             tool_hint="search_knowledge_base", expected_output="Умови ОВДП"),
                    PlanStep(step_number=2, description="Ціна AAPL",
                             tool_hint="stock_price", expected_output="Ціна AAPL"),
                ],
            ),
            ReplanDecision(
                should_continue=True, reason="Залишився один крок.",
                updated_steps=[PlanStep(step_number=1, description="Ціна AAPL",
                                        tool_hint="stock_price", expected_output="Ціна AAPL")],
            ),
        ],
        executor_script=[
            _tool_call_msg("compound_interest",
                           {"principal": 100000, "rate": 12, "years": 5, "frequency": 1}, "a1"),
            AIMessage(content="Депозит: 176 234.17 грн."),
            _tool_call_msg("search_knowledge_base", {"query": "умови ОВДП"}, "a2"),
            AIMessage(content="ОВДП: 13.5% річних (базовий сценарій)."),
            _tool_call_msg("stock_price", {"ticker": "AAPL"}, "a3"),
            AIMessage(content="Ціна AAPL - $225.50."),
        ],
    )
    state = graph.invoke({"goal": "Депозит + порівняльний контекст"}, config)
    values = graph.get_state(config).values
    assert values["executed_counter"] == 3
    # план був адаптований без помилок: виконано 3 кроки при початковому плані з 1
    assert "176 234.17" in state["final_answer"]
    assert "13.5" in state["final_answer"]
    assert "225.50" in state["final_answer"]
    # подія replanner із 2 оновленими кроками зафіксована
    logger = get_trajectory_logger()
    adapt_events = [e for e in logger.events if e["type"] == "replanner"
                    and e["data"].get("n_updated_steps") == 2]
    assert adapt_events, "Не знайдено replanner-подію з адаптацією (2 кроки)"


# ---------------------------------------------------------------------------
# 6. Ізоляція thread_id підграфів
# ---------------------------------------------------------------------------

def test_subgraph_thread_isolation():
    """Два послідовні запуски ПЕ-графу (різні run_id) не ділять стан
    підграфів - другий запуск стартує зі step_count == 0."""
    one_step_plan = Plan(goal="Один крок", steps=[
        PlanStep(step_number=1, description="Розрахунок",
                 tool_hint="compound_interest", expected_output="Сума"),
    ])
    graph, config = _build_pe(
        planner_script=[one_step_plan, one_step_plan],
        replanner_script=[],
        executor_script=[
            _tool_call_msg("compound_interest",
                           {"principal": 100, "rate": 5, "years": 1}, "i1"),
            AIMessage(content="Перший запуск: 105.00."),
            _tool_call_msg("stock_price", {"ticker": "AAPL"}, "i2"),
            AIMessage(content="Другий запуск: $225.50."),
        ],
        thread="pe-isol",
    )
    s1 = graph.invoke({"goal": "Перший запуск"}, config)
    s2 = graph.invoke({"goal": "Другий запуск"}, config)

    logger = get_trajectory_logger()
    run1_threads = {e["thread_id"] for e in logger.events
                    if e["thread_id"].startswith("pe-isol_") and e["type"] == "llm_call"}
    assert len(run1_threads) == 2, f"Очікувалось 2 різні thread_id підграфів, отримано: {run1_threads}"
    t1, t2 = sorted(run1_threads)
    assert t1 != t2
    # у кожному підграфі перший llm_call має step=1 (step_count стартує з 0)
    for t in (t1, t2):
        first_calls = [e["step"] for e in logger.events
                       if e["thread_id"] == t and e["type"] == "llm_call"]
        assert first_calls and first_calls[0] == 1, f"Підграф {t} не стартує зі step=1"
    assert s1["executed_counter"] == 1
    # другий запуск - новий лічильник (свіжий стан підграфа)
    assert s2["executed_counter"] == 1


# ---------------------------------------------------------------------------
# 7. Зовнішній таймаут P&E-графу (invoke_with_timeout, stop_node="planner")
# ---------------------------------------------------------------------------

class _SlowExecutorLLM(MockFinancialLLM):
    """Executor-LLM, що «зависає» - імітує повільний зовнішній виклик."""

    def __init__(self, script, delay: float) -> None:
        super().__init__(name="executor", tool_script=script)
        self._delay = delay

    def invoke(self, messages, config=None):
        out = super().invoke(messages, config)
        time.sleep(self._delay)
        return out


def test_pe_outer_timeout():
    """Зовнішній таймаут P&E-графу спрацьовує: TimeoutError кидається,
    а в лог траєкторії записано подію error (type='timeout').

    (Персистентний запис stop_reason у стан графа - best-effort: фоновий
    потік, що ще виконує крок, може перезаписати checkpoint - race
    задокументовано в invoke_with_timeout; тому асерт лише на подію.)
    """
    planner_script = [Plan(goal="Тест", steps=[
        PlanStep(step_number=1, description="Розрахунок",
                 tool_hint="compound_interest", expected_output="Сума"),
    ])]
    executor_script = [
        _tool_call_msg("compound_interest",
                       {"principal": 100, "rate": 5, "years": 1}, "to1"),
        AIMessage(content="105.00"),
    ]
    graph = build_plan_execute_agent(
        tools=TOOLS,
        planner_llm=MockFinancialLLM(name="planner", structured_script=list(planner_script)),
        replanner_llm=MockFinancialLLM(name="replanner", structured_script=[]),
        executor_llm=_SlowExecutorLLM(executor_script, delay=1.0),
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": "pe-timeout"}}
    with pytest.raises(Exception) as exc_info:
        invoke_with_timeout(graph, {"goal": "Тест"}, config,
                            timeout=0.2, stop_node="planner", agent="pe")
    assert "Timeout" in type(exc_info.value).__name__
    # Фоновий потік має завершитись (subgraph-крок, що «завис», доживе):
    # очікуємо подію 'end' підграфа (thread_id починається з 'pe-timeout_')
    # замість фіксованого sleep - тест не флейк-чутливий до навантаження ЦІ.
    logger = get_trajectory_logger()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if any(e["thread_id"].startswith("pe-timeout_") and e["type"] == "end"
               for e in logger.events):
            break
        time.sleep(0.1)
    else:
        pytest.fail("Фоновий потік не завершив підграф за 5 с")
    timeout_events = [e for e in logger.events
                      if e["thread_id"] == "pe-timeout" and e["type"] == "error"
                      and e["data"].get("type") == "timeout"]
    assert timeout_events, "Не записано подію error (type='timeout') в лог траєкторії"
    assert timeout_events[0]["agent"] == "pe"


# ---------------------------------------------------------------------------
# 8. Planner: порожній план → явна помилка (не мовчазний «успіх»)
# ---------------------------------------------------------------------------

def test_planner_empty_plan_raises():
    """Порожній план (structured output повернув dict з порожнім "steps")
    не повинен мовчки завершувати граф із порожнім final_answer: вузол
    planner записує подію error і зупиняє виконання."""
    graph, config = _build_pe(
        planner_script=[{"goal": "Тест", "steps": []}],
        replanner_script=[],
        executor_script=[],
    )
    with pytest.raises(RuntimeError):
        graph.invoke({"goal": "Розрахунок"}, config)
    # подія error зафіксована в логі траєкторії
    logger = get_trajectory_logger()
    err = [e for e in logger.events
           if e["type"] == "error" and "кроку плану" in e["data"].get("message", "")]
    assert err, "Не записано подію error для порожнього плану"
