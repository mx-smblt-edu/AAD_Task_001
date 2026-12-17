"""
Єдиний CLI-скрипт демо-сценаріїв Task_001 (demo.py).

Використання (з кореня Task_001/):
    python demo.py <scenario> [--dry-run]

Прапор --dry-run - детермінований mock-LLM (без API-ключу/бюджету):
артефакт trajectory.json відтворюваний ЗА СЕМАНТИКОЮ ПОДІЙ (набір,
порядок, тип і вміст подій; випадковими між запусками залишаються
лише run_id та timestamps); призначений для генерації артефакта та
перевірки логіки. Без прапора - живий LLM (потребує
OPEN_API_KEY/OPENAI_API_KEY; live-запуски - реальна демонстрація).

Сценарії (доступні в обох режимах, крім повної перевірки check, яка
у dry-run не чіпає API):
  check            - pre-flight перевірка середовища
  calculators      - ReAct: кредитний + інфляційний калькулятор
                     (НЕГАТИВНИЙ RAG-приклад: агент не звертається до KB)
  plan_execute     - P&E: 100 000 грн на 5 років, три варіанти
  replanner_error  - P&E: невідомий тікер XYZ -> адаптація плану через RAG
  hitl_approve     - HITL: переказ, граф зупиняється, затвердження
  hitl_reject      - HITL: переказ, граф зупиняється, відхилення
  rag              - ReAct: запит, що ПЕВНО спирається на базу знань
  persist_part1    - SqliteSaver: розрахунок на 2 роки (процес 1)
  persist_part2    - SqliteSaver: продовження того самого thread (процес 2)
  restore_part1    - SqliteSaver: переказ, процес завершується на interrupt
  restore_part2    - SqliteSaver: відновлення стану через get_state()
  full_trajectory  - послідовність ключових сценаріїв -> trajectory.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage

import config
from llm_client import check_environment, get_llm
from mock_llm import MockFinancialLLM
from plan_execute_agent import build_plan_execute_agent
from rag import deterministic_search_knowledge_base, search_knowledge_base
from react_agent import (
    build_react_agent,
    get_sqlite_checkpointer,
    hitl_rejection_message,
    invoke_with_timeout,
    log_hitl_event,
    reset_sqlite_checkpointer,
)
from schemas import Plan, PlanStep, ReplanDecision
from tools import DOMAIN_TOOLS, transfer_funds
from trajectory_logger import get_trajectory_logger

# Зовнішній таймаут live-запуску (CLI --timeout). За замовчуванням None ->
# AGENTS_LIMITS.TIMEOUT_S (120 с) - значення за специфікацією НЕ змінюється;
# для живого Plan-and-Execute (багато викликів чат-моделі, висока латентність)
# можна тимчасово збільшити, напр. `--timeout 600`.
_CLI_TIMEOUT: Optional[float] = None


# ---------------------------------------------------------------------------
# Допоміжні функції
# ---------------------------------------------------------------------------

def _fresh_sqlite_db() -> None:
    """Видалити task_001.db (best-effort) - сценарій стартує з чистого стану.

    Гарантує ідемпотентність повторних запусків демо (стан попередніх
    запусків - step_count, recent_calls, історія повідомлень - не
    накопичується в SqliteSaver). Частини-продовження (persist_part2,
    restore_part2) цього НЕ викликають: їм потрібен збережений стан.

    Спочатку закриваємо singleton-з'єднання SqliteSaver: інакше воно
    «залишилось би» на видаленому (орфаненому) inode, а нові графи
    бачили б порожню базу.
    """
    reset_sqlite_checkpointer()
    db_path = config.SRC_DIR / "task_001.db"
    try:
        if db_path.exists():
            db_path.unlink()
    except OSError:
        # Не критично: якщо файл зайнятий/недоступний - продовжуємо як було
        pass


def _banner(title: str, dry_run: bool = False) -> None:
    mode = " [DRY-RUN, mock-LLM]" if dry_run else " [LIVE, живий LLM]"
    print(f"\n{'=' * 78}\n {title}{mode}\n{'=' * 78}")


def _print_state(label: str, state: Any) -> None:
    """Вивести знімок стану графа (get_state / результат invoke)."""
    print(f"\n--- {label} ---")
    if isinstance(state, dict):
        for key, value in state.items():
            if key == "messages":
                for m in value:
                    cls = type(m).__name__
                    content = str(getattr(m, "content", ""))[:200]
                    extra = ""
                    calls = getattr(m, "tool_calls", None)
                    if calls:
                        extra = " tool_calls=" + ",".join(c["name"] for c in calls)
                    print(f"  [{cls}] {content}{extra}")
            else:
                if isinstance(value, str) and "\n" in value:
                    print(f"  {key} (багато рядків):")
                    for line in value.splitlines():
                        print(f"    {line}")
                else:
                    print(f"  {key}: {value}")


def _react_tools(dry_run: bool) -> list:
    """Набір інструментів для ReAct-сценаріїв: 5 доменних + transfer_funds + RAG."""
    rag_tool = deterministic_search_knowledge_base if dry_run else search_knowledge_base
    return DOMAIN_TOOLS + [transfer_funds, rag_tool]


def _react_llm(dry_run: bool, script: Optional[list] = None) -> Any:
    return MockFinancialLLM(tool_script=script or []) if dry_run else get_llm()


def _run_react(
    query: str,
    thread_id: str,
    dry_run: bool,
    script: Optional[list] = None,
    tools: Optional[list] = None,
    enable_hitl: bool = True,
    fresh_db: bool = True,
) -> Any:
    """Запустити ReAct-граф з query та повернути кінцевий стан.

    fresh_db=True - очистити task_001.db перед запуском (ідемпотентність);
    False - продовжити з вже збереженого стану (частини-продовження).
    """
    if fresh_db:
        _fresh_sqlite_db()
    graph = build_react_agent(
        tools if tools is not None else _react_tools(dry_run),
        llm=_react_llm(dry_run, script),
        checkpointer=get_sqlite_checkpointer(),
        enable_hitl=enable_hitl,
    )
    return invoke_with_timeout(
        graph,
        {"messages": [HumanMessage(content=query)]},
        {"configurable": {"thread_id": thread_id}},
    )


def _pe_agent(dry_run: bool, planner_llm=None, replanner_llm=None, executor_llm=None,
              fresh_db: bool = True):
    if fresh_db:
        _fresh_sqlite_db()
    tools = DOMAIN_TOOLS + (
        [deterministic_search_knowledge_base] if dry_run else [search_knowledge_base]
    )
    if not dry_run:
        base = get_llm()
        planner_llm = planner_llm or base
        replanner_llm = replanner_llm or base
        executor_llm = executor_llm or base
    return build_plan_execute_agent(
        tools=tools,
        planner_llm=planner_llm,
        replanner_llm=replanner_llm,
        executor_llm=executor_llm,
        checkpointer=get_sqlite_checkpointer(),  # ПЕ-граф - єдиний персистентний
    )


def _tool_call(*calls: tuple) -> AIMessage:
    """Скласти AIMessage з одним або кількома tool_calls."""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"call-{name}-{i}"}
        for i, (name, args) in enumerate(calls)
    ])


# ---------------------------------------------------------------------------
# Сценарій: check
# ---------------------------------------------------------------------------

def scenario_check(dry_run: bool) -> None:
    _banner("Pre-flight перевірка середовища", dry_run)
    if dry_run:
        # легка перевірка без API-викликів
        from llm_client import get_api_key, get_base_url, get_model
        from rag import load_kb_chunks

        kb = load_kb_chunks()
        print(f"  api_key_present: {bool(get_api_key())}")
        print(f"  model: {get_model()}")
        print(f"  base_url: {get_base_url()}")
        print(f"  knowledge_base chunks: {len(kb)}")
        print(f"  dry-run: mock-LLM - API не потрібен")
        print("\n✅ ДRY-RUN середовище готове (без API).")
        return

    result = check_environment()
    for key, value in result.items():
        print(f"  {key}: {value}")
    ok = result.get("model_available") and result.get("chromadb_available")
    print("\n" + ("✅ LIVE середовище готове." if ok else "⚠️ Перевірте ключ/доступ (див. вище)."))


# ---------------------------------------------------------------------------
# Сценарій: calculators (негативний RAG-приклад)
# ---------------------------------------------------------------------------

CALCULATORS_QUERY = (
    "Розрахуй щомісячний платіж за кредитом 200 000 грн під 14% річних на 36 місяців, "
    "а також порахуй, якою буде сума 100 000 грн через 3 роки при річній інфляції 9%."
)

CALCULATORS_SCRIPT = [
    _tool_call(
        ("loan_payment", {"principal": 200000, "annual_rate": 14, "months": 36}),
        ("inflation_adjust", {"amount": 100000, "years": 3, "rate": 9}),
    ),
    AIMessage(content=(
        "За інструментами:\n"
        "• Щомісячний платіж за кредитом 200 000 грн під 14% на 36 міс: 6 835.53 грн "
        "(загалом 246 079.08, переплата 46 079.08 грн).\n"
        "• Сума 100 000 грн через 3 роки при інфляції 9%: 129 502.90 грн "
        "(ріст 29 502.90 грн)."
    )),
]


def scenario_calculators(dry_run: bool) -> None:
    _banner("ReAct: кредитний та інфляційний калькулятори (агент НЕ звертається до KB)", dry_run)
    print(f"  Запит: {CALCULATORS_QUERY}\n")
    state = _run_react(CALCULATORS_QUERY, "sc_calculators", dry_run, CALCULATORS_SCRIPT)
    _print_state("Результат", state)
    print("\n  💡 Чисті розрахунки не потребують довідкової інформації - у trajectory.json "
          "відсутні tool_call до search_knowledge_base (негативний приклад agentic RAG).")


# ---------------------------------------------------------------------------
# Сценарій: plan_execute (головне порівняльне завдання)
# ---------------------------------------------------------------------------

PLAN_EXECUTE_GOAL = (
    "Клієнт хоче інвестувати 100 000 грн на 5 років. Порівняй три варіанти: "
    "банківський депозит (12% річних), ОВДП, купівля акцій Apple. "
    "Порахуй очікуваний дохід для кожного."
)


def _pe_plan_execute_scripts():
    plan = Plan(goal=PLAN_EXECUTE_GOAL, steps=[
        PlanStep(step_number=1, description="Пошук умов ОВДП та очікуваної дохідності акцій у базі знань",
                 tool_hint="search_knowledge_base", expected_output="Ставки для розрахунку"),
        PlanStep(step_number=2, description="Дохід за банківським депозитом: 100 000 грн, 12%, 5 років",
                 tool_hint="compound_interest", expected_output="Сума депозиту через 5 років"),
        PlanStep(step_number=3, description="Дохід за ОВДП: 100 000 грн, ставка з KB, 5 років, піврічна капіталізація",
                 tool_hint="compound_interest", expected_output="Сума за ОВДП через 5 років"),
        PlanStep(step_number=4, description="Дохід за акціями Apple: UAH->USD, зростання в USD, USD->UAH",
                 tool_hint="currency_rate", expected_output="Сума акцій в грн через 5 років"),
    ])
    planner = [plan]
    executor = [
        _tool_call(("search_knowledge_base",
                    {"query": "дохідність ОВДП та очікувана дохідність акцій для базового сценарію"})),
        AIMessage(content="За базою знань: ОВДП - 13.5% річних (щопіврічна капіталізація, frequency=2), "
                          "акції Apple - очікувана середньорічна дохідність 9%."),
        _tool_call(("compound_interest", {"principal": 100000, "rate": 12, "years": 5, "frequency": 1})),
        AIMessage(content="Депозит: 176 234.17 грн (дохід 76 234.17 грн)."),
        _tool_call(("compound_interest", {"principal": 100000, "rate": 13.5, "years": 5, "frequency": 2})),
        AIMessage(content="ОВДП: 192 167.01 грн (дохід 92 167.01 грн)."),
        _tool_call(
            ("currency_rate", {"base": "UAH", "target": "USD", "amount": 100000}),
            ("stock_price", {"ticker": "AAPL"}),
        ),
        _tool_call(
            ("compound_interest", {"principal": 2409.60, "rate": 9, "years": 5, "frequency": 1}),
        ),
        _tool_call(
            ("currency_rate", {"base": "USD", "target": "UAH", "amount": 3707.47}),
        ),
        AIMessage(content="Apple: 100 000 грн -> 2 409.60 USD (currency_rate, amount=100000) -> "
                          "зростання 9%/рік, 5 р. -> 3 707.47 USD (compound_interest) -> "
                          "153 860.01 грн (currency_rate, amount=3707.47); дохід 53 860.01 грн. "
                          "Усі конвертації суми виконано інструментом currency_rate, а не вручну."),
    ]
    replanner = [
        ReplanDecision(should_continue=True, reason="Отримано ставки з KB, залишилось 3 розрахункові кроки.",
                       updated_steps=[plan.steps[1], plan.steps[2], plan.steps[3]]),
        ReplanDecision(should_continue=True, reason="Депозит розраховано, залишилось 2 кроки.",
                       updated_steps=[plan.steps[2], plan.steps[3]]),
        ReplanDecision(should_continue=True, reason="ОВДП розраховано, залишився 1 крок (акції).",
                       updated_steps=[plan.steps[3]]),
    ]
    return planner, executor, replanner


def scenario_plan_execute(dry_run: bool, thread_id: str = "sc_plan_execute") -> None:
    _banner("Plan-and-Execute: порівняння трьох інвестиційних варіантів (100 000 грн, 5 років)", dry_run)
    print(f"  Мета: {PLAN_EXECUTE_GOAL}\n")
    planner, executor, replanner = _pe_plan_execute_scripts()
    graph = _pe_agent(
        dry_run,
        planner_llm=MockFinancialLLM(name="planner", structured_script=planner) if dry_run else None,
        replanner_llm=MockFinancialLLM(name="replanner", structured_script=replanner) if dry_run else None,
        executor_llm=MockFinancialLLM(name="executor", tool_script=executor) if dry_run else None,
    )
    config_ = {"configurable": {"thread_id": thread_id}}
    state = invoke_with_timeout(
        graph,
        {"goal": PLAN_EXECUTE_GOAL},
        config_,
        timeout=_CLI_TIMEOUT,
        stop_node="planner",
        agent="pe",
    )
    _print_state("Результат", state)


# ---------------------------------------------------------------------------
# Сценарій: replanner_error (адаптація при невідомому тікері)
# ---------------------------------------------------------------------------

REPLANNER_ERROR_GOAL = "Оціни, скільки принесе інвестиція 100 000 грн на 5 років в акції XYZ."


def _pe_replanner_error_scripts():
    planner = [Plan(goal=REPLANNER_ERROR_GOAL, steps=[
        PlanStep(step_number=1, description="Поточна ціна акції XYZ",
                 tool_hint="stock_price", expected_output="Ціна XYZ"),
    ])]
    executor = [
        _tool_call(("stock_price", {"ticker": "XYZ"})),
        AIMessage(content="Тікер XYZ не знайдено в ринкових даних."),
        _tool_call(("search_knowledge_base",
                    {"query": "середньоринкова очікувана дохідність акцій"})),
        AIMessage(content="За базою знань: очікувана середньорічна дохідність акцій - 9%."),
        _tool_call(("compound_interest", {"principal": 100000, "rate": 9, "years": 5, "frequency": 1})),
        AIMessage(content="Очікувана сума через 5 років за середньою дохідністю 9%: 153 862.40 грн."),
    ]
    replanner = [
        ReplanDecision(should_continue=True,
                       reason="Тікер XYZ невідомий (not_found) - замінюю на середньоринкову дохідність із KB.",
                       updated_steps=[
                           PlanStep(step_number=1, description="Пошук середньоринкової дохідності акцій у KB",
                                    tool_hint="search_knowledge_base", expected_output="Середня дохідність"),
                           PlanStep(step_number=2, description="Розрахунок за середньою дохідністю 9%, 5 років",
                                    tool_hint="compound_interest", expected_output="Очікувана сума"),
                       ]),
        ReplanDecision(should_continue=True, reason="Дохідність отримано, залишився розрахунок.",
                       updated_steps=[
                           PlanStep(step_number=1, description="Розрахунок за середньою дохідністю 9%, 5 років",
                                    tool_hint="compound_interest", expected_output="Очікувана сума"),
                       ]),
        ReplanDecision(should_continue=False,
                       reason="Усі доступні кроки виконано; невідомий тікер XYZ компенсовано середньоринковою дохідністю."),
    ]
    return planner, executor, replanner


def scenario_replanner_error(dry_run: bool, thread_id: str = "sc_replanner_error") -> None:
    _banner("Plan-and-Execute: невідомий тікер XYZ -> replanner адаптує план (RAG)", dry_run)
    print(f"  Мета: {REPLANNER_ERROR_GOAL}\n")
    planner, executor, replanner = _pe_replanner_error_scripts()
    graph = _pe_agent(
        dry_run,
        planner_llm=MockFinancialLLM(name="planner", structured_script=planner) if dry_run else None,
        replanner_llm=MockFinancialLLM(name="replanner", structured_script=replanner) if dry_run else None,
        executor_llm=MockFinancialLLM(name="executor", tool_script=executor) if dry_run else None,
    )
    config_ = {"configurable": {"thread_id": thread_id}}
    state = invoke_with_timeout(
        graph,
        {"goal": REPLANNER_ERROR_GOAL},
        config_,
        timeout=_CLI_TIMEOUT,
        stop_node="planner",
        agent="pe",
    )
    _print_state("Результат", state)


# ---------------------------------------------------------------------------
# Сценарії: hitl_approve / hitl_reject
# ---------------------------------------------------------------------------

HITL_QUERY = "Перекажи 5 000 грн з рахунку ACC_001 на рахунок ACC_002."
HITL_SCRIPT_FIRST = [
    _tool_call(("transfer_funds", {"from_account": "ACC_001", "to_account": "ACC_002", "amount": 5000})),
]


def _hitl_setup(dry_run: bool, approve: bool):
    _fresh_sqlite_db()  # ідемпотентність: сценарій стартує з чистого стану
    script = HITL_SCRIPT_FIRST + [
        AIMessage(content="Переказ виконано." if approve else "Переказ скасовано за відхиленням користувача."),
    ]
    graph = build_react_agent(
        _react_tools(dry_run),
        llm=_react_llm(dry_run, script),
        checkpointer=get_sqlite_checkpointer(),
        enable_hitl=True,
    )
    return graph


def scenario_hitl_approve(dry_run: bool) -> None:
    _banner("HITL: переказ коштів -> затвердження користувачем", dry_run)
    print(f"  Запит: {HITL_QUERY}\n")
    thread = "sc_hitl_approve"
    graph = _hitl_setup(dry_run, approve=True)
    config_ = {"configurable": {"thread_id": thread}}
    invoke_with_timeout(graph, {"messages": [HumanMessage(content=HITL_QUERY)]}, config_)
    snap = graph.get_state(config_)
    print(f"  ⏸️  Граф зупинено перед risky_tools: next={snap.next}")
    _print_state("Знімок стану (interrupt)", snap.values)
    if snap.next == ("risky_tools",):
        log_hitl_event(config_, "interrupt", "граф зупинено перед risky_tools - очікує рішення користувача")
    print("  ✅ Користувач ЗАТВЕРДЖУЄ переказ -> invoke(None, config)")
    log_hitl_event(config_, "approval", "користувач ЗАТВЕРДЖУЄ переказ -> invoke(None, config)")
    final = invoke_with_timeout(graph, None, config_)
    _print_state("Результат після затвердження", final)
    assert any("TXN-ACC_001-ACC_002-5000" in str(m.content) for m in final["messages"]), \
        "Переказ не був виконаний після затвердження"
    print("\n  💡 transfer_funds виконано лише після явного затвердження.")


def scenario_hitl_reject(dry_run: bool) -> None:
    _banner("HITL: переказ коштів -> відхилення користувачем", dry_run)
    print(f"  Запит: {HITL_QUERY}\n")
    thread = "sc_hitl_reject"
    graph = _hitl_setup(dry_run, approve=False)
    config_ = {"configurable": {"thread_id": thread}}
    invoke_with_timeout(graph, {"messages": [HumanMessage(content=HITL_QUERY)]}, config_)
    snap = graph.get_state(config_)
    print(f"  ⏸️  Граф зупинено перед risky_tools: next={snap.next}")
    _print_state("Знімок стану (interrupt)", snap.values)
    if snap.next == ("risky_tools",):
        log_hitl_event(config_, "interrupt", "граф зупинено перед risky_tools - очікує рішення користувача")
    print("  ❌ Користувач ВІДХИЛЯЄ переказ -> update_state + ToolMessage-відхилення")
    log_hitl_event(config_, "rejection", "користувач ВІДХИЛЯЄ переказ -> update_state + hitl_rejection_message")
    # Відхилення інжектується як ToolMessage з відповідним tool_call_id
    # (а НЕ HumanMessage): OpenAI-сумісні API вимагають відповідь role=tool
    # на кожний tool_call, інакше наступний виклик LLM поверне HTTP 400.
    last_ai = next(
        (m for m in reversed(snap.values["messages"])
         if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)),
        None,
    )
    rejected_call = last_ai.tool_calls[0] if last_ai else {"id": "", "name": "transfer_funds"}
    graph.update_state(
        config_,
        {"messages": [hitl_rejection_message(rejected_call, "Користувач відхилив переказ коштів.")]},
        as_node="risky_tools",
    )
    final = invoke_with_timeout(graph, None, config_)
    _print_state("Результат після відхилення", final)
    assert not any("TXN-" in str(m.content) for m in final["messages"]), \
        "Переказ НЕ повинен був виконатися після відхилення"
    assert any("rejected" in str(m.content) for m in final["messages"]), \
        "У стані має бути ToolMessage-відхилення (type=rejected)"
    print("\n  💡 transfer_funds не виконано - жодної транзакції TXN-*.")


# ---------------------------------------------------------------------------
# Сценарій: rag (позитивний приклад agentic RAG)
# ---------------------------------------------------------------------------

RAG_QUERY = (
    "За нашою базою знань, яка дохідність ОВДП закладена для базового сценарію, "
    "як оподатковується дохід від ОВДП в Україні та які гарантії діють для банківських депозитів?"
)

RAG_SCRIPT = [
    _tool_call(("search_knowledge_base",
                {"query": "дохідність ОВДП базовий сценарій оподаткування гарантії банківських депозитів"})),
    AIMessage(content=(
        "За базою знань:\n"
        "• Дохідність ОВДП у базовому сценарії - 13.5% річних із щопіврічною капіталізацією "
        "(допущення сценарію, config.OVDP_ANNUAL_RATE).\n"
        "• Дохід від ОВДП для резидентів - нульова ставка оподаткування (без ПДФО та військовий збір).\n"
        "• Гарантії депозитів: ФГВФО - у воєнний час відшкодування 100% суми вкладу, "
        "після завершення - ліміт 600 000 грн."
    )),
]


def scenario_rag(dry_run: bool) -> None:
    _banner("ReAct: запит, що потребує бази знань (позитивний приклад agentic RAG)", dry_run)
    print(f"  Запит: {RAG_QUERY}\n")
    state = _run_react(RAG_QUERY, "sc_rag", dry_run, RAG_SCRIPT)
    _print_state("Результат", state)
    print("\n  💡 Агент самостійно вирішив звернутися до search_knowledge_base "
          "для довідкової інформації (позитивний приклад у pairs із сценарієм calculators).")


# ---------------------------------------------------------------------------
# Сценарії: persist_part1 / persist_part2 (SqliteSaver, один thread)
# ---------------------------------------------------------------------------

PERSIST_QUERY_1 = "Розрахуй, скільки буде 100 000 грн через 2 роки під 12% річних (щорічна капіталізація)."
PERSIST_QUERY_2 = "А скільки буде, якщо збільшити термін до 3 років?"

PERSIST_SCRIPT_1 = [
    _tool_call(("compound_interest", {"principal": 100000, "rate": 12, "years": 2, "frequency": 1})),
    AIMessage(content="Через 2 роки: 125 440.00 грн (дохід 25 440.00 грн)."),
]
PERSIST_SCRIPT_2 = [
    _tool_call(("compound_interest", {"principal": 100000, "rate": 12, "years": 3, "frequency": 1})),
    AIMessage(content="Через 3 роки: 140 492.80 грн (дохід 40 492.80 грн; база 100 000 грн, 12% - зі збереженого контексту)."),
]


def scenario_persist_part1(dry_run: bool) -> None:
    _banner("Checkpointer (процес 1/2): перший запит у thread 'persist_demo'", dry_run)
    print(f"  Запит: {PERSIST_QUERY_1}\n")
    state = _run_react(PERSIST_QUERY_1, "persist_demo", dry_run, PERSIST_SCRIPT_1)
    _print_state("Результат (стан збережено в task_001.db)", state)
    print("\n  💡 Процес завершується; стан залишився в SqliteSaver.")


def scenario_persist_part2(dry_run: bool) -> None:
    _banner("Checkpointer (процес 2/2): другий запит у ТИЙ САМИЙ thread", dry_run)
    print(f"  Запит: {PERSIST_QUERY_2}\n")
    # fresh_db=False: продовжуємо зі стану, збереженим частиною 1
    state = _run_react(PERSIST_QUERY_2, "persist_demo", dry_run, PERSIST_SCRIPT_2,
                       fresh_db=False)
    _print_state("Результат (агент брав суму/ставку зі збереженого контексту)", state)
    print("\n  💡 Агент знав про 100 000 грн та 12% без повторного запитування - стан "
          "відновлено з SqliteSaver за thread_id.")


# ---------------------------------------------------------------------------
# Сценарії: restore_part1 / restore_part2 (відновлення після переривання)
# ---------------------------------------------------------------------------

RESTORE_QUERY = "Перекажи 3 000 грн з рахунку ACC_003 на рахунок ACC_004."
RESTORE_SCRIPT_FIRST = [
    _tool_call(("transfer_funds", {"from_account": "ACC_003", "to_account": "ACC_004", "amount": 3000})),
]
RESTORE_SCRIPT_AFTER = [
    AIMessage(content="Переказ виконано (відновлено з переривання)."),
]


def scenario_restore_part1(dry_run: bool) -> None:
    _banner("Checkpointer (процес 1/2): переказ, процес завершується на точці interrupt", dry_run)
    print(f"  Запит: {RESTORE_QUERY}\n")
    _fresh_sqlite_db()  # ідемпотентність: стартуємо з чистого стану
    graph = build_react_agent(
        _react_tools(dry_run),
        llm=_react_llm(dry_run, RESTORE_SCRIPT_FIRST),
        checkpointer=get_sqlite_checkpointer(),
        enable_hitl=True,
    )
    config_ = {"configurable": {"thread_id": "restore_demo"}}
    invoke_with_timeout(graph, {"messages": [HumanMessage(content=RESTORE_QUERY)]}, config_)
    snap = graph.get_state(config_)
    print(f"  ⏸️  Граф зупинено: next={snap.next}; стан збережено в task_001.db.")
    _print_state("Знімок стану (перед перериванням процесу)", snap.values)
    if snap.next == ("risky_tools",):
        log_hitl_event(config_, "interrupt", "граф зупинено перед risky_tools - стан збережено, процес завершується")
    print("\n  💡 Процес ЗАВЕРШУЄТЬСЯ тут (імітація краху/переривання).")


def scenario_restore_part2(dry_run: bool) -> None:
    _banner("Checkpointer (процес 2/2): відновлення стану через get_state() і продовження", dry_run)
    graph = build_react_agent(
        _react_tools(dry_run),
        llm=_react_llm(dry_run, RESTORE_SCRIPT_AFTER),
        checkpointer=get_sqlite_checkpointer(),
        enable_hitl=True,
    )
    config_ = {"configurable": {"thread_id": "restore_demo"}}
    snap = graph.get_state(config_)
    print(f"  🔄 Новий процес: next={snap.next}")
    _print_state("Відновлений стан (get_state)", snap.values)
    assert snap.next == ("risky_tools",), f"Очікувалось next=('risky_tools',), отримано: {snap.next}"
    log_hitl_event(config_, "approval", "новий процес: стан відновлено через get_state(), користувач ЗАТВЕРДЖУЄ -> invoke(None, config)")
    print("  ✅ Затверджено -> invoke(None, config)")
    final = invoke_with_timeout(graph, None, config_)
    _print_state("Результат після відновлення", final)
    assert any("TXN-ACC_003-ACC_004-3000" in str(m.content) for m in final["messages"]), \
        "Переказ не був виконаний після відновлення"
    print("\n  💡 Виконання відновлено з SqliteSaver без повторного запиту.")


# ---------------------------------------------------------------------------
# Сценарій: full_trajectory (артефакт trajectory.json)
# ---------------------------------------------------------------------------

def scenario_full_trajectory(dry_run: bool) -> None:
    _banner(
        "Повна траєкторія: plan_execute + calculators + rag + HITL + replanner_error + checkpointer",
        dry_run,
    )
    logger = get_trajectory_logger()
    logger.reset()
    _fresh_sqlite_db()  # чиста база станів для відтворюваного запуску

    scenario_plan_execute(dry_run, thread_id="full_plan_execute")
    scenario_calculators(dry_run)
    scenario_rag(dry_run)
    scenario_hitl_approve(dry_run)
    scenario_hitl_reject(dry_run)
    scenario_replanner_error(dry_run, thread_id="full_replanner_error")
    scenario_persist_part1(dry_run)
    scenario_persist_part2(dry_run)
    scenario_restore_part1(dry_run)
    scenario_restore_part2(dry_run)

    events = logger.events
    by_type: dict[str, int] = {}
    for e in events:
        by_type[e["type"]] = by_type.get(e["type"], 0) + 1
    threads = {e["thread_id"] for e in events}
    print(f"\n{'=' * 78}\n📊 Підсумок trajectory.json\n{'=' * 78}")
    print(f"  Загальна кількість подій: {len(events)}")
    print(f"  Розподіл за типами: {json.dumps(by_type, ensure_ascii=False, indent=2)}")
    print(f"  Thread-и: {len(threads)}")
    for t in sorted(threads):
        print(f"    - {t}")
    print(f"\n  ✅ Артефакт: {config.SRC_DIR / 'trajectory.json'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SCENARIOS = {
    "check": scenario_check,
    "calculators": scenario_calculators,
    "plan_execute": scenario_plan_execute,
    "replanner_error": scenario_replanner_error,
    "hitl_approve": scenario_hitl_approve,
    "hitl_reject": scenario_hitl_reject,
    "rag": scenario_rag,
    "persist_part1": scenario_persist_part1,
    "persist_part2": scenario_persist_part2,
    "restore_part1": scenario_restore_part1,
    "restore_part2": scenario_restore_part2,
    "full_trajectory": scenario_full_trajectory,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Демо-сценарії фінансового агента Task_001")
    parser.add_argument("scenario", choices=sorted(SCENARIOS), help="Сценарій для запуску")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Детермінований mock-LLM (без API-ключу); для артефакту trajectory.json",
    )
    parser.add_argument(
        "--timeout", type=float, default=None,
        help="Зовнішній таймаут виконання, с (за замовчуванням 120 с за специфікацією; "
             "для живого Plan-and-Execute з високою латентністю LLM можна збільшити, напр. 600)",
    )
    args = parser.parse_args()
    global _CLI_TIMEOUT
    _CLI_TIMEOUT = args.timeout
    # Кожний запуск CLI - окремий «процес»: артефакт trajectory.json
    # перезаписується з початком сценарію, щоб одиночні сценарії НЕ
    # накопичували події у здавальному файлі від попередніх запусків.
    get_trajectory_logger().reset()
    try:
        SCENARIOS[args.scenario](args.dry_run)
    except concurrent.futures.TimeoutError:
        # Захисний таймаут виконання агента (invoke_with_timeout):
        # подія error (type='timeout') вже записана в trajectory.json,
        # stop_reason="timeout" - у стані графа (best-effort).
        limit = _CLI_TIMEOUT if _CLI_TIMEOUT is not None else config.AGENTS_LIMITS.TIMEOUT_S
        print(
            f"\n!! Перевищено зовнішній таймаут виконання ({limit} с): агент не завершив сценарій."
            f"\n   Подія error (type='timeout') записано у {config.SRC_DIR / 'trajectory.json'}."
            f"\n   Повторіть запуск з більшим таймаутом: --timeout N (напр. 900)."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
