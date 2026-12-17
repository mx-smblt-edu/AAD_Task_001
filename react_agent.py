"""
ReAct-агент у LangGraph для Task_001.

Структура графа:
    START → llm → (tools | risky_tools | END)
    tools → llm
    risky_tools → llm

Пояснення до README: завдання формує цикл як «LLM–tools–LLM»;
реалізація свідомо розбиває вузол інструментів на два -
`tools` (безпечні) та `risky_tools` (transfer_funds) - для
коректної постановки interrupt_before=["risky_tools"] (HITL).
Цикл llm → tools → llm зберігається; risky_tools - лише
спеціалізована гілка того самого вузла інструментів.

Захисні механізми:
- max_steps (AGENTS_LIMITS.MAX_STEPS) - лічильник кроків циклу;
- детекція повторних викликів (REPEAT_DETECTION_LIMIT ідентичних
  викликів поспіль);
- зовнішній таймаут (AGENTS_LIMITS.TIMEOUT_S) через
  invoke_with_timeout із записом stop_reason="timeout" у стан графа
  (двохрівнева модель таймаутів - див. README.md).

HITL: при enable_hitl=True граф компілюється з
interrupt_before=["risky_tools"]; затвердження - invoke(None, config),
відхилення - update_state(config, {"messages": [hitl_rejection_message(call)]}, as_node="risky_tools"): інжектується ToolMessage (JSON type="rejected") з відповідним tool_call_id - обов'язкова відповідь role=tool на tool_call (OpenAI-сумісні API інакше повертають 400); інструмент при відхиленні НЕ виконується.
"""
from __future__ import annotations

import concurrent.futures
import json
import sqlite3
from typing import Annotated, Any, Optional, Sequence, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from config import AGENTS_LIMITS, SRC_DIR
from trajectory_logger import get_trajectory_logger
from tools import RISKY_TOOL_NAMES

# Системний промпт доменної задачі (українською) - додається як
# SystemMessage у вузлі llm, якщо в історії ще немає SystemMessage
SYSTEM_PROMPT = """Ти - професійний фінансовий аналітик та інвестиційний консультант.
Тобі доступні інструменти для точних розрахунків та ринкових даних.

ПРАВИЛА:
1. Категорично ЗАБОРОНЕНО виконувати будь-які арифметичні чи фінансові
   обчислення самостійно («в умі») - усі розрахунки складних відсотків,
   кредитних платежів, інфляції та валютних конвертацій ОБОВ'ЯЗКОВО
   делегуй відповідним інструментам (compound_interest, loan_payment,
   currency_rate, inflation_adjust).
2. Для отримання специфічних фінансових ставок, податкових правил,
   умов ОВДП, гарантій депозитів чи іншої довідкової інформації
   ПЕРЕД розрахунками звертайся до інструмента search_knowledge_base.
   Для чистих розрахунків за вже відомими параметрами до бази знань
   звертатися НЕ потрібно.
3. Грошові перекази (transfer_funds) виконуй лише за прямою вимогою
   користувача та окремим кроком. Переказ - ризикова операція:
   після його ініціювання система попросить користувача затвердити
   або відхилити його.
4. Відповідай українською мовою, спираючись виключно на фактичні
   дані, повернуті інструментами. Ніколи не вигадуй ставки, курси,
   ціни чи податкові ставки.
5. Якщо інструмент повернув помилку, повідом про це користувача і,
   за можливості, скористайся альтернативною стратегією."""


class ReActState(TypedDict, total=False):
    """Стан ReAct-графу."""

    # Історія повідомлень (add_messages - накопичення)
    messages: Annotated[list[AnyMessage], add_messages]
    # Лічильник кроків ReAct-циклу (інкрементується при кожному вході у вузол llm)
    step_count: int
    # Сигнатури виконаних викликів інструментів: f"{name}:{json.dumps(args, sort_keys=True)}"
    recent_calls: list[str]
    # Причина примусової зупинки захисним механізмом (max_steps / repeat / timeout)
    stop_reason: Optional[str]


def _signature_of(tool_call: dict) -> str:
    """Сигнатура виклику інструмента для детекції повторів."""
    return f"{tool_call['name']}:{json.dumps(tool_call.get('args', {}), sort_keys=True, ensure_ascii=False)}"


_sqlite_saver: Optional[SqliteSaver] = None


def get_sqlite_checkpointer(db_path: Optional[Any] = None) -> SqliteSaver:
    """Повернути singleton SqliteSaver на task_001.db (персистентний checkpointer).

    Одна з'єднання на процес: сценарії demo.py створюють багато графів
    поспіль, і кожен новий connect() лише викачував fd без закриття.
    Перед видаленням task_001.db спочатку викличте
    reset_sqlite_checkpointer() - інакше з'єднання залишатиметься
    «навічно» на видаленому (орфаненому) файлі.
    """
    global _sqlite_saver
    if _sqlite_saver is None:
        path = db_path if db_path is not None else SRC_DIR / "task_001.db"
        conn = sqlite3.connect(str(path), check_same_thread=False)
        _sqlite_saver = SqliteSaver(conn)
    return _sqlite_saver


def reset_sqlite_checkpointer() -> None:
    """Закрити з'єднання singleton-SqliteSaver (викликати перед
    видаленням/перевідкриттям task_001.db)."""
    global _sqlite_saver
    if _sqlite_saver is not None:
        try:
            _sqlite_saver.conn.close()
        except Exception:
            pass
        _sqlite_saver = None


def log_hitl_event(config: Any, kind: str, detail: str) -> dict:
    """Записати подію HITL ('interrupt' | 'approval' | 'rejection') в
    JSON-лог траєкторії.

    Рішення людини ухвалюється оркестратором (demo.py) поза графом -
    саме тому події логує оркестратор, а не вузли графа. Подія
    прив'язується до thread_id поточного стану графа, щоб в
    trajectory.json було відновлюваний аудиторський ланцюг
    «interrupt -> approval/rejection» для ризикової операції.
    """
    if kind not in ("interrupt", "approval", "rejection"):
        raise ValueError(f"Неочікуваний тип події HITL: {kind!r}")
    thread_id = _thread_id_of(config)
    return get_trajectory_logger().log_event(
        thread_id=thread_id, agent="react", step=0, type=kind,
        data={"detail": detail},
    )


def _thread_id_of(cfg: Any) -> str:
    """Вилучити thread_id з RunnableConfig (модульний рівень)."""
    try:
        return str(cfg.get("configurable", {}).get("thread_id", "default"))
    except Exception:
        return "default"


def build_react_agent(
    tools: Sequence[BaseTool],
    *,
    llm: Optional[Any] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    enable_hitl: bool = True,
    max_steps: Optional[int] = None,
    repeat_limit: Optional[int] = None,
    parent_step: Optional[int] = None,
) -> CompiledStateGraph:
    """Зібрати та компілювати ReAct-граф.

    tools - набір інструментів (5 доменних + transfer_funds та за
    потреби search_knowledge_base); ліміти за замовчуванням - з
    AGENTS_LIMITS. llm - чат-модель (за замовчуванням - get_llm());
    у тестах/dry-run може бути mock-моделлю.
    parent_step - номер кроку плану P&E, для якого виконується цей
    підграф (записується в події траєкторії; None - для зовнішніх
    сценаріїв).
    """
    if llm is None:
        from llm_client import get_llm

        llm = get_llm()
    if max_steps is None:
        max_steps = AGENTS_LIMITS.MAX_STEPS
    if repeat_limit is None:
        repeat_limit = AGENTS_LIMITS.REPEAT_DETECTION_LIMIT

    all_tools = list(tools)
    # Ризикові інструменти - з єдиного реєстру RISKY_TOOL_NAMES (tools.py),
    # серед переданих tools (набір може не містити ризикових)
    risky_tool_names = RISKY_TOOL_NAMES & {t.name for t in all_tools}
    safe_tools = [t for t in all_tools if t.name not in risky_tool_names]
    risky_tools = [t for t in all_tools if t.name in risky_tool_names]
    llm_with_tools = llm.bind_tools(all_tools)

    logger = get_trajectory_logger()
    safe_tool_node = ToolNode(safe_tools) if safe_tools else None
    _parent_step = parent_step  # фіксуємо для подій траєкторії

    # Модульний _thread_id_of використовується і для внутрішніх вузлів,
    # і для log_hitl_event (зовнішній оркестратор HITL)
    _thread_id = _thread_id_of

    def _result_event_type(content: str) -> str:
        """Тип події траєкторії для результату інструмента за статусом JSON.

        Контракт усіх інструментів проєкту - СТРОГИЙ JSON-рядок
        {status, ...}: status="success" -> 'tool_result',
        status="error" -> 'error'. НЕ-JSON (або JSON без "status") -
        порушення контракту (напр. несподіваний формат у live-режимі) -
        теж логується як 'error', щоб не маскуватися як успіх.
        """
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return "error"
        if isinstance(parsed, dict) and parsed.get("status") == "success":
            return "tool_result"
        return "error"

    # ------------------------------------------------------------------
    # Вузол llm: перевірка лімітів, системний промпт, виклик LLM,
    # детекція повторів, лог події llm_call
    # ------------------------------------------------------------------

    def llm_node(state: ReActState, config) -> dict:
        # Параметр 'config' інжектується LangGraph як RunnableConfig за ім'ям
        thread_id = _thread_id(config)
        step = state.get("step_count", 0)

        # Якщо стан уже має stop_reason (max_steps / repeat_detected /
        # timeout) - за замовчуванням не повторюємо виклик LLM: граф
        # одразу завершується через END (роутер бачить stop_reason).
        # Якщо ж після зупинки прийшов НОВИЙ запит користувача (останнє
        # повідомлення - HumanMessage), знімаємо захисний прапорець,
        # скидаємо лічильник кроків і ПРОДОВЖУЄМО розмову в межах
        # того самого вузла (виклик LLM далі за текстом) з повним новим
        # обмеженням max_steps - інакше гілка б зупинилася на
        # зупиненому стані назавжди.
        resumed = False
        if state.get("stop_reason"):
            if not (state.get("messages") and isinstance(state["messages"][-1], HumanMessage)):
                return {}
            step = 0
            resumed = True

        # Захисний механізм: максимум кроків циклу
        if step >= max_steps:
            logger.log_event(
                thread_id=thread_id, agent="react", step=step, type="guard_stop",
                parent_step=_parent_step,
                data={"reason": "max_steps", "max_steps": max_steps},
            )
            return {
                "stop_reason": "max_steps",
                "messages": [AIMessage(
                    content=f"Зупинено: досягнуто максимальну кількість кроків ReAct-циклу ({max_steps})."
                )],
            }

        # Системний промпт передається LLM на кожному кроці: SystemMessage
        # НЕ зберігається у стані графа (стан накопичує лише відповіді LLM
        # та результати інструментів), тож перевірка нижче є страховкою
        # від явного вставлення промпту викликаним.
        messages = list(state.get("messages", []))
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages.insert(0, SystemMessage(content=SYSTEM_PROMPT))

        response = llm_with_tools.invoke(messages)
        logger.log_event(
            thread_id=thread_id, agent="react", step=step + 1, type="llm_call",
            parent_step=_parent_step,
            data={"n_tool_calls": len(getattr(response, "tool_calls", []) or [])},
        )

        # Захисний механізм: детекція повторних викликів.
        # Нова сигнатура + (repeat_limit - 1) останніх однакових сигнатур
        # в стані = повторний цикл. Сигнатури додаємо в локальний список
        # по мірі обходу, щоб дублі ВМЕЖІ ОДНОЇ відповіді LLM теж
        # рахувалися (інакше їх би "з’їдено" наступним кроком).
        # При відновленні розмови після guard-stop бюджет детекції
        # скидається: старі сигнатури попереднього ходу не повинні
        # одразу зупиняти НОВИЙ хід, якщо той повторює той самий виклик.
        new_calls = list(getattr(response, "tool_calls", []) or [])
        recent = [] if resumed else list(state.get("recent_calls", []))
        for call in new_calls:
            sig = _signature_of(call)
            tail = recent[-(repeat_limit - 1):]
            if len(tail) == repeat_limit - 1 and all(s == sig for s in tail):
                logger.log_event(
                    thread_id=thread_id, agent="react", step=step + 1, type="guard_stop",
                    parent_step=_parent_step,
                    data={"reason": "repeat_detection", "signature": sig, "limit": repeat_limit},
                )
                return {
                    "stop_reason": "repeat_detected",
                    "messages": [AIMessage(
                        content=(
                            f"Зупинено: детектовано {repeat_limit} ідентичні виклики інструмента "
                            f"«{call['name']}» поспіль (ймовірна циклічність)."
                        )
                    )],
                }

            recent.append(sig)

        result = {"messages": [response], "step_count": step + 1}
        # Знімаємо stop_reason ТА скидаємо recent_calls ТІЛЬКИ коли цей
        # виклик є відновленням після зупинки (resumed): на звичайному
        # шляху ці поля не торкаємо - інакше фоновий вузол, що завершився
        # після зовнішнього таймауту, перезаписав би stop_reason="timeout",
        # записаний через update_state. Новий хід отримує повний бюджет
        # детекції повторів (інакше старі сигнатури з попереднього ходу
        # могли б одразу зупинити перший повторний виклик нового ходу).
        if resumed:
            result["stop_reason"] = None
            result["recent_calls"] = []
        return result

    # ------------------------------------------------------------------
    # Умовний роутинг після llm: END | tools | risky_tools
    # ------------------------------------------------------------------

    def route_after_llm(state: ReActState, config) -> str:
        # Функція умовного переходу отримує state та config (LangGraph)
        thread_id = _thread_id(config)
        if state.get("stop_reason"):
            return END
        messages = state.get("messages", [])
        if not messages:
            # Порожній стан (виклик без повідомлень) - безпечне завершення
            return END
        last = messages[-1]
        calls = getattr(last, "tool_calls", []) or []
        if not calls:
            # Фінальна відповідь без викликів інструментів - кінець
            logger.log_event(
                thread_id=thread_id, agent="react",
                step=state.get("step_count", 0), type="end",
                parent_step=_parent_step,
                data={"final_message": (last.content or "")[:300]},
            )
            return END
        if any(c["name"] in risky_tool_names for c in calls):
            return "risky_tools"
        return "tools"

    # ------------------------------------------------------------------
    # Вузол tools: виконання безпечних інструментів
    # ------------------------------------------------------------------

    def tools_node(state: ReActState, config) -> dict:
        thread_id = _thread_id(config)
        last = state.get("messages", [])[-1]
        calls = [c for c in (getattr(last, "tool_calls", []) or []) if c["name"] not in risky_tool_names]
        if not calls:
            return {}
        result = safe_tool_node.invoke({"messages": state.get("messages", [])})
        tool_messages = result.get("messages", [])
        # Логування: tool_call (кожен виклик) та tool_result/error (кожний результат)
        for call in calls:
            logger.log_event(
                thread_id=thread_id, agent="react", step=state.get("step_count", 0),
                type="tool_call", parent_step=_parent_step,
                data={"tool": call["name"], "args": call.get("args", {})},
            )
        for tm in tool_messages:
            logger.log_event(
                thread_id=thread_id, agent="react", step=state.get("step_count", 0),
                type=_result_event_type(tm.content), parent_step=_parent_step,
                data={"tool": getattr(tm, "name", "unknown"), "content": tm.content[:500]},
            )
        # Тримаємо лише останні repeat_limit сигнатур - детектору повторів
        # потрібні тільки вони, а стан checkpoint не зростає безмежно
        recent = (list(state.get("recent_calls", [])) + [_signature_of(c) for c in calls])[-repeat_limit:]
        return {"messages": tool_messages, "recent_calls": recent}

    # ------------------------------------------------------------------
    # Вузол risky_tools: transfer_funds (HITL) + делегування безпечних
    # викликів того самого ходу через ToolNode (щоб кожен tool_call_id
    # отримав ToolMessage)
    # ------------------------------------------------------------------

    def risky_tools_node(state: ReActState, config) -> dict:
        thread_id = _thread_id(config)
        last = state.get("messages", [])[-1]
        calls = list(getattr(last, "tool_calls", []) or [])
        risky_calls = [c for c in calls if c["name"] in risky_tool_names]
        safe_calls = [c for c in calls if c["name"] not in risky_tool_names]

        # Результати безпечних інструментів цього ходу - через ToolNode.
        # Передаємо ТІЛЬКИ безпечні tool_calls (окреме повідомлення):
        # інакше ToolNode обробив би й ризикові виклики того самого
        # AIMessage і створив би зайву error-ToolMessage ("tool not
        # found") на їхні tool_call_id - поведінка залежала б від
        # конкретної версії langgraph.
        safe_results: dict[str, Any] = {}
        if safe_calls and safe_tool_node is not None:
            safe_only_message = AIMessage(content="", tool_calls=safe_calls)
            safe_result = safe_tool_node.invoke({"messages": [safe_only_message]})
            for tm in safe_result.get("messages", []):
                safe_results[tm.tool_call_id] = tm

        tool_messages = []
        for call in calls:  # зберігаємо порядок tool_calls
            if call["name"] in risky_tool_names:
                risky_tool = next(t for t in risky_tools if t.name == call["name"])
                content = risky_tool.invoke(call.get("args", {}))
                tool_messages.append(_tool_message_for(call, content))
                logger.log_event(
                    thread_id=thread_id, agent="react", step=state.get("step_count", 0),
                    type="tool_call", parent_step=_parent_step,
                    data={"tool": call["name"], "args": call.get("args", {}), "risky": True},
                )
                logger.log_event(
                    thread_id=thread_id, agent="react", step=state.get("step_count", 0),
                    type=_result_event_type(content), parent_step=_parent_step,
                    data={"tool": call["name"], "content": content[:500]},
                )
            else:
                tm = safe_results.get(call.get("id"))
                if tm is not None:
                    tool_messages.append(tm)
                    logger.log_event(
                        thread_id=thread_id, agent="react", step=state.get("step_count", 0),
                        type="tool_call", parent_step=_parent_step,
                        data={"tool": call["name"], "args": call.get("args", {})},
                    )
                    logger.log_event(
                        thread_id=thread_id, agent="react", step=state.get("step_count", 0),
                        type=_result_event_type(tm.content), parent_step=_parent_step,
                        data={"tool": getattr(tm, "name", "unknown"), "content": tm.content[:500]},
                    )

        # Тримаємо лише останні repeat_limit сигнатур - детектору повторів
        # потрібні тільки вони, а стан checkpoint не зростає безмежно
        recent = (list(state.get("recent_calls", [])) + [_signature_of(c) for c in calls])[-repeat_limit:]
        return {"messages": tool_messages, "recent_calls": recent}

    # ------------------------------------------------------------------
    # Компіляція графа
    # ------------------------------------------------------------------

    graph_builder = StateGraph(ReActState)
    graph_builder.add_node("llm", llm_node)
    graph_builder.add_node("tools", tools_node)
    if risky_tools:
        graph_builder.add_node("risky_tools", risky_tools_node)
    graph_builder.add_edge(START, "llm")
    graph_builder.add_conditional_edges("llm", route_after_llm, [END, "tools", "risky_tools"] if risky_tools else [END, "tools"])
    graph_builder.add_edge("tools", "llm")
    if risky_tools:
        graph_builder.add_edge("risky_tools", "llm")

    compile_kwargs: dict[str, Any] = {}
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer
    if enable_hitl and risky_tools:
        compile_kwargs["interrupt_before"] = ["risky_tools"]
    return graph_builder.compile(**compile_kwargs)


def _tool_message_for(call: dict, content: str) -> ToolMessage:
    """Створити ToolMessage для результату ризикового інструмента."""
    return ToolMessage(content=content, tool_call_id=call.get("id", ""), name=call.get("name", ""))


def hitl_rejection_message(tool_call: dict, detail: str = "Користувач відхилив виконання операції") -> ToolMessage:
    """Скласти ToolMessage-відхилення ризикової операції для конкретного tool_call.

    Відхилення інжектується в стан оркестратором (demo.py) через
    update_state(..., as_node="risky_tools") ЗАМІСТЬ HumanMessage:
    OpenAI-сумісні API вимагають відповідь role=tool з відповідним
    tool_call_id для кожного tool_call у попередній assistant-повідомленні,
    інакше наступний виклик LLM поверне HTTP 400. Сам інструмент при
    відхиленні НЕ виконується - це рішення людини, а не результат
    інструмента, тому вміст - стандартна JSON-помилка type="rejected".
    """
    content = json.dumps(
        {"status": "error", "error": {"type": "rejected", "message": detail}},
        ensure_ascii=False,
    )
    return ToolMessage(content=content, tool_call_id=tool_call.get("id", ""), name=tool_call.get("name", ""))


def invoke_with_timeout(
    graph: CompiledStateGraph,
    input_data: Optional[dict],
    config: dict,
    timeout: Optional[float] = None,
    stop_node: str = "llm",
    agent: str = "react",
) -> Any:
    """Зовнішній захисний таймаут виконання графа (AGENTS_LIMITS.TIMEOUT_S).

    «М'який» таймаут через ThreadPoolExecutor: при перевищенні
    перестаємо чекати, але НЕ вбиваємо завислий виклик (Python не дає
    безпечного переривання потоків). При таймауті ЯВНО записується:
    - подія error (type="timeout") в логер траєкторії;
    - stop_reason="timeout" у стан графа через update_state(..., as_node=stop_node)
      - тобто захисний механізм має персистентний наслідок, а не лише лог.

    stop_node - ім'я вузла, від якого «писати» стан при таймауті
    ('llm' для ReAct-графу; 'planner' для Plan-and-Execute-графу -
    його вузли executor/replanner також реагують на stop_reason);
    agent - мітка агента для подій траєкторії ('react' / 'pe').
    """
    if timeout is None:
        timeout = AGENTS_LIMITS.TIMEOUT_S
    logger = get_trajectory_logger()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = executor.submit(graph.invoke, input_data, config)
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        thread_id = _thread_id_of(config)
        logger.log_event(
            thread_id=thread_id, agent=agent, step=0, type="error",
            data={"type": "timeout", "timeout_s": timeout},
        )
        # Персистентний наслідок у стані графа. Якщо фоновий потік ще пише
        # checkpoint того самого thread, update_state може не вийти (race) -
        # тоді ЯВНО фіксуємо провал подією, а не мовчки ігноруємо:
        # наступний запуск графа без stop_reason може повторити завислий цикл.
        try:
            graph.update_state(config, {"stop_reason": "timeout"}, as_node=stop_node)
        except Exception as exc:
            logger.log_event(
                thread_id=thread_id, agent=agent, step=0, type="error",
                data={"type": "timeout_state_update_failed",
                      "message": f"{type(exc).__name__}: {exc}"},
            )
        raise
    finally:
        executor.shutdown(wait=False)
