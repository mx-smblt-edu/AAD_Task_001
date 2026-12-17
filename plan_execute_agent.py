"""
Plan-and-Execute агент Task_001: три вузли - planner → executor → replanner.

- planner: генерує план через structured outputs (Pydantic-модель Plan),
  системний промпт містить явний список доступних інструментів і
  правило «кожен крок плану має використовувати інструмент
  (tool_hint)»; фінальний синтез/порівняння виконує replanner.
- executor: бере крок plan[current_step_idx] і виконує його
  внутрішнім ReAct-агентом (build_react_agent БЕЗ transfer_funds
  та без interrupt_before, з MemorySaver - стан підграфів не має
  переживати запуск; персистентність забезпечує єдиний ПЕ-граф
  з SqliteSaver). thread_id підграфа:
  f"{parent_thread_id}_{run_id}_step_{executed_counter}" - глобальний
  лічильник виконаних кроків (а НЕ індекс поточного плану, який скидається
  в 0 після кожного replan - інакше кроки 2..N мали б однаковий
  thread_id у логі траєкторії); унікальний run_id (uuid4) на запуск
  ПЕ-графу виключає повторне використання застарілого стану підграфів.
- replanner: оцінює прогрес ПІСЛЯ КОЖНОГО кроку (адаптація
  стратегії можлива й без помилок) і за ReplanDecision або
  продовжує (updated_steps - рештові кроки, переномеровані від 1),
  або завершує роботу з фінальним підсумком.
  Захисти: MAX_REPLANS (3) та детекція дублювання плану
  (сигнатура updated_steps == last_plan_signature).
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from config import AGENTS_LIMITS
from react_agent import build_react_agent
from schemas import Plan, PlanStep, ReplanDecision
from trajectory_logger import get_trajectory_logger


class PEState(TypedDict, total=False):
    """Стан Plan-and-Execute графа."""

    goal: str
    run_id: str                     # унікальний ідентифікатор запуску ПЕ-графу
    plan: list[dict]                # кроки плану (dict-вид PlanStep)
    current_step_idx: int           # індекс наступного до виконання кроку
    executed_results: dict          # {"step_{n}": {"description", "output", "ok"}}
    executed_counter: int           # глобальний лічильник виконаних кроків
    replan_count: int               # кількість реальних адаптацій плану
    last_plan_signature: str        # сигнатура поточного плану (детекція дублів)
    final_answer: str               # фінальний підсумок
    stop_reason: Optional[str]      # причина примусової зупинки (timeout)


def _to_step_dict(s: Any) -> dict:
    """Привести крок плану до dict (план може містити dict, PlanStep або словник)."""
    if isinstance(s, dict):
        return s
    if isinstance(s, PlanStep):
        return s.model_dump()
    return PlanStep(**s).model_dump()


def _renumber_steps(steps: list[dict]) -> list[dict]:
    """Переномерувати рештові кроки replanner'а послідовно від 1.

    Модель ReplanDecision не валідує step_number у updated_steps (на відміну
    від Plan), а executor/логіка очікують нумерацію від 1, тому нормалізуємо
    її детерміновано, щоб нетипова нумерація від LLM не зламала подальший цикл.
    """
    return [
        {**s, "step_number": idx + 1} for idx, s in enumerate(steps)
    ]


def _steps_signature(steps: list) -> str:
    """Сигнатура кроків плану (без step_number - він нормалізується)."""
    items = [
        {
            "tool_hint": s.get("tool_hint"),
            "description": s.get("description"),
            "expected_output": s.get("expected_output"),
        }
        for s in steps
    ]
    return json.dumps(items, sort_keys=True, ensure_ascii=False)


def _compose_final_answer(state: PEState, note: str = "") -> str:
    """Детермінований фінальний підсумок на основі executed_results."""
    lines = [f"Мета: {state.get('goal', '')}"]
    if note:
        lines.append(f"Зауваження: {note}")
    results = state.get("executed_results", {})
    for key in sorted(results, key=lambda k: int(k.split("_")[1])):
        item = results[key]
        output = str(item.get("output", ""))
        if item.get("ok"):
            lines.append(f"- [{key}] {item.get('description', '')}: {output}")
        else:
            lines.append(f"- [{key}] {item.get('description', '')}: ПОМИЛКА - {output}")
    return "\n".join(lines)


def _thread_id_of(config: Any) -> str:
    try:
        return str(config.get("configurable", {}).get("thread_id", "default"))
    except Exception:
        return "default"


def build_plan_execute_agent(
    *,
    tools: Optional[list] = None,
    planner_llm: Optional[Any] = None,
    replanner_llm: Optional[Any] = None,
    executor_llm: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
) -> CompiledStateGraph:
    """Зібрати та компілювати P&E-граф (planner → executor → replanner).

    tools - набір інструментів для executor (без transfer_funds, без
    interrupt_before); за замовчуванням - 5 доменних + search_knowledge_base
    (live). checkpointer за замовчуванням - SqliteSaver (єдиний
    персистентний граф проєкту).
    """
    if tools is None:
        from rag import search_knowledge_base
        from tools import DOMAIN_TOOLS

        tools = DOMAIN_TOOLS + [search_knowledge_base]

    if planner_llm is None or replanner_llm is None or executor_llm is None:
        from llm_client import get_llm

        base_llm = get_llm()
        if planner_llm is None:
            planner_llm = base_llm
        if replanner_llm is None:
            replanner_llm = base_llm
        if executor_llm is None:
            executor_llm = base_llm

    if checkpointer is None:
        from react_agent import get_sqlite_checkpointer

        checkpointer = get_sqlite_checkpointer()

    planner_structured = planner_llm.with_structured_output(Plan)
    replanner_structured = replanner_llm.with_structured_output(ReplanDecision)
    logger = get_trajectory_logger()

    tool_list_text = "\n".join(
        f"- {t.name}: {t.description.split('.')[0]}." for t in tools
    )

    planner_system = f"""Ти - фінансовий планувальник. Розбий задану мету на кроки, кожен з яких
виконується конкретним інструментом.

Доступні інструменти:
{tool_list_text}

ПРАВИЛА:
1. Кожний крок плану МАЄ використовувати конкретний інструмент (поле tool_hint).
2. НЕ створюй кроки «порівняти/зробити висновок без інструментів» -
   фінальний синтез і порівняння результатів виконає replanner.
3. Якщо для розрахунку потрібна довідкова інформація (ставки ОВДП,
   очікувана дохідність акцій, податки), першим кроком постав
   пошук у search_knowledge_base.
4. step_number - послідовні цілі числа від 1.
5. Максимум {AGENTS_LIMITS.MAX_PLAN_STEPS} кроків."""

    def _replanner_prompt(state: PEState) -> list:
        plan = state.get("plan", [])
        idx = state.get("current_step_idx", 0)
        results = state.get("executed_results", {})
        just_executed = None
        for key in sorted(results, key=lambda k: int(k.split("_")[1])):
            just_executed = results[key]
        msgs = [
            SystemMessage(content=(
                "Ти - планувальник-рев'юер фінансового плану. Оціни прогрес ПІСЛЯ "
                "виконаного кроку та адаптуй стратегію (можна додати пропущений крок, "
                "замінити інструмент, змінити порядок, або припинити роботу). "
                "Поверни updated_steps - список РЕШТОВИХ кроків плану (переномеровані "
                "від 1), які ще мають бути виконані. Якщо мета досягнута - "
                "should_continue=False."
            )),
            HumanMessage(content=(
                f"Мета: {state.get('goal', '')}\n"
                f"Поточний план (кроків: {len(plan)}, наступний індекс: {idx}):\n"
                + json.dumps(plan, ensure_ascii=False, indent=1)
                + f"\n\nВиконані результати (останній - щойно виконаний):\n"
                + json.dumps(results, ensure_ascii=False, indent=1)
                + f"\n\nОстанній крок: ok={'так' if just_executed and just_executed.get('ok') else 'НІ'}.\n"
                f"Ріши, чи продовжувати, і яким має бути план решти кроків."
            )),
        ]
        return msgs

    # ------------------------------------------------------------------
    # Вузол planner
    # ------------------------------------------------------------------

    def planner(state: PEState, config) -> dict:
        thread_id = _thread_id_of(config)
        # planner запускається лише на старті нового виконання ПЕ-графу,
        # тому run_id (унікальний ідентифікатор запуску) генерується щоразу
        run_id = uuid.uuid4().hex[:8]
        goal = state.get("goal", "")
        plan_model = planner_structured.invoke([
            SystemMessage(content=planner_system),
            HumanMessage(content=f"Мета: {goal}"),
        ])
        plan = plan_model
        if isinstance(plan, Plan):
            plan = [s.model_dump() for s in plan.steps]
        elif isinstance(plan, dict):
            plan = plan.get("steps", [])
        plan = [_to_step_dict(s) for s in plan]
        # Захисний механізм: порожній план (напр. live-LLM повернула dict
        # без "steps") не повинно мовчки завершувати граф «успішно» з
        # порожнім final_answer - фіксуємо подію error і зупиняємо граф.
        if not plan:
            logger.log_event(
                thread_id=thread_id, agent="planner", step=0, type="error",
                data={"message": "planner не сформував жодного кроку плану",
                      "raw_output": str(plan_model)[:300]},
            )
            raise RuntimeError("Planner не сформував жодного кроку плану (empty plan)")
        logger.log_event(
            thread_id=thread_id, agent="planner", step=0, type="planner",
            data={"run_id": run_id, "n_steps": len(plan),
                  "steps": [s.get("tool_hint") for s in plan]},
        )
        return {
            "plan": plan,
            "current_step_idx": 0,
            "run_id": run_id,
            "executed_counter": 0,
            "replan_count": 0,
            "last_plan_signature": _steps_signature(plan),
            # новий запуск - свіжі результати (раніше виконані кроки
            # попередніх запусків не переносяться)
            "executed_results": {},
        }

    # ------------------------------------------------------------------
    # Вузол executor
    # ------------------------------------------------------------------

    def executor(state: PEState, config) -> dict:
        parent_thread_id = _thread_id_of(config)
        # Захисний механізм: якщо зовнішній таймаут уже виставив
        # stop_reason="timeout" (invoke_with_timeout, stop_node="planner"),
        # не виконуємо наступний крок - передаємо слово replanner'ові,
        # який детерміновано завершить граф (без нових LLM-викликів).
        if state.get("stop_reason"):
            logger.log_event(
                thread_id=parent_thread_id, agent="pe", step=state.get("current_step_idx", 0),
                type="guard_stop",
                data={"reason": state["stop_reason"]},
            )
            return {}
        run_id = state.get("run_id", "run")
        plan = state.get("plan", [])
        idx = state.get("current_step_idx", 0)
        counter = state.get("executed_counter", 0)
        if idx >= len(plan):
            return {}
        step = plan[idx]

        # Ізоляція підграфів: MemorySaver (in-memory) + унікальний thread_id
        # за запуском - стан підграфів не має переживати запуск P&E.
        # У імені - глобальний counter, а не idx: індекс плану скидається
        # в 0 після replan, тоді б кроки 2..N мали однаковий thread_id
        # у логі траєкторії (розрізняв би лише parent_step).
        sub_thread_id = f"{parent_thread_id}_{run_id}_step_{counter}"
        subgraph = build_react_agent(
            tools,
            llm=executor_llm,
            checkpointer=MemorySaver(),
            enable_hitl=False,
            parent_step=idx + 1,
        )

        results_ctx = state.get("executed_results", {})
        prompt = (
            f"Мета: {state.get('goal', '')}\n\n"
            f"ВИКОНАЙ ПІДГОТОВЛЕНИЙ КРОК ПЛАНУ:\n"
            f"Опис: {step.get('description', '')}\n"
            f"Інструмент: {step.get('tool_hint', '')}\n"
            f"Очікуваний результат: {step.get('expected_output', '')}\n\n"
            f"Результати попередніх кроків (JSON, контекст):\n"
            f"{json.dumps(results_ctx, ensure_ascii=False)}\n\n"
            f"Використовуй інструменти; не виконуй обчислення самостійно."
        )
        sub_state = subgraph.invoke(
            {"messages": [HumanMessage(content=prompt)]},
            {"configurable": {"thread_id": sub_thread_id}},
        )

        # Детерміноване визначення ok з фолбек-правилами:
        # 1) stop_reason (max_steps / repeat) → ok=False;
        # 2) жодного ToolMessage → ok=False (no_tool_call);
        # 3) JSON останнього ToolMessage: status="error" → ok=False.
        sub_stop_reason = sub_state.get("stop_reason")
        messages = sub_state.get("messages", [])
        tool_messages = [m for m in messages if m.__class__.__name__ == "ToolMessage"]
        if sub_stop_reason:
            ok, output = False, f"[{sub_stop_reason}] Підграф зупинений захисним механізмом."
        elif not tool_messages:
            ok, output = False, "[no_tool_call] Підграф не викликав жодного інструмента."
        else:
            last_tm = tool_messages[-1]
            try:
                parsed = json.loads(last_tm.content)
                if parsed.get("status") == "error":
                    ok = False
                    output = (
                        f"[error:{parsed.get('error', {}).get('type', 'runtime')}]"
                        f" {parsed.get('error', {}).get('message', '')}"
                    )
                else:
                    ok = True
                    output = last_tm.content
            except (json.JSONDecodeError, TypeError):
                ok, output = True, last_tm.content
        # Фінальний текст підграфа (якщо є) - більш інформативний output;
        # для помилок зберігаємо лише маркер [error:...]/[stop_reason]
        # (текст помилки інструменту вже є в message)
        ai_messages = [m for m in messages if m.__class__.__name__ == "AIMessage" and m.content]
        if ai_messages and ok:
            output = ai_messages[-1].content

        new_results = dict(results_ctx)
        new_results[f"step_{counter}"] = {
            "description": step.get("description", ""),
            "output": output,
            "ok": ok,
        }
        return {
            "executed_results": new_results,
            "current_step_idx": idx + 1,
            "executed_counter": counter + 1,
        }

    # ------------------------------------------------------------------
    # Вузол replanner (оцінює прогрес після КОЖНОГО кроку)
    # ------------------------------------------------------------------

    def replanner(state: PEState, config) -> dict:
        thread_id = _thread_id_of(config)
        plan = state.get("plan", [])
        idx = state.get("current_step_idx", 0)
        replan_count = state.get("replan_count", 0)

        # 0) Захисний механізм: зовнішній таймаут (stop_reason="timeout") -
        #    детерміноване завершення без нових LLM-викликів.
        if state.get("stop_reason"):
            final_answer = _compose_final_answer(
                state, note=f"Зупинено: {state['stop_reason']} - перевищено зовнішній таймаут виконання графа."
            )
            logger.log_event(
                thread_id=thread_id, agent="replanner", step=idx, type="replanner",
                data={"decision": "stop_reason", "reason": state["stop_reason"]},
            )
            return {"final_answer": final_answer}

        # 1) Усі кроки виконано І всі кроки ok - фінальний підсумок.
        #    Якщо кроки виконано, але є помилки - replanner все одно
        #    оцінює стан через LLM (може адаптувати або завершити).
        all_ok = all(item.get("ok") for item in state.get("executed_results", {}).values())
        if idx >= len(plan) and all_ok:
            final_answer = _compose_final_answer(state)
            logger.log_event(
                thread_id=thread_id, agent="replanner", step=idx, type="replanner",
                data={"decision": "finish", "n_steps_executed": state.get("executed_counter", 0)},
            )
            return {"final_answer": final_answer}

        # 2) Захист від зациклення: ліміт реальних адаптацій
        if replan_count >= AGENTS_LIMITS.MAX_REPLANS:
            final_answer = _compose_final_answer(
                state, note=f"Зупинено: перевищено ліміт адаптацій плану ({AGENTS_LIMITS.MAX_REPLANS})."
            )
            logger.log_event(
                thread_id=thread_id, agent="replanner", step=idx, type="replanner",
                data={"decision": "max_replans", "max_replans": AGENTS_LIMITS.MAX_REPLANS},
            )
            return {"final_answer": final_answer}

        # 3) Оцінка прогресу через structured outputs
        decision = replanner_structured.invoke(_replanner_prompt(state))
        if not isinstance(decision, ReplanDecision):
            decision = ReplanDecision(**decision)
        logger.log_event(
            thread_id=thread_id, agent="replanner", step=idx, type="replanner",
            data={
                "decision": "continue" if decision.should_continue else "finish",
                "reason": decision.reason[:300],
                "n_updated_steps": len(decision.updated_steps or []),
            },
        )

        if not decision.should_continue:
            final_answer = _compose_final_answer(
                state, note=f"Пропозиція replanner: завершити роботу. Обґрунтування: {decision.reason}"
            )
            return {"final_answer": final_answer}

        updated = decision.updated_steps or []
        updated_dicts = _renumber_steps([_to_step_dict(s) for s in updated])
        sig = _steps_signature(updated_dicts)

        # 4) Детекція дублювання плану (без прогресу)
        if sig == state.get("last_plan_signature"):
            final_answer = _compose_final_answer(
                state, note="Зупинено: replanner повернув ідентичний план двічі поспіль (ризи зациклення)."
            )
            logger.log_event(
                thread_id=thread_id, agent="replanner", step=idx, type="replanner",
                data={"decision": "duplicate_plan_stop"},
            )
            return {"final_answer": final_answer}

        # 5) Лічимо реальні адаптації (місткість плану змінилась)
        expected_remainder = plan[idx:]
        new_replan_count = replan_count
        if sig != _steps_signature(expected_remainder):
            new_replan_count = replan_count + 1

        return {
            "plan": updated_dicts,
            "current_step_idx": 0,
            "last_plan_signature": sig,
            "replan_count": new_replan_count,
        }

    # ------------------------------------------------------------------
    # Компіляція графа
    # ------------------------------------------------------------------

    def route_after_replanner(state: PEState) -> str:
        # stop_reason теж веде в END (наприклад, таймаут, записаний
        # update_state, але replanner ще не сформував final_answer)
        return END if (state.get("final_answer") or state.get("stop_reason")) else "executor"

    graph_builder = StateGraph(PEState)
    graph_builder.add_node("planner", planner)
    graph_builder.add_node("executor", executor)
    graph_builder.add_node("replanner", replanner)
    graph_builder.add_edge(START, "planner")
    graph_builder.add_edge("planner", "executor")
    graph_builder.add_edge("executor", "replanner")
    graph_builder.add_conditional_edges("replanner", route_after_replanner, [END, "executor"])
    return graph_builder.compile(checkpointer=checkpointer)
