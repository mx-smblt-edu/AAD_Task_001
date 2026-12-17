"""
Детермінований mock-LLM для тестів та сценаріїв --dry-run (mock_llm.py).

Імплементує мінімальний інтерфейс чат-моделі, необхідний ReAct та
P&E графам:
- bind_tools(tools) — повертає себе; invoke() знімає повідомлення
  з черги tool_script (AIMessage з tool_calls або фінальна відповідь);
- with_structured_output(schema) — повертає обгортку, яка знімає
  інстанси Pydantic-моделей (Plan / ReplanDecision) з черги
  structured_script (structured outputs).

Якщо черга вичерпана — викидається ScriptExhaustedError (детермінована
помилка тесту/сценарію). invoked_messages зберігає всі історії,
передані в invoke — для асертів на SystemMessage у тестах.
"""
from __future__ import annotations

from typing import Any, Optional

from langchain_core.messages import BaseMessage


class ScriptExhaustedError(RuntimeError):
    """Чергу mock-LLM вичерпано — сценарій пішов не за скриптом."""


class _StructuredMock:
    """Обгортка with_structured_output: повертає інстанси Pydantic-моделей.

    УВАГА: параметр `schema` зберігається, але НЕ використовується для
    перевірки — черга повертає наступний об'єкт без валідації за схемою
    (mock, а не справжні structured outputs; тест/сценарій має сам
    гарантувати, що об'єкти у structured_script відповідають схемі).
    """

    def __init__(self, script: list, schema: Any) -> None:
        self._script = list(script)
        self._schema = schema

    def invoke(self, messages: Any, config: Optional[Any] = None) -> Any:
        if not self._script:
            raise ScriptExhaustedError("Вичерпано чергу structured_script mock-LLM")
        return self._script.pop(0)


class MockFinancialLLM:
    """Детермінований mock фінансового LLM із bind_tools та structured outputs."""

    def __init__(self, name: str = "mock", tool_script: Optional[list] = None,
                 structured_script: Optional[list] = None) -> None:
        self.name = name
        self._tool_script = list(tool_script or [])
        self._structured_script = list(structured_script or [])
        self.bound_tools: Optional[list] = None
        self.invoked_messages: list[list[BaseMessage]] = []

    def bind_tools(self, tools: list) -> "MockFinancialLLM":
        """Реєструє набір інструментів (для імітації LLM з tools)."""
        self.bound_tools = list(tools)
        return self

    def with_structured_output(self, schema: Any) -> _StructuredMock:
        """Обгортка structured outputs: повертає чергу моделей за схемою."""
        return _StructuredMock(self._structured_script, schema)

    def invoke(self, messages: Any, config: Optional[Any] = None) -> Any:
        """Знімає наступне повідомлення з tool_script (детерміновано)."""
        self.invoked_messages.append(list(messages))
        if not self._tool_script:
            raise ScriptExhaustedError(f"Вичерпано чергу tool_script mock-LLM «{self.name}»")
        return self._tool_script.pop(0)
