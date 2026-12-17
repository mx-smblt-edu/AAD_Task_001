"""
Тести RAG-компоненту Task_001 (test_rag.py).

Перевіряють:
- наявність 8 документів бази знань та розбиття на чанки;
- УЗГОДЖЕНІСТЬ ставок у документах knowledge_base/ та config.py
  (асерт рівності - вимога плану: змінити ставки можна лише в config
  і узгодити документи);
- детермінований локальний пошук (top-3, релевантність, повторюваність);
- валідацію запиту через RAGInput на рівні інструмента.
"""
from __future__ import annotations

import json
import re

import config
from rag import (
    deterministic_search_knowledge_base,
    load_kb_chunks,
    local_search,
)


def test_knowledge_base_has_eight_documents():
    """База знань містить щонайменше 8 документів (вимога: >= 8)."""
    chunks = load_kb_chunks()
    sources = {c["source"] for c in chunks}
    assert len(sources) >= 8, f"Очікувалося >= 8 документів, отримано: {sources}"


def test_kb_rates_consistent_with_config():
    """Ставки у документах KB узгоджені з config.py (допущення сценарію)."""
    ovdp_doc = config.BASE_DIR / "knowledge_base" / "03_ovdp.md"
    shares_doc = config.BASE_DIR / "knowledge_base" / "04_shares.md"
    assert ovdp_doc.is_file() and shares_doc.is_file()

    ovdp_text = ovdp_doc.read_text(encoding="utf-8")
    shares_text = shares_doc.read_text(encoding="utf-8")

    def _rate_regex(rate: float) -> re.Pattern:
        # 13.5 → «13.5%», 9.0 → «9%» (компактне числове подання :g)
        return re.compile(rf"(?<![\d.]){re.escape(f'{rate:g}')}\s*%")

    # Демонстраційна ставка ОВДП у документі == config.OVDP_ANNUAL_RATE
    assert _rate_regex(config.OVDP_ANNUAL_RATE).search(ovdp_text), \
        "03_ovdp.md не містить демонстраційну ставку ОВДП з config.py"

    # Демонстраційна дохідність акцій у документі == config.AAPL_EXPECTED_ANNUAL_RETURN
    assert _rate_regex(config.AAPL_EXPECTED_ANNUAL_RETURN).search(shares_text), \
        "04_shares.md не містить демонстраційну дохідність Apple з config.py"


def test_local_search_deterministic_top3():
    """Локальний пошук детермінований: той самий запит → той самі top-3."""
    query = "яка дохідність ОВДП та як оподатковується дохід"
    r1 = local_search(query)
    r2 = local_search(query)
    assert len(r1) == 3
    assert [c["id"] for c in r1] == [c["id"] for c in r2]
    # релевантні документи знаходяться в топ-3
    sources = {c["source"] for c in r1}
    assert "03_ovdp.md" in sources
    assert "05_ukraine_tax.md" in sources


def test_rag_tool_returns_json_success():
    raw = deterministic_search_knowledge_base.invoke({"query": "гарантії банківських депозитів ФГВФО"})
    parsed = json.loads(raw)
    assert parsed["status"] == "success"
    assert len(parsed["data"]["results"]) == 3
    assert any(r["source"] == "02_deposits.md" for r in parsed["data"]["results"])


def test_rag_tool_validation_error():
    """Короткий запит → JSON status=error, type=validation (без винятку)."""
    raw = deterministic_search_knowledge_base.invoke({"query": " ab "})
    parsed = json.loads(raw)
    assert parsed["status"] == "error"
    assert parsed["error"]["type"] == "validation"
