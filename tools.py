"""
Доменні інструменти фінансового агента Task_001.

Кожний інструмент:
- має детальний опис українською мовою для LLM (StructuredTool.description);
- прив'язаний до Pydantic v2 схеми через args_schema (Field +
  @field_validator / @model_validator автоматично застосовуються до
  аргументів, ініційованих LLM, ДО виконання функції);
- ЗАВЖИ повертає JSON-рядок (json.dumps(..., ensure_ascii=False)):
    успіх:  {"status": "success", "data": {...}}
    помилка: {"status": "error", "error": {"type": "validation" | "not_found" | "runtime", "message": "..."}}

SafeStructuredTool повертає JSON-помилку validation, НЕ залежно від
того, яким винятком конкретна версія langchain-core сигналізує
невалідні аргументи: аргументи пре-валідуються через args_schema
ДО виклику super().invoke (ValidationError → type="validation");
будь-який інший виняток під час виконання функції інструмента
(напр. відмова ChromaDB/мережі в live-режимі RAG) - на
type="runtime". Виняток не пропливає назовні з tool.invoke(...).
JSON формуються з allow_nan=False: навіть якщо в результат
якось потрапить inf/nan, це дасть явний ValueError (→ runtime-JSON),
а не мовчазний нестрокий JSON-рядок з «Infinity»/«NaN».
"""
from __future__ import annotations

import json
from typing import Any, Optional

from langchain_core.tools import StructuredTool
from pydantic import ValidationError

from config import FX_USD_EUR, FX_USD_UAH
from schemas import (
    CompoundInterestInput,
    CurrencyRateInput,
    InflationAdjustInput,
    LoanPaymentInput,
    StockPriceInput,
    TransferFundsInput,
)


# ---------------------------------------------------------------------------
# Допоміжні функції для JSON-відповідей
# ---------------------------------------------------------------------------

def _success_json(data: dict) -> str:
    """Сформувати JSON-рядок успіху стандартної структури.

    allow_nan=False - інваріант контракту: результат інструмента
    завжди СТРОГИЙ JSON; inf/nan дадуть явний ValueError, який
    SafeStructuredTool перетворить на type="runtime", замість
    мовчазного рядка з «Infinity»/«NaN», несприйнятного для
    JSON-парсерів (напр. OpenAI API).
    """
    return json.dumps({"status": "success", "data": data}, ensure_ascii=False, allow_nan=False)


def _error_json(error_type: str, message: str) -> str:
    """Сформувати JSON-рядок помилки стандартної структури."""
    return json.dumps(
        {"status": "error", "error": {"type": error_type, "message": message}},
        ensure_ascii=False, allow_nan=False,
    )


def _validation_error_json(tool_name: str, exc: ValidationError) -> str:
    """Перетворити ValidationError на JSON-рядок помилки type='validation'."""
    try:
        first = exc.errors()[0]
        loc = ".".join(str(x) for x in first.get("loc", ()))
        msg = first.get("msg", "помилка валідації")
        # У pydantic v2 msg часто містить зайвий префікс 'Value error, '
        msg = msg.replace("Value error, ", "", 1)
        detail = f"{loc}: {msg}" if loc else msg
    except Exception:
        detail = str(exc)
    return _error_json("validation", f"Некоректні аргументи інструмента {tool_name}: {detail}")


def _runtime_error_json(tool_name: str, exc: BaseException) -> str:
    """Перетворити runtime-виняток функції інструмента на JSON-рядок
    помилки type='runtime' (напр. відмова зовнішнього сервісу/мережі)."""
    return _error_json("runtime", f"Помилка виконання інструмента {tool_name}: {type(exc).__name__}: {exc}")


class SafeStructuredTool(StructuredTool):
    """StructuredTool, який повертає JSON замість виключення на помилку валідації.

    LLM бачить у JSON-schema саме поля Pydantic-схеми (args_schema)
    (описи полів, діапазони) - це й є «чіткий опис для LLM».
    """

    def _prevalidate(self, input: Any) -> Optional[str]:
        """Пре-валідація аргументів через args_schema ДО виклику функції.

        Повертає JSON-рядок type="validation", якщо inпут не відповідає
        схемі, або None - якщо валідний. Необхідна для того, щоб
        класифікація «validation vs runtime» НЕ залежала від версії
        langchain-core: у різних версіях StructuredTool може сигналізувати
        невалідні аргументи різним винятком (ValidationError /
        ToolException) або навіть рядком «Invalid tool input» - пре-
        валідація гарантує стабільну поведінку незалежно від цього.
        """
        # LangGraph ToolNode може передавати цілий ToolCall-дикт
        # {"name", "args", "id", "type"} - валідація стосується лише "args"
        # (базовий StructuredTool робить те саме усередині invoke).
        if (
            isinstance(input, dict)
            and isinstance(input.get("args"), dict)
            and ("name" in input or "id" in input or input.get("type") == "tool_call")
        ):
            input = input["args"]
        try:
            if isinstance(input, dict):
                self.args_schema(**input)  # перевірка валідності (func не викликається)
            else:
                self.args_schema.model_validate(input)
        except ValidationError as e:
            return _validation_error_json(self.name, e)
        return None

    def invoke(self, input, config=None):  # type: ignore[override]
        pre = self._prevalidate(input)
        if pre is not None:
            return pre
        try:
            return super().invoke(input, config=config)
        except ValidationError as e:
            return _validation_error_json(self.name, e)
        except Exception as e:  # noqa: BLE001 - runtime-помилка функції інструмента
            return _runtime_error_json(self.name, e)

    def run(self, *args, **kwargs):  # type: ignore[override]
        # BaseTool.run приймає tool_input як перший позиційний аргумент
        # (dict аргументів або цілий ToolCall-дикт) - пре-валідація коректна.
        tool_input = args[0] if args else kwargs.get("input")
        if tool_input is not None:
            pre = self._prevalidate(tool_input)
            if pre is not None:
                return pre
        try:
            return super().run(*args, **kwargs)
        except ValidationError as e:
            return _validation_error_json(self.name, e)
        except Exception as e:  # noqa: BLE001 - runtime-помилка функції інструмента
            return _runtime_error_json(self.name, e)

    async def ainvoke(self, input, config=None):  # type: ignore[override]
        pre = self._prevalidate(input)
        if pre is not None:
            return pre
        try:
            return await super().ainvoke(input, config=config)
        except ValidationError as e:
            return _validation_error_json(self.name, e)
        except Exception as e:  # noqa: BLE001 - runtime-помилка функції інструмента
            return _runtime_error_json(self.name, e)


# ---------------------------------------------------------------------------
# Реалізації інструментів (чисті функції; валідація вже пройдена через
# args_schema, значення нормалізовані валідаторами)
# ---------------------------------------------------------------------------

def _compound_interest_impl(principal: float, rate: float, years: float, frequency: int = 1) -> str:
    """Розрахунок складних відсотків: A = P * (1 + r/f)^(f*t)."""
    final_amount = round(principal * (1 + (rate / 100) / frequency) ** (frequency * years), 2)
    data = {
        "principal": round(principal, 2),
        "final_amount": final_amount,
        "interest_earned": round(final_amount - principal, 2),
        "rate": rate,
        "years": years,
        "frequency": frequency,
    }
    return _success_json(data)


def _loan_payment_impl(principal: float, annual_rate: float, months: int) -> str:
    """Ануйтетний місячний платіж за кредитом."""
    if annual_rate == 0:
        monthly_payment = principal / months
    else:
        r = (annual_rate / 100) / 12
        monthly_payment = principal * (r * (1 + r) ** months) / ((1 + r) ** months - 1)
    monthly_payment = round(monthly_payment, 2)
    total_payment = round(monthly_payment * months, 2)
    data = {
        "principal": round(principal, 2),
        "annual_rate": annual_rate,
        "months": months,
        "monthly_payment": monthly_payment,
        "total_payment": total_payment,
        "overpayment": round(total_payment - principal, 2),
    }
    return _success_json(data)


# Детерміновані mock-ціни акцій у USD (навчальні демонстраційні значення)
MOCK_STOCK_PRICES: dict[str, float] = {
    "AAPL": 225.50,
    "MSFT": 420.00,
    "GOOGL": 175.25,
    "NVDA": 135.80,
    "AMZN": 195.40,
}


def _stock_price_impl(ticker: str) -> str:
    """Поточна ціна акції (детермінований mock)."""
    price = MOCK_STOCK_PRICES.get(ticker)
    if price is None:
        return _error_json("not_found", f"Тікер {ticker} не знайдено в ринкових даних")
    return _success_json({"ticker": ticker, "price_usd": price})


def _build_fx_rates(usd_uah: float) -> dict[tuple[str, str], float]:
    """Скласти узгоджений двосторонній словник курсів.

    Конвенція: rate = скільки одиниць target коштує 1 одиниця base.
    USD/UAH береться з config.FX_USD_UAH, USD/EUR - з config.FX_USD_EUR
    (допущення сценарію, можна замінити через змінні середовища);
    EUR/UAH походить з трикутника (usd_uah / usd_eur), а не
    жорстко задано, - тож курси узгоджені без cross-rate розбіжностей.
    """
    usd_eur = FX_USD_EUR                    # EUR за 1 USD (конфіг-овний)
    eur_uah = round(usd_uah / usd_eur, 2)   # похідне: UAH за 1 EUR
    return {
        ("USD", "UAH"): usd_uah,
        ("UAH", "USD"): round(1 / usd_uah, 6),
        ("EUR", "UAH"): eur_uah,
        ("UAH", "EUR"): round(1 / eur_uah, 6),
        ("USD", "EUR"): usd_eur,
        ("EUR", "USD"): round(1 / usd_eur, 6),
    }


FX_RATES: dict[tuple[str, str], float] = _build_fx_rates(FX_USD_UAH)


def _currency_rate_impl(base: str, target: str, amount: Optional[float] = None) -> str:
    """Курс валют (детермінований mock, двосторонні пари).

    Якщо передано amount - додатково повертається converted_amount =
    round(amount * rate, 2): саме інструмент виконує конвертацію суми,
    а не LLM (детермінований розрахунок замість арифметики «в умі»).
    """
    rate = FX_RATES.get((base, target))
    if rate is None:
        return _error_json("not_found", f"Пара валют {base}/{target} не знайдена в ринкових даних")
    data = {
        "base": base,
        "target": target,
        "rate": rate,
        "convention": "rate = скільки одиниць цільової валюти коштує 1 одиниця базової валюти",
    }
    if amount is not None:
        data["amount"] = round(amount, 2)
        data["converted_amount"] = round(amount * rate, 2)
    return _success_json(data)


def _inflation_adjust_impl(amount: float, years: float, rate: float) -> str:
    """Коригування суми на інфляцію: A = P * (1 + i)^t."""
    adjusted_amount = round(amount * ((1 + rate / 100) ** years), 2)
    data = {
        "original_amount": round(amount, 2),
        "adjusted_amount": adjusted_amount,
        "inflation_delta": round(adjusted_amount - amount, 2),
        "years": years,
        "rate": rate,
    }
    return _success_json(data)


def _transfer_funds_impl(from_account: str, to_account: str, amount: float) -> str:
    """Mock-виконання переказу коштів (ризиковий інструмент, під контролем HITL)."""
    amount_r = round(amount, 2)
    amount_str = f"{amount_r:g}"  # 5000.0 → "5000", 1234.5 → "1234.5"
    transaction_id = f"TXN-{from_account}-{to_account}-{amount_str}"
    data = {
        "transaction_id": transaction_id,
        "from_account": from_account,
        "to_account": to_account,
        "amount": round(amount, 2),
        "status_detail": "completed",
    }
    return _success_json(data)


# ---------------------------------------------------------------------------
# Інструменти (StructuredTool з явним args_schema)
# ---------------------------------------------------------------------------

compound_interest: Any = SafeStructuredTool(
    name="compound_interest",
    description=(
        "Розрахунок суми за складних відсотків: final = principal * (1 + rate/100/frequency)^(frequency*years). "
        "Використовуй для розрахунку доходу за банківським депозитом, ОВДП чи інвестицією в акції "
        "за відомої очікуваної річної дохідності. Аргументи: principal (сума, грн/USD, > 0), "
        "rate (річна ставка у відсотках, 0 < rate <= 100), years (термін у роках, > 0), "
        "frequency (частота капіталізації на рік: 1, 2, 4 або 12, за замовчуванням 1). "
        "Повертає JSON із final_amount, interest_earned та входами."
    ),
    args_schema=CompoundInterestInput,
    func=_compound_interest_impl,
)

loan_payment: Any = SafeStructuredTool(
    name="loan_payment",
    description=(
        "Розрахунок ануйтетного місячного платежу за кредитом. "
        "Аргументи: principal (сума кредиту, > 0), annual_rate (річна ставка у відсотках, 0 <= rate <= 100), "
        "months (термін у місяцях, 1..600). Повертає JSON із monthly_payment, total_payment та overpayment."
    ),
    args_schema=LoanPaymentInput,
    func=_loan_payment_impl,
)

stock_price: Any = SafeStructuredTool(
    name="stock_price",
    description=(
        "Поточна ціна акції у доларах США (детерміновані mock-дані). "
        "Аргумент: ticker (біржовий тікер, 1–6 латинських літер, напр. AAPL). "
        "Якщо тікер не відомий - повертає JSON із status=error, type=not_found."
    ),
    args_schema=StockPriceInput,
    func=_stock_price_impl,
)

currency_rate: Any = SafeStructuredTool(
    name="currency_rate",
    description=(
        "Курс конвертації валют (детерміновані mock-дані, двосторонні пари). "
        "Конвенція: rate = скільки одиниць target коштує 1 одиниця base. "
        "Аргументи: base, target - ISO-коди валют (3 латинські літери, напр. USD, UAH), мають відрізнятися; "
        "amount - ОПЦІЙНА сума для конвертації (більше 0): якщо передано, інструмент сам повертає "
        "converted_amount = round(amount * rate, 2) (використовуй, щоб НЕ конвертувати суму вручну). "
        "Доступні пари: USD/UAH, EUR/UAH, USD/EUR (у обох напрямках). "
        "Якщо пара не відома - повертає JSON із status=error, type=not_found."
    ),
    args_schema=CurrencyRateInput,
    func=_currency_rate_impl,
)

inflation_adjust: Any = SafeStructuredTool(
    name="inflation_adjust",
    description=(
        "Коригування грошової суми на інфляцію: adjusted = amount * (1 + rate/100)^years. "
        "Аргументи: amount (сума, > 0), years (кількість років, 0..100), rate (річний рівень інфляції у відсотках, 0..100). "
        "Повертає JSON із adjusted_amount та inflation_delta."
    ),
    args_schema=InflationAdjustInput,
    func=_inflation_adjust_impl,
)

transfer_funds: Any = SafeStructuredTool(
    name="transfer_funds",
    description=(
        "РИЗКОВИЙ інструмент: переказ коштів між рахунками (виконується лише з підтвердженням користувача - HITL). "
        "Аргументи: from_account (рахунок відправника), to_account (рахунок отримувача, інший від відправника), "
        "amount (сума переказу, > 0). Повертає JSON із transaction_id та status_detail=completed."
    ),
    args_schema=TransferFundsInput,
    func=_transfer_funds_impl,
)


# Імена ризикових інструментів (для вузла risky_tools та HITL)
RISKY_TOOL_NAMES: frozenset[str] = frozenset({"transfer_funds"})

# 5 доменних інструментів (вимога завдання «3–5 інструментів»)
DOMAIN_TOOLS: list = [
    compound_interest,
    loan_payment,
    stock_price,
    currency_rate,
    inflation_adjust,
]
