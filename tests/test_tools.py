"""
Тести поведінки та обробки помилок інструментів Task_001 (test_tools.py).

Перевіряють:
- точні математичні значення для compound_interest, loan_payment,
  inflation_adjust;
- mock-дані stock_price та currency_rate (успіх + not_found);
- mock-виконання transfer_funds;
- що валідатори працюють НА РІВНІ ІНСТРУМЕНТА: tool.invoke({...}) з
  невалідними аргументами повертає JSON status="error", type="validation"
  - а НЕ викидає ValidationError.
"""
from __future__ import annotations

import json

import pytest

from tools import (
    compound_interest,
    currency_rate,
    DOMAIN_TOOLS,
    FX_RATES,
    inflation_adjust,
    loan_payment,
    stock_price,
    transfer_funds,
)


def _parsed_json(raw: str) -> dict:
    """Розпарсити JSON-рядок результату інструмента."""
    return json.loads(raw)


# ---------------------------------------------------------------------------
# compound_interest
# ---------------------------------------------------------------------------

def test_compound_interest_deposit():
    """Депозит: 100 000 грн, 12% річних, 5 років, щорічна капіталізація."""
    data = _parsed_json(compound_interest.invoke({
        "principal": 100000, "rate": 12, "years": 5, "frequency": 1,
    }))
    assert data["status"] == "success"
    assert data["data"]["final_amount"] == 176234.17
    assert data["data"]["interest_earned"] == 76234.17


def test_compound_interest_ovdp_semiannual():
    """ОВДП: 100 000 грн, 13.5% річних, 5 років, щопіврічна капіталізація."""
    data = _parsed_json(compound_interest.invoke({
        "principal": 100000, "rate": 13.5, "years": 5, "frequency": 2,
    }))
    assert data["status"] == "success"
    assert data["data"]["final_amount"] == 192167.01
    assert data["data"]["interest_earned"] == 92167.01


def test_compound_interest_default_frequency():
    """За замовчуванням частота капіталізації дорівнює 1."""
    data = _parsed_json(compound_interest.invoke({"principal": 1000, "rate": 10, "years": 2}))
    assert data["data"]["frequency"] == 1
    assert data["data"]["final_amount"] == 1210.0


# ---------------------------------------------------------------------------
# loan_payment
# ---------------------------------------------------------------------------

def test_loan_payment_annuity():
    """Кредит 200 000 грн під 14% річних на 36 місяців."""
    data = _parsed_json(loan_payment.invoke({
        "principal": 200000, "annual_rate": 14, "months": 36,
    }))
    assert data["status"] == "success"
    assert data["data"]["monthly_payment"] == 6835.53
    assert data["data"]["total_payment"] == 246079.08
    assert data["data"]["overpayment"] == 46079.08


def test_loan_payment_zero_rate():
    """Кредит без відсотків: платіж = сума / місяців."""
    data = _parsed_json(loan_payment.invoke({
        "principal": 120000, "annual_rate": 0, "months": 12,
    }))
    assert data["status"] == "success"
    assert data["data"]["monthly_payment"] == 10000.0
    assert data["data"]["overpayment"] == 0.0


# ---------------------------------------------------------------------------
# stock_price
# ---------------------------------------------------------------------------

def test_stock_price_known_ticker():
    data = _parsed_json(stock_price.invoke({"ticker": "aapl"}))
    assert data["status"] == "success"
    assert data["data"]["ticker"] == "AAPL"
    assert data["data"]["price_usd"] == 225.50


def test_stock_price_unknown_ticker():
    data = _parsed_json(stock_price.invoke({"ticker": "XYZ"}))
    assert data["status"] == "error"
    assert data["error"]["type"] == "not_found"
    assert "XYZ" in data["error"]["message"]


# ---------------------------------------------------------------------------
# currency_rate
# ---------------------------------------------------------------------------

def test_currency_rate_usd_uah():
    data = _parsed_json(currency_rate.invoke({"base": "usd", "target": "UAH"}))
    assert data["status"] == "success"
    assert data["data"]["rate"] == FX_RATES[("USD", "UAH")]


def test_currency_rate_uah_usd():
    """Зворотний курс узгоджений: UAH→USD = 1 / USD→UAH (округлення до 6 знаків)."""
    data = _parsed_json(currency_rate.invoke({"base": "UAH", "target": "usd"}))
    assert data["status"] == "success"
    assert data["data"]["rate"] == round(1 / FX_RATES[("USD", "UAH")], 6)


def test_currency_rate_unknown_pair():
    data = _parsed_json(currency_rate.invoke({"base": "GBP", "target": "UAH"}))
    assert data["status"] == "error"
    assert data["error"]["type"] == "not_found"


def test_currency_rate_amount_only_when_provided():
    """Без amount повертається тільки курс (конвертації немає)."""
    data = _parsed_json(currency_rate.invoke({"base": "USD", "target": "UAH"}))
    assert data["status"] == "success"
    assert "converted_amount" not in data["data"]
    assert "rate" in data["data"]


def test_currency_rate_with_amount_uah_usd():
    """currency_rate з amount конвертує суму: 100 000 UAH -> USD."""
    data = _parsed_json(currency_rate.invoke(
        {"base": "UAH", "target": "USD", "amount": 100000}
    ))
    assert data["status"] == "success"
    assert data["data"]["rate"] == round(1 / FX_RATES[("USD", "UAH")], 6)
    assert data["data"]["amount"] == 100000.0
    # converted_amount = round(amount * rate, 2)
    expected = round(100000 * round(1 / FX_RATES[("USD", "UAH")], 6), 2)
    assert data["data"]["converted_amount"] == expected
    assert data["data"]["converted_amount"] == 2409.60


def test_currency_rate_with_amount_usd_uah():
    """Зворотна конвертація суми: 3 707.47 USD -> UAH."""
    data = _parsed_json(currency_rate.invoke(
        {"base": "USD", "target": "UAH", "amount": 3707.47}
    ))
    assert data["status"] == "success"
    assert data["data"]["converted_amount"] == round(3707.47 * FX_RATES[("USD", "UAH")], 2)
    assert data["data"]["converted_amount"] == 153860.01


# ---------------------------------------------------------------------------
# inflation_adjust
# ---------------------------------------------------------------------------

def test_inflation_adjust():
    """100 000 грн через 3 роки при інфляції 9% річних."""
    data = _parsed_json(inflation_adjust.invoke({"amount": 100000, "years": 3, "rate": 9}))
    assert data["status"] == "success"
    assert data["data"]["adjusted_amount"] == 129502.9
    assert data["data"]["inflation_delta"] == 29502.9


# ---------------------------------------------------------------------------
# transfer_funds
# ---------------------------------------------------------------------------

def test_transfer_funds_success():
    data = _parsed_json(transfer_funds.invoke({
        "from_account": "acc_001", "to_account": "ACC_002", "amount": 5000,
    }))
    assert data["status"] == "success"
    assert data["data"]["from_account"] == "ACC_001"
    assert data["data"]["to_account"] == "ACC_002"
    assert data["data"]["amount"] == 5000.0
    assert data["data"]["status_detail"] == "completed"
    assert data["data"]["transaction_id"].startswith("TXN-")


def test_transfer_funds_same_accounts_validation():
    data = _parsed_json(transfer_funds.invoke({
        "from_account": "ACC_001", "to_account": " acc_001 ", "amount": 100,
    }))
    assert data["status"] == "error"
    assert data["error"]["type"] == "validation"


# ---------------------------------------------------------------------------
# Runtime-помилки функції інструмента (type="runtime")
# ---------------------------------------------------------------------------

def test_runtime_error_returns_json_not_exception():
    """Будь-який runtime-виняток у func інструмента (напр. відмова
    зовнішнього сервісу) перетворюється на JSON type='runtime' -
    виняток НЕ пропливає назовні з tool.invoke(...)."""
    from pydantic import BaseModel

    from tools import SafeStructuredTool

    class BoomInput(BaseModel):
        x: int

    def boom(x: int) -> str:
        raise RuntimeError("пошкоджене зовнішнє джерело даних")

    tool = SafeStructuredTool(
        name="boom_tool", description="тестовий інструмент",
        args_schema=BoomInput, func=boom,
    )
    parsed = json.loads(tool.invoke({"x": 1}))
    assert parsed["status"] == "error"
    assert parsed["error"]["type"] == "runtime"
    assert "boom_tool" in parsed["error"]["message"]
    assert "RuntimeError" in parsed["error"]["message"]


# ---------------------------------------------------------------------------
# Валідація на рівні інструмента (tool.invoke НЕ кидає ValidationError)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tool, bad_args", [
    (compound_interest, {"principal": -1, "rate": 12, "years": 5}),
    (compound_interest, {"principal": 1000, "rate": 12, "years": 5, "frequency": 3}),
    (loan_payment, {"principal": 1000, "annual_rate": 14, "months": 0}),
    (loan_payment, {"principal": 1000, "annual_rate": 14, "months": True}),
    (stock_price, {"ticker": "AA1"}),
    (currency_rate, {"base": "USD", "target": "usd"}),
    (inflation_adjust, {"amount": -100, "years": 3, "rate": 9}),
    (transfer_funds, {"from_account": "A", "to_account": "B", "amount": -5}),
    (compound_interest, {"principal": True, "rate": 12, "years": 5}),
    (inflation_adjust, {"amount": 100, "years": 3, "rate": True}),
    (currency_rate, {"base": "USD", "target": "UAH", "amount": 0}),
    (currency_rate, {"base": "USD", "target": "UAH", "amount": -5}),
    (currency_rate, {"base": "USD", "target": "UAH", "amount": True}),
])
def test_invalid_args_return_json_error_not_exception(tool, bad_args):
    """Жоден інструмент не викидає виняток назовні за невалідних аргументів:
    повертається валідний JSON зі статусом error і type=validation."""
    raw = tool.invoke(bad_args)
    parsed = json.loads(raw)
    assert parsed["status"] == "error"
    assert parsed["error"]["type"] == "validation"
    assert parsed["error"]["message"]


def test_all_domain_tools_return_json_success_shape():
    """Усі 5 доменних інструментів повертають JSON стандартної структури."""
    samples = {
        "compound_interest": {"principal": 100, "rate": 5, "years": 1},
        "loan_payment": {"principal": 1000, "annual_rate": 10, "months": 12},
        "stock_price": {"ticker": "MSFT"},
        "currency_rate": {"base": "USD", "target": "UAH"},
        "inflation_adjust": {"amount": 100, "years": 1, "rate": 5},
    }
    for tool in DOMAIN_TOOLS:
        raw = tool.invoke(samples[tool.name])
        parsed = json.loads(raw)
        assert parsed["status"] == "success"
        assert isinstance(parsed["data"], dict)


# ---------------------------------------------------------------------------
# Скінченність: inf на грошових полях → validation, НЕ нестрогий JSON
# ---------------------------------------------------------------------------

def test_inf_principal_returns_validation_json():
    """inf проскакує gt=0 на рівні значення, але field_validator
    скінченності відхиляє його: інструмент повертає СТРОГИЙ JSON
    type='validation' - а не 'Infinity'/'NaN' у результаті
    (які б були несприйнятними для строгого JSON-парсера)."""
    raw = compound_interest.invoke({"principal": float("inf"), "rate": 12, "years": 5})
    parsed = json.loads(raw)
    assert parsed["status"] == "error"
    assert parsed["error"]["type"] == "validation"
    # Результат - СТРОГИЙ JSON: жодних констант Infinity/NaN (текст
    # помилки містить слова "inf"/"NaN" - тому перевіряємо саме JSON-парсинг)
    json.loads(raw, parse_constant=lambda s: pytest.fail(f"не-JSON константа: {s}"))


def test_prevalidation_blocks_func_on_invalid_args():
    """Пре-валідація в SafeStructuredTool: при невалідних аргументах
    func інструмента НЕ викликається, повертається validation-JSON
    (класифікація не залежить від версії langchain-core)."""
    from pydantic import BaseModel, Field

    from tools import SafeStructuredTool

    class MoneyInput(BaseModel):
        x: float = Field(..., gt=0)

    calls: list = []

    def boom(x: float) -> str:
        calls.append(x)
        return "не повинно виконатися"

    tool = SafeStructuredTool(
        name="boom_tool_2", description="тестовий інструмент",
        args_schema=MoneyInput, func=boom,
    )
    raw = tool.invoke({"x": -1})
    parsed = json.loads(raw)
    assert parsed["status"] == "error"
    assert parsed["error"]["type"] == "validation"
    assert calls == [], "func інструмента не повинна викликатися при невалідних аргументах"
