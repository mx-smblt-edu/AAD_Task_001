"""
Тести Pydantic v2 схем Task_001 (test_schemas.py).

Перевіряють коректні та некоректні входи для всіх схем інструментів:
захист від від'ємних сум, діапазони ставок, валідація ISO-кодів валют,
нормалізація тікерів/рахунків, частота капіталізації, запити RAG.
"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from schemas import (
    CompoundInterestInput,
    CurrencyRateInput,
    InflationAdjustInput,
    LoanPaymentInput,
    RAGInput,
    StockPriceInput,
    TransferFundsInput,
)


# ---------------------------------------------------------------------------
# CompoundInterestInput
# ---------------------------------------------------------------------------

class TestCompoundInterestInput:

    def test_valid_input(self):
        """Коректний вхід проходить валідацію без помилок."""
        m = CompoundInterestInput(principal=100000, rate=12, years=5, frequency=1)
        assert m.frequency == 1

    def test_default_frequency(self):
        """Частота капіталізації за замовчуванням дорівнює 1."""
        m = CompoundInterestInput(principal=1000, rate=10, years=1)
        assert m.frequency == 1

    def test_principal_must_be_positive(self):
        """Від'ємна/нульова сума інвестиції відхиляється."""
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=0, rate=12, years=5)
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=-1000, rate=12, years=5)

    def test_rate_must_be_positive(self):
        """Нульова від'ємна ставка відхиляється (rate > 0)."""
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=1000, rate=0, years=5)
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=1000, rate=-5, years=5)

    def test_rate_cannot_exceed_100(self):
        """Ставка вище 100% відхиляється."""
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=1000, rate=150, years=5)

    def test_years_must_be_positive(self):
        """Нульовий/від'ємний термін інвестування відхиляється."""
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=1000, rate=12, years=0)
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=1000, rate=12, years=-2)

    def test_frequency_must_be_1_2_4_or_12(self):
        """Частота капіталізації поза множиною {1, 2, 4, 12} відхиляється."""
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=1000, rate=12, years=5, frequency=3)
        with pytest.raises(ValidationError):
            CompoundInterestInput(principal=1000, rate=12, years=5, frequency=10)

    def test_bool_numeric_fields_invalid(self):
        """Булеві значення відхиляються на всіх числових полях (bool ≠ float/int)."""
        base = {"principal": 1000, "rate": 12, "years": 5}
        for field in ("principal", "rate", "years", "frequency"):
            args = dict(base)
            args[field] = True
            with pytest.raises(ValidationError):
                CompoundInterestInput(**args)


# ---------------------------------------------------------------------------
# LoanPaymentInput
# ---------------------------------------------------------------------------

class TestLoanPaymentInput:

    def test_valid_input(self):
        m = LoanPaymentInput(principal=200000, annual_rate=14, months=36)
        assert m.months == 36

    def test_zero_rate_is_valid(self):
        """Ставка 0% - валідний випадок (безвідсотковий кредит)."""
        m = LoanPaymentInput(principal=120000, annual_rate=0, months=12)
        assert m.annual_rate == 0

    def test_negative_rate_invalid(self):
        with pytest.raises(ValidationError):
            LoanPaymentInput(principal=120000, annual_rate=-1, months=12)

    def test_months_must_be_positive(self):
        with pytest.raises(ValidationError):
            LoanPaymentInput(principal=120000, annual_rate=14, months=0)
        with pytest.raises(ValidationError):
            LoanPaymentInput(principal=120000, annual_rate=14, months=-3)

    def test_bool_months_invalid(self):
        """Булеве months=True відхиляється (bool є підкласом int в Python)."""
        with pytest.raises(ValidationError):
            LoanPaymentInput(principal=120000, annual_rate=14, months=True)

    def test_bool_principal_and_rate_invalid(self):
        """Булеві principal/annual_rate відхиляються на числових полях."""
        base = {"principal": 120000, "annual_rate": 14, "months": 12}
        for field in ("principal", "annual_rate"):
            args = dict(base)
            args[field] = True
            with pytest.raises(ValidationError):
                LoanPaymentInput(**args)


# ---------------------------------------------------------------------------
# StockPriceInput
# ---------------------------------------------------------------------------

class TestStockPriceInput:

    def test_ticker_normalization(self):
        """'aapl' нормалізується до 'AAPL'."""
        m = StockPriceInput(ticker="aapl")
        assert m.ticker == "AAPL"

    def test_ticker_too_long_invalid(self):
        with pytest.raises(ValidationError):
            StockPriceInput(ticker="ABCDEFG")

    def test_ticker_with_digits_invalid(self):
        with pytest.raises(ValidationError):
            StockPriceInput(ticker="AA1")

    def test_ticker_cyrillic_invalid(self):
        """Кирилиця - не латинські літери (isalpha() її б пропускало,
        тому у валідаторі isascii() AND isalpha())."""
        with pytest.raises(ValidationError):
            StockPriceInput(ticker="ААРА")


# ---------------------------------------------------------------------------
# CurrencyRateInput
# ---------------------------------------------------------------------------

class TestCurrencyRateInput:

    def test_currency_codes_normalized(self):
        """'usd', 'uah' нормалізуються до 'USD', 'UAH'."""
        m = CurrencyRateInput(base="usd", target="uah")
        assert m.base == "USD"
        assert m.target == "UAH"

    def test_same_currency_invalid(self):
        """Однакові валюти відхиляються (model_validator)."""
        with pytest.raises(ValidationError):
            CurrencyRateInput(base="USD", target="usd")

    def test_non_three_letter_code_invalid(self):
        """Код, що не складається з 3 літер, відхиляється."""
        with pytest.raises(ValidationError):
            CurrencyRateInput(base="US", target="UAH")
        with pytest.raises(ValidationError):
            CurrencyRateInput(base="USD1", target="UAH")

    def test_currency_code_cyrillic_invalid(self):
        """Кириличний код валюти відхиляється (ISO-код - латиниця)."""
        with pytest.raises(ValidationError):
            CurrencyRateInput(base="УАН", target="UAH")
        with pytest.raises(ValidationError):
            CurrencyRateInput(base="USD", target="уаh")

    def test_amount_optional_default_none(self):
        """Опційна сума конвертації за замовчуванням відсутня (None)."""
        m = CurrencyRateInput(base="USD", target="UAH")
        assert m.amount is None

    def test_amount_must_be_positive(self):
        """Нульова/від'ємна сума конвертації відхиляється (amount > 0)."""
        with pytest.raises(ValidationError):
            CurrencyRateInput(base="USD", target="UAH", amount=0)
        with pytest.raises(ValidationError):
            CurrencyRateInput(base="USD", target="UAH", amount=-10)

    def test_amount_bool_invalid(self):
        """Булеве amount=True відхиляється на числовому полі конвертації."""
        with pytest.raises(ValidationError):
            CurrencyRateInput(base="USD", target="UAH", amount=True)


# ---------------------------------------------------------------------------
# InflationAdjustInput
# ---------------------------------------------------------------------------

class TestInflationAdjustInput:

    def test_valid_input(self):
        m = InflationAdjustInput(amount=100000, years=3, rate=9)
        assert m.rate == 9

    def test_amount_must_be_positive(self):
        with pytest.raises(ValidationError):
            InflationAdjustInput(amount=0, years=3, rate=9)
        with pytest.raises(ValidationError):
            InflationAdjustInput(amount=-100, years=3, rate=9)

    def test_years_negative_invalid(self):
        with pytest.raises(ValidationError):
            InflationAdjustInput(amount=100000, years=-1, rate=9)

    def test_years_zero_is_valid(self):
        """years=0 - коректний випадок (сума не змінюється), ge=0."""
        m = InflationAdjustInput(amount=100000, years=0, rate=9)
        assert m.years == 0

    def test_bool_numeric_fields_invalid(self):
        """Булеві amount/years/rate відхиляються на числових полях."""
        base = {"amount": 100000, "years": 3, "rate": 9}
        for field in ("amount", "years", "rate"):
            args = dict(base)
            args[field] = True
            with pytest.raises(ValidationError):
                InflationAdjustInput(**args)


# ---------------------------------------------------------------------------
# TransferFundsInput
# ---------------------------------------------------------------------------

class TestTransferFundsInput:

    def test_accounts_normalized(self):
        """' acc_01 ' нормалізується до 'ACC_01'."""
        m = TransferFundsInput(from_account=" acc_01 ", to_account="acc_02", amount=5000)
        assert m.from_account == "ACC_01"
        assert m.to_account == "ACC_02"

    def test_same_accounts_invalid(self):
        """Однакові рахунки після нормалізації відхиляються."""
        with pytest.raises(ValidationError):
            TransferFundsInput(from_account="acc_01", to_account=" ACC_01 ", amount=5000)

    def test_amount_must_be_positive(self):
        """Нульова/від'ємна сума переказу відхиляється."""
        with pytest.raises(ValidationError):
            TransferFundsInput(from_account="ACC_01", to_account="ACC_02", amount=0)
        with pytest.raises(ValidationError):
            TransferFundsInput(from_account="ACC_01", to_account="ACC_02", amount=-10)

    def test_bool_amount_invalid(self):
        """Булеве amount=True відхиляється на числовому полі."""
        with pytest.raises(ValidationError):
            TransferFundsInput(from_account="ACC_01", to_account="ACC_02", amount=True)


# ---------------------------------------------------------------------------
# RAGInput
# ---------------------------------------------------------------------------

class TestRAGInput:

    def test_query_whitespace_stripped(self):
        m = RAGInput(query="   умови   ОВДП  ")
        assert m.query == "умови ОВДП"

    def test_short_query_invalid(self):
        """Запит, що після очищення має менш як 3 символів, відхиляється."""
        with pytest.raises(ValidationError):
            RAGInput(query="  ab  ")


# ---------------------------------------------------------------------------
# Скінченність: +inf проскакує gt=0 (inf > 0 - True)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "schema, field, base",
    [
        (CompoundInterestInput, "principal", {"principal": 100000, "rate": 12, "years": 5}),
        (CompoundInterestInput, "rate", {"principal": 100000, "rate": 12, "years": 5}),
        (CompoundInterestInput, "years", {"principal": 100000, "rate": 12, "years": 5}),
        (LoanPaymentInput, "principal", {"principal": 200000, "annual_rate": 14, "months": 36}),
        (LoanPaymentInput, "annual_rate", {"principal": 200000, "annual_rate": 14, "months": 36}),
        (CurrencyRateInput, "amount", {"base": "USD", "target": "UAH"}),
        (InflationAdjustInput, "amount", {"amount": 100000, "years": 3, "rate": 9}),
        (TransferFundsInput, "amount", {"from_account": "A01", "to_account": "B02"}),
    ],
)
def test_float_fields_reject_infinity(schema, field, base):
    """Явна перевірка скінченності відхиляє +inf для ВСІХ float-полів
    фінансових інструментів (gt/le-обмеження самі по собі +inf не блокують)."""
    args = dict(base)
    args[field] = float("inf")
    with pytest.raises(ValidationError):
        schema(**args)


def test_principal_nan_invalid():
    """NaN відхиляється (нан у порівняннях False - обмеження gt/ge падають)."""
    with pytest.raises(ValidationError):
        CompoundInterestInput(principal=float("nan"), rate=12, years=5)
