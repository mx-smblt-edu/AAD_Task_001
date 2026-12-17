"""
Pydantic v2 схеми Task_001: вхідні схеми інструментів та моделі
Plan-and-Execute (Plan, PlanStep, ReplanDecision).

Ключова вимога завдання: фінансові інструменти мають НАЙСУВОРІШУ
Pydantic-валідацію - кожна схема інструменту містить і Field(...)
з обмеженнями (діапазони, довжини), і @field_validator /
@model_validator із додатковими бізнес-правилами:

- захист від від'ємних сум і нульових/від'ємних термінів;
- захист від bool на ВСІХ числових полях (BeforeValidator _reject_bool);
- діапазони ставок: compound_interest.rate - (0; 100],
  loan_payment / inflation_adjust - [0; 100];
- перевірка скінченності ВСІХ float-полів (inf/NaN): gt/le-обмеження
  самі по собі +inf НЕ блокують (inf > 0 - True), тож є явні
  field_validator'и скінченності (_ensure_finite);
- валідація ISO-кодів валют (3 латинські літери) та заборона
  base == target;
- нормалізація тікерів та номерів рахунків;
- обмеження частоти капіталізації {1, 2, 4, 12};
- обмеження довжини та порядку кроків плану (Plan).
"""
from __future__ import annotations

import math
from typing import Annotated, Optional

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator

from config import AGENTS_LIMITS


def _reject_bool(value):
    """BeforeValidator: забороняє булеві значення для int-полів.

    У Python bool є підкласом int, і pydantic у lax-режимі приводить
    True/False до 1/0 ДО виконання field_validator, тому захист
    потрібний на рівні BeforeValidator.
    """
    if isinstance(value, bool):
        raise ValueError("Булеве значення не є допустимим для цього поля")
    return value


def _ensure_finite(value: float) -> float:
    """Перевірка скінченності для float-полів (inf/NaN - ValidationError).

    gt/le-обмеження Pydantic НЕ блокують +inf: «inf > 0» - True, тож
    поле грошової суми з gt=0 пропускає +inf, а далі інструмент
    повернув би нестрогий JSON (json.dumps за замовчуванням дає
    «Infinity»/«NaN» - порушення контракту {status, data/error}).
    Явна перевірка застосовується до ВСІХ float-полів інструментів.
    """
    if not math.isfinite(value):
        raise ValueError("Значення має бути скінченним числом (inf/NaN не допускаються)")
    return value


# Анотації для числових полів з явним bool-захистом:
# pydantic у lax-режимі приводить True/False до 1/0, тому всі числові
# параметри фінансових інструментів захищені _reject_bool (як int, так і float)
FloatNoBool = Annotated[float, BeforeValidator(_reject_bool)]
IntNoBool = Annotated[int, BeforeValidator(_reject_bool)]


# ---------------------------------------------------------------------------
# Схеми інструментів
# ---------------------------------------------------------------------------

class CompoundInterestInput(BaseModel):
    """Вхідні параметри інструмента compound_interest."""

    principal: FloatNoBool = Field(..., gt=0, description="Початкова сума інвестиції (більше 0)")
    rate: FloatNoBool = Field(..., gt=0, le=100, description="Річна відсоткова ставка у відсотках (0 < rate <= 100)")
    years: FloatNoBool = Field(..., gt=0, le=100, description="Термін інвестування в роках (більше 0)")
    frequency: IntNoBool = Field(default=1, description="Частота капіталізації на рік: 1, 2, 4 або 12")

    @field_validator("frequency")
    @classmethod
    def _validate_frequency(cls, v: int) -> int:
        # Частота капіталізації має бути однією з допустимих
        if v not in (1, 2, 4, 12):
            raise ValueError("Частота капіталізації має бути одним із значень: 1, 2, 4 або 12")
        return v

    @field_validator("principal", "rate", "years")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        # +inf проскакує gt=0 (inf > 0 - True) - явна перевірка скінченності
        return _ensure_finite(v)


class LoanPaymentInput(BaseModel):
    """Вхідні параметри інструмента loan_payment."""

    principal: FloatNoBool = Field(..., gt=0, description="Сума кредиту (більше 0)")
    annual_rate: FloatNoBool = Field(..., ge=0, le=100, description="Річна відсоткова ставка у відсотках (0 <= rate <= 100)")
    # IntNoBool = Annotated[int, BeforeValidator(_reject_bool)] - явний захист
    # від bool (підклас int), який pydantic в іншому випадку привів би до 1/0
    months: IntNoBool = Field(
        ..., gt=0, le=600, description="Термін кредиту в місяцях (ціле число, більше 0)"
    )

    @field_validator("months")
    @classmethod
    def _validate_months(cls, v: int) -> int:
        # Додаткова перевірка: ціле додатне число в межах 1..600
        if not isinstance(v, int) or isinstance(v, bool) or v < 1 or v > 600:
            raise ValueError("Термін кредиту має бути цілим числом від 1 до 600 місяців")
        return v

    @field_validator("principal", "annual_rate")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        # +inf проскакує gt=0 (inf > 0 - True) - явна перевірка скінченності
        return _ensure_finite(v)


class StockPriceInput(BaseModel):
    """Вхідні параметри інструмента stock_price."""

    ticker: str = Field(..., min_length=1, max_length=6, description="Біржовий тікер акції (1–6 латинських літер)")

    @field_validator("ticker")
    @classmethod
    def _validate_ticker(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("Тікер не може бути порожнім")
        if len(v) > 6:
            raise ValueError("Тікер має містити не більше 6 символів")
        # isascii() - кирилиця теж є «літерами» для isalpha(),
        # а опис поля обіцяє саме латинські літери
        if not (v.isascii() and v.isalpha()):
            raise ValueError("Тікер має містити лише латинські літери")
        return v


class CurrencyRateInput(BaseModel):
    """Вхідні параметри інструмента currency_rate."""

    base: str = Field(..., min_length=3, max_length=3, description="ISO-код базової валюти (3 літери, напр. USD)")
    target: str = Field(..., min_length=3, max_length=3, description="ISO-код цільової валюти (3 літери, напр. UAH)")
    # Опційна сума для конвертації: якщо передано - інструмент повертає
    # converted_amount = amount * rate (детермінований розрахунок, тому
    # LLM не повинна самостійно множити суму на курс).
    amount: Optional[FloatNoBool] = Field(
        default=None, gt=0,
        description="Опційна сума для конвертації (більше 0); якщо передано - повертається converted_amount",
    )

    @field_validator("base", "target")
    @classmethod
    def _validate_currency_code(cls, v: str) -> str:
        v = v.strip().upper()
        # isascii() - кирилиця теж є «літерами» для isalpha(),
        # а ISO-код валюти - рівно 3 латинські літери
        if len(v) != 3 or not (v.isascii() and v.isalpha()):
            raise ValueError("Код валюти має містити рівно 3 латинські літери (ISO-код)")
        return v

    @field_validator("amount")
    @classmethod
    def _validate_amount_finite(cls, v: float) -> float:
        # field_validator не виконується для None (amount - опційний);
        # +inf проскакує gt=0 - явна перевірка скінченності
        return _ensure_finite(v)

    @model_validator(mode="after")
    def _validate_currency_pair(self) -> "CurrencyRateInput":
        # Конвертація валюти у себе саму безглузда
        if self.base == self.target:
            raise ValueError("Базова та цільова валюти мають бути різними")
        return self


class InflationAdjustInput(BaseModel):
    """Вхідні параметри інструмента inflation_adjust."""

    amount: FloatNoBool = Field(..., gt=0, description="Грошова сума (більше 0)")
    years: FloatNoBool = Field(..., ge=0, le=100, description="Кількість років (>= 0; 0 - сума не змінюється)")
    rate: FloatNoBool = Field(..., ge=0, le=100, description="Річний рівень інфляції у відсотках (0 <= rate <= 100)")

    @field_validator("rate", "years")
    @classmethod
    def _validate_finite_range(cls, v: float) -> float:
        # Двійна перевірка: скінченність значення та діапазон [0; 100]
        if not math.isfinite(v):
            raise ValueError("Значення має бути скінченним числом")
        if not (0 <= v <= 100):
            raise ValueError("Значення має бути в діапазоні від 0 до 100")
        return v

    @field_validator("amount")
    @classmethod
    def _validate_amount_finite(cls, v: float) -> float:
        # amount - грошова сума без верхнього діапазону, тож inf
        # блокується явно (gt=0 його пропускає)
        return _ensure_finite(v)


class TransferFundsInput(BaseModel):
    """Вхідні параметри ризикового інструмента transfer_funds (HITL)."""

    from_account: str = Field(..., min_length=2, description="Номер рахунку відправника")
    to_account: str = Field(..., min_length=2, description="Номер рахунку отримувача")
    amount: FloatNoBool = Field(..., gt=0, description="Сума переказу (більше 0)")

    @field_validator("from_account", "to_account")
    @classmethod
    def _validate_account(cls, v: str) -> str:
        # Нормалізація: прибрання пробілів та великі літери;
        # після нормалізації номер має містити щонайменше 2 символи
        v = v.strip().upper()
        if len(v) < 2:
            raise ValueError("Номер рахунку має містити щонайменше 2 символи після нормалізації")
        return v

    @field_validator("amount")
    @classmethod
    def _validate_amount_finite(cls, v: float) -> float:
        # +inf проскакує gt=0 - явна перевірка скінченності
        return _ensure_finite(v)

    @model_validator(mode="after")
    def _validate_different_accounts(self) -> "TransferFundsInput":
        if self.from_account == self.to_account:
            raise ValueError("Рахунки відправника та отримувача мають бути різними")
        return self


class RAGInput(BaseModel):
    """Вхідні параметри RAG-інструмента search_knowledge_base."""

    query: str = Field(..., min_length=3, description="Пошуковий запит до бази знань українською мовою")

    @field_validator("query")
    @classmethod
    def _validate_query(cls, v: str) -> str:
        # Очищення зайвих пробілів (навіть кратних); після очищення
        # запит має містити щонайменше 3 змістовні символи
        v = " ".join(v.split())
        if len(v) < 3:
            raise ValueError("Пошуковий запит має містити щонайменше 3 символи після прибирання пробілів")
        return v


# ---------------------------------------------------------------------------
# Моделі Plan-and-Execute
# ---------------------------------------------------------------------------

class PlanStep(BaseModel):
    """Окремий крок плану.

    Кожен крок плану має використовувати конкретний інструмент
    (tool_hint - обов'язкове непорожнє поле); фінальний синтез і
    порівняння результатів виконує replanner, тому кроків типу
    «порівняти без інструментів» у плані бути не повинно.
    """

    step_number: int = Field(..., description="Номер кроку (ціле, починаючи з 1)")
    description: str = Field(..., min_length=1, description="Опис кроку українською мовою")
    tool_hint: str = Field(
        ..., min_length=1,
        description="Ім'я інструмента, що використовується на цьому кроці (напр. compound_interest)",
    )
    expected_output: str = Field(..., min_length=1, description="Очікуваний результат кроку")


class Plan(BaseModel):
    """План, сформований вузлом planner через structured outputs."""

    goal: str = Field(..., min_length=1, description="Мета, яку розв'язує план")
    steps: list[PlanStep] = Field(..., min_length=1, description="Кроки плану")

    @model_validator(mode="after")
    def _validate_plan_structure(self) -> "Plan":
        # Обмеження довжини та порядку плану тримається на рівні
        # Pydantic-схеми, а не лише логікою replanner
        if len(self.steps) > AGENTS_LIMITS.MAX_PLAN_STEPS:
            raise ValueError(f"План може містити не більше {AGENTS_LIMITS.MAX_PLAN_STEPS} кроків")
        for idx, step in enumerate(self.steps):
            if step.step_number != idx + 1:
                raise ValueError(
                    f"step_number має бути послідовним цілим числом від 1: крок {idx + 1} має step_number={idx + 1}, "
                    f"отримано {step.step_number}"
                )
        return self


class ReplanDecision(BaseModel):
    """Рішення вузла replanner про продовження/адаптацію плану.

    updated_steps - список РЕШТОВИХ кроків плану (переномерованих
    від 1), що мають бути виконані після поточного кроку.
    """

    should_continue: bool = Field(..., description="Чи продовжувати виконання плану")
    reason: str = Field(..., min_length=1, description="Обґрунтування рішення українською мовою")
    updated_steps: Optional[list[PlanStep]] = Field(
        default=None,
        description="Рештові кроки плану (переномеровані від 1); обов'язкові, якщо should_continue=True",
    )

    @model_validator(mode="after")
    def _validate_continue(self) -> "ReplanDecision":
        if self.should_continue and not self.updated_steps:
            raise ValueError("Якщо should_continue=True, поле updated_steps має містити щонайменше один крок")
        return self
