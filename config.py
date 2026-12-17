"""
Конфігурація проєкту Task_001: ЄДИНИЙ блок лімітів та допущень сценарію.

- AGENTS_LIMITS - захисні ліміти агентів (ReAct та Plan-and-Execute).
- Допущення сценарію (демонстраційні ставки) - читаються зі змінних
  середовища з демонстраційними значеннями за замовчуванням.
  Значення явно задокументовано в README.md («Допущення сценарію»)
  та мають бути підтверджені/замінені користувачем.
- load_env_files() - завантаження .env (локальний Task_001/.env має
  пріоритет; потім - спільний .env у батьківській директорії).
  Існуючі змінні середовища НЕ переопределюються.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path

# Базові шляхи проєкту (варіант А - код у корені Task_001/):
# - BASE_DIR - корінь Task_001/ (knowledge_base/, .env, README.md, код +
#   runtime-артефакти: task_001.db, chroma_db/, trajectory.json).
# Шляхи будуються відносно розташування цього файла, щоб поведінка коду
# не залежала від робочої директорії, з якої запущено процес.
BASE_DIR = Path(__file__).resolve().parent  # Task_001/ - корінь проєкту
SRC_DIR = BASE_DIR                          # код і артефакти теж у корені


@dataclass(frozen=True)
class AgentsLimits:
    """Захисні ліміти агентів (єдиний блок лімітів для всіх агентів)."""

    MAX_STEPS: int = 10            # максимум кроків ReAct-циклу
    TIMEOUT_S: int = 120           # зовнішній таймаут виконання агента, сек
    REPEAT_DETECTION_LIMIT: int = 3  # скільки ідентичних викликів поспіль
                                     # вважається циклом
    MAX_REPLANS: int = 3           # максимум адаптацій плану в Plan-and-Execute
    MAX_PLAN_STEPS: int = 8        # максимум кроків у Plan (на рівні Pydantic-схеми)


# Єдиний блок лімітів для всіх агентів
AGENTS_LIMITS = AgentsLimits()


# ---------------------------------------------------------------------------
# Допущення сценарію (демонстраційні ставки)
# ---------------------------------------------------------------------------
# Навчальні демонстраційні значення для відтворюваності базового
# розрахункового сценарію (hw-2.md: 100 000 грн на 5 років, три варіанти).
# Можна замінити через змінні середовища; еталонні цифри README перераховуються.

def _env_float(name: str, default: float) -> float:
    """Зчитати float-значення зі змінної середовища з фолбеком на default."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        warnings.warn(f"{name}={raw!r} не є числом - використовую значення за замовчуванням {default}")
        return default


# Демонстраційна ставка ОВДП, % річних (зафіксовано в knowledge_base/03_ovdp.md)
OVDP_ANNUAL_RATE: float = _env_float("OVDP_ANNUAL_RATE", 13.5)
# Демонстраційна очікувана середньорічна дохідність акцій Apple, %
# (зафіксовано в knowledge_base/04_shares.md)
AAPL_EXPECTED_ANNUAL_RETURN: float = _env_float("AAPL_EXPECTED_ANNUAL_RETURN", 9.0)
# Фіксований демонстраційний курс USD/UAH (без зміни курсу через 5 років)
FX_USD_UAH: float = _env_float("FX_USD_UAH", 41.50)
# Демонстраційний курс USD/EUR (EUR за 1 USD): від нього похідно
# розраховується EUR/UAH у tools._build_fx_rates (узгодженість без
# cross-rate розбіжностей)
FX_USD_EUR: float = _env_float("FX_USD_EUR", 0.92)


# ---------------------------------------------------------------------------
# Завантаження .env-файлів
# ---------------------------------------------------------------------------

def _parse_env_file(path: Path) -> dict[str, str]:
    """Простий парсер .env: рядки KEY=VALUE, коментарі '#', кавички опційно."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def load_env_files() -> None:
    """Завантажити .env-файли: локальний (Task_001/.env) - пріоритет,
    потім - спільний .env у батьківській директорії (якщо є).

    Існуючі змінні середовища не перевизначаються (setdefault).
    """
    candidates = [
        BASE_DIR / ".env",          # локальний .env проєкту (корінь Task_001) - пріоритет
        BASE_DIR.parent / ".env",   # спільний .env вище за корінь проєкту
    ]
    for path in candidates:
        for key, value in _parse_env_file(path).items():
            os.environ.setdefault(key, value)


# Виконується при імпорту модулів, які імпортують config
load_env_files()
