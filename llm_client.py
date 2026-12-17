"""
Конфігурація LLM-клієнтів Task_001.

Змінні середовища (пріоритет - локальний .env у корені Task_001/,
який завантажує config.load_env_files()):
- ключ:  OPEN_API_KEY або OPENAI_API_KEY;
- модель: LLM_MODEL (за замовчуванням gpt-4o-mini);
- URL:   BASE_URL або LLM_BASE_URL (опційно, OpenAI-сумісні API);
- embeddings: EMBEDDINGS_MODEL (за замовчуванням bge-m3-dense).

Двохрівнева модель таймаутів (деталі - в README.md):
- внутрішній: timeout=60 на рівні HTTP-клієнта LLM (захист від
  завислого окремого виклику);
- зовнішній: «м'який» таймаут AGENTS_LIMITS.TIMEOUT_S (120 с)
  реалізовано в invoke_with_timeout (react_agent.py) із записом
  stop_reason="timeout" у стан графа.
"""
from __future__ import annotations

import os
import warnings
from typing import Any, Optional

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

DEFAULT_MODEL = "gpt-4o-mini"
# Базова embeddings-модель OpenAI-сумісного провайдера (переглянути список:
# GET /v1/models). Можна перевизначити через змінну EMBEDDINGS_MODEL.
DEFAULT_EMBEDDINGS_MODEL = "bge-m3-dense"


def get_embeddings_model() -> str:
    """Embeddings-модель: EMBEDDINGS_MODEL (env) або значення за замовчуванням."""
    return os.environ.get("EMBEDDINGS_MODEL") or DEFAULT_EMBEDDINGS_MODEL

_llm_instance: Optional[ChatOpenAI] = None


def get_api_key() -> Optional[str]:
    """Ключ API: OPEN_API_KEY (кореневий .env) або OPENAI_API_KEY (фолбек)."""
    return os.environ.get("OPEN_API_KEY") or os.environ.get("OPENAI_API_KEY")


def get_base_url() -> Optional[str]:
    """Базовий URL (OpenAI-сумісне API): BASE_URL або LLM_BASE_URL."""
    return os.environ.get("BASE_URL") or os.environ.get("LLM_BASE_URL")


def get_model() -> str:
    """Ім'я чат-моделі: LLM_MODEL або значення за замовчуванням."""
    return os.environ.get("LLM_MODEL") or DEFAULT_MODEL


def _env_int(name: str, default: int) -> int:
    """Прочитати int-значення зі змінної середовища з фолбеком на default."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        warnings.warn(f"{name}={raw!r} не є цілим числом - використовую значення за замовчуванням {default}")
        return default


def get_llm_timeout() -> int:
    """Внутрішній таймаут окремого LLM-виклику, с: LLM_TIMEOUT_S (env) або 60.

    60 с - значення за специфікацією/README. Для живих сценаріїв з високою
    латентністю провайдера можна збільшити через LLM_TIMEOUT_S (напр. 120),
    не змінюючи значення за замовчуванням.
    """
    return _env_int("LLM_TIMEOUT_S", 60)


def get_llm_retries() -> int:
    """Кількість повторних спроб openai-клієнта: LLM_MAX_RETRIES (env) або 2."""
    return _env_int("LLM_MAX_RETRIES", 2)


def get_llm() -> ChatOpenAI:
    """Єдиний екземпляр ChatOpenAI на процес (temperature=0).

    Внутрішній таймаут (LLM_TIMEOUT_S, дефолт 60 с) + повторні спроби
    (max_retries, дефолт 2) - захист від повільного/нестабільного
    провайдера: openai-клієнт автоматично повторює транзитні помилки
    мережі та таймаути з експоненційним backoff.
    """
    global _llm_instance
    if _llm_instance is None:
        kwargs: dict[str, Any] = {
            "model": get_model(),
            "temperature": 0,
            "timeout": get_llm_timeout(),  # внутрішній HTTP-таймаут виклику LLM
            "max_retries": get_llm_retries(),  # повторні спроби транзитних помилок
        }
        api_key = get_api_key()
        if api_key:
            kwargs["api_key"] = api_key
        base_url = get_base_url()
        if base_url:
            kwargs["base_url"] = base_url
        _llm_instance = ChatOpenAI(**kwargs)
    return _llm_instance


def get_embeddings() -> OpenAIEmbeddings:
    """Embeddings-клієнт для ChromaDB (OpenAI-сумісний).

    Також отримує повторні спроби (max_retries) - embeddings-ендпоінт може
    бути нестабільним; додатковий retry на рівні пачок - у rag._embed_batched.
    """
    kwargs: dict[str, Any] = {
        "model": get_embeddings_model(),
        "max_retries": get_llm_retries(),  # повторні спроби транзитних помилок
    }
    api_key = get_api_key()
    if api_key:
        kwargs["api_key"] = api_key
    base_url = get_base_url()
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAIEmbeddings(**kwargs)


def check_environment() -> dict[str, Any]:
    """Pre-flight перевірка середовища перед живими сценаріями.

    Повертає словник результатів перевірок:
    - api_key_present: наявність ключа OPEN_API_KEY/OPENAI_API_KEY;
    - model_available: чи відповідає LLM на мінімальний запит;
    - embeddings_available: чи відповідає embeddings-модель;
    - chromadb_available: чи ініціалізується ChromaDB та чи є індекс.
    """
    result: dict[str, Any] = {
        "api_key_present": bool(get_api_key()),
        "model": get_model(),
        "base_url": get_base_url(),
        "model_available": False,
        "embeddings_available": False,
        "chromadb_available": False,
        "chroma_index_count": 0,
    }

    if not result["api_key_present"]:
        return result

    # Перевірка чат-моделі (мінімальний запит)
    try:
        get_llm().invoke("Привіт. Відповідай одним словом.")
        result["model_available"] = True
    except Exception as e:  # noqa: BLE001 - pre-flight: фіксуємо будь-яку помилку
        result["model_error"] = f"{type(e).__name__}: {e}"

    # Перевірка embeddings
    try:
        get_embeddings().embed_query("перевірка")
        result["embeddings_available"] = True
    except Exception as e:  # noqa: BLE001
        result["embeddings_error"] = f"{type(e).__name__}: {e}"

    # Перевірка ChromaDB та наявності індексу
    try:
        from rag import get_chroma_collection

        collection = get_chroma_collection()
        result["chromadb_available"] = True
        result["chroma_index_count"] = collection.count()
    except Exception as e:  # noqa: BLE001
        result["chromadb_error"] = f"{type(e).__name__}: {e}"

    return result
