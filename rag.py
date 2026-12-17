"""
Agentic RAG для Task_001: база знань (knowledge_base/) + інструмент
search_knowledge_base.

Два режими пошуку:
- LIVE: ChromaDB (PersistentClient на chroma_db/, колекція finance_kb)
  + OpenAIEmbeddings. Індексація — ідемпотентна (upsert за стабільними
  ID f"{file_stem}_chunk_{i}"); при force_reindex=True колекцію
  перестворюють.
- DRY-RUN / ТЕСТИ: детермінований локальний пошук (пошук за токенами
  українською мовою без embeddings/мережі) — ідемпотентний,
  відтворюваний, не потребує OPEN_API_KEY.

Інструмент search_knowledge_base — StructuredTool(args_schema=RAGInput):
агент самостійно вирішує, коли звертатися до бази знань (системний
промпт ReAct-агента вимагає звернення до KB для довідкової
інформації — ставки ОВДП, податки, гарантії депозитів).
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Optional

import config
from schemas import RAGInput
from tools import SafeStructuredTool, _success_json

KNOWLEDGE_DIR = config.BASE_DIR / "knowledge_base"
CHROMA_DIR = config.SRC_DIR / "chroma_db"
COLLECTION_NAME = "finance_kb"
TOP_K = 3
# Провайдер обмежує batch-size для embeddings (емпірично — 31);
# індексуємо пачками по 24 (безпечний запас).
EMBED_BATCH_SIZE = 24

RAG_DESCRIPTION = (
    "Пошук у базі знань про фінансові інструменти українською мовою: "
    "основи інвестування, депозити та гарантії ФГВФО, ОВДП (ставка та оподаткування), "
    "акції (очікувана дохідність), податкове законодавство України, інфляція, ризики інвестицій, "
    "фінансова грамотність. Використовуй ПЕРЕД розрахунками, коли потрібна довідкова "
    "інформація: ставки ОВДП, очікувана дохідність акцій, податкові правила, гарантії вкладів. "
    "Аргумент: query — запит українською мовою. Повертає JSON зі списком top-3 релевантних "
    "фрагментів (source, title, text)."
)


# ---------------------------------------------------------------------------
# Розбиття документів на чанки (стабільна структура)
# ---------------------------------------------------------------------------

def load_kb_chunks() -> list[dict[str, str]]:
    """Прочитати всі .md документи knowledge_base/ і розбити на чанки.

    Чанк — секція документа (за заголовком '## '); перший чанк —
    вступ до документа. Повертає список dict з полями:
    id, source, title, text.
    """
    chunks: list[dict[str, str]] = []
    if not KNOWLEDGE_DIR.is_dir():
        return chunks
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        # Розбиваємо на секції за '## '
        parts = re.split(r"^## ", text, flags=re.MULTILINE)
        intro = parts[0].strip()
        sections = parts[1:]
        if intro:
            title_line = intro.splitlines()[0].lstrip("# ").strip()
            chunks.append({
                "id": f"{path.stem}_chunk_0",
                "source": path.name,
                "title": title_line,
                "text": intro,
            })
        for i, section in enumerate(sections, start=1):
            lines = section.splitlines()
            title = lines[0].strip() if lines else ""
            body = "\n".join(lines[1:]).strip()
            chunks.append({
                "id": f"{path.stem}_chunk_{i}",
                "source": path.name,
                "title": title,
                "text": body,
            })
    return chunks


def _tokenize(text: str) -> list[str]:
    """Простий токенайзер для українського тексту (латиниця/кирилиця/цифри)."""
    return [t for t in re.split(r"[^a-zа-яіїєґ0-9]+", text.lower()) if len(t) >= 3]


def _tokens_match(query_tok: str, text_tok: str) -> bool:
    """Лаконічне «stem-подібне» збігання без морфологічного аналізатора:

    - точне збігання;
    - один токен є префіксом іншого (коротший >= 4), напр.
      «дохід» ↔ «дохідність»;
    - спільний префікс довжиною len(коротший) - 4 (коротший >= 6),
      напр. «оподатковується» ↔ «оподатковуються».
    """
    if query_tok == text_tok:
        return True
    shorter, longer = sorted((query_tok, text_tok), key=len)
    if len(shorter) < 4:
        return False
    if longer.startswith(shorter):
        return True
    prefix_len = len(shorter) - 4
    if prefix_len >= 5:
        return query_tok[:prefix_len] == text_tok[:prefix_len]
    return False


def local_search(query: str, top_k: int = TOP_K) -> list[dict[str, str]]:
    """Детермінований локальний пошук за спільними токенами.

    Оцінка: для кожного пошукового токена — кількість збігів (за
    _tokens_match) у заголовку (вага 2) та в тексті чанку (вага 1),
    помножені на IDF-вагу токена (рідкі слова — сильніший сигнал).
    Повертає top_k чанків (сортування за оцінкою, потім за стабільним
    порядком документів).
    """
    chunks = load_kb_chunks()
    if not chunks:
        return []
    query_tokens = _tokenize(query)
    # IDF-вага: рідкі токени (напр. «овдп», «оподаткування») дають більше
    # сигналів, ніж поширені (напр. «дохідність»)
    def idf(tok: str) -> float:
        df = sum(
            1
            for c in chunks
            if any(_tokens_match(tok, t) for t in _tokenize(c["title"] + " " + c["text"]))
        )
        return math.log(len(chunks) / df) if df else 0.0

    weights = {qt: idf(qt) for qt in set(query_tokens)}
    scored: list[tuple[float, int, dict[str, str]]] = []
    for idx, chunk in enumerate(chunks):
        title_tokens = _tokenize(chunk["title"])
        text_tokens = _tokenize(chunk["text"])
        score = 0.0
        for qt in query_tokens:
            w = weights[qt]
            score += sum(2.0 * w for tt in title_tokens if _tokens_match(qt, tt))
            score += sum(1.0 * w for tt in text_tokens if _tokens_match(qt, tt))
        scored.append((score, idx, chunk))
    # Сортування: спочатку за спаданням оцінки, потім за порядком
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in scored[:top_k]]


# ---------------------------------------------------------------------------
# ChromaDB (LIVE-режим)
# ---------------------------------------------------------------------------

def _embed_batched(
    embeddings,
    texts: list[str],
    batch_size: int = EMBED_BATCH_SIZE,
    max_retries: int = 3,
    base_delay: float = 1.5,
) -> list[list[float]]:
    """Векторизація пачками (провайдер обмежує batch-size).

    Живий embeddings-ендпоінт може бути нестабільним (транзитні
    ConnectTimeout/APITimeout). Тому кожна пачка векторизується з
    обмеженим числом спроб та лінійним backoff; після вичерпання
    спроб останній виняток пробивається назовні (SafeStructuredTool
    перетворить його на JSON type='runtime', а не впаде граф).
    """
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        last_exc: Optional[BaseException] = None
        for attempt in range(max_retries):
            try:
                vectors.extend(embeddings.embed_documents(chunk))
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001 — транзитна помилка мережі/API
                last_exc = exc
                if attempt < max_retries - 1:
                    time.sleep(base_delay * (attempt + 1))
        if last_exc is not None:
            raise last_exc
    return vectors


def _get_chroma_client():
    """Створити PersistentClient (chromadb 0.5.x API)."""
    import chromadb

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_chroma_collection() -> Any:
    """Отримати (створити за потреби) колекцію finance_kb."""
    client = _get_chroma_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


_EMBED_MODEL_FILE = CHROMA_DIR / ".embedding_model"


def _stored_embedding_model() -> Optional[str]:
    """Ім'я embeddings-моделі, якою побудовано поточний індекс."""
    if _EMBED_MODEL_FILE.is_file():
        return _EMBED_MODEL_FILE.read_text(encoding="utf-8").strip() or None
    return None


def _collection_for_current_model() -> Any:
    """Колекція, узгоджена з поточною embeddings-моделлю.

    Якщо колекція існує, але побудована іншою моделлю (простір векторів
    не сумісний), перестворюється з нуля, щоб пошук не мішав вектори
    різних моделей.
    """
    from llm_client import get_embeddings_model

    collection = get_chroma_collection()
    model = get_embeddings_model()
    if collection.count() > 0 and _stored_embedding_model() not in (None, model):
        client = _get_chroma_client()
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        collection = get_chroma_collection()
    return collection


def index_knowledge_base(force_reindex: bool = False) -> int:
    """Проіндексувати knowledge_base/ у ChromaDB (ідемпотентно).

    - Стабільні ID f"{stem}_chunk_{i}" — повторний запуск НЕ створює
      дублікатів (upsert);
    - force_reindex=True — перестворення колекції з нуля;
    - повертає кількість записаних чанків.
    """
    from llm_client import get_embeddings, get_embeddings_model

    model = get_embeddings_model()
    if force_reindex:
        client = _get_chroma_client()
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = _collection_for_current_model()

    chunks = load_kb_chunks()
    if not chunks:
        raise RuntimeError(f"Не знайдено документів у {KNOWLEDGE_DIR}")

    embeddings = get_embeddings()
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    vectors = _embed_batched(embeddings, texts)

    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=vectors,
        metadatas=[
            {"source": c["source"], "title": c["title"]} for c in chunks
        ],
    )
    # Фіксуємо модель, якою побудовано індекс (для _collection_for_current_model)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    _EMBED_MODEL_FILE.write_text(model, encoding="utf-8")
    return len(chunks)


def chroma_search(query: str, top_k: int = TOP_K) -> list[dict[str, str]]:
    """Векторний пошук у ChromaDB (LIVE-режим, потребує API-ключ)."""
    from llm_client import get_embeddings

    collection = _collection_for_current_model()
    if collection.count() == 0:
        # Колекція порожня — автоматична індексація
        index_knowledge_base()
    # Запит векторизуємо тією самою моделлю, що й документи, — інакше
    # простір векторів не збігається (Chroma за замовчуванням використовує
    # іншу embedding-функцію для query_texts).
    query_vector = _embed_batched(get_embeddings(), [query])[0]
    result = collection.query(query_embeddings=[query_vector], n_results=top_k)
    chunks = []
    for i, doc in enumerate(result.get("documents", [[]])[0]):
        meta = (result.get("metadatas", [[]])[0] or [{}])[i]
        chunks.append({
            "source": meta.get("source", "unknown"),
            "title": meta.get("title", ""),
            "text": doc,
        })
    return chunks


# ---------------------------------------------------------------------------
# Інструменти
# ---------------------------------------------------------------------------

def _rag_impl_chroma(query: str) -> str:
    results = chroma_search(query)
    return _success_json({"results": results})


def _rag_impl_local(query: str) -> str:
    results = local_search(query)
    if not results or all(len(r["text"]) == 0 for r in results):
        return _success_json({"results": [], "note": "У базі знань порожньо"})
    return _success_json({"results": results})


# LIVE-інструмент: ChromaDB + embeddings (потребує OPEN_API_KEY)
search_knowledge_base: Any = SafeStructuredTool(
    name="search_knowledge_base",
    description=RAG_DESCRIPTION,
    args_schema=RAGInput,
    func=_rag_impl_chroma,
)

# DRY-RUN/тести: детермінований локальний пошук (без мережі та API)
deterministic_search_knowledge_base: Any = SafeStructuredTool(
    name="search_knowledge_base",
    description=RAG_DESCRIPTION,
    args_schema=RAGInput,
    func=_rag_impl_local,
)


# ---------------------------------------------------------------------------
# CLI: python rag.py index [--force]
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if args and args[0] == "index":
        force = "--force" in args
        try:
            n = index_knowledge_base(force_reindex=force)
            print(f"Індексовано чанків: {n} (колекція {COLLECTION_NAME}, force={force})")
        except Exception as e:  # noqa: BLE001 — CLI: показуємо помилку користувачу
            print(f"Помилка індексації: {type(e).__name__}: {e}")
            sys.exit(1)
    else:
        print("Використання: python rag.py index [--force]")
