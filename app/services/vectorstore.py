"""Owner-scoped FAISS index management.

A single in-process read/write lock per user prevents concurrent FAISS
mutations. Index files are written to a temporary directory and swapped into
place after a successful save so readers never observe a half-written index.
"""

from __future__ import annotations

import logging
import shutil
import threading
import uuid
from pathlib import Path

from langchain_core.documents import Document as LangChainDocument

from app.core.config import settings

logger = logging.getLogger(__name__)
_embeddings = None
_embeddings_lock = threading.Lock()
_user_locks: dict[int, threading.RLock] = {}
_user_locks_guard = threading.Lock()


class VectorStoreError(RuntimeError):
    pass


def embeddings():
    global _embeddings
    if _embeddings is None:
        with _embeddings_lock:
            if _embeddings is None:
                try:
                    from langchain_huggingface import HuggingFaceEmbeddings
                except ImportError:  # pragma: no cover - compatibility fallback
                    from langchain_community.embeddings import HuggingFaceEmbeddings

                _embeddings = HuggingFaceEmbeddings(
                    model_name=settings.embedding_model,
                    model_kwargs={"device": settings.embedding_device},
                    encode_kwargs={"normalize_embeddings": True},
                )
    return _embeddings


def _user_lock(user_id: int) -> threading.RLock:
    with _user_locks_guard:
        lock = _user_locks.get(user_id)
        if lock is None:
            lock = threading.RLock()
            _user_locks[user_id] = lock
        return lock


def user_index_path(user_id: int) -> Path:
    path = Path(settings.vector_dir).resolve() / f"user_{user_id}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _index_exists(path: Path) -> bool:
    return (path / "index.faiss").exists() and (path / "index.pkl").exists()


def _save_atomic(store, path: Path) -> None:
    temp_path = path.parent / f".{path.name}-{uuid.uuid4().hex}"
    temp_path.mkdir(parents=True, exist_ok=False)
    try:
        store.save_local(str(temp_path))
        for file in temp_path.iterdir():
            if file.is_file():
                file.replace(path / file.name)
        for stale in ("index.faiss", "index.pkl"):
            if not (temp_path / stale).exists():
                (path / stale).unlink(missing_ok=True)
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)


def _load(path: Path):
    from langchain_community.vectorstores import FAISS

    if not _index_exists(path):
        return None
    try:
        return FAISS.load_local(
            str(path),
            embeddings(),
            allow_dangerous_deserialization=True,
        )
    except Exception as exc:
        logger.exception("Unable to load FAISS index", extra={"index_path": str(path)})
        raise VectorStoreError("The document index could not be loaded") from exc


def add_documents(user_id: int, documents: list[LangChainDocument]) -> None:
    from langchain_community.vectorstores import FAISS

    if not documents:
        raise VectorStoreError("No readable text was found in the document")
    path = user_index_path(user_id)
    with _user_lock(user_id):
        store = _load(path)
        if store is None:
            store = FAISS.from_documents(documents, embeddings())
        else:
            store.add_documents(documents)
        _save_atomic(store, path)


def replace_user_index(user_id: int, documents: list[LangChainDocument]) -> None:
    from langchain_community.vectorstores import FAISS

    path = user_index_path(user_id)
    with _user_lock(user_id):
        if not documents:
            _remove_index_files(path)
            return
        store = FAISS.from_documents(documents, embeddings())
        _save_atomic(store, path)


def _remove_index_files(path: Path) -> None:
    for file in path.glob("index.*"):
        if file.is_file():
            file.unlink(missing_ok=True)
    for tmp in path.parent.glob(f".{path.name}-*"):
        if tmp.is_dir():
            shutil.rmtree(tmp, ignore_errors=True)


def remove_user_index(user_id: int) -> None:
    path = user_index_path(user_id)
    with _user_lock(user_id):
        _remove_index_files(path)


def search(
    user_id: int,
    question: str,
    limit: int | None = None,
    document_ids: list[int] | None = None,
) -> list[tuple[LangChainDocument, float]]:
    """Return (chunk, distance) pairs for the most relevant owner-scoped chunks."""
    path = user_index_path(user_id)
    with _user_lock(user_id):
        store = _load(path)
        if store is None:
            return []
        requested = {str(document_id) for document_id in document_ids or []}
        search_limit = max(limit or settings.retrieval_k, 1)
        if requested:
            search_limit = max(search_limit * 6, 20)
        try:
            results = store.similarity_search_with_score(question, k=search_limit)
        except Exception as exc:
            logger.exception("FAISS similarity search failed", extra={"user_id": user_id})
            raise VectorStoreError("The document index could not be searched") from exc
    if requested:
        results = [
            (document, score)
            for document, score in results
            if str(document.metadata.get("document_id")) in requested
        ]
    return results[: (limit or settings.retrieval_k)]
