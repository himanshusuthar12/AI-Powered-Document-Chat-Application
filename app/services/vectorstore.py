"""Local FAISS vector search over document chunks with role-based access.

All users share a single FAISS index persisted on disk under
``<vector_dir>/faiss`` (``index.faiss`` + ``index.pkl``). Every chunk keeps the
owning user (``owner_id``), the document it belongs to, and its metadata in the
document store, so access control is enforced at query time with a metadata
predicate:

- regular users may only ever match their own chunks;
- administrators may search everyone (no owner filter), or narrow the search
  to a set of owner ids and/or specific documents they are allowed to see.

FAISS is an in-process library, so no server or API key is required. The index
is rebuilt from the database automatically when it is missing or empty.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from langchain_core.documents import Document as LangChainDocument

from app.core.config import settings

logger = logging.getLogger(__name__)

_store_lock = threading.RLock()
_store = None
_embeddings = None
_embeddings_lock = threading.Lock()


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


def _index_path() -> Path:
    path = Path(settings.faiss_index_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _index_files_exist() -> bool:
    path = _index_path()
    return (path / "index.faiss").exists() and (path / "index.pkl").exists()


def _new_store():
    """Create an empty cosine-similarity index (normalized inner product)."""
    import faiss
    from langchain_community.docstore.in_memory import InMemoryDocstore
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy

    probe = embeddings().embed_query("dimension probe")
    index = faiss.IndexFlatIP(len(probe))
    return FAISS(
        embedding_function=embeddings(),
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={},
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )


def _vector_store():
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                from langchain_community.vectorstores import FAISS
                from langchain_community.vectorstores.utils import DistanceStrategy

                if _index_files_exist():
                    _store = FAISS.load_local(
                        str(_index_path()),
                        embeddings(),
                        allow_dangerous_deserialization=True,
                    )
                    _store.distance_strategy = DistanceStrategy.MAX_INNER_PRODUCT
                    logger.info(
                        "FAISS vector store loaded from %s (%d vectors)",
                        _index_path(),
                        int(_store.index.ntotal),
                    )
                else:
                    _store = _new_store()
                    logger.info("Created a new local FAISS index at %s", _index_path())
    return _store


def _persist(store) -> None:
    store.save_local(str(_index_path()))


def index_point_count() -> int:
    try:
        return int(_vector_store().index.ntotal)
    except Exception:
        return 0


def _document_doc_ids(store, document_id: int) -> list[str]:
    target = str(int(document_id))
    docstore = getattr(store, "docstore", None)
    documents = getattr(docstore, "_dict", {}) or {}
    return [
        doc_id
        for doc_id, document in documents.items()
        if isinstance(document, LangChainDocument)
        and str(document.metadata.get("document_id")) == target
    ]


# ---------------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------------


def replace_document_points(
    document_id: int, owner_id: int, documents: list[LangChainDocument]
) -> None:
    """Insert or replace every indexed chunk belonging to one document."""
    if not documents:
        raise VectorStoreError("No readable text was found in the document")
    for document in documents:
        metadata = dict(document.metadata)
        metadata["owner_id"] = int(owner_id)
        metadata["document_id"] = int(document_id)
        document.metadata = metadata
    try:
        with _store_lock:
            store = _vector_store()
            existing = _document_doc_ids(store, document_id)
            if existing:
                store.delete(existing)
            store.add_documents(documents)
            _persist(store)
    except Exception as exc:
        logger.exception("FAISS write failed", extra={"document_id": document_id})
        raise VectorStoreError("The vector database could not be updated") from exc


def delete_document_points(document_id: int) -> None:
    """Remove every indexed chunk of a document (called on document delete)."""
    if not _index_files_exist():
        return
    try:
        with _store_lock:
            store = _vector_store()
            existing = _document_doc_ids(store, document_id)
            if existing:
                store.delete(existing)
                _persist(store)
    except Exception as exc:
        logger.exception("FAISS delete failed", extra={"document_id": document_id})
        raise VectorStoreError("The vector database could not be updated") from exc


# ---------------------------------------------------------------------------
# Read path (role-based access control)
# ---------------------------------------------------------------------------


def _access_predicate(
    is_admin: bool,
    user_id: int,
    document_ids: set[int],
    owner_ids: set[int],
):
    """Build a metadata predicate matching the previous server-side filters."""

    def allowed(metadata: dict) -> bool:
        try:
            document_id = int(metadata.get("document_id"))
        except (TypeError, ValueError):
            return False
        if document_ids and document_id not in document_ids:
            return False
        if is_admin:
            if not owner_ids:
                return True
            try:
                return int(metadata.get("owner_id")) in owner_ids
            except (TypeError, ValueError):
                return False
        try:
            return int(metadata.get("owner_id")) == int(user_id)
        except (TypeError, ValueError):
            return False

    return allowed


def search(
    user: object,
    question: str,
    limit: int | None = None,
    document_ids: list[int] | None = None,
    owner_ids: list[int] | None = None,
) -> list[tuple[LangChainDocument, float]]:
    """Return (chunk, score) pairs the caller is allowed to see.

    ``user`` is the authenticated principal (needs ``id``, ``role``).
    Regular users are always restricted to their own documents regardless of
    what ``owner_ids`` or ``document_ids`` they pass; administrators may widen
    the search to selected owners or to everyone.

    Scores are cosine similarities (higher is more relevant).
    """
    is_admin = getattr(user, "role", None) == "admin"
    if not is_admin:
        owner_ids = [int(user.id)]

    requested = {int(value) for value in document_ids or []}
    allowed_owners = {int(value) for value in owner_ids or []}
    search_limit = max(limit or settings.retrieval_k, 1)
    predicate = _access_predicate(is_admin, int(user.id), requested, allowed_owners)

    try:
        with _store_lock:
            store = _vector_store()
            total = int(store.index.ntotal)
            if total == 0:
                return []
            # Filtering happens after the vector search, so fetch a generous
            # candidate pool before applying the role predicate.
            fetch_k = min(total, max(search_limit * 10, 50))
            results = store.similarity_search_with_score(
                question, k=fetch_k, fetch_k=fetch_k, filter=predicate
            )
    except Exception as exc:
        logger.exception("FAISS similarity search failed")
        raise VectorStoreError("The vector database could not be searched") from exc
    return results[:search_limit]
