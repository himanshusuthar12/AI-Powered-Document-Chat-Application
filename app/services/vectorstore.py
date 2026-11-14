"""Qdrant-backed vector search over document chunks with role-based access.

All users share one collection. Every point payload carries the owning user
(``owner_id``), the document it belongs to, and the chunk metadata, so access
control is enforced at query time through Qdrant filters:

- regular users may only ever match their own points;
- administrators may search everyone (no owner filter), or narrow the search
  to a set of owner ids and/or specific documents they are allowed to see.

When ``QDRANT_URL`` is configured the collection lives on a Qdrant server;
otherwise an embedded, file-persisted local instance under ``vector_data/`` is
used so the stack runs without extra infrastructure.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from langchain_core.documents import Document as LangChainDocument

from app.core.config import settings

logger = logging.getLogger(__name__)

_store_lock = threading.Lock()
_store = None
_embeddings = None
_embeddings_lock = threading.Lock()

METADATA_FIELDS = (
    "owner_id",
    "document_id",
    "chunk_index",
    "filename",
    "page_number",
    "section",
)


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


def _local_path() -> Path:
    path = Path(settings.qdrant_local_path or (settings.vector_dir + "/qdrant"))
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def client():
    from qdrant_client import QdrantClient

    if settings.qdrant_url:
        return QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key or None,
            timeout=settings.llm_timeout_seconds,
        )
    return QdrantClient(path=str(_local_path()))


def ensure_collection() -> None:
    """Create the collection (with payload indexes) if it does not exist yet.

    The vector size is probed from the embedding model at runtime, so the
    collection adapts automatically when EMBEDDING_MODEL changes. Payload
    indexes on ``owner_id``/``document_id`` keep role-scoped filtered searches
    fast on a real Qdrant server.
    """
    from qdrant_client import models

    qdrant = client()
    name = settings.qdrant_collection
    if not qdrant.collection_exists(name):
        probe = embeddings().embed_query("dimension probe")
        qdrant.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(
                size=len(probe),
                distance=models.Distance.COSINE,
            ),
        )
        logger.info("Created Qdrant collection '%s' (%d dims)", name, len(probe))
    payload_schema = qdrant.get_collection(name).payload_schema or {}
    for field in ("owner_id", "document_id"):
        payload_field = f"metadata.{field}"
        if payload_field not in payload_schema:
            qdrant.create_payload_index(
                collection_name=name,
                field_name=payload_field,
                field_schema=models.PayloadSchemaType.INTEGER,
            )


def _vector_store():
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                from langchain_qdrant import QdrantVectorStore

                ensure_collection()
                _store = QdrantVectorStore(
                    client=client(),
                    collection_name=settings.qdrant_collection,
                    embedding=embeddings(),
                )
                logger.info(
                    "Qdrant vector store ready (%s collection '%s')",
                    settings.qdrant_url or "embedded local mode",
                    settings.qdrant_collection,
                )
    return _store


def reset_client_cache() -> None:
    """Drop cached clients (used after settings changes in tests)."""
    global _store, _embeddings
    with _store_lock:
        _store = None
    with _embeddings_lock:
        _embeddings = None


def collection_exists() -> bool:
    try:
        return _vector_store().client.collection_exists(settings.qdrant_collection)
    except Exception as exc:
        logger.exception("Qdrant collection check failed")
        raise VectorStoreError("The vector database is not reachable") from exc


def collection_point_count() -> int:
    try:
        info = _vector_store().client.get_collection(settings.qdrant_collection)
        return int(info.points_count or 0)
    except Exception:
        return 0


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
    store = _vector_store()
    try:
        _delete_document_points(document_id)
        store.add_documents(documents)
    except Exception as exc:
        logger.exception("Qdrant write failed", extra={"document_id": document_id})
        raise VectorStoreError("The vector database could not be updated") from exc


def _delete_document_points(document_id: int) -> None:
    from qdrant_client import models

    _vector_store().client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.document_id",
                        match=models.MatchValue(value=int(document_id)),
                    )
                ]
            )
        ),
    )


def delete_document_points(document_id: int) -> None:
    """Remove every indexed chunk of a document (called on document delete)."""
    try:
        if not collection_exists():
            return
        _delete_document_points(document_id)
    except VectorStoreError:
        raise
    except Exception as exc:
        logger.exception("Qdrant delete failed", extra={"document_id": document_id})
        raise VectorStoreError("The vector database could not be updated") from exc


# ---------------------------------------------------------------------------
# Read path (role-based access control)
# ---------------------------------------------------------------------------


def _access_filter(
    is_admin: bool,
    user_id: int,
    document_ids: list[int] | None,
    owner_ids: list[int] | None,
):
    from qdrant_client import models

    must: list = []
    if is_admin:
        if owner_ids:
            must.append(
                models.FieldCondition(
                    key="metadata.owner_id",
                    match=models.MatchAny(any=[int(value) for value in owner_ids]),
                )
            )
        # no owner filter -> administrators search every user's documents
    else:
        must.append(
            models.FieldCondition(
                key="metadata.owner_id",
                match=models.MatchValue(value=int(user_id)),
            )
        )
    if document_ids:
        must.append(
            models.FieldCondition(
                key="metadata.document_id",
                match=models.MatchAny(any=[int(value) for value in document_ids]),
            )
        )
    if not must:
        return None
    return models.Filter(must=must)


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
    """
    is_admin = getattr(user, "role", None) == "admin"
    if not is_admin:
        owner_ids = [int(user.id)]

    requested = {int(value) for value in document_ids or []}
    search_limit = max(limit or settings.retrieval_k, 1)
    if requested:
        search_limit = max(search_limit * 6, 20)
    elif is_admin and not owner_ids:
        # cross-user search: fetch extra points so one owner cannot crowd out
        # relevant passages from another user before re-ranking
        search_limit = max(search_limit * 3, 15)

    qdrant_filter = _access_filter(is_admin, user.id, document_ids, owner_ids)
    try:
        results = _vector_store().similarity_search_with_score(
            question, k=search_limit, filter=qdrant_filter
        )
    except Exception as exc:
        logger.exception("Qdrant similarity search failed")
        raise VectorStoreError("The vector database could not be searched") from exc
    return results[: (limit or settings.retrieval_k)]
