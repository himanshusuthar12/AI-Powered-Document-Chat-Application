"""Transactional document ingestion and Qdrant index maintenance."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document as LangChainDocument
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models import Document, DocumentChunk
from app.services.documents import (
    DocumentProcessingError,
    process_document,
    replace_document_chunks,
)
from app.services.vectorstore import (
    VectorStoreError,
    collection_point_count,
    delete_document_points,
    replace_document_points,
)

logger = logging.getLogger(__name__)
USER_SAFE_FAILURE = (
    "The document could not be processed. Check that it contains selectable text."
)


def _chunk_documents(document: Document, chunks: list) -> list[LangChainDocument]:
    """Convert persisted chunk rows into LangChain documents for indexing."""
    return [
        LangChainDocument(
            page_content=chunk.content,
            metadata={
                "document_id": document.id,
                "owner_id": document.owner_id,
                "chunk_index": chunk.chunk_index,
                "filename": document.filename,
                "page_number": chunk.page_number,
                "section": chunk.section,
            },
        )
        for chunk in chunks
    ]


def index_document(db: Session, document: Document) -> None:
    """(Re-)index the persisted chunks of one document into Qdrant."""
    chunks = list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
    )
    replace_document_points(
        document.id, document.owner_id, _chunk_documents(document, chunks)
    )


def ingest_document(db: Session, document: Document) -> None:
    """Extract, chunk, persist and index a document.

    The Qdrant replacement happens before the database transaction commits. If
    indexing fails, the database is rolled back and the previous points are
    kept, so the index and the database never disagree about a document.
    """
    document_id = document.id
    document.status = "processing"
    document.error_message = None
    db.commit()

    try:
        chunks = process_document(Path(document.stored_path))
        replace_document_chunks(db, document, chunks)
        document.status = "ready"
        db.flush()
        index_document(db, document)
        db.commit()
    except DocumentProcessingError as exc:
        db.rollback()
        _mark_failed(db, document_id, str(exc))
        raise
    except VectorStoreError:
        db.rollback()
        _mark_failed(db, document_id, "The search index could not be updated.")
        raise
    except Exception as exc:
        db.rollback()
        logger.exception(
            "Unexpected document processing failure", extra={"document_id": document_id}
        )
        _mark_failed(db, document_id, USER_SAFE_FAILURE)
        raise DocumentProcessingError(USER_SAFE_FAILURE) from exc


def remove_document_points(db: Session, document_id: int) -> None:
    """Delete a document's points from Qdrant (called after the row is gone)."""
    delete_document_points(document_id)
    db.commit()


def backfill_all_documents(db: Session) -> int:
    """Index every ready document's stored chunks (used when Qdrant is empty)."""
    ready = list(db.scalars(select(Document).where(Document.status == "ready")).all())
    indexed = 0
    for document in ready:
        try:
            index_document(db, document)
            indexed += 1
        except Exception:
            logger.exception(
                "Backfill failed for document", extra={"document_id": document.id}
            )
    return indexed


def maybe_backfill(db: Session) -> None:
    """One-time backfill of legacy documents into an empty Qdrant collection."""
    if not settings.qdrant_auto_backfill or settings.app_env == "test":
        return
    try:
        if collection_point_count() > 0:
            return
    except VectorStoreError:
        logger.warning("Qdrant unreachable at startup; skipping backfill")
        return
    count = backfill_all_documents(db)
    if count:
        logger.info("Backfilled %d document(s) into Qdrant", count)


def remove_file_if_managed(stored_path: str) -> None:
    upload_root = Path(settings.upload_dir).resolve()
    path = Path(stored_path).resolve()
    if upload_root == path or upload_root not in path.parents:
        logger.warning(
            "Refused to delete a file outside the upload directory",
            extra={"path": str(path)},
        )
        return
    path.unlink(missing_ok=True)


def _mark_failed(db: Session, document_id: int, message: str) -> None:
    document = db.get(Document, document_id)
    if document is None:
        return
    document.status = "failed"
    document.error_message = message[:2000]
    document.chunk_count = 0
    db.commit()
