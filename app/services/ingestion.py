"""Transactional document ingestion and index maintenance."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.models import Document
from app.services.documents import (
    DocumentProcessingError,
    chunks_for_user_index,
    process_document,
    replace_document_chunks,
)
from app.services.vectorstore import VectorStoreError, replace_user_index

logger = logging.getLogger(__name__)
USER_SAFE_FAILURE = (
    "The document could not be processed. Check that it contains selectable text."
)


def rebuild_user_index(db: Session, user_id: int) -> None:
    replace_user_index(user_id, chunks_for_user_index(db, user_id))


def ingest_document(db: Session, document: Document) -> None:
    """Extract, chunk, persist and index a document.

    The FAISS replacement happens before the database transaction commits. If
    indexing fails, the database is rolled back and the previous index is kept.
    """
    document_id = document.id
    owner_id = document.owner_id
    document.status = "processing"
    document.error_message = None
    db.commit()

    try:
        chunks = process_document(Path(document.stored_path))
        replace_document_chunks(db, document, chunks)
        document.status = "ready"
        db.flush()
        rebuild_user_index(db, owner_id)
        db.commit()
    except DocumentProcessingError as exc:
        db.rollback()
        _mark_failed(db, document_id, str(exc))
        _best_effort_rebuild(db, owner_id)
        raise
    except VectorStoreError:
        db.rollback()
        _mark_failed(db, document_id, "The search index could not be updated.")
        _best_effort_rebuild(db, owner_id)
        raise
    except Exception as exc:
        db.rollback()
        logger.exception(
            "Unexpected document processing failure", extra={"document_id": document_id}
        )
        _mark_failed(db, document_id, USER_SAFE_FAILURE)
        _best_effort_rebuild(db, owner_id)
        raise DocumentProcessingError(USER_SAFE_FAILURE) from exc


def rebuild_after_delete(db: Session, user_id: int) -> None:
    """Rebuild the owner index; called after a document row is flushed away."""
    rebuild_user_index(db, user_id)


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


def _best_effort_rebuild(db: Session, user_id: int) -> None:
    try:
        rebuild_user_index(db, user_id)
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Best-effort index rebuild failed", extra={"user_id": user_id})
