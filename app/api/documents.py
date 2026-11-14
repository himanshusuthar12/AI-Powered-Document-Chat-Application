from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import ai_user, client_ip, current_user
from app.core.config import settings
from app.core.database import get_db
from app.core.ratelimit import limiter
from app.models import Document, User
from app.schemas import DocumentOut
from app.services.audit import record_audit
from app.services.documents import (
    DocumentProcessingError,
    clean_filename,
    validate_upload,
)
from app.services.ingestion import (
    ingest_document,
    remove_document_points,
    remove_file_if_managed,
)
from app.services.vectorstore import VectorStoreError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


def _owned_document(db: Session, user_id: int, document_id: int) -> Document:
    document = db.scalar(
        select(Document).where(Document.id == document_id, Document.owner_id == user_id)
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found"
        )
    return document


@router.get("", response_model=list[DocumentOut])
def list_documents(
    scope: str = "mine",
    owner_id: int | None = None,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    """List documents.

    Regular users always receive only their own uploads. Administrators may
    pass ``scope=all`` for every user's documents (each item includes
    ``owner_email``) or ``owner_id=<id>`` for one specific user's documents.
    """
    if user.role == "admin" and (scope == "all" or owner_id is not None):
        statement = select(Document).order_by(Document.created_at.desc())
        if owner_id is not None:
            statement = statement.where(Document.owner_id == owner_id)
        documents = list(db.scalars(statement).all())
        emails: dict[int, str] = {
            row[0]: row[1] for row in db.execute(select(User.id, User.email)).all()
        }
        results = []
        for document in documents:
            out = DocumentOut.model_validate(document)
            out.owner_email = emails.get(document.owner_id)
            results.append(out)
        return results
    return list(
        db.scalars(
            select(Document)
            .where(Document.owner_id == user.id)
            .order_by(Document.created_at.desc())
        ).all()
    )


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: int,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    return _owned_document(db, user.id, document_id)


@router.post("", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
@limiter.limit("15/minute")
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    user: User = Depends(ai_user),
    db: Session = Depends(get_db),
):
    filename = clean_filename(file.filename)
    max_bytes = settings.max_upload_mb * 1024 * 1024
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {settings.max_upload_mb} MB limit",
        )
    try:
        mime_type = validate_upload(filename, content)
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        ) from exc

    directory = Path(settings.upload_dir).resolve() / str(user.id)
    directory.mkdir(parents=True, exist_ok=True)
    stored_path = directory / f"{uuid.uuid4().hex}{Path(filename).suffix.lower()}"
    try:
        stored_path.write_bytes(content)
    except OSError as exc:
        logger.exception("Could not persist upload")
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail="The uploaded file could not be stored",
        ) from exc

    document = Document(
        owner_id=user.id,
        filename=filename,
        stored_path=str(stored_path),
        mime_type=mime_type,
        size_bytes=len(content),
        status="processing",
    )
    db.add(document)
    try:
        db.commit()
        db.refresh(document)
    except Exception:
        db.rollback()
        stored_path.unlink(missing_ok=True)
        raise

    try:
        ingest_document(db, document)
        record_audit(
            db,
            user.id,
            "document_uploaded",
            "document",
            document.id,
            client_ip(request),
            {
                "filename": filename,
                "bytes": len(content),
                "chunks": document.chunk_count,
            },
        )
        db.commit()
        db.refresh(document)
    except (DocumentProcessingError, VectorStoreError) as exc:
        record_audit(
            db,
            user.id,
            "document_processing_failed",
            "document",
            document.id,
            client_ip(request),
            {"filename": filename},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    return document


@router.post("/{document_id}/reprocess", response_model=DocumentOut)
@limiter.limit("10/minute")
def reprocess_document(
    request: Request,
    document_id: int,
    user: User = Depends(ai_user),
    db: Session = Depends(get_db),
):
    document = _owned_document(db, user.id, document_id)
    if not Path(document.stored_path).exists():
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="The stored document file is missing",
        )
    try:
        ingest_document(db, document)
        record_audit(
            db,
            user.id,
            "document_reprocessed",
            "document",
            document.id,
            client_ip(request),
            {"chunks": document.chunk_count},
        )
        db.commit()
        db.refresh(document)
    except (DocumentProcessingError, VectorStoreError) as exc:
        record_audit(
            db,
            user.id,
            "document_reprocessing_failed",
            "document",
            document.id,
            client_ip(request),
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    return document


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    request: Request,
    document_id: int,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    document = _owned_document(db, user.id, document_id)
    stored_path = document.stored_path
    db.delete(document)
    db.flush()
    try:
        remove_document_points(db, document_id)
        record_audit(
            db,
            user.id,
            "document_deleted",
            "document",
            document_id,
            client_ip(request),
            {"filename": document.filename},
        )
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception(
            "Could not rebuild index after document deletion",
            extra={"document_id": document_id},
        )
        if isinstance(exc, VectorStoreError):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The search index could not be updated; the document was not deleted",
            ) from exc
        raise
    remove_file_if_managed(stored_path)
