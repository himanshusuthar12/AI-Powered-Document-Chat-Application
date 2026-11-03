import logging
import secrets
from datetime import datetime, timezone
from pathlib import Path
from slowapi import Limiter
from slowapi.util import get_remote_address

import jwt
from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import admin_user, ai_user, current_user
from app.core.config import settings
from app.core.database import get_db
from app.core.security import (create_access_token, hash_password, hash_refresh_token,
                               new_refresh_token, refresh_expiry, verify_password)
from app.models import Document, QueryRecord, RefreshSession, User, utc_now
from app.services.audit import record_audit
from app.schemas import ChatRequest, DocumentOut, LoginRequest, PasswordReset, UserCreate, UserOut, UserUpdate
from app.services.chat import answer
from app.services.documents import SUPPORTED_EXTENSIONS, extract_text, split_document
from app.services.vectorstore import add_documents, replace_user_index

logger = logging.getLogger(__name__)
router = APIRouter()
limiter = Limiter(key_func=get_remote_address)


def _set_auth_cookies(response: Response, access_token: str, refresh_token: str) -> None:
    common = {"httponly": True, "secure": settings.cookie_secure, "samesite": "strict", "path": "/"}
    response.set_cookie("access_token", access_token, max_age=settings.access_token_minutes * 60, **common)
    response.set_cookie("refresh_token", refresh_token, max_age=settings.refresh_token_days * 86400, **common)


def _new_session(db: Session, user_id: int) -> str:
    token = new_refresh_token()
    db.add(RefreshSession(user_id=user_id, token_hash=hash_refresh_token(token), expires_at=refresh_expiry()))
    return token


@router.post("/auth/login", response_model=UserOut)
@limiter.limit("5/minute")
def login(request: Request, payload: LoginRequest, response: Response, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == payload.email.lower()))
    if not user or not user.is_active or not verify_password(payload.password, user.password_hash):
        record_audit(db, user.id if user else None, "login_failed", "user", user.id if user else None, request.client.host if request.client else None)
        db.commit()
        raise HTTPException(status_code=401, detail="Invalid email or password")
    refresh = _new_session(db, user.id)
    record_audit(db, user.id, "login_succeeded", "user", user.id, request.client.host if request.client else None)
    db.commit()
    _set_auth_cookies(response, create_access_token(user.id), refresh)
    return user


@router.post("/auth/refresh", response_model=UserOut)
def refresh(request: Request, response: Response, db: Session = Depends(get_db)):
    token = request.cookies.get("refresh_token")
    if not token:
        raise HTTPException(status_code=401, detail="Refresh session required")
    session = db.scalar(select(RefreshSession).where(RefreshSession.token_hash == hash_refresh_token(token)))
    now = datetime.now(timezone.utc)
    expiry = session.expires_at.replace(tzinfo=timezone.utc) if session and session.expires_at.tzinfo is None else (session.expires_at if session else now)
    if not session or session.revoked_at or expiry <= now:
        raise HTTPException(status_code=401, detail="Refresh session expired")
    user = db.get(User, session.user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="Account unavailable")
    session.revoked_at = now
    new_token = _new_session(db, user.id)
    db.commit()
    _set_auth_cookies(response, create_access_token(user.id), new_token)
    return user


@router.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    token = request.cookies.get("refresh_token")
    if token:
        session = db.scalar(select(RefreshSession).where(RefreshSession.token_hash == hash_refresh_token(token)))
        if session:
            session.revoked_at = utc_now()
            db.commit()
    response.delete_cookie("access_token", path="/")
    response.delete_cookie("refresh_token", path="/")


@router.get("/auth/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user


@router.get("/users", response_model=list[UserOut])
def list_users(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    return list(db.scalars(select(User).order_by(User.created_at.desc())).all())


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(request: Request, payload: UserCreate, admin: User = Depends(admin_user), db: Session = Depends(get_db)):
    email = payload.email.lower()
    if db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(status_code=409, detail="Email is already registered")
    user = User(email=email, password_hash=hash_password(payload.password), role=payload.role, can_use_ai=payload.can_use_ai)
    db.add(user)
    db.commit()
    db.refresh(user)
    record_audit(db, admin.id, "user_created", "user", user.id, request.client.host if request.client else None)
    db.commit()
    return user


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(request: Request, user_id: int, payload: UserUpdate, admin: User = Depends(admin_user), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    changes = payload.model_dump(exclude_unset=True)
    if user.id == admin.id and (changes.get("role") == "user" or changes.get("is_active") is False):
        raise HTTPException(status_code=400, detail="You cannot remove your own administrator access")
    for key, value in changes.items():
        setattr(user, key, value)
    record_audit(db, admin.id, "user_updated", "user", user.id, request.client.host if request.client else None)
    db.commit()
    db.refresh(user)
    return user


@router.post("/users/{user_id}/reset-password", status_code=204)
def reset_password(request: Request, user_id: int, payload: PasswordReset, admin: User = Depends(admin_user), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    user.password_hash = hash_password(payload.password)
    for session in db.scalars(select(RefreshSession).where(RefreshSession.user_id == user_id, RefreshSession.revoked_at.is_(None))):
        session.revoked_at = utc_now()
    record_audit(db, admin.id, "password_reset", "user", user.id, request.client.host if request.client else None)
    db.commit()


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return list(db.scalars(select(Document).where(Document.owner_id == user.id).order_by(Document.created_at.desc())).all())


@router.post("/documents", response_model=DocumentOut, status_code=201)
async def upload_document(request: Request, file: UploadFile = File(...), user: User = Depends(ai_user), db: Session = Depends(get_db)):
    filename = Path(file.filename or "").name
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Supported formats: PDF, DOCX, XLSX, XLSM")
    content = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds the upload size limit")
    extension = Path(filename).suffix.lower()
    if (extension == ".pdf" and not content.startswith(b"%PDF-")) or (extension != ".pdf" and not content.startswith(b"PK\x03\x04")):
        raise HTTPException(status_code=415, detail="File contents do not match the selected document type")
    directory = Path(settings.upload_dir).resolve() / str(user.id)
    directory.mkdir(parents=True, exist_ok=True)
    stored_path = directory / f"{secrets.token_hex(16)}{Path(filename).suffix.lower()}"
    stored_path.write_bytes(content)
    document = Document(owner_id=user.id, filename=filename[:255], stored_path=str(stored_path), status="processing")
    db.add(document)
    db.commit()
    db.refresh(document)
    try:
        chunks = split_document(document, extract_text(stored_path))
        add_documents(user.id, chunks)
        document.chunk_count = len(chunks)
        document.status = "ready"
        record_audit(db, user.id, "document_uploaded", "document", document.id, request.client.host if request.client else None)
        db.commit()
        db.refresh(document)
    except Exception:
        logger.exception("Document processing failed", extra={"document_id": document.id, "user_id": user.id})
        document.status = "failed"
        db.commit()
        raise HTTPException(status_code=422, detail="Document could not be processed")
    return document


@router.post("/documents/{document_id}/reprocess", response_model=DocumentOut)
def reprocess_document(request: Request, document_id: int, user: User = Depends(ai_user), db: Session = Depends(get_db)):
    document = db.scalar(select(Document).where(Document.id == document_id, Document.owner_id == user.id))
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    document.status = "processing"
    db.commit()
    try:
        document_chunks = split_document(document, extract_text(Path(document.stored_path)))
        ready_documents = db.scalars(select(Document).where(
            Document.owner_id == user.id,
            (Document.status == "ready") | (Document.id == document.id),
        )).all()
        all_chunks = []
        for item in ready_documents:
            all_chunks.extend(document_chunks if item.id == document.id else split_document(item, extract_text(Path(item.stored_path))))
        replace_user_index(user.id, all_chunks)
        document.chunk_count = len(document_chunks)
        document.status = "ready"
        record_audit(db, user.id, "document_reprocessed", "document", document.id, request.client.host if request.client else None)
        db.commit()
        db.refresh(document)
        return document
    except Exception:
        logger.exception("Document reprocessing failed", extra={"document_id": document.id, "user_id": user.id})
        document.status = "failed"
        db.commit()
        raise HTTPException(status_code=422, detail="Document could not be reprocessed")


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(request: Request, document_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)):
    document = db.scalar(select(Document).where(Document.id == document_id, Document.owner_id == user.id))
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    Path(document.stored_path).unlink(missing_ok=True)
    db.delete(document)
    record_audit(db, user.id, "document_deleted", "document", document_id, request.client.host if request.client else None)
    db.commit()
    remaining = db.scalars(select(Document).where(Document.owner_id == user.id, Document.status == "ready")).all()
    chunks = []
    for item in remaining:
        chunks.extend(split_document(item, extract_text(Path(item.stored_path))))
    replace_user_index(user.id, chunks)


@router.post("/chat", response_model=dict)
def chat(payload: ChatRequest, user: User = Depends(ai_user), db: Session = Depends(get_db)):
    result = answer(user.id, payload.question, payload.provider, payload.model_name)
    record = QueryRecord(
        user_id=user.id,
        query=payload.question,
        response=result["response"],
        provider=result["provider"],
        model_name=result["model_name"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        response_time=result["response_time"],
        estimated_cost=result["estimated_cost"],
        cost_currency=result["cost_currency"],
    )
    db.add(record)
    db.commit()
    return result


@router.get("/history")
def query_history(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    records = db.execute(select(QueryRecord, User.email).join(User).order_by(QueryRecord.created_at.desc()).limit(1000)).all()
    return [{**{column.name: getattr(record, column.name) for column in QueryRecord.__table__.columns}, "user_email": email} for record, email in records]


@router.get("/analytics")
def cost_analytics(_: User = Depends(admin_user), db: Session = Depends(get_db)):
    records = db.scalars(select(QueryRecord)).all()
    totals: dict[str, dict[str, float | int]] = {}
    for record in records:
        entry = totals.setdefault(record.cost_currency, {"queries": 0, "estimated_cost": 0.0, "input_tokens": 0, "output_tokens": 0})
        entry["queries"] += 1
        entry["estimated_cost"] += record.estimated_cost
        entry["input_tokens"] += record.input_tokens
        entry["output_tokens"] += record.output_tokens
    return [{"currency": currency, **values} for currency, values in totals.items()]
