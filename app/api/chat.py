from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.core.database import get_db
from app.core.ratelimit import limiter
from app.models import Document, QueryRecord, User
from app.schemas import ChatOut, ChatRequest, ProviderList
from app.services.chat import answer
from app.services.providers import LOCAL_MODEL, LOCAL_PROVIDER, providers_payload

router = APIRouter(tags=["chat"])


def run_document_chat(
    db: Session,
    user: User,
    *,
    question: str,
    provider: str,
    model_name: str,
    document_ids: list[int] | None = None,
    owner_ids: list[int] | None = None,
) -> dict:
    """Answer a document question with RBAC checks and persist the exchange.

    Accounts with AI mode disabled always answer from local retrieval only.
    Shared by ``POST /api/chat`` and Buddy's ``POST /api/buddy/chat``.
    """
    is_admin = user.role == "admin"
    owner_ids = [int(value) for value in owner_ids or []] if is_admin else []
    document_ids = [int(value) for value in document_ids or []]

    if not user.can_use_ai:
        provider = LOCAL_PROVIDER
        model_name = LOCAL_MODEL

    if document_ids:
        statement = (
            select(func.count())
            .select_from(Document)
            .where(
                Document.id.in_(document_ids),
                Document.status == "ready",
            )
        )
        if is_admin:
            # Administrators may pick their own documents, documents of the
            # selected owners, or any document when searching everyone.
            if not owner_ids:
                allowed_owner = None
            else:
                allowed_owner = Document.owner_id.in_([user.id, *owner_ids])
        else:
            allowed_owner = Document.owner_id == user.id
        if allowed_owner is not None:
            statement = statement.where(allowed_owner)
        available = int(db.scalar(statement) or 0)
        if available != len(document_ids):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="One or more selected documents are unavailable",
            )

    result = answer(
        user,
        question,
        provider,
        model_name,
        document_ids=document_ids or None,
        owner_ids=owner_ids or None,
    )
    record = QueryRecord(
        user_id=user.id,
        query=question,
        response=result["response"],
        provider=result["provider"],
        model_name=result["model_name"],
        input_tokens=result["input_tokens"],
        output_tokens=result["output_tokens"],
        response_time=result["response_time"],
        estimated_cost=result["estimated_cost"],
        cost_currency=result["cost_currency"],
        usage_estimated=result["usage_estimated"],
        citations_json=json.dumps(result["citations"], ensure_ascii=False),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {**result, "history_id": record.id}


@router.get("/providers", response_model=ProviderList)
def list_providers(user: User = Depends(current_user)):
    payload = providers_payload()
    if not user.can_use_ai:
        # Accounts without AI mode may only use local retrieval.
        payload["providers"] = [
            item for item in payload["providers"] if item["id"] == LOCAL_PROVIDER
        ]
        payload["default_provider"] = LOCAL_PROVIDER
    payload["can_use_ai"] = bool(user.can_use_ai)
    return payload


@router.post("/chat", response_model=ChatOut)
@limiter.limit("20/minute")
def chat(
    request: Request,
    payload: ChatRequest,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    return run_document_chat(
        db,
        user,
        question=payload.question,
        provider=payload.provider,
        model_name=payload.model_name,
        document_ids=payload.document_ids,
        owner_ids=payload.owner_ids,
    )
