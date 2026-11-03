from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import ai_user
from app.core.database import get_db
from app.core.ratelimit import limiter
from app.models import Document, QueryRecord, User
from app.schemas import ChatOut, ChatRequest, ProviderList
from app.services.chat import answer
from app.services.providers import providers_payload

router = APIRouter(tags=["chat"])


@router.get("/providers", response_model=ProviderList)
def list_providers(_: User = Depends(ai_user)):
    return providers_payload()


@router.post("/chat", response_model=ChatOut)
@limiter.limit("20/minute")
def chat(
    request: Request,
    payload: ChatRequest,
    user: User = Depends(ai_user),
    db: Session = Depends(get_db),
):
    if payload.document_ids:
        available = int(
            db.scalar(
                select(func.count())
                .select_from(Document)
                .where(
                    Document.owner_id == user.id,
                    Document.id.in_(payload.document_ids),
                    Document.status == "ready",
                )
            )
            or 0
        )
        if available != len(payload.document_ids):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="One or more selected documents are unavailable",
            )

    result = answer(
        user.id,
        payload.question,
        payload.provider,
        payload.model_name,
        payload.document_ids or None,
    )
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
        usage_estimated=result["usage_estimated"],
        citations_json=json.dumps(result["citations"], ensure_ascii=False),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {**result, "history_id": record.id}
