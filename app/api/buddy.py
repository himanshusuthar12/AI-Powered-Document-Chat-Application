"""Buddy assistant endpoints.

Buddy is a wake-word activated personal assistant. The client owns the
awake/asleep state and sends it with every message; the response reports the
resulting state so a client that misses a transition stays in sync. Accounts
with AI mode disabled can still use every built-in skill — only the free-form
LLM fallback is withheld.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.deps import current_user
from app.core.ratelimit import limiter
from app.models import User
from app.schemas import BuddyOut, BuddyRequest, BuddyStatusOut
from app.services import buddy
from app.services.buddy import BuddyError

router = APIRouter(prefix="/buddy", tags=["buddy"])


@router.get("/status", response_model=BuddyStatusOut)
def buddy_status(user: User = Depends(current_user)):
    return {**buddy.status(), "can_use_ai": bool(user.can_use_ai)}


@router.post("/message", response_model=BuddyOut)
@limiter.limit("30/minute")
def buddy_message(
    request: Request,
    payload: BuddyRequest,
    user: User = Depends(current_user),
):
    try:
        return buddy.respond(
            payload.message,
            awake=payload.awake,
            can_use_ai=bool(user.can_use_ai),
        )
    except BuddyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
