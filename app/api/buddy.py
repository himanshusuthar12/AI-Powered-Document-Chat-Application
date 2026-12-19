"""Buddy assistant endpoints.

Buddy is a wake-word activated personal assistant. The client owns the
awake/asleep state and sends it with every message; the response reports the
resulting state so a client that misses a transition stays in sync. Accounts
with AI mode disabled can still use every built-in skill — only the free-form
LLM fallback is withheld.

``POST /api/buddy/chat`` adds voice-controlled document chat on top of the same
turn handling: after built-in skills, questions that ask about documents (or
arrive while Document chat mode is on) are answered from the user's uploaded
documents with the selected provider/model, RBAC-scoped and recorded in query
history. Lookup problems are returned as a spoken reply so Buddy can read the
guidance aloud.
"""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.api.chat import run_document_chat
from app.api.deps import current_user
from app.core.database import get_db
from app.core.ratelimit import limiter
from app.models import User
from app.schemas import (
    BuddyChatOut,
    BuddyChatRequest,
    BuddyOut,
    BuddyRequest,
    BuddyStatusOut,
)
from app.services import buddy
from app.services.buddy import BuddyError
from app.services.providers import (
    LOCAL_MODEL,
    LOCAL_PROVIDER,
    PROVIDER_LABELS,
    providers_payload,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/buddy", tags=["buddy"])


def _available_providers(user: User) -> tuple[list[dict], str]:
    """Configured providers the account may select for Buddy chat replies."""
    payload = providers_payload()
    if not user.can_use_ai:
        items = [
            item for item in payload["providers"] if item["id"] == LOCAL_PROVIDER
        ]
        return items, LOCAL_PROVIDER
    items = [item for item in payload["providers"] if item.get("configured")]
    default = payload.get("default_provider")
    provider_ids = {item["id"] for item in items}
    if default not in provider_ids:
        default = items[0]["id"] if items else LOCAL_PROVIDER
    return items, default


def _resolve_selection(
    user: User, requested_provider: str | None, requested_model: str | None
) -> tuple[str, str]:
    """Pick the provider/model for one Buddy turn, enforcing account AI mode."""
    if not user.can_use_ai:
        return LOCAL_PROVIDER, LOCAL_MODEL
    items, default = _available_providers(user)
    by_id = {item["id"]: item for item in items}
    provider = requested_provider or default
    if provider not in by_id:
        label = PROVIDER_LABELS.get(provider, provider)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"{label} is not available on this server",
        )
    if provider == LOCAL_PROVIDER:
        return LOCAL_PROVIDER, LOCAL_MODEL
    item = by_id[provider]
    models = list(item.get("models") or [])
    if not models:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"No models are enabled for {item['label']}",
        )
    model_name = requested_model or models[0]
    if model_name not in models:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Model '{model_name}' is not enabled for {item['label']}",
        )
    return provider, model_name


def _spoken_failure(exc: HTTPException) -> str:
    """Turn a document-chat failure into a voice-friendly reply."""
    detail = str(exc.detail or "")
    if "Upload and process a document" in detail:
        return (
            "I don't have any ready documents to search yet. Upload and process a "
            "document in the Documents tab, then ask me again."
        )
    if "No relevant content" in detail:
        return (
            "I couldn't find that in your documents. Try rephrasing your question, "
            "or make sure the right document is uploaded and processed."
        )
    if exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
        return "Document search is unavailable right now. Please try again in a moment."
    return (
        "I couldn't reach the AI model just now. Check the provider or switch to "
        "Local retrieval using the model option, then ask again."
    )


def _chat_out(
    result: dict,
    *,
    citations: list | None = None,
    history_id: int | None = None,
) -> dict:
    return {
        "reply": result["reply"],
        "intent": result["intent"],
        "activated": result["activated"],
        "awake": result["awake"],
        "sleeping": result["sleeping"],
        "action": result.get("action"),
        "provider": result["provider"],
        "model": result["model"],
        "seconds": result["seconds"],
        "citations": citations or [],
        "history_id": history_id,
    }


@router.get("/status", response_model=BuddyStatusOut)
def buddy_status(user: User = Depends(current_user)):
    items, default = _available_providers(user)
    return {
        **buddy.status(),
        "can_use_ai": bool(user.can_use_ai),
        "providers": items,
        "default_provider": default,
    }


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


@router.post("/chat", response_model=BuddyChatOut)
@limiter.limit("30/minute")
def buddy_chat(
    request: Request,
    payload: BuddyChatRequest,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    started = time.perf_counter()
    can_use_ai = bool(user.can_use_ai)
    try:
        turn = buddy.prepare_turn(payload.message, payload.awake)
    except BuddyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc

    if turn["kind"] in {"ignored", "wake", "sleep"}:
        # Wake word, silent ignore and sleep phrases behave exactly like
        # /api/buddy/message.
        try:
            result = buddy.respond(
                payload.message,
                awake=payload.awake,
                can_use_ai=can_use_ai,
                provider=payload.provider,
                model_name=payload.model_name,
            )
        except BuddyError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        return _chat_out(result)

    command = turn["command"]
    skill = buddy.builtin_skill(command)
    if skill is not None:
        return {
            "reply": skill["reply"],
            "intent": skill["intent"],
            "activated": turn["activated"],
            "awake": True,
            "sleeping": False,
            "action": skill.get("action"),
            "provider": skill.get("provider", buddy.SKILL_PROVIDER),
            "model": skill.get("model", buddy.SKILL_MODEL),
            "seconds": round(time.perf_counter() - started, 3),
            "citations": [],
            "history_id": None,
        }

    provider, model_name = _resolve_selection(
        user, payload.provider, payload.model_name
    )
    wants_documents = bool(payload.document_mode) or buddy.is_document_query(command)

    if wants_documents:
        try:
            result = run_document_chat(
                db,
                user,
                question=command,
                provider=provider,
                model_name=model_name,
                document_ids=payload.document_ids,
                owner_ids=payload.owner_ids,
            )
        except HTTPException as exc:
            detail = str(exc.detail or "")
            if detail.startswith("One or more selected documents"):
                raise
            if exc.status_code in {
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                status.HTTP_502_BAD_GATEWAY,
                status.HTTP_503_SERVICE_UNAVAILABLE,
            }:
                logger.warning("Buddy document chat failed: %s", detail)
                return {
                    "reply": _spoken_failure(exc),
                    "intent": "document",
                    "activated": turn["activated"],
                    "awake": True,
                    "sleeping": False,
                    "action": None,
                    "provider": provider,
                    "model": model_name,
                    "seconds": round(time.perf_counter() - started, 3),
                    "citations": [],
                    "history_id": None,
                }
            raise
        return {
            "reply": result["response"],
            "intent": "document",
            "activated": turn["activated"],
            "awake": True,
            "sleeping": False,
            "action": None,
            "provider": result["provider"],
            "model": result["model_name"],
            "seconds": round(time.perf_counter() - started, 3),
            "citations": result["citations"],
            "history_id": result["history_id"],
        }

    # Free-form AI chat keeps working with the selected provider/model.
    try:
        result = buddy.respond(
            command,
            awake=True,
            can_use_ai=can_use_ai,
            provider=provider,
            model_name=model_name,
        )
    except BuddyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    out = _chat_out(result)
    out["activated"] = turn["activated"]
    return out
