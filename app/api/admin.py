from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.api.deps import admin_user
from app.core.config import settings
from app.core.database import get_db
from app.models import AuditLog, QueryRecord, User
from app.schemas import (
    AnalyticsOut,
    AuditLogOut,
    AuditPage,
    Citation,
    HistoryItem,
    HistoryPage,
)

router = APIRouter(tags=["administration"])


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value


def _citations(raw: str | None) -> list[Citation]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    result: list[Citation] = []
    for item in parsed:
        if isinstance(item, dict):
            try:
                result.append(Citation(**item))
            except (TypeError, ValueError):
                continue
    return result


@router.get("/history", response_model=HistoryPage)
def query_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    user_id: int | None = Query(None, ge=1),
    provider: str | None = Query(None),
    q: str | None = Query(None, max_length=200),
    start: datetime | None = Query(None),
    end: datetime | None = Query(None),
    _: User = Depends(admin_user),
    db: Session = Depends(get_db),
):
    conditions = []
    if user_id is not None:
        conditions.append(QueryRecord.user_id == user_id)
    if provider in {"local", "openai", "anthropic", "google"}:
        conditions.append(QueryRecord.provider == provider)
    if q and q.strip():
        pattern = f"%{q.strip()}%"
        conditions.append(
            or_(QueryRecord.query.ilike(pattern), QueryRecord.response.ilike(pattern))
        )
    if start:
        conditions.append(QueryRecord.created_at >= _aware(start))
    if end:
        conditions.append(QueryRecord.created_at <= _aware(end))

    base = select(QueryRecord, User.email).join(User, User.id == QueryRecord.user_id)
    count_statement = (
        select(func.count())
        .select_from(QueryRecord)
        .join(User, User.id == QueryRecord.user_id)
    )
    for condition in conditions:
        base = base.where(condition)
        count_statement = count_statement.where(condition)

    total = int(db.scalar(count_statement) or 0)
    rows = db.execute(
        base.order_by(QueryRecord.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    items = [
        HistoryItem(
            id=record.id,
            user_id=record.user_id,
            user_email=email,
            query=record.query,
            response=record.response,
            provider=record.provider,
            model_name=record.model_name,
            input_tokens=record.input_tokens,
            output_tokens=record.output_tokens,
            response_time=record.response_time,
            estimated_cost=record.estimated_cost,
            cost_currency=record.cost_currency,
            usage_estimated=record.usage_estimated,
            citations=_citations(record.citations_json),
            created_at=record.created_at,
        )
        for record, email in rows
    ]
    return HistoryPage(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        pages=max(1, math.ceil(total / page_size)),
    )


@router.get("/analytics", response_model=AnalyticsOut)
def cost_analytics(
    days: int = Query(30, ge=1, le=365),
    _: User = Depends(admin_user),
    db: Session = Depends(get_db),
):
    cutoff = datetime.now(UTC) - timedelta(days=days)
    rows = db.execute(
        select(QueryRecord, User.email)
        .join(User, User.id == QueryRecord.user_id)
        .where(QueryRecord.created_at >= cutoff)
        .order_by(QueryRecord.created_at.asc())
    ).all()

    totals = {
        "queries": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost": 0.0,
        "time": 0.0,
    }
    by_provider: dict[str, dict] = defaultdict(
        lambda: {
            "queries": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "time": 0.0,
        }
    )
    by_user: dict[int, dict] = defaultdict(
        lambda: {
            "email": "",
            "queries": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
            "time": 0.0,
        }
    )
    daily: dict[str, dict] = defaultdict(
        lambda: {"queries": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0}
    )

    for record, email in rows:
        values = {
            "queries": 1,
            "input_tokens": record.input_tokens,
            "output_tokens": record.output_tokens,
            "cost": record.estimated_cost,
            "time": record.response_time,
        }
        for key, value in values.items():
            totals[key] += value
        provider_entry = by_provider[record.provider]
        for key, value in values.items():
            provider_entry[key] += value
        user_entry = by_user[record.user_id]
        user_entry["email"] = email
        for key, value in values.items():
            user_entry[key] += value
        day = record.created_at.date().isoformat()
        daily_entry = daily[day]
        daily_entry["queries"] += 1
        daily_entry["input_tokens"] += record.input_tokens
        daily_entry["output_tokens"] += record.output_tokens
        daily_entry["cost"] += record.estimated_cost

    query_count = totals["queries"]
    average_time = round(totals["time"] / query_count, 3) if query_count else 0.0

    def summary(entry: dict) -> dict:
        return {
            "queries": entry["queries"],
            "input_tokens": entry["input_tokens"],
            "output_tokens": entry["output_tokens"],
            "estimated_cost": round(entry["cost"], 8),
            "average_response_time": round(entry["time"] / entry["queries"], 3)
            if entry["queries"]
            else 0.0,
        }

    return {
        "period_days": days,
        "currency": settings.cost_currency,
        "totals": {**summary(totals), "average_response_time": average_time},
        "by_provider": [
            {"provider": provider, **summary(entry)}
            for provider, entry in sorted(
                by_provider.items(), key=lambda item: item[1]["cost"], reverse=True
            )
        ],
        "by_user": [
            {"user_id": user_id, "user_email": entry["email"], **summary(entry)}
            for user_id, entry in sorted(
                by_user.items(), key=lambda item: item[1]["cost"], reverse=True
            )
        ],
        "daily": [
            {
                "date": day,
                "queries": entry["queries"],
                "input_tokens": entry["input_tokens"],
                "output_tokens": entry["output_tokens"],
                "estimated_cost": round(entry["cost"], 8),
            }
            for day, entry in sorted(daily.items())
        ],
    }


@router.get("/audit", response_model=AuditPage)
def audit_logs(
    page: int = Query(1, ge=1),
    page_size: int = Query(25, ge=1, le=100),
    action: str | None = Query(None, max_length=64),
    _: User = Depends(admin_user),
    db: Session = Depends(get_db),
):
    statement = select(AuditLog, User.email).outerjoin(
        User, User.id == AuditLog.actor_id
    )
    count_statement = select(func.count()).select_from(AuditLog)
    if action and action.strip():
        statement = statement.where(AuditLog.action == action.strip())
        count_statement = count_statement.where(AuditLog.action == action.strip())
    total = int(db.scalar(count_statement) or 0)
    rows = db.execute(
        statement.order_by(AuditLog.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    items = []
    for record, email in rows:
        details = None
        if record.details:
            try:
                parsed = json.loads(record.details)
                details = parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                details = None
        items.append(
            AuditLogOut(
                id=record.id,
                actor_id=record.actor_id,
                actor_email=email,
                action=record.action,
                entity_type=record.entity_type,
                entity_id=record.entity_id,
                client_ip=record.client_ip,
                details=details,
                created_at=record.created_at,
            )
        )
    return AuditPage(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        pages=max(1, math.ceil(total / page_size)),
    )
