from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import admin_user, client_ip
from app.core.database import get_db
from app.core.ratelimit import limiter
from app.core.security import hash_password
from app.models import RefreshSession, User, utc_now
from app.schemas import PasswordReset, UserCreate, UserOut, UserUpdate
from app.services.audit import record_audit

router = APIRouter(prefix="/users", tags=["user management"])


def _revoke_sessions(db: Session, user_id: int) -> None:
    now = utc_now()
    for session in db.scalars(
        select(RefreshSession).where(
            RefreshSession.user_id == user_id,
            RefreshSession.revoked_at.is_(None),
        )
    ):
        session.revoked_at = now


def _active_admin_count(db: Session) -> int:
    return int(
        db.scalar(
            select(func.count())
            .select_from(User)
            .where(User.role == "admin", User.is_active.is_(True))
        )
        or 0
    )


@router.get("", response_model=list[UserOut])
def list_users(
    q: str | None = None,
    role: str | None = None,
    _: User = Depends(admin_user),
    db: Session = Depends(get_db),
):
    statement = select(User)
    if q and q.strip():
        statement = statement.where(User.email.ilike(f"%{q.strip()}%"))
    if role in {"admin", "user"}:
        statement = statement.where(User.role == role)
    return list(db.scalars(statement.order_by(User.created_at.desc())).all())


@router.post("", response_model=UserOut, status_code=status.HTTP_201_CREATED)
@limiter.limit("30/minute")
def create_user(
    request: Request,
    payload: UserCreate,
    admin: User = Depends(admin_user),
    db: Session = Depends(get_db),
):
    email = payload.email.lower().strip()
    if db.scalar(select(User.id).where(User.email == email)):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Email is already registered"
        )
    user = User(
        email=email,
        password_hash=hash_password(payload.password),
        role=payload.role,
        can_use_ai=payload.can_use_ai,
    )
    db.add(user)
    try:
        db.flush()
        record_audit(
            db,
            admin.id,
            "user_created",
            "user",
            user.id,
            client_ip(request),
            {"email": email, "role": payload.role, "can_use_ai": payload.can_use_ai},
        )
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Email is already registered"
        ) from exc
    db.refresh(user)
    return user


@router.patch("/{user_id}", response_model=UserOut)
def update_user(
    request: Request,
    user_id: int,
    payload: UserUpdate,
    admin: User = Depends(admin_user),
    db: Session = Depends(get_db),
):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found"
        )
    changes = payload.model_dump(exclude_unset=True)
    if not changes:
        return user
    if user.id == admin.id and (
        changes.get("role") == "user" or changes.get("is_active") is False
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="You cannot remove your own administrator access",
        )
    if (
        user.role == "admin"
        and user.is_active
        and ("role" in changes or changes.get("is_active") is False)
        and _active_admin_count(db) <= 1
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one active administrator is required",
        )

    for key, value in changes.items():
        setattr(user, key, value)
    if changes.get("role") is not None or changes.get("is_active") is False:
        user.token_version += 1
        _revoke_sessions(db, user.id)
    record_audit(
        db,
        admin.id,
        "user_updated",
        "user",
        user.id,
        client_ip(request),
        {"changes": changes},
    )
    db.commit()
    db.refresh(user)
    return user


@router.post("/{user_id}/reset-password", status_code=status.HTTP_204_NO_CONTENT)
def reset_password(
    request: Request,
    user_id: int,
    payload: PasswordReset,
    admin: User = Depends(admin_user),
    db: Session = Depends(get_db),
):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="User not found"
        )
    user.password_hash = hash_password(payload.password)
    user.token_version += 1
    _revoke_sessions(db, user.id)
    record_audit(db, admin.id, "password_reset", "user", user.id, client_ip(request))
    db.commit()
