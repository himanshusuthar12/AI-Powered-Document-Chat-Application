from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.api.deps import client_ip, current_user
from app.core.config import settings
from app.core.database import get_db
from app.core.ratelimit import limiter
from app.core.security import (
    as_utc,
    create_access_token,
    hash_password,
    hash_refresh_token,
    new_refresh_token,
    refresh_expiry,
    validate_password_strength,
    verify_dummy_password,
    verify_password,
)
from app.models import RefreshSession, User, utc_now
from app.schemas import (
    ChangePassword,
    LoginRequest,
    SessionInfo,
    SessionList,
    UserOut,
)
from app.services.audit import record_audit

router = APIRouter(prefix="/auth", tags=["authentication"])
REFRESH_COOKIE_PATH = f"{settings.api_prefix}/auth"


def _cookie_options() -> dict:
    options = {
        "httponly": True,
        "secure": settings.cookie_secure,
        "samesite": settings.cookie_samesite,
        "path": "/",
    }
    if settings.cookie_domain:
        options["domain"] = settings.cookie_domain
    return options


def _set_auth_cookies(
    response: Response, access_token: str, refresh_token: str
) -> None:
    options = _cookie_options()
    response.set_cookie(
        "access_token",
        access_token,
        max_age=settings.access_token_minutes * 60,
        **options,
    )
    refresh_options = {**options, "path": REFRESH_COOKIE_PATH}
    response.set_cookie(
        "refresh_token",
        refresh_token,
        max_age=settings.refresh_token_days * 86400,
        **refresh_options,
    )
    response.headers["Cache-Control"] = "no-store"


def _clear_auth_cookies(response: Response) -> None:
    options = _cookie_options()
    response.delete_cookie("access_token", **options)
    response.delete_cookie("refresh_token", **{**options, "path": REFRESH_COOKIE_PATH})


def _new_session(db: Session, user_id: int, request: Request) -> str:
    token = new_refresh_token()
    db.add(
        RefreshSession(
            user_id=user_id,
            token_hash=hash_refresh_token(token),
            expires_at=refresh_expiry(),
            user_agent=(request.headers.get("user-agent") or "")[:255] or None,
            client_ip=client_ip(request),
        )
    )
    return token


def _revoke_all_sessions(db: Session, user_id: int) -> None:
    now = utc_now()
    for session in db.scalars(
        select(RefreshSession).where(
            RefreshSession.user_id == user_id,
            RefreshSession.revoked_at.is_(None),
        )
    ):
        session.revoked_at = now


@router.post("/login", response_model=UserOut)
@limiter.limit("5/minute")
def login(
    request: Request,
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
):
    email = payload.email.lower().strip()
    user = db.scalar(select(User).where(User.email == email))
    if user is None:
        verify_dummy_password(payload.password)
        record_audit(
            db,
            None,
            "login_failed",
            "user",
            None,
            client_ip(request),
            {"reason": "unknown_account"},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password"
        )

    password_ok = verify_password(payload.password, user.password_hash)
    if not password_ok or not user.is_active:
        record_audit(
            db,
            user.id,
            "login_failed",
            "user",
            user.id,
            client_ip(request),
            {"reason": "inactive" if password_ok else "bad_password"},
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password"
        )

    now = utc_now()
    db.execute(
        delete(RefreshSession).where(
            RefreshSession.user_id == user.id,
            RefreshSession.expires_at < now,
        )
    )
    refresh = _new_session(db, user.id, request)
    user.last_login_at = now
    record_audit(db, user.id, "login_succeeded", "user", user.id, client_ip(request))
    db.commit()
    _set_auth_cookies(
        response, create_access_token(user.id, user.token_version), refresh
    )
    return user


@router.post("/refresh", response_model=UserOut)
def refresh(request: Request, response: Response, db: Session = Depends(get_db)):
    token = request.cookies.get("refresh_token")
    if not token:
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh session required"
        )

    session = db.scalar(
        select(RefreshSession).where(
            RefreshSession.token_hash == hash_refresh_token(token)
        )
    )
    if session is None:
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh session expired"
        )

    now = datetime.now(UTC)
    if session.revoked_at is not None:
        # A revoked token being presented again indicates replay or a lost
        # rotation race. Revoke the whole family and require a fresh login.
        _revoke_all_sessions(db, session.user_id)
        record_audit(
            db,
            session.user_id,
            "refresh_reuse_detected",
            "session",
            session.id,
            client_ip(request),
        )
        db.commit()
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh session is no longer valid",
        )

    expiry = as_utc(session.expires_at)
    if expiry is None or expiry <= now:
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh session expired"
        )

    user = db.get(User, session.user_id)
    if user is None or not user.is_active:
        _clear_auth_cookies(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Account is unavailable"
        )

    session.revoked_at = now
    new_token = _new_session(db, user.id, request)
    db.commit()
    _set_auth_cookies(
        response, create_access_token(user.id, user.token_version), new_token
    )
    return user


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    token = request.cookies.get("refresh_token")
    if token:
        session = db.scalar(
            select(RefreshSession).where(
                RefreshSession.token_hash == hash_refresh_token(token)
            )
        )
        if session and session.revoked_at is None:
            session.revoked_at = utc_now()
            db.commit()
    _clear_auth_cookies(response)


@router.post("/logout-all", status_code=status.HTTP_204_NO_CONTENT)
def logout_all(
    request: Request,
    response: Response,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    _revoke_all_sessions(db, user.id)
    user.token_version += 1
    record_audit(db, user.id, "logout_all", "user", user.id, client_ip(request))
    db.commit()
    _clear_auth_cookies(response)


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user


@router.get("/sessions", response_model=SessionList)
def sessions(
    request: Request, user: User = Depends(current_user), db: Session = Depends(get_db)
):
    current_hash = (
        hash_refresh_token(request.cookies.get("refresh_token", ""))
        if request.cookies.get("refresh_token")
        else None
    )
    rows = db.scalars(
        select(RefreshSession)
        .where(
            RefreshSession.user_id == user.id,
            RefreshSession.revoked_at.is_(None),
            RefreshSession.expires_at > datetime.now(UTC),
        )
        .order_by(RefreshSession.created_at.desc())
    ).all()
    return {
        "sessions": [
            SessionInfo(
                id=session.id,
                created_at=session.created_at,
                expires_at=session.expires_at,
                user_agent=session.user_agent,
                client_ip=session.client_ip,
                current=session.token_hash == current_hash,
            )
            for session in rows
        ]
    }


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def revoke_session(
    session_id: int,
    request: Request,
    response: Response,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    session = db.scalar(
        select(RefreshSession).where(
            RefreshSession.id == session_id,
            RefreshSession.user_id == user.id,
        )
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Session not found"
        )
    is_current = (
        request.cookies.get("refresh_token")
        and hash_refresh_token(request.cookies["refresh_token"]) == session.token_hash
    )
    session.revoked_at = utc_now()
    record_audit(
        db, user.id, "session_revoked", "session", session.id, client_ip(request)
    )
    db.commit()
    if is_current:
        _clear_auth_cookies(response)


@router.post("/change-password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(
    payload: ChangePassword,
    request: Request,
    response: Response,
    user: User = Depends(current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(payload.current_password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect",
        )
    validate_password_strength(payload.new_password)
    user.password_hash = hash_password(payload.new_password)
    user.token_version += 1
    _revoke_all_sessions(db, user.id)
    record_audit(db, user.id, "password_changed", "user", user.id, client_ip(request))
    db.commit()
    _clear_auth_cookies(response)
