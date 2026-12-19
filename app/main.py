from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.httpsredirect import HTTPSRedirectMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from sqlalchemy import delete, inspect, select

from app.api.routes import router
from app.core.config import settings
from app.core.database import SessionLocal, check_database, engine
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware, SecurityHeadersMiddleware
from app.core.ratelimit import limiter
from app.core.security import hash_password, validate_password_strength
from app.models import RefreshSession, User, utc_now
from app.services.ingestion import maybe_backfill
from app.services.speech import warmup as warmup_speech

configure_logging()
logger = logging.getLogger(__name__)


def bootstrap_initial_admin() -> None:
    """Create the first administrator from .env without a separate setup script.

    The bootstrap is intentionally one-way: once an administrator exists, the
    application never resets or overwrites that account from environment values.
    """
    if settings.app_env == "test":
        return
    email = (settings.admin_email or "").strip().lower()
    password = settings.admin_password or ""
    if not email:
        return

    with SessionLocal() as db:
        if db.scalar(select(User.id).where(User.role == "admin").limit(1)) is not None:
            return
        existing = db.scalar(select(User).where(User.email == email))
        if existing is not None:
            existing.role = "admin"
            existing.is_active = True
            existing.can_use_ai = True
            existing.token_version += 1
            db.commit()
            logger.info("Promoted configured ADMIN_EMAIL to administrator")
            return
        if not password:
            logger.warning(
                "No administrator exists. Set ADMIN_EMAIL and ADMIN_PASSWORD in .env."
            )
            return
        try:
            validate_password_strength(password)
        except ValueError as exc:
            logger.error("ADMIN_PASSWORD was rejected: %s", exc)
            return
        db.add(
            User(
                email=email,
                password_hash=hash_password(password),
                role="admin",
                can_use_ai=True,
            )
        )
        db.commit()
        logger.info("Initial administrator created from ADMIN_EMAIL")


@asynccontextmanager
async def lifespan(_: FastAPI):
    for path in (settings.upload_dir, settings.vector_dir, settings.backup_dir):
        Path(path).mkdir(parents=True, exist_ok=True)
    try:
        if not inspect(engine).has_table("users"):
            logger.warning(
                "Database schema is not initialized. Run: alembic upgrade head"
            )
        else:
            with SessionLocal() as db:
                db.execute(
                    delete(RefreshSession).where(RefreshSession.expires_at < utc_now())
                )
                db.commit()
            bootstrap_initial_admin()
        check_database()
        if inspect(engine).has_table("documents"):
            with SessionLocal() as db:
                maybe_backfill(db)
    except Exception:
        logger.exception("Database readiness check failed")
    # Warm the speech models in the background so the first STT/TTS request
    # after a restart does not pay the model download/load cost.
    if settings.speech_warmup and settings.app_env != "test":
        warmup_speech()
    if not any(
        [settings.openai_api_key, settings.anthropic_api_key, settings.google_api_key]
    ):
        logger.warning(
            "No AI provider API key is configured; document chat will be unavailable"
        )
    yield


_docs_enabled = settings.docs_enabled
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Private, role-controlled document chat with retrieval-augmented answers. Created by Himanshu Suthar.",
    docs_url=f"{settings.api_prefix}/docs" if _docs_enabled else None,
    redoc_url=f"{settings.api_prefix}/redoc" if _docs_enabled else None,
    openapi_url=f"{settings.api_prefix}/openapi.json" if _docs_enabled else None,
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Middleware runs in reverse registration order: CORS is outermost here.
app.add_middleware(SlowAPIMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=settings.trusted_host_list or ["*"]
)
if settings.https_redirect:
    app.add_middleware(HTTPSRedirectMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
    max_age=600,
)

app.include_router(router, prefix=settings.api_prefix)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = []
    for error in exc.errors():
        errors.append(
            {
                "type": error.get("type"),
                "loc": list(error.get("loc", [])),
                "msg": error.get("msg"),
            }
        )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "detail": errors,
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled request error", extra={"path": request.url.path})
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "An unexpected error occurred",
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.get("/health/live", tags=["health"])
def liveness():
    return {
        "status": "ok",
        "version": settings.app_version,
        "environment": settings.app_env,
    }


@app.get("/health/ready", tags=["health"])
def readiness():
    try:
        check_database()
    except Exception:
        logger.exception("Readiness check failed")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "unavailable", "database": "down"},
        )
    return {"status": "ok", "database": "up", "version": settings.app_version}


@app.get("/health", tags=["health"], include_in_schema=False)
def health():
    return readiness()


@app.get("/", include_in_schema=False)
def root():
    return {"name": settings.app_name, "version": settings.app_version}
