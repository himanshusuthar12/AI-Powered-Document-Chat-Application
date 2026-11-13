"""Request-scoped security, origin checks and observability headers."""

from __future__ import annotations

import logging
import time
import uuid
from urllib.parse import urlsplit

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.config import settings

logger = logging.getLogger("app.request")
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}
REQUEST_ID_HEADER = "X-Request-ID"


def _security_headers(response: Response) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
    )
    response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    response.headers.setdefault("Cross-Origin-Resource-Policy", "same-site")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "script-src 'self' https://cdn.jsdelivr.net; frame-ancestors 'none'",
    )
    if settings.is_production:
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        _security_headers(response)
        if request.url.path.startswith(f"{settings.api_prefix}/auth"):
            response.headers["Cache-Control"] = "no-store"
        return response


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assign request IDs, enforce origin/body limits and emit access logs."""

    def __init__(self, app):
        super().__init__(app)
        self.allowed_origins = set(settings.cors_origins)

    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER, "")
        if not request_id or len(request_id) > 128:
            request_id = uuid.uuid4().hex
        request.state.request_id = request_id

        origin = request.headers.get("origin")
        if request.method in UNSAFE_METHODS and origin:
            normalized = (
                f"{urlsplit(origin).scheme}://{urlsplit(origin).netloc}".rstrip("/")
            )
            if normalized not in self.allowed_origins:
                response = JSONResponse(
                    {"detail": "Request origin is not allowed"}, status_code=403
                )
                response.headers[REQUEST_ID_HEADER] = request_id
                _security_headers(response)
                return response

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > settings.max_request_mb * 1024 * 1024:
                    response = JSONResponse(
                        {
                            "detail": f"Request body exceeds the {settings.max_request_mb} MB limit"
                        },
                        status_code=413,
                    )
                    response.headers[REQUEST_ID_HEADER] = request_id
                    _security_headers(response)
                    return response
            except ValueError:
                response = JSONResponse(
                    {"detail": "Invalid Content-Length header"}, status_code=400
                )
                response.headers[REQUEST_ID_HEADER] = request_id
                _security_headers(response)
                return response

        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        response.headers[REQUEST_ID_HEADER] = request_id
        logger.info(
            "%s %s %s %.1fms request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response
