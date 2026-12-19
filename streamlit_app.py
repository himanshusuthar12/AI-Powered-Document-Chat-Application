"""Streamlit UI for the Document Intelligence API.

An alternative client for the same FastAPI backend the React app uses. It
reuses every endpoint unchanged: cookie-based authentication with automatic
token refresh, provider-gated chat with local-retrieval fallback, document
management, and the administrator console (users, history, cost).

Run from the project root (AI-Powered Document Chat Application):

    .venv\\Scripts\\python -m streamlit run streamlit_app.py

The backend URL is resolved in this order: the ``DCA_API_URL`` environment
variable, ``VITE_PROXY_TARGET`` from the ``.env`` file in the project root,
then ``http://127.0.0.1:8000``.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import html
import threading
import time
from pathlib import Path
from typing import Any

import requests
import streamlit as st
import streamlit.components.v1 as components

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

API_DIR = Path(__file__).resolve().parent


def resolve_api_url() -> str:
    """Pick the backend base URL without importing the backend settings."""
    import os

    from_env = os.environ.get("DCA_API_URL", "").strip()
    if from_env:
        return from_env.rstrip("/")

    env_file = API_DIR / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("VITE_PROXY_TARGET="):
                value = stripped.partition("=")[2].strip()
                if value:
                    return value.rstrip("/")
    return "http://127.0.0.1:8000"


API_URL = resolve_api_url()

STORAGE_SYMBOLS = ("B", "KB", "MB", "GB")


def format_bytes(size: float) -> str:
    value = float(size)
    for symbol in STORAGE_SYMBOLS:
        if value < 1024 or symbol == STORAGE_SYMBOLS[-1]:
            return f"{value:.0f} {symbol}" if symbol == "B" else f"{value:.1f} {symbol}"
        value /= 1024
    return f"{value:.1f} GB"


def format_timestamp(value: str | None) -> str:
    if not value:
        return "-"
    return value.replace("T", " ").partition(".")[0]


# --------------------------------------------------------------------------
# API client
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------


class ApiClient:
    """Thin HTTP client holding the backend cookie session for one UI user.

    The backend authenticates with HttpOnly cookies and rotates the refresh
    token on every use, so a 401 is resolved by calling ``/auth/refresh``
    once and retrying. A lock serializes calls because rotation is not
    idempotent: presenting the same refresh token twice revokes the family.
    """

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.http = requests.Session()
        self.lock = threading.Lock()

    def _url(self, path: str) -> str:
        return f"{self.base_url}/api{path}"

    def request(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        data: dict | None = None,
        files: dict | None = None,
        params: dict | None = None,
        retry_on_auth: bool = True,
    ) -> requests.Response:
        with self.lock:
            response = self.http.request(
                method,
                self._url(path),
                json=json,
                data=data,
                files=files,
                params=params,
                timeout=180,
            )
            if (
                response.status_code == 401
                and retry_on_auth
                and path != "/auth/refresh"
            ):
                refreshed = self.http.post(self._url("/auth/refresh"), timeout=60)
                if refreshed.ok:
                    # The refresh token rotates on every use; remember the new
                    # pair so the browser copy can be updated on this rerun.
                    st.session_state["auth_tokens"] = self.token_cookies()
                    response = self.http.request(
                        method,
                        self._url(path),
                        json=json,
                        data=data,
                        files=files,
                        params=params,
                        timeout=180,
                    )
        if response.status_code == 401 and path != "/auth/login":
            # Built-in type on purpose: it survives Streamlit module reloads
            # while a cached client keeps raising across reruns.
            raise PermissionError("Session expired")
        return response

    def get(self, path: str, **kwargs: Any) -> Any:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> Any:
        return self.request("POST", path, **kwargs)

    def patch(self, path: str, **kwargs: Any) -> Any:
        return self.request("PATCH", path, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> Any:
        return self.request("DELETE", path, **kwargs)

    @staticmethod
    def detail(response: requests.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return f"Request failed with status {response.status_code}"
        detail = payload.get("detail")
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list):
            first = detail[0] if detail else {}
            message = first.get("msg") if isinstance(first, dict) else None
            return str(message or "Request failed")
        return "Request failed"

    # -- typed helpers -----------------------------------------------------

    def _token(self, name: str) -> str:
        """Read a token without tripping over duplicate cookie domains/paths."""
        value = ""
        for cookie in self.http.cookies:
            if cookie.name == name and cookie.value:
                value = cookie.value
        return value

    def _clear_tokens(self) -> None:
        for cookie in list(self.http.cookies):
            if cookie.name in {"access_token", "refresh_token"}:
                with contextlib.suppress(KeyError):
                    self.http.cookies.clear(cookie.domain, cookie.path, cookie.name)

    def login(self, email: str, password: str) -> dict:
        # A fresh login replaces any cookies left over from an earlier session
        # in this browser tab; otherwise duplicate ``access_token`` cookies
        # would make the jar raise CookieConflictError on the next read.
        self._clear_tokens()
        response = self.post(
            "/auth/login",
            json={"email": email, "password": password},
            retry_on_auth=False,
        )
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def token_cookies(self) -> tuple[str, str]:
        """The access/refresh tokens currently held by the cookie jar."""
        return self._token("access_token"), self._token("refresh_token")

    def set_token_cookies(self, access: str, refresh: str) -> None:
        """Reinstall tokens (used when restoring a session after a reload).

        The refresh token is scoped to ``/api/auth`` exactly like the backend
        sets it, so it is only sent to the refresh endpoint.
        """
        self._clear_tokens()
        if access:
            self.http.cookies.set("access_token", access, path="/")
        if refresh:
            self.http.cookies.set("refresh_token", refresh, path="/api/auth")

    def logout(self) -> None:
        self.post("/auth/logout", retry_on_auth=False)

    def me(self) -> dict:
        return self.get("/auth/me").json()

    def providers(self) -> dict:
        return self.get("/providers").json()

    def documents(
        self,
        scope: str | None = None,
        owner_id: int | None = None,
    ) -> list[dict]:
        params: dict[str, Any] = {}
        if scope:
            params["scope"] = scope
        if owner_id is not None:
            params["owner_id"] = owner_id
        return self.get("/documents", params=params or None).json()

    def upload_document(self, file_name: str, data: bytes) -> dict:
        response = self.post("/documents", files={"file": (file_name, data)})
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def reprocess_document(self, document_id: int) -> dict:
        response = self.post(f"/documents/{document_id}/reprocess")
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def delete_document(self, document_id: int) -> None:
        response = self.delete(f"/documents/{document_id}")
        if not response.ok:
            raise ValueError(self.detail(response))

    def chat(
        self,
        question: str,
        provider: str,
        model_name: str,
        document_ids: list[int],
        owner_ids: list[int] | None = None,
    ) -> dict:
        body: dict[str, Any] = {
            "question": question,
            "provider": provider,
            "model_name": model_name,
            "document_ids": document_ids,
        }
        if owner_ids is not None:
            body["owner_ids"] = owner_ids
        response = self.post("/chat", json=body)
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def speech_providers(self) -> dict:
        return self.get("/speech/providers").json()

    def transcribe(self, audio: bytes, filename: str, provider: str = "auto") -> dict:
        response = self.post(
            "/speech/transcribe",
            files={"file": (filename, audio)},
            data={"provider": provider},
            retry_on_auth=True,
        )
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def tts(self, text: str, provider: str = "auto") -> tuple[bytes, str]:
        response = self.post("/speech/tts", json={"text": text, "provider": provider})
        if not response.ok:
            raise ValueError(self.detail(response))
        mime = response.headers.get("Content-Type", "audio/wav").split(";")[0]
        return response.content, mime

    def buddy_status(self) -> dict:
        return self.get("/buddy/status").json()

    def buddy_message(self, message: str, awake: bool = False) -> dict:
        response = self.post(
            "/buddy/message", json={"message": message, "awake": awake}
        )
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def buddy_chat(
        self,
        message: str,
        awake: bool = False,
        provider: str | None = None,
        model_name: str | None = None,
        document_mode: bool = False,
        document_ids: list[int] | None = None,
        owner_ids: list[int] | None = None,
    ) -> dict:
        body: dict[str, Any] = {
            "message": message,
            "awake": awake,
            "document_mode": bool(document_mode),
        }
        if provider:
            body["provider"] = provider
        if model_name:
            body["model_name"] = model_name
        if document_ids:
            body["document_ids"] = document_ids
        if owner_ids:
            body["owner_ids"] = owner_ids
        response = self.post("/buddy/chat", json=body)
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def history(self, page: int, page_size: int, filters: dict) -> dict:
        return self.get(
            "/history",
            params={"page": page, "page_size": page_size, **filters},
        ).json()

    def analytics(self, days: int) -> dict:
        return self.get("/analytics", params={"days": days}).json()

    def users(self, q: str | None = None, role: str | None = None) -> list[dict]:
        params = {key: value for key, value in (("q", q), ("role", role)) if value}
        return self.get("/users", params=params).json()

    def create_user(
        self, email: str, password: str, role: str, can_use_ai: bool
    ) -> dict:
        response = self.post(
            "/users",
            json={
                "email": email,
                "password": password,
                "role": role,
                "can_use_ai": can_use_ai,
            },
        )
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def update_user(self, user_id: int, changes: dict) -> dict:
        response = self.patch(f"/users/{user_id}", json=changes)
        if not response.ok:
            raise ValueError(self.detail(response))
        return response.json()

    def reset_password(self, user_id: int, password: str) -> None:
        response = self.post(
            f"/users/{user_id}/reset-password", json={"password": password}
        )
        if not response.ok:
            raise ValueError(self.detail(response))

    def change_password(self, current: str, new: str) -> None:
        response = self.post(
            "/auth/change-password",
            json={"current_password": current, "new_password": new},
        )
        if not response.ok:
            raise ValueError(self.detail(response))

    def backend_ready(self) -> bool:
        try:
            return requests.get(f"{self.base_url}/health/ready", timeout=5).ok
        except requests.RequestException:
            return False


# The client is created per Streamlit session in main(); it must never be
# shared across sessions because each one owns a distinct cookie jar.


# --------------------------------------------------------------------------
# Theming
# --------------------------------------------------------------------------

THEME_VARIABLES = {
    "dark": {
        "bg": "#07080D",
        "bg_soft": "#0B0D14",
        "sidebar": "rgba(11, 13, 20, 0.96)",
        "border": "rgba(255, 255, 255, 0.08)",
        "border_strong": "rgba(255, 255, 255, 0.14)",
        "card": "rgba(16, 19, 30, 0.68)",
        "card_hover": "rgba(23, 27, 42, 0.82)",
        "text": "#E2E8F0",
        "muted": "#94A3B8",
        "accent": "#6366F1",
        "accent2": "#8B5CF6",
        "accent_text": "#FFFFFF",
        "input": "#0B0D14",
        "chip": "rgba(255, 255, 255, 0.04)",
        "grid": "rgba(255, 255, 255, 0.018)",
        "ambient1": "rgba(99, 102, 241, 0.10)",
        "ambient2": "rgba(139, 92, 246, 0.09)",
        "glow": "rgba(99, 102, 241, 0.35)",
        "shadow": "rgba(0, 0, 0, 0.45)",
    },
    "light": {
        "bg": "#F5F7FB",
        "bg_soft": "#FFFFFF",
        "sidebar": "rgba(255, 255, 255, 0.96)",
        "border": "rgba(15, 23, 42, 0.10)",
        "border_strong": "rgba(15, 23, 42, 0.18)",
        "card": "rgba(255, 255, 255, 0.86)",
        "card_hover": "#F1F5F9",
        "text": "#0F172A",
        "muted": "#64748B",
        "accent": "#4F46E5",
        "accent2": "#7C3AED",
        "accent_text": "#FFFFFF",
        "input": "#FFFFFF",
        "chip": "rgba(15, 23, 42, 0.04)",
        "grid": "rgba(15, 23, 42, 0.035)",
        "ambient1": "rgba(99, 102, 241, 0.10)",
        "ambient2": "rgba(139, 92, 246, 0.08)",
        "glow": "rgba(79, 70, 229, 0.22)",
        "shadow": "rgba(15, 23, 42, 0.12)",
    },
}

THEME_CSS_TEMPLATE = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* ---------------------------------------------------------------- frame */
    .stApp {
        background-color: {bg};
        background-image:
            radial-gradient(circle at 18% 0%, {ambient1} 0%, transparent 45%),
            radial-gradient(circle at 82% 8%, {ambient2} 0%, transparent 42%),
            linear-gradient({grid} 1px, transparent 1px),
            linear-gradient(90deg, {grid} 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 40px 40px, 40px 40px;
        background-attachment: fixed;
        color: {text};
        --primary-color: {accent};
        --primary: {accent};
        --text-color: {text};
        --background-color: {bg};
    }
    html, body, .stApp, .stApp * {
        font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
    }
    /* Keep Streamlit's own Material icon glyphs working despite the global font. */
    [data-testid="stIconMaterial"] {
        font-family: 'Material Symbols Rounded' !important;
    }
    code, pre, kbd, .dca-mono, .dca-card-value {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { background: transparent; }
    [data-testid="stAppDeployButton"], [data-testid="stStatusWidget"],
    #MainMenu, footer { display: none !important; }
    .stApp .block-container, .stMainBlockContainer {
        max-width: 1240px;
        padding-top: 0rem;
        padding-bottom: 7.5rem;
    }

    /* ---------------------------------------------------------------- sidebar */
    section[data-testid="stSidebar"] {
        background: {sidebar};
        border-right: 1px solid {border};
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    section[data-testid="stSidebar"] > div { background: transparent; }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding: 1rem 0.9rem 1.4rem;
    }
    section[data-testid="stSidebar"] hr { border-color: {border}; margin: 0.75rem 0; }
    section[data-testid="stSidebar"] * { color: {text}; }
    section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: {muted} !important;
    }

    .dca-brand {
        display: flex; align-items: center; gap: 12px;
        padding: 4px 2px 12px;
    }
    .dca-brand-logo {
        width: 38px; height: 38px; border-radius: 12px;
        display: grid; place-items: center; flex: 0 0 auto;
        font-size: 1.05rem; color: #fff;
        background: linear-gradient(135deg, {accent}, {accent2});
        box-shadow: 0 8px 24px {glow};
    }
    .dca-brand-name {
        font-size: 0.98rem; font-weight: 650; letter-spacing: -0.01em;
        color: {text}; line-height: 1.2;
    }
    .dca-brand-sub {
        font-size: 0.68rem; color: {muted};
        font-family: 'JetBrains Mono', monospace; letter-spacing: 0.02em;
    }
    .dca-api-pill {
        display: flex; align-items: center; justify-content: space-between;
        gap: 8px; padding: 8px 12px; border-radius: 12px;
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.20);
        font-size: 0.74rem; font-weight: 600; color: #6EE7B7;
    }
    .dca-api-pill.offline {
        background: rgba(239, 68, 68, 0.08);
        border-color: rgba(239, 68, 68, 0.22); color: #FCA5A5;
    }
    .dca-api-dot {
        width: 7px; height: 7px; border-radius: 50%;
        background: #34D399; box-shadow: 0 0 8px #34D399;
        display: inline-block; margin-right: 7px;
    }
    .dca-api-pill.offline .dca-api-dot { background: #F87171; box-shadow: 0 0 8px #F87171; }
    .dca-api-latency { color: {muted}; font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; }
    .dca-section-label {
        margin: 18px 2px 7px;
        font-size: 0.62rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.14em; color: {muted};
    }

    /* sidebar nav: only the radio right after the nav anchor becomes icon pills */
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioGroup"] {
        gap: 6px; display: flex; flex-direction: column;
    }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioOption"] {
        display: flex; align-items: center; gap: 10px;
        padding: 9px 12px; border-radius: 12px;
        border: 1px solid transparent;
        color: {muted};
        cursor: pointer;
        transition: background 0.18s ease, border-color 0.18s ease, color 0.18s ease;
    }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioOption"] > div > div:first-child {
        display: none !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.86rem; font-weight: 500; color: inherit;
    }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioOption"]:hover {
        background: {chip}; color: {text};
    }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioOption"][data-selected="true"] {
        background: linear-gradient(90deg, rgba(99, 102, 241, 0.16), rgba(139, 92, 246, 0.05));
        border-color: rgba(99, 102, 241, 0.30);
        color: #FFFFFF;
        box-shadow: inset 3px 0 0 {accent2};
    }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioGroup"] > div:nth-child(1) [data-testid="stRadioOption"]::before { content: "💬"; font-size: 0.95rem; }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioGroup"] > div:nth-child(2) [data-testid="stRadioOption"]::before { content: "🎙"; font-size: 0.95rem; }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioGroup"] > div:nth-child(3) [data-testid="stRadioOption"]::before { content: "📁"; font-size: 0.95rem; }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioGroup"] > div:nth-child(4) [data-testid="stRadioOption"]::before { content: "📊"; font-size: 0.95rem; }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioGroup"] > div:nth-child(5) [data-testid="stRadioOption"]::before { content: "👥"; font-size: 0.95rem; }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioGroup"] > div:nth-child(1) [data-testid="stRadioOption"]::after {
        content: "AI"; margin-left: auto; font-size: 0.58rem; font-weight: 700;
        letter-spacing: 0.04em; padding: 2px 6px; border-radius: 6px;
        color: #A5B4FC; background: rgba(99, 102, 241, 0.18);
    }
    section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(.dca-nav-anchor) + div[data-testid="stElementContainer"] [data-testid="stRadioGroup"] > div:nth-child(2) [data-testid="stRadioOption"]::after {
        content: "Voice"; margin-left: auto; font-size: 0.58rem; font-weight: 700;
        letter-spacing: 0.04em; padding: 2px 6px; border-radius: 6px;
        color: #C4B5FD; background: rgba(139, 92, 246, 0.18);
    }

    .dca-profile-card {
        display: flex; align-items: center; gap: 10px;
        margin-top: 14px; padding: 10px;
        border: 1px solid {border}; border-radius: 14px;
        background: {chip};
    }
    .dca-avatar {
        width: 36px; height: 36px; border-radius: 11px;
        display: grid; place-items: center; flex: 0 0 auto;
        font-size: 0.72rem; font-weight: 700; color: #fff;
        background: linear-gradient(135deg, #818CF8, #7C3AED);
        box-shadow: 0 6px 18px {glow};
    }
    .dca-profile-name { font-size: 0.8rem; font-weight: 600; color: {text}; line-height: 1.25; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .dca-profile-role { font-size: 0.68rem; color: {muted}; }
    .dca-credit {
        margin: 14px 0 4px; padding-top: 12px;
        border-top: 1px solid {border};
        font-size: 0.68rem; color: {muted}; text-align: center;
    }
    .dca-credit strong { color: {text}; font-weight: 600; }

    /* ------------------------------------------------------------- typography */
    h1, h2, h3, h4 { color: {text} !important; font-weight: 650; letter-spacing: -0.02em; }
    p, li, span, .stMarkdown { color: {text}; }
    [data-testid="stCaptionContainer"], .stCaption { color: {muted} !important; }
    a { color: #A5B4FC; }
    code, pre { color: {text} !important; background: {chip} !important; border-radius: 8px; }
    hr { border-color: {border} !important; }

    .dca-topbar {
        position: sticky; top: 0; z-index: 25;
        display: flex; align-items: center; justify-content: space-between;
        gap: 12px; padding: 10px 2px 14px; margin-bottom: 12px;
        border-bottom: 1px solid {border};
        background: linear-gradient(180deg, {bg} 30%, transparent);
        backdrop-filter: blur(12px);
    }
    .dca-crumb {
        display: flex; align-items: center; gap: 7px;
        font-size: 0.72rem; color: {muted};
    }
    .dca-crumb strong { color: {text}; font-weight: 600; }
    .dca-crumb-sep { color: {muted}; opacity: 0.6; }
    .dca-top-chip {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 5px 10px; border-radius: 9px;
        border: 1px solid {border}; background: {chip};
        font-size: 0.68rem; color: {muted};
    }
    .dca-top-chip .dca-api-dot { margin-right: 0; }
    .dca-top-chip.offline {
        background: rgba(239, 68, 68, 0.08);
        border-color: rgba(239, 68, 68, 0.22); color: #FCA5A5;
    }
    .dca-top-chip.offline .dca-api-dot { background: #F87171; box-shadow: 0 0 8px #F87171; }

    .dca-page-head { margin: 4px 0 18px; }
    .dca-eyebrow {
        font-size: 0.62rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.16em; color: {muted}; margin-bottom: 5px;
    }
    .dca-page-title {
        margin: 0; font-size: 1.65rem; line-height: 1.15;
        font-weight: 650; letter-spacing: -0.025em; color: {text};
    }
    .dca-page-sub { margin-top: 5px; font-size: 0.86rem; color: {muted}; }

    /* -------------------------------------------------------------- chat hero */
    .dca-hero {
        display: flex; flex-direction: column; align-items: center;
        text-align: center; padding: 34px 8px 18px;
    }
    .dca-hero-icon {
        width: 62px; height: 62px; border-radius: 20px;
        display: grid; place-items: center; font-size: 1.65rem;
        color: #C7D2FE;
        background: {card};
        border: 1px solid rgba(99, 102, 241, 0.32);
        box-shadow: 0 0 45px {glow};
        backdrop-filter: blur(18px);
        margin-bottom: 18px;
    }
    .dca-hero-title {
        margin: 0; font-size: clamp(1.6rem, 3vw, 2.35rem);
        line-height: 1.12; font-weight: 650; letter-spacing: -0.03em;
        color: {text};
    }
    .dca-hero-sub {
        margin: 10px auto 0; max-width: 620px;
        font-size: 0.9rem; line-height: 1.55; color: {muted};
    }
    .dca-context-pill {
        display: inline-flex; align-items: center; flex-wrap: wrap;
        justify-content: center; gap: 7px; margin-top: 18px;
        padding: 7px 13px; border-radius: 999px;
        border: 1px solid {border}; background: {card};
        font-size: 0.72rem; color: {muted};
        backdrop-filter: blur(14px);
    }
    .dca-context-pill .dca-context-dot {
        width: 6px; height: 6px; border-radius: 50%;
        background: {accent}; box-shadow: 0 0 8px {accent};
    }
    .dca-context-pill strong { color: #C7D2FE; font-weight: 600; }
    .dca-context-pill .dca-sep { opacity: 0.45; }
    .dca-context-pill .dca-scope { color: #C4B5FD; }

    /* suggested prompts: cards inside the columns block right after the anchor */
    div[data-testid="stElementContainer"]:has(.dca-suggest-anchor) + div[data-testid="stLayoutWrapper"] div[data-testid="stButton"] button {
        min-height: 76px; height: auto;
        justify-content: flex-start; text-align: left;
        padding: 15px 16px; border-radius: 16px;
        background: {card}; border: 1px solid {border};
        color: {text}; font-size: 0.84rem; font-weight: 550;
        box-shadow: 0 8px 32px {shadow};
        backdrop-filter: blur(16px);
        transition: transform 0.18s ease, border-color 0.18s ease, background 0.18s ease;
    }
    div[data-testid="stElementContainer"]:has(.dca-suggest-anchor) + div[data-testid="stLayoutWrapper"] div[data-testid="stButton"] button p {
        text-align: left; white-space: normal; line-height: 1.45;
    }
    div[data-testid="stElementContainer"]:has(.dca-suggest-anchor) + div[data-testid="stLayoutWrapper"] div[data-testid="stButton"] button:hover {
        transform: translateY(-2px);
        border-color: rgba(129, 140, 248, 0.38);
        background: {card_hover};
        color: {text};
    }

    /* ----------------------------------------------------------------- cards */
    .dca-card {
        background: {card}; border: 1px solid {border};
        border-radius: 16px; padding: 16px 18px;
        box-shadow: 0 8px 32px {shadow};
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }
    .dca-card-label {
        font-size: 0.66rem; font-weight: 650; text-transform: uppercase;
        letter-spacing: 0.1em; color: {muted};
    }
    .dca-card-value {
        margin-top: 6px; font-size: 1.55rem; line-height: 1.1;
        font-weight: 600; color: {text};
    }
    .dca-card-foot { margin-top: 5px; font-size: 0.72rem; color: {muted}; }
    .dca-card-foot.good { color: #6EE7B7; }
    .dca-card-foot.accent { color: #A5B4FC; }

    div[data-testid="stMetric"] {
        background: {card}; border: 1px solid {border};
        border-radius: 16px; padding: 16px 18px;
        box-shadow: 0 8px 32px {shadow};
        backdrop-filter: blur(18px);
    }
    div[data-testid="stMetricLabel"] p {
        color: {muted} !important; font-size: 0.68rem; font-weight: 650;
        text-transform: uppercase; letter-spacing: 0.08em;
    }
    div[data-testid="stMetricValue"] { color: {text} !important; font-family: 'JetBrains Mono', monospace; }
    div[data-testid="stMetricDelta"] { font-family: 'JetBrains Mono', monospace; }

    div[data-testid="stForm"], div[data-testid="stExpander"] {
        background: {card}; border: 1px solid {border} !important;
        border-radius: 14px; backdrop-filter: blur(16px);
    }
    details[data-testid="stExpander"] summary { color: {text}; font-size: 0.84rem; }
    details[data-testid="stExpander"] summary:hover { color: #C7D2FE; }

    /* ----------------------------------------------------------------- tables */
    .dca-table-wrap {
        width: 100%; overflow-x: auto;
        border: 1px solid {border}; border-radius: 16px;
        background: {card}; box-shadow: 0 8px 32px {shadow};
        backdrop-filter: blur(18px);
    }
    table.dca-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
    .dca-table thead th {
        padding: 11px 15px; text-align: left;
        font-size: 0.64rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.1em; color: {muted};
        background: {chip}; border-bottom: 1px solid {border};
        white-space: nowrap;
    }
    .dca-table tbody td {
        padding: 11px 15px; border-bottom: 1px solid {border};
        color: {text}; vertical-align: middle;
    }
    .dca-table tbody tr:last-child td { border-bottom: none; }
    .dca-table tbody tr { transition: background 0.15s ease; }
    .dca-table tbody tr:hover { background: {chip}; }
    .dca-table .muted { color: {muted}; }
    .dca-table .mono { font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; }
    .dca-table .right { text-align: right; }
    .dca-table .doc-cell { display: flex; align-items: center; gap: 9px; min-width: 0; }
    .dca-table .doc-icon {
        width: 28px; height: 28px; border-radius: 8px; flex: 0 0 auto;
        display: grid; place-items: center;
        background: {chip}; border: 1px solid {border}; color: #A5B4FC;
        font-size: 0.8rem;
    }
    .dca-badge {
        display: inline-flex; align-items: center; gap: 5px;
        padding: 3px 9px; border-radius: 999px;
        border: 1px solid {border}; background: {chip};
        color: {muted}; font-size: 0.68rem; font-weight: 600;
        white-space: nowrap;
    }
    .dca-badge::before {
        content: ""; width: 5px; height: 5px; border-radius: 50%;
        background: currentColor; opacity: 0.9;
    }
    .dca-badge.ready { color: #6EE7B7; background: rgba(16, 185, 129, 0.12); border-color: rgba(16, 185, 129, 0.24); }
    .dca-badge.processing { color: #FCD34D; background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.24); }
    .dca-badge.error { color: #FCA5A5; background: rgba(239, 68, 68, 0.12); border-color: rgba(239, 68, 68, 0.24); }
    .dca-badge.admin { color: #A5B4FC; background: rgba(99, 102, 241, 0.14); border-color: rgba(99, 102, 241, 0.26); }
    .dca-badge.member { color: #C4B5FD; background: rgba(139, 92, 246, 0.12); border-color: rgba(139, 92, 246, 0.24); }
    .dca-badge.ai-on { color: #6EE7B7; background: rgba(16, 185, 129, 0.10); border-color: rgba(16, 185, 129, 0.22); }
    .dca-badge.ai-off { color: {muted}; }

    /* ----------------------------------------------------------------- inputs */
    .stTextInput input, .stTextArea textarea, .stNumberInput input,
    div[data-baseweb="input"] input {
        background-color: {input} !important; color: {text} !important;
        border: 1px solid {border} !important; border-radius: 11px;
    }
    .stTextInput input:focus, .stTextArea textarea:focus,
    div[data-baseweb="input"]:focus-within {
        border-color: {accent} !important;
        box-shadow: 0 0 0 2px {glow};
    }
    div[data-baseweb="select"] > div {
        background-color: {input} !important;
        border-color: {border} !important; border-radius: 11px;
    }
    div[data-baseweb="select"] > div:hover { border-color: {border_strong} !important; }
    div[data-baseweb="popover"] { background: {bg_soft}; border: 1px solid {border}; border-radius: 12px; }
    div[data-baseweb="menu"] { background: {bg_soft}; }
    div[data-baseweb="menu"] li { color: {text}; }
    div[data-baseweb="menu"] li:hover { background: {chip}; }
    div[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
        background-color: {chip}; color: {text}; border-radius: 8px;
    }
    label[data-testid="stWidgetLabel"] p { color: {muted} !important; font-size: 0.74rem; }

    /* ---------------------------------------------------------------- buttons */
    .stButton button, .stDownloadButton button, .stFormSubmitButton button {
        border-radius: 11px; border: 1px solid {border};
        background: {chip}; color: {text};
        font-weight: 550;
        transition: background 0.16s ease, border-color 0.16s ease, transform 0.12s ease;
    }
    .stButton button:hover, .stDownloadButton button:hover,
    .stFormSubmitButton button:hover {
        background: {card_hover}; border-color: {accent}; color: {text};
    }
    .stButton button:active, .stFormSubmitButton button:active { transform: scale(0.985); }
    .stButton button[kind="primary"], .stButton button[kind="primaryFormSubmit"],
    .stFormSubmitButton button[kind="primary"], .stFormSubmitButton button[kind="primaryFormSubmit"] {
        background: linear-gradient(135deg, {accent}, {accent2});
        color: {accent_text}; border-color: transparent;
        box-shadow: 0 8px 24px {glow};
    }
    .stButton button[kind="primary"]:hover,
    .stButton button[kind="primaryFormSubmit"]:hover,
    .stFormSubmitButton button[kind="primary"]:hover,
    .stFormSubmitButton button[kind="primaryFormSubmit"]:hover { filter: brightness(1.08); }
    .stButton button:disabled, .stFormSubmitButton button:disabled { opacity: 0.45; }

    /* --------------------------------------------------------------- uploader */
    div[data-testid="stFileUploaderDropzone"] {
        border: 2px dashed rgba(99, 102, 241, 0.35) !important;
        background: rgba(99, 102, 241, 0.03) !important;
        border-radius: 18px;
        padding: 22px;
        transition: border-color 0.18s ease, background 0.18s ease;
    }
    div[data-testid="stFileUploaderDropzone"]:hover {
        border-color: rgba(129, 140, 248, 0.70) !important;
        background: rgba(99, 102, 241, 0.06) !important;
    }

    /* ------------------------------------------------------------------- chat */
    div[data-testid="stChatMessage"] {
        background: transparent; border: none; padding: 0;
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"], [data-testid="chatAvatarIcon-assistant"]) {
        background: {card}; border: 1px solid {border};
        border-radius: 18px; padding: 14px 16px;
        box-shadow: 0 8px 32px {shadow};
        backdrop-filter: blur(18px);
    }
    div[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"], [data-testid="chatAvatarIcon-user"]) {
        background: transparent; border: none;
    }
    div[data-testid^="stChatMessageAvatar"], div[data-testid^="chatAvatarIcon"] {
        background: {chip}; border: 1px solid {border}; border-radius: 12px;
    }
    div[data-testid="stChatMessage"]:has(.dca-user-bubble) [data-testid="stMarkdownContainer"] {
        display: flex; justify-content: flex-end;
    }
    .dca-user-bubble {
        background: linear-gradient(135deg, {accent}, {accent2});
        color: #FFFFFF; padding: 11px 16px;
        border-radius: 18px 18px 4px 18px;
        display: inline-block; max-width: 85%;
        margin-left: auto; line-height: 1.5;
        box-shadow: 0 8px 24px {glow};
        text-align: left;
    }
    .dca-assistant-meta {
        color: {muted}; font-size: 0.74rem; margin-top: 8px;
        font-family: 'JetBrains Mono', monospace;
    }
    .dca-composer-hint {
        color: {muted}; font-size: 0.72rem; margin-top: 7px;
        text-align: center;
    }

    /* composer */
    div[data-testid="stChatInput"] { background: transparent; }
    div[data-testid="stChatInput"] > div {
        background: {card}; border: 1px solid {border_strong};
        border-radius: 18px;
        box-shadow: 0 12px 40px {shadow};
        backdrop-filter: blur(18px);
    }
    div[data-testid="stChatInput"] textarea {
        background-color: transparent !important; color: {text} !important;
        caret-color: {accent};
    }
    button[data-testid="stChatInputSubmitButton"] {
        background: linear-gradient(135deg, {accent}, {accent2}) !important;
        color: #FFFFFF !important; border-radius: 11px !important;
        border: none !important; box-shadow: 0 6px 18px {glow};
    }
    button[data-testid="stChatInputSubmitButton"]:disabled {
        background: {chip} !important; color: {muted} !important;
        box-shadow: none;
    }
    button[data-testid="stPopoverButton"] {
        background: {card} !important;
        border: 1px solid {border} !important; border-radius: 14px !important;
        box-shadow: none !important;
        min-width: 44px !important; height: 42px;
        white-space: nowrap; overflow: visible;
    }
    button[data-testid="stPopoverButton"] .stMarkdownEllipsis {
        width: auto !important; max-width: none !important;
        overflow: visible !important; white-space: nowrap;
    }
    button[data-testid="stPopoverButton"] [data-testid="stIconMaterial"] {
        display: none !important;
    }
    button[data-testid="stPopoverButton"] p,
    button[data-testid="stPopoverButton"] span {
        color: {muted} !important; font-size: 1.1rem !important;
    }
    button[data-testid="stPopoverButton"]:hover { border-color: {accent} !important; }
    button[data-testid="stPopoverButton"]:hover p,
    button[data-testid="stPopoverButton"]:hover span { color: {text} !important; }
    div[data-testid="stPopoverBody"] {
        background: {bg_soft}; border: 1px solid {border};
        border-radius: 14px;
    }

    /* ------------------------------------------------------------------- tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid {border}; }
    .stTabs [data-baseweb="tab"] {
        color: {muted}; border-radius: 10px 10px 0 0;
        padding: 8px 14px; font-size: 0.82rem;
    }
    .stTabs [aria-selected="true"] { color: {text} !important; }
    .stTabs [data-baseweb="tab-highlight"] { background: linear-gradient(90deg, {accent}, {accent2}); }
    div[data-testid="stSpinner"] > div { border-top-color: {accent} !important; }

    /* ------------------------------------------------------------------ login */
    .dca-login-hero { text-align: center; padding: 42px 0 10px; }
    .dca-login-hero .dca-hero-icon { margin: 0 auto 16px; }
    .dca-login-hero h1 {
        margin: 0; font-size: 2rem; letter-spacing: -0.03em;
    }
    .dca-login-hero p { margin: 8px auto 0; max-width: 520px; color: {muted}; font-size: 0.88rem; }

    /* --------------------------------------------------------------- alerts */
    div[data-testid="stAlert"] {
        border-radius: 13px; border: 1px solid {border};
        background: {card}; color: {text};
    }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
        background: rgba(239, 68, 68, 0.10); border-color: rgba(239, 68, 68, 0.30);
    }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
        background: rgba(16, 185, 129, 0.10); border-color: rgba(16, 185, 129, 0.28);
    }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
        background: rgba(245, 158, 11, 0.10); border-color: rgba(245, 158, 11, 0.30);
    }
    div[data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
        background: rgba(99, 102, 241, 0.10); border-color: rgba(99, 102, 241, 0.28);
    }

    /* ------------------------------------------------------------- scrollbar */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.20); border-radius: 8px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(139, 92, 246, 0.45); }
    ::-webkit-scrollbar-track { background: transparent; }

    @media (max-width: 780px) {
        .stApp .block-container, .stMainBlockContainer { padding-left: 1rem; padding-right: 1rem; }
        .dca-page-title { font-size: 1.4rem; }
        .dca-hero { padding-top: 20px; }
        .dca-topbar { padding-top: 6px; }
    }
</style>
"""


def apply_theme() -> None:
    theme = st.session_state.get("theme", "dark")
    variables = THEME_VARIABLES.get(theme, THEME_VARIABLES["dark"])
    css = THEME_CSS_TEMPLATE
    for name, value in variables.items():
        css = css.replace(f"{{{name}}}", value)
    st.markdown(css, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small HTML presentation helpers (the visual shell around Streamlit widgets)
# --------------------------------------------------------------------------


def dca_escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def dca_page_header(title: str, subtitle: str, eyebrow: str = "Workspace") -> None:
    eyebrow_html = (
        f'<div class="dca-eyebrow">{dca_escape(eyebrow)}</div>' if eyebrow else ""
    )
    st.markdown(
        f'<div class="dca-page-head">{eyebrow_html}'
        f'<h1 class="dca-page-title">{dca_escape(title)}</h1>'
        f'<div class="dca-page-sub">{dca_escape(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def dca_topbar(nav: str, ready: bool) -> None:
    status_class = "" if ready else " offline"
    status_text = "API online" if ready else "API offline"
    st.markdown(
        '<div class="dca-topbar">'
        '<div class="dca-crumb"><span>Workspace</span>'
        '<span class="dca-crumb-sep">›</span>'
        f"<strong>{dca_escape(nav)}</strong></div>"
        f'<span class="dca-top-chip{status_class}">'
        '<span class="dca-api-dot"></span>'
        f"{status_text}</span></div>",
        unsafe_allow_html=True,
    )


def dca_card(label: str, value: str, foot: str = "", tone: str = "") -> str:
    foot_class = f"dca-card-foot {tone}".strip()
    return (
        '<div class="dca-card">'
        f'<div class="dca-card-label">{dca_escape(label)}</div>'
        f'<div class="dca-card-value">{dca_escape(value)}</div>'
        f'<div class="{foot_class}">{dca_escape(foot)}</div>'
        "</div>"
    )


def dca_badge(text: str, kind: str = "") -> str:
    return f'<span class="dca-badge {kind}">{dca_escape(text)}</span>'


def dca_table(
    headers: list[str], rows: list[list[str]], right: set[int] | None = None
) -> None:
    """Render a styled HTML table; every cell is already-safe HTML."""
    right = right or set()
    head = "".join(
        f'<th class="{"right" if index in right else ""}">{dca_escape(label)}</th>'
        for index, label in enumerate(headers)
    )
    body = "".join(
        "<tr>"
        + "".join(
            f'<td class="{"right" if index in right else ""}">{cell}</td>'
            for index, cell in enumerate(row)
        )
        + "</tr>"
        for row in rows
    )
    st.markdown(
        '<div class="dca-table-wrap"><table class="dca-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Session bootstrap
# --------------------------------------------------------------------------


def init_state() -> None:
    requested_theme = st.query_params.get("theme", "").lower()
    if requested_theme not in {"dark", "light"}:
        requested_theme = "dark"
    defaults = {
        "theme": requested_theme,
        "user": None,
        "messages": [],
        "provider_id": None,
        "model_name": None,
        "doc_scope": [],
        "page_size": 25,
        "buddy_messages": [],
        "buddy_awake": False,
        "buddy_last_reply": None,
        "buddy_event_seq": None,
        "buddy_settings_seq": None,
        "buddy_provider_id": None,
        "buddy_model_name": None,
        "buddy_doc_mode": False,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def sign_out() -> None:
    client = st.session_state.client
    with contextlib.suppress(Exception):
        client.logout()
    # Drop the tokens from the client jar as well; otherwise the next run
    # could still authenticate with a not-yet-expired access token.
    with contextlib.suppress(Exception):
        client.set_token_cookies("", "")
    st.session_state.user = None
    st.session_state.messages = []
    st.session_state.buddy_messages = []
    st.session_state.buddy_awake = False
    st.session_state.buddy_last_reply = None
    st.session_state.buddy_event_seq = None
    st.session_state.buddy_settings_seq = None
    st.session_state.buddy_provider_id = None
    st.session_state.buddy_model_name = None
    st.session_state.buddy_doc_mode = False
    st.session_state.auth_tokens = "clear"
    st.rerun()


def force_login(message: str) -> None:
    with contextlib.suppress(Exception):
        st.session_state.client.set_token_cookies("", "")
    st.session_state.user = None
    st.session_state.messages = []
    st.session_state.buddy_messages = []
    st.session_state.buddy_awake = False
    st.session_state.buddy_last_reply = None
    st.session_state.buddy_event_seq = None
    st.session_state.buddy_settings_seq = None
    st.session_state.buddy_provider_id = None
    st.session_state.buddy_model_name = None
    st.session_state.buddy_doc_mode = False
    st.session_state.auth_tokens = "clear"
    if message:
        st.warning(message)
    st.rerun()


def require_login() -> None:
    try:
        st.session_state.user = st.session_state.client.me()
    except PermissionError:
        st.session_state.user = None


# --------------------------------------------------------------------------
# Browser-side session persistence
# --------------------------------------------------------------------------
#
# A browser refresh destroys the Streamlit websocket session, together with
# the server-side cookie jar. To keep the user signed in across reloads the
# tokens are mirrored into browser cookies ("dca_at" / "dca_rt") by a tiny
# script, and read back through st.context.cookies on the next page load.


def _browser_auth_script(tokens: tuple[str, str] | str) -> str:
    if tokens == "clear":
        payload = {
            "dca_at": "document.cookie='dca_at=; path=/; SameSite=Lax; max-age=0'",
            "dca_rt": "document.cookie='dca_rt=; path=/; SameSite=Lax; max-age=0'",
        }
    else:
        access, refresh = tokens
        payload = {
            "dca_at": (
                f"document.cookie='dca_at={access}; path=/; SameSite=Lax; max-age=604800'"
            ),
            "dca_rt": (
                f"document.cookie='dca_rt={refresh}; path=/; SameSite=Lax; max-age=604800'"
            ),
        }
    lines = ";".join(f"try{{{value}}}catch(e){{}}" for value in payload.values())
    return f"<script>(function(){{{lines}}})()</script>"


def sync_browser_auth() -> None:
    """Mirror the current tokens into the browser whenever they rotate."""
    tokens = st.session_state.get("auth_tokens")
    if tokens == st.session_state.get("auth_synced"):
        return
    if tokens:
        st.session_state.auth_synced = tokens
        # st.markdown strips <script> tags even with unsafe_allow_html=True,
        # so the cookie writer runs inside a zero-height component iframe.
        # Component iframes are rendered from srcdoc and therefore inherit
        # the app's origin, letting document.cookie write on the same domain
        # st.context.cookies later reads back after a page reload.
        components.html(_browser_auth_script(tokens), height=0)


def restore_session() -> None:
    """Rebuild the API session from the browser's token cookies after reload."""
    try:
        cookies = st.context.cookies
    except Exception:
        return
    refresh_token = cookies.get("dca_rt")
    if not refresh_token:
        return
    client: ApiClient = st.session_state.client
    client.set_token_cookies(cookies.get("dca_at") or "", refresh_token)
    try:
        user = client.me()
    except (PermissionError, requests.RequestException):
        st.session_state.auth_tokens = "clear"
        return
    st.session_state.user = user
    # The refresh token rotated during the restore; mirror the new pair.
    st.session_state.auth_tokens = client.token_cookies()


# --------------------------------------------------------------------------
# Login page
# --------------------------------------------------------------------------


def login_page() -> None:
    apply_theme()
    sync_browser_auth()
    client: ApiClient = st.session_state.client

    with st.sidebar:
        st.markdown(
            '<div class="dca-brand">'
            '<div class="dca-brand-logo">◆</div>'
            '<div><div class="dca-brand-name">DocIntelligence</div>'
            '<div class="dca-brand-sub">v2.4 Enterprise</div></div></div>',
            unsafe_allow_html=True,
        )
        ready = client.backend_ready()
        st.markdown(
            f'<div class="dca-api-pill{"" if ready else " offline"}">'
            f'<span><span class="dca-api-dot"></span>{"API online" if ready else "API unreachable"}</span>'
            f'<span class="dca-api-latency">{API_URL.replace("http://", "")}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="dca-section-label">Secure access</div>', unsafe_allow_html=True
        )
        st.caption(
            "Sign in to search your indexed documents with citations, or talk to Buddy."
        )

    left, center, right = st.columns([1, 1.45, 1])
    with center:
        st.markdown(
            '<div class="dca-login-hero">'
            '<div class="dca-hero-icon">✦</div>'
            "<h1>Document Intelligence</h1>"
            "<p>Your private AI workspace for documents, citations and hands-free "
            "voice answers.</p></div>",
            unsafe_allow_html=True,
        )
        with st.form("login", border=False):
            email = st.text_input("Email", autocomplete="email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button(
                "Sign in", type="primary", use_container_width=True
            )
        st.caption(f"Connected to the API at {API_URL}")
        st.markdown(
            '<div class="dca-credit">Created by <strong>Himanshu Suthar</strong></div>',
            unsafe_allow_html=True,
        )
        if submitted:
            try:
                user = client.login(email.strip(), password)
            except ValueError as exc:
                st.error(str(exc))
            except requests.RequestException:
                st.error("Could not reach the API. Is the backend running?")
            else:
                st.session_state.user = user
                st.session_state.messages = []
                st.session_state.auth_tokens = client.token_cookies()
                st.rerun()


# --------------------------------------------------------------------------
# Chat page
# --------------------------------------------------------------------------


def chat_page() -> None:
    client: ApiClient = st.session_state.client
    user = st.session_state.user
    dca_page_header(
        "Chat",
        "Ask questions across your indexed documents with inline page citations.",
    )

    try:
        payload = client.providers()
    except (PermissionError, requests.RequestException) as exc:
        handle_api_failure(exc)
        return

    providers = [p for p in payload["providers"] if p["configured"]]
    if not providers:
        st.warning("No provider is configured. Ask an administrator for AI access.")
        return
    labels = {p["id"]: p["label"] for p in providers}
    provider_ids = [p["id"] for p in providers]
    if st.session_state.provider_id not in provider_ids:
        st.session_state.provider_id = (
            payload.get("default_provider") or provider_ids[0]
        )
    current = next(p for p in providers if p["id"] == st.session_state.provider_id)
    models = current["models"] or ["default"]
    if st.session_state.model_name not in models:
        st.session_state.model_name = models[0]

    is_admin = user.get("role") == "admin"
    ai_enabled = bool(payload.get("can_use_ai", True))

    try:
        if is_admin:
            scope_choice = st.session_state.setdefault("admin_scope", "My documents")
            if scope_choice == "All users":
                documents = client.documents(scope="all")
            elif scope_choice == "Specific user":
                members = client.users()
                if members:
                    chosen = st.session_state.setdefault("admin_scope_user", None)
                    valid = (
                        next((m for m in members if m["id"] == chosen), None)
                        or members[0]
                    )
                    documents = client.documents(owner_id=valid["id"])
                else:
                    documents = []
            else:
                documents = client.documents()
        else:
            documents = client.documents()
    except (PermissionError, requests.RequestException) as exc:
        handle_api_failure(exc)
        return

    ready = [doc for doc in documents if doc["status"] == "ready"]
    doc_labels: dict[int, str] = {}
    for doc in ready:
        label = doc["filename"]
        owner_email = doc.get("owner_email")
        if owner_email:
            label = f"{label} — {owner_email}"
        doc_labels[doc["id"]] = label
    doc_scope = st.session_state.doc_scope or []
    doc_scope = [doc_id for doc_id in doc_scope if doc_id in doc_labels]

    if not ai_enabled:
        st.info(
            "AI mode is disabled for your account — answers use local retrieval only."
        )

    provider_label = labels[st.session_state.provider_id]
    if doc_scope:
        scope_label = f"{len(doc_scope)} of {len(doc_labels)} documents"
    elif is_admin:
        scope_label = {
            "My documents": "my documents",
            "All users": "all users' documents",
            "Specific user": "a specific user's documents",
        }.get(st.session_state.get("admin_scope", "My documents"), "all documents")
    else:
        scope_label = "all documents"

    if not st.session_state.messages:
        st.markdown(
            '<div class="dca-hero">'
            '<div class="dca-hero-icon">✦</div>'
            '<h1 class="dca-hero-title">What can I help you analyze today?</h1>'
            '<p class="dca-hero-sub">Ask questions across your indexed PDFs, '
            "spreadsheets and contracts with inline page citations.</p>"
            '<div class="dca-context-pill">'
            '<span class="dca-context-dot"></span>'
            f"<strong>{dca_escape(provider_label)}</strong>"
            '<span class="dca-sep">·</span>'
            f'<span class="dca-mono">{dca_escape(st.session_state.model_name)}</span>'
            '<span class="dca-sep">·</span>'
            f'<span class="dca-scope">{dca_escape(scope_label)}</span>'
            "</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown('<div class="dca-suggest-anchor"></div>', unsafe_allow_html=True)
        suggestions = [
            (
                "📄 Summarize a document",
                "Summarize the key points of my documents.",
                "Extract the main ideas and important numbers",
            ),
            (
                "⚖️ Compare two documents",
                "Compare the main points of my documents and highlight the differences.",
                "Spot differences in terms, pricing or policy",
            ),
            (
                "✅ Extract action items",
                "Extract the action items from my documents and group them by owner and deadline.",
                "Turn notes into an owner-by-owner task list",
            ),
            (
                "✍️ Draft an executive brief",
                "Draft a one-page executive brief from my documents.",
                "Synthesize the key findings into a short memo",
            ),
        ]
        suggestion_cols = st.columns(2)
        for index, (label, prompt, help_text) in enumerate(suggestions):
            if suggestion_cols[index % 2].button(
                label,
                key=f"chat_suggestion_{index}",
                help=help_text,
                use_container_width=True,
            ):
                st.session_state.chat_suggestion = prompt
                st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(
                    f'<div class="dca-user-bubble">{dca_escape(message["content"])}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(message["content"])
                render_citations(message.get("citations", []))
                meta = message.get("meta")
                if meta:
                    st.markdown(
                        f'<div class="dca-assistant-meta">{dca_escape(meta)}</div>',
                        unsafe_allow_html=True,
                    )
                audio = message.get("audio")
                if audio:
                    st.audio(audio[0], format=audio[1])

    # Composer bar: (＋) scope popup on the left, chat input on the right.
    composer_plus, composer_main = st.columns([0.7, 10.9], gap="small")
    with (
        composer_plus,
        st.popover("＋", help="Provider, model and document scope"),
    ):
        st.selectbox(
            "Provider",
            provider_ids,
            format_func=lambda value: labels[value],
            key="provider_id",
        )
        active = next(p for p in providers if p["id"] == st.session_state.provider_id)
        active_models = active["models"] or ["default"]
        if st.session_state.model_name not in active_models:
            st.session_state.model_name = active_models[0]
        st.selectbox("Model", active_models, key="model_name")
        if is_admin:
            st.selectbox(
                "Search scope",
                ["My documents", "All users", "Specific user"],
                key="admin_scope",
            )
            if st.session_state.admin_scope == "Specific user":
                members = client.users()
                if members:
                    chosen = st.session_state.setdefault("admin_scope_user", None)
                    valid = (
                        next((m for m in members if m["id"] == chosen), None)
                        or members[0]
                    )
                    st.selectbox(
                        "User",
                        [m["id"] for m in members],
                        index=[m["id"] for m in members].index(valid["id"]),
                        format_func=lambda value: next(
                            m["email"] for m in members if m["id"] == value
                        ),
                        key="admin_scope_user",
                    )
        st.multiselect(
            "Search in specific documents (empty = all)",
            options=list(doc_labels),
            format_func=lambda value: doc_labels[value],
            key="doc_scope",
        )
        st.divider()
        st.toggle("🔊 Speak answers", key="speak_answers")
        st.audio_input("🎙 Ask with your voice", key="mic_audio")
    with composer_main:
        question = st.chat_input("Message Document Intelligence…")

    suggestion = st.session_state.pop("chat_suggestion", None)
    if not question and suggestion:
        question = suggestion
    st.markdown(
        f'<div class="dca-composer-hint">{dca_escape(provider_label)} · '
        f"{dca_escape(st.session_state.model_name)} · {dca_escape(scope_label)}</div>",
        unsafe_allow_html=True,
    )

    if not question or not question.strip():
        # A freshly recorded microphone clip is transcribed and used as the
        # question instead (processed once per recording via a hash guard).
        mic_value = st.session_state.get("mic_audio")
        if mic_value is not None:
            digest = hashlib.md5(mic_value.getvalue()).hexdigest()
            if st.session_state.get("mic_hash") != digest:
                st.session_state.mic_hash = digest
                with st.spinner("Transcribing your voice…"):
                    try:
                        voice = client.transcribe(
                            mic_value.getvalue(),
                            mic_value.name or "voice.wav",
                            "auto",
                        )
                    except (ValueError, requests.RequestException) as exc:
                        st.error(f"Voice input failed: {exc}")
                    else:
                        question = voice.get("text", "").strip()
        if not question:
            return

    provider_id = st.session_state.provider_id
    model_name = st.session_state.model_name
    selection = [
        doc_id for doc_id in (st.session_state.doc_scope or []) if doc_id in doc_labels
    ]
    admin_owner_ids: list[int] | None = None
    if is_admin:
        if st.session_state.get("admin_scope") == "All users":
            admin_owner_ids = None
        elif st.session_state.get("admin_scope") == "Specific user":
            admin_owner_ids = [st.session_state.get("admin_scope_user") or user["id"]]
        else:
            admin_owner_ids = [user["id"]]

    st.session_state.messages.append({"role": "user", "content": question.strip()})
    with st.chat_message("user"):
        st.markdown(
            f'<div class="dca-user-bubble">{dca_escape(question.strip())}</div>',
            unsafe_allow_html=True,
        )

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result = client.chat(
                    question.strip(),
                    provider_id,
                    model_name,
                    selection,
                    owner_ids=admin_owner_ids,
                )
            except ValueError as exc:
                st.error(str(exc))
                st.session_state.messages.pop()
                return
            except (PermissionError, requests.RequestException) as exc:
                handle_api_failure(exc)
                return
        st.markdown(result["response"])
        render_citations(result["citations"])
        meta = (
            f"{provider_label} · {result['model_name']} · "
            f"{result['input_tokens']} in / {result['output_tokens']} out tokens · "
            f"{result['response_time']:.2f}s · "
            f"est. {result['estimated_cost']:.6f} {result['cost_currency']}"
            + (" (usage estimated)" if result["usage_estimated"] else "")
        )
        st.markdown(
            f'<div class="dca-assistant-meta">{meta}</div>',
            unsafe_allow_html=True,
        )
        answer_audio = None
        if st.session_state.get("speak_answers"):
            with st.spinner("Synthesizing audio…"):
                try:
                    audio_bytes, mime = client.tts(result["response"], "auto")
                    st.audio(audio_bytes, format=mime)
                    answer_audio = (audio_bytes, mime)
                except (ValueError, requests.RequestException) as exc:
                    st.warning(f"Text-to-speech unavailable: {exc}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["response"],
            "citations": result["citations"],
            "meta": meta,
            **({"audio": answer_audio} if answer_audio else {}),
        }
    )


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", expanded=False):
        for index, citation in enumerate(citations, start=1):
            location = []
            if citation.get("page_number"):
                location.append(f"page {citation['page_number']}")
            if citation.get("section"):
                location.append(citation["section"])
            if citation.get("chunk_index") is not None:
                location.append(f"chunk {citation['chunk_index']}")
            suffix = (
                f" · {' · '.join(str(part) for part in location)}" if location else ""
            )
            st.markdown(f"**{index}. {citation['filename']}**{suffix}")
            if citation.get("excerpt"):
                st.markdown(f"> {citation['excerpt']}")


# --------------------------------------------------------------------------
# Documents page
# --------------------------------------------------------------------------


def documents_page() -> None:
    client: ApiClient = st.session_state.client
    user = st.session_state.user
    dca_page_header(
        "Documents",
        "Manage your vector-indexed knowledge base and source files.",
    )

    uploaded = st.file_uploader(
        "Upload PDF, DOCX, XLSX or XLSM files",
        accept_multiple_files=True,
        type=["pdf", "docx", "xlsx", "xlsm"],
    )
    if uploaded and st.button("Process uploads", type="primary"):
        progress = st.progress(0, "Uploading…")
        failures = []
        for index, file in enumerate(uploaded):
            try:
                client.upload_document(file.name, file.getvalue())
            except (ValueError, requests.RequestException) as exc:
                failures.append(f"{file.name}: {exc}")
            progress.progress((index + 1) / len(uploaded), file.name)
        progress.empty()
        if failures:
            st.error("Some files failed: " + " · ".join(failures))
        else:
            st.success(f"Processed {len(uploaded)} file(s).")
        st.rerun()

    is_admin = user.get("role") == "admin"
    view_all = False
    if is_admin:
        view_all = (
            st.selectbox(
                "View", ["My documents", "All users' documents"], key="doc_view"
            )
            == "All users' documents"
        )

    try:
        documents = client.documents(scope="all") if view_all else client.documents()
    except (PermissionError, requests.RequestException) as exc:
        handle_api_failure(exc)
        return

    total_chunks = sum(int(doc.get("chunk_count") or 0) for doc in documents)
    total_size = sum(int(doc.get("size_bytes") or 0) for doc in documents)
    ready_count = sum(1 for doc in documents if doc.get("status") == "ready")
    stat_cols = st.columns(4)
    stat_cols[0].markdown(
        dca_card(
            "Total Documents",
            f"{len(documents)}",
            f"{ready_count} ready for chat",
            "good" if ready_count else "",
        ),
        unsafe_allow_html=True,
    )
    stat_cols[1].markdown(
        dca_card("Indexed Chunks", f"{total_chunks:,}", "embedded segments", "accent"),
        unsafe_allow_html=True,
    )
    stat_cols[2].markdown(
        dca_card("Storage Used", format_bytes(total_size), "across uploaded files"),
        unsafe_allow_html=True,
    )
    stat_cols[3].markdown(
        dca_card(
            "Vector Status",
            "Healthy" if ready_count else "Empty",
            "Ready to answer" if ready_count else "Upload & process a document",
            "good" if ready_count else "",
        ),
        unsafe_allow_html=True,
    )

    status_kinds = {"ready": "ready", "processing": "processing", "error": "error"}
    type_icons = {"PDF": "📄", "DOCX": "📝", "XLSX": "📊", "XLSM": "📊"}
    headers = ["Document"]
    if view_all:
        headers.append("Owner")
    headers += ["Type", "Size", "Chunks", "Status", "Uploaded"]
    rows: list[list[str]] = []
    for document in documents:
        name = str(document["filename"])
        ext = Path(name).suffix.lstrip(".").upper() or "FILE"
        icon = type_icons.get(ext, "📄")
        status = str(document["status"])
        cells = [
            '<div class="doc-cell">'
            f'<span class="doc-icon">{icon}</span>'
            f"<span>{dca_escape(name)}</span></div>"
        ]
        if view_all:
            cells.append(
                f'<span class="muted">{dca_escape(document.get("owner_email") or "-")}</span>'
            )
        cells += [
            f'<span class="dca-badge">{dca_escape(ext)}</span>',
            f'<span class="mono muted">{dca_escape(format_bytes(document["size_bytes"]))}</span>',
            f'<span class="mono">{int(document.get("chunk_count") or 0):,}</span>',
            dca_badge(status, status_kinds.get(status, "")),
            f'<span class="muted">{dca_escape(format_timestamp(document["created_at"]))}</span>',
        ]
        rows.append(cells)
    if rows:
        dca_table(headers, rows)
    else:
        st.info("No documents yet — upload one above.")

    with st.expander("Document actions"):
        if not documents:
            st.caption("Nothing to manage yet.")
            return
        # Only the caller's own documents can be reprocessed or deleted.
        try:
            own_documents = client.documents()
        except (PermissionError, requests.RequestException) as exc:
            handle_api_failure(exc)
            return
        doc_labels = {doc["id"]: doc["filename"] for doc in own_documents}
        if not doc_labels:
            st.caption("You have no personal documents to manage yet.")
            return
        chosen = st.selectbox(
            "Document",
            list(doc_labels),
            format_func=lambda value: doc_labels[value],
            key="doc_action",
        )
        action_left, action_right = st.columns(2)
        if action_left.button("Reprocess", use_container_width=True):
            try:
                client.reprocess_document(chosen)
                st.success("Reprocessed.")
            except ValueError as exc:
                st.error(str(exc))
            except (PermissionError, requests.RequestException) as exc:
                handle_api_failure(exc)
                return
            st.rerun()
        if action_right.button("Delete", use_container_width=True):
            try:
                client.delete_document(chosen)
                st.success("Deleted.")
            except ValueError as exc:
                st.error(str(exc))
            except (PermissionError, requests.RequestException) as exc:
                handle_api_failure(exc)
                return
            st.rerun()


# --------------------------------------------------------------------------
# Buddy - AI Assistant page (hands-free, voice-only)
# --------------------------------------------------------------------------

_BUDDY_WIDGET_DIR = Path(__file__).resolve().parent / "app" / "ui" / "buddy_widget"
_buddy_voice_component = components.declare_component(
    "buddy_voice", path=str(_BUDDY_WIDGET_DIR)
)

BUDDY_PROVIDER_LABELS = {
    "builtin": "Built-in skill",
    "local": "Local retrieval",
    "openai": "OpenAI",
    "anthropic": "Anthropic Claude",
    "google": "Google Gemini",
}
_BUDDY_AUDIO_EXTENSIONS = {
    "audio/webm": "webm",
    "audio/ogg": "ogg",
    "audio/wav": "wav",
    "audio/wave": "wav",
    "audio/x-wav": "wav",
    "audio/mp4": "m4a",
    "audio/mpeg": "mp3",
}


def _buddy_audio_extension(mime: str) -> str:
    base = (mime or "").split(";")[0].strip().lower()
    return _BUDDY_AUDIO_EXTENSIONS.get(base, "webm")


def _buddy_error_reply(seq: int, message: str) -> dict[str, Any]:
    return {
        "id": seq,
        "transcript": "",
        "text": "",
        "audio": None,
        "audio_error": None,
        "intent": "error",
        "action": None,
        "citations": [],
        "meta": "",
        "error": message,
    }


def _buddy_voice_turn(client: ApiClient, event: dict[str, Any]) -> None:
    """Run one recorded utterance through STT → Buddy → TTS.

    The Buddy chat API handles wake/sleep state, built-in skills, document
    chat and AI chat with the provider/model chosen in the widget. The result
    is stored in ``session_state.buddy_last_reply``; the voice widget receives
    it as a render argument and speaks it automatically.
    """
    try:
        seq = int(event.get("seq") or 0)
    except (TypeError, ValueError):
        seq = 0

    try:
        audio_bytes = base64.b64decode(str(event.get("audio") or ""))
    except (ValueError, binascii.Error):
        audio_bytes = b""

    if not audio_bytes:
        st.session_state.buddy_last_reply = _buddy_error_reply(
            seq, "I didn't receive any audio — please try again."
        )
        return

    filename = f"voice.{_buddy_audio_extension(str(event.get('mime') or ''))}"
    try:
        transcription = client.transcribe(audio_bytes, filename, "auto")
    except ValueError as exc:
        st.session_state.buddy_last_reply = _buddy_error_reply(
            seq, f"Speech recognition failed: {exc}"
        )
        return
    except requests.RequestException:
        st.session_state.buddy_last_reply = _buddy_error_reply(
            seq, "Could not reach the API — is the backend running?"
        )
        return

    transcript = " ".join(str(transcription.get("text") or "").split())
    if not transcript:
        st.session_state.buddy_last_reply = _buddy_error_reply(
            seq,
            "I couldn't make out any words — try speaking a little closer to "
            "the microphone.",
        )
        return

    try:
        result = client.buddy_chat(
            transcript,
            awake=bool(st.session_state.get("buddy_awake")),
            provider=st.session_state.get("buddy_provider_id"),
            model_name=st.session_state.get("buddy_model_name"),
            document_mode=bool(st.session_state.get("buddy_doc_mode")),
        )
    except ValueError as exc:
        st.session_state.buddy_last_reply = _buddy_error_reply(seq, str(exc))
        return
    except requests.RequestException:
        st.session_state.buddy_last_reply = _buddy_error_reply(
            seq, "Could not reach the API — is the backend running?"
        )
        return

    st.session_state.buddy_awake = bool(result["awake"])
    if result["intent"] == "ignored":
        st.session_state.buddy_last_reply = {
            "id": seq,
            "transcript": transcript,
            "text": "",
            "audio": None,
            "audio_error": None,
            "intent": "ignored",
            "action": None,
            "citations": [],
            "meta": "asleep · wake word needed",
            "error": None,
        }
        return

    citations = list(result.get("citations") or [])
    provider_label = BUDDY_PROVIDER_LABELS.get(result["provider"], result["provider"])
    meta = f"{provider_label} · {result['model']} · {result['seconds']:.2f}s"
    if result["intent"] == "document":
        count = len(citations)
        source_label = f"{count} source" + ("" if count == 1 else "s")
        meta = f"📄 {source_label} · {meta}"
    elif result["intent"] == "wake":
        meta = f"woken up · {meta}"
    elif result["intent"] == "sleep":
        meta = f"went to sleep · {meta}"

    reply: dict[str, Any] = {
        "id": seq,
        "transcript": transcript,
        "text": result["reply"],
        "audio": None,
        "audio_error": None,
        "intent": result["intent"],
        "action": result.get("action"),
        "citations": citations,
        "meta": meta,
        "error": None,
    }
    if result["reply"]:
        try:
            audio, mime = client.tts(result["reply"], "auto")
            encoded = base64.b64encode(audio).decode("ascii")
            reply["audio"] = f"data:{mime};base64,{encoded}"
        except (ValueError, requests.RequestException) as exc:
            reply["audio_error"] = str(exc)
    st.session_state.buddy_last_reply = reply

    history: list[dict[str, Any]] = st.session_state.buddy_messages
    history.append({"role": "user", "text": transcript})
    history.append({"role": "assistant", "text": result["reply"], "meta": meta})
    del history[:-8]  # keep the last four exchanges for the recent list


def buddy_page() -> None:
    client: ApiClient = st.session_state.client

    try:
        info = client.buddy_status()
    except (PermissionError, requests.RequestException) as exc:
        handle_api_failure(exc)
        return

    dca_page_header(
        "Buddy AI Assistant",
        "Voice-first document intelligence companion.",
    )

    providers = [
        {
            "id": item["id"],
            "label": item.get("label", item["id"]),
            "models": list(item.get("models") or []),
        }
        for item in (info.get("providers") or [])
        if item.get("models")
    ]
    if not providers:
        providers = [
            {
                "id": "local",
                "label": "Local retrieval (no LLM)",
                "models": ["semantic-retrieval"],
            }
        ]
    provider_ids = [item["id"] for item in providers]
    provider = st.session_state.get("buddy_provider_id")
    if provider not in provider_ids:
        default = info.get("default_provider")
        provider = default if default in provider_ids else provider_ids[0]
        st.session_state.buddy_provider_id = provider
    current = next(item for item in providers if item["id"] == provider)
    models = current["models"]
    if st.session_state.get("buddy_model_name") not in models:
        st.session_state.buddy_model_name = models[0]
    model_name = st.session_state.buddy_model_name
    doc_mode = bool(st.session_state.get("buddy_doc_mode"))

    # A single voice widget owns the microphone, wake-word listening,
    # provider/model + Document chat options, captions and spoken replies —
    # there is deliberately no text input.
    event = _buddy_voice_component(
        key="buddy_voice",
        name=info.get("name", "Buddy"),
        awake=bool(st.session_state.get("buddy_awake")),
        theme=st.session_state.get("theme", "dark"),
        can_use_ai=bool(info.get("can_use_ai")),
        wake_words=info.get("wake_words", []),
        reply=st.session_state.get("buddy_last_reply"),
        history=st.session_state.get("buddy_messages", []),
        providers=providers,
        provider=provider,
        model=model_name,
        doc_mode=doc_mode,
        default=None,
    )

    if not isinstance(event, dict):
        return
    kind = event.get("kind")
    if kind == "settings":
        seq = event.get("seq")
        if seq != st.session_state.get("buddy_settings_seq"):
            st.session_state.buddy_settings_seq = seq
            new_provider = event.get("provider")
            if new_provider in provider_ids:
                st.session_state.buddy_provider_id = new_provider
                new_models = next(
                    item["models"] for item in providers if item["id"] == new_provider
                )
                new_model = event.get("model")
                st.session_state.buddy_model_name = (
                    new_model if new_model in new_models else new_models[0]
                )
            st.session_state.buddy_doc_mode = bool(event.get("doc_mode"))
            st.rerun()
    elif kind == "utterance":
        seq = event.get("seq")
        if seq != st.session_state.get("buddy_event_seq"):
            st.session_state.buddy_event_seq = seq
            _buddy_voice_turn(client, event)
            st.rerun()


# --------------------------------------------------------------------------
# History & cost page (administrators)
# --------------------------------------------------------------------------


def history_page() -> None:
    client: ApiClient = st.session_state.client
    dca_page_header(
        "History & cost",
        "Real-time API usage, token consumption and spend analytics.",
    )

    history_tab, cost_tab = st.tabs(["Query history", "Cost usage"])

    with history_tab:
        filter_left, filter_right = st.columns([3, 1])
        search = filter_left.text_input("Search query or response", key="history_q")
        provider_filter = filter_right.selectbox(
            "Provider",
            ["", "local", "openai", "anthropic", "google"],
            format_func=lambda value: value or "All",
            key="history_provider",
        )
        filters = {}
        if search.strip():
            filters["q"] = search.strip()
        if provider_filter:
            filters["provider"] = provider_filter

        state_key = "history_state"
        state = st.session_state.setdefault(state_key, {"page": 1})
        page = state["page"]

        try:
            result = client.history(page, st.session_state.page_size, filters)
        except (PermissionError, requests.RequestException) as exc:
            handle_api_failure(exc)
            return

        if result["items"]:
            provider_styles = {
                "openai": "admin",
                "anthropic": "member",
                "google": "ready",
                "local": "",
            }
            rows: list[list[str]] = []
            for item in result["items"]:
                provider = str(item["provider"])
                rows.append(
                    [
                        f'<span class="mono muted">{dca_escape(format_timestamp(item["created_at"]))}</span>',
                        dca_escape(item["user_email"]),
                        dca_badge(provider, provider_styles.get(provider, "")),
                        f'<span class="mono">{dca_escape(item["model_name"])}</span>',
                        dca_escape(str(item["query"])[:90]),
                        f'<span class="mono">{int(item["input_tokens"] or 0):,}</span>',
                        f'<span class="mono">{int(item["output_tokens"] or 0):,}</span>',
                        f'<span class="mono">{float(item["response_time"]):.1f}s</span>',
                        f'<span class="mono" style="color:#6EE7B7">{float(item["estimated_cost"]):.6f} {dca_escape(item["cost_currency"])}</span>',
                    ]
                )
            dca_table(
                [
                    "Time",
                    "User",
                    "Provider",
                    "Model",
                    "Query",
                    "In",
                    "Out",
                    "Latency",
                    "Cost",
                ],
                rows,
                right={5, 6, 7, 8},
            )
        else:
            st.info("No queries recorded for this filter.")

        nav_left, nav_center, nav_right = st.columns([1, 2, 1])
        if nav_left.button("← Previous", disabled=result["page"] <= 1):
            state["page"] = result["page"] - 1
            st.rerun()
        nav_center.caption(
            f"Page {result['page']} of {result['pages']} · {result['total']} records"
        )
        if nav_right.button("Next →", disabled=result["page"] >= result["pages"]):
            state["page"] = result["page"] + 1
            st.rerun()

        viewable = result["items"]
        if viewable:
            pick = st.selectbox(
                "Inspect a record",
                [item["id"] for item in viewable],
                format_func=lambda value: next(
                    f"#{item['id']} {item['query'][:60]}"
                    for item in viewable
                    if item["id"] == value
                ),
            )
            record = next(item for item in viewable if item["id"] == pick)
            st.markdown(f"**Q:** {record['query']}")
            st.markdown(f"**A:** {record['response']}")
            render_citations(record["citations"])

    with cost_tab:
        days = st.select_slider("Period", options=[7, 30, 90, 180, 365], value=30)
        try:
            report = client.analytics(days)
        except (PermissionError, requests.RequestException) as exc:
            handle_api_failure(exc)
            return
        totals = report["totals"]
        cards = st.columns(4)
        cards[0].metric("Queries", totals["queries"])
        cards[1].metric(
            "Est. spend", f"{totals['estimated_cost']:.4f} {report['currency']}"
        )
        cards[2].metric(
            "Tokens",
            f"{totals['input_tokens'] + totals['output_tokens']:,}",
            f"{totals['input_tokens']:,} in / {totals['output_tokens']:,} out",
        )
        cards[3].metric("Avg response", f"{totals['average_response_time']:.2f}s")

        if report["by_provider"]:
            st.markdown(
                '<div class="dca-section-label">By provider</div>',
                unsafe_allow_html=True,
            )
            dca_table(
                ["Provider", "Queries", "Est. cost", "Avg latency"],
                [
                    [
                        dca_badge(str(row["provider"]), "admin"),
                        f'<span class="mono">{int(row["queries"]):,}</span>',
                        f'<span class="mono">{float(row["estimated_cost"]):.6f}</span>',
                        f'<span class="mono">{float(row["average_response_time"]):.2f}s</span>',
                    ]
                    for row in report["by_provider"]
                ],
                right={1, 2, 3},
            )
        if report["by_user"]:
            st.markdown(
                '<div class="dca-section-label">By user</div>',
                unsafe_allow_html=True,
            )
            dca_table(
                ["User", "Queries", "Est. cost"],
                [
                    [
                        dca_escape(row["user_email"]),
                        f'<span class="mono">{int(row["queries"]):,}</span>',
                        f'<span class="mono">{float(row["estimated_cost"]):.6f}</span>',
                    ]
                    for row in report["by_user"]
                ],
                right={1, 2},
            )
        if report["daily"]:
            st.markdown(
                '<div class="dca-section-label">Daily estimated cost</div>',
                unsafe_allow_html=True,
            )
            st.bar_chart(
                {row["date"]: row["estimated_cost"] for row in report["daily"]}
            )


# --------------------------------------------------------------------------
# Users page (administrators)
# --------------------------------------------------------------------------


def users_page() -> None:
    client: ApiClient = st.session_state.client
    dca_page_header(
        "Users & access",
        "Manage team roles, AI access and workspace permissions.",
    )

    with (
        st.expander("Create user", expanded=False),
        st.form("create_user", border=False),
    ):
        new_email = st.text_input("Email")
        new_password = st.text_input("Password", type="password")
        st.caption("At least 12 characters with upper-case, lower-case and a digit.")
        create_left, create_right = st.columns(2)
        new_role = create_left.selectbox("Role", ["user", "admin"])
        new_ai = create_right.checkbox("AI access", value=True)
        if st.form_submit_button("Create", type="primary"):
            if not new_email.strip() or not new_password:
                st.error("Email and password are required.")
            else:
                try:
                    created = client.create_user(
                        new_email.strip(), new_password, new_role, new_ai
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.success(f"Created {created['email']}.")
                    st.rerun()

    search_left, search_right = st.columns([3, 1])
    search = search_left.text_input("Search by email", key="users_q")
    role_filter = search_right.selectbox(
        "Role", ["", "admin", "user"], format_func=lambda value: value or "All"
    )
    try:
        users = client.users(search.strip() or None, role_filter or None)
    except (PermissionError, requests.RequestException) as exc:
        handle_api_failure(exc)
        return

    if not users:
        st.info("No users match.")
        return

    active_count = sum(1 for user in users if user["is_active"])
    admin_count = sum(1 for user in users if user["role"] == "admin")
    ai_count = sum(1 for user in users if user["can_use_ai"])
    stat_cols = st.columns(4)
    stat_cols[0].markdown(
        dca_card("Total Users", f"{len(users)}", "matching current filter"),
        unsafe_allow_html=True,
    )
    stat_cols[1].markdown(
        dca_card(
            "Active Accounts",
            f"{active_count}",
            f"{len(users) - active_count} disabled",
            "good" if active_count == len(users) else "",
        ),
        unsafe_allow_html=True,
    )
    stat_cols[2].markdown(
        dca_card("Administrators", f"{admin_count}", "full workspace access", "accent"),
        unsafe_allow_html=True,
    )
    stat_cols[3].markdown(
        dca_card(
            "AI Access",
            f"{ai_count}",
            f"{len(users) - ai_count} local retrieval only",
            "good" if ai_count else "",
        ),
        unsafe_allow_html=True,
    )

    def avatar_for(email: str) -> str:
        local = email.split("@", 1)[0]
        letters = "".join(ch for ch in local if ch.isalnum())[:2].upper() or "US"
        return letters

    rows: list[list[str]] = []
    for user in users:
        role_kind = "admin" if user["role"] == "admin" else "member"
        role_text = "Admin" if user["role"] == "admin" else "Member"
        ai_badge = (
            dca_badge("Enabled", "ai-on")
            if user["can_use_ai"]
            else dca_badge("Local only", "ai-off")
        )
        active_badge = (
            dca_badge("Active", "ready")
            if user["is_active"]
            else dca_badge("Disabled", "error")
        )
        rows.append(
            [
                '<div class="doc-cell">'
                f'<span class="dca-avatar">{dca_escape(avatar_for(user["email"]))}</span>'
                f"<span>{dca_escape(user['email'])}</span></div>",
                dca_badge(role_text, role_kind),
                ai_badge,
                active_badge,
                f'<span class="mono muted">{dca_escape(format_timestamp(user.get("last_login_at")))}</span>',
            ]
        )
    dca_table(
        ["Member", "Role", "AI access", "Status", "Last sign-in"],
        rows,
    )

    with st.expander("Manage a user"):
        user_labels = {user["id"]: f"#{user['id']} {user['email']}" for user in users}
        chosen_id = st.selectbox(
            "User", list(user_labels), format_func=lambda value: user_labels[value]
        )
        chosen = next(user for user in users if user["id"] == chosen_id)

        role_left, active_left, ai_left = st.columns(3)
        new_role = role_left.selectbox(
            "Role",
            ["user", "admin"],
            index=["user", "admin"].index(chosen["role"]),
            key="edit_role",
        )
        new_active = active_left.checkbox(
            "Active", value=chosen["is_active"], key="edit_active"
        )
        new_ai = ai_left.checkbox(
            "AI access", value=chosen["can_use_ai"], key="edit_ai"
        )

        changes = {}
        if new_role != chosen["role"]:
            changes["role"] = new_role
        if new_active != chosen["is_active"]:
            changes["is_active"] = new_active
        if new_ai != chosen["can_use_ai"]:
            changes["can_use_ai"] = new_ai

        if st.button("Save changes", disabled=not changes):
            try:
                client.update_user(chosen_id, changes)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success("Saved.")
                st.rerun()

        st.divider()
        reset_password = st.text_input("New password", type="password", key="reset_pw")
        st.caption("Resets the password and signs the user out of every device.")
        if st.button("Reset password", disabled=not reset_password):
            try:
                client.reset_password(chosen_id, reset_password)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success("Password reset.")
            st.rerun()


# --------------------------------------------------------------------------
# Sidebar / workspace
# --------------------------------------------------------------------------


def sidebar(client: ApiClient) -> bool:
    user = st.session_state.user
    ready = client.backend_ready()
    with st.sidebar:
        st.markdown(
            '<div class="dca-brand">'
            '<div class="dca-brand-logo">◆</div>'
            '<div><div class="dca-brand-name">DocIntelligence</div>'
            '<div class="dca-brand-sub">v2.4 Enterprise</div></div></div>',
            unsafe_allow_html=True,
        )
        host = API_URL.replace("http://", "").replace("https://", "")
        st.markdown(
            f'<div class="dca-api-pill{"" if ready else " offline"}">'
            f'<span><span class="dca-api-dot"></span>'
            f"{'API online' if ready else 'API offline'}</span>"
            f'<span class="dca-api-latency">{dca_escape(host)}</span></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="dca-section-label">Workspace</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="dca-nav-anchor"></div>', unsafe_allow_html=True)
        nav_home = st.radio(
            "Workspace",
            ["Chat", "Buddy", "Documents"]
            + (["History & cost", "Users"] if user["role"] == "admin" else []),
            label_visibility="collapsed",
        )
        st.session_state["nav"] = nav_home

        email = str(user["email"])
        local = email.split("@", 1)[0]
        initials = "".join(ch for ch in local if ch.isalnum())[:2].upper() or "US"
        role_label = "Administrator" if user["role"] == "admin" else "Member"
        st.markdown(
            '<div class="dca-profile-card">'
            f'<div class="dca-avatar">{dca_escape(initials)}</div>'
            '<div style="min-width:0"><div class="dca-profile-name">'
            f"{dca_escape(email)}</div>"
            f'<div class="dca-profile-role">{dca_escape(role_label)}</div>'
            "</div></div>",
            unsafe_allow_html=True,
        )

        with st.expander("Profile & settings", expanded=False):
            st.markdown(f"**{dca_escape(email)}**")
            st.caption(role_label)
            st.caption(f"Member since {format_timestamp(user['created_at'])}")
            if user.get("last_login_at"):
                st.caption(f"Last sign-in {format_timestamp(user['last_login_at'])}")

            st.radio("Theme", ["dark", "light"], horizontal=True, key="theme")
            apply_theme()

            with (
                st.expander("Change password"),
                st.form("change_password", border=False),
            ):
                current = st.text_input("Current password", type="password")
                new = st.text_input("New password", type="password")
                confirm = st.text_input("Confirm new password", type="password")
                if st.form_submit_button("Update"):
                    if new != confirm:
                        st.error("The new passwords do not match.")
                    else:
                        try:
                            client.change_password(current, new)
                        except ValueError as exc:
                            st.error(str(exc))
                        else:
                            st.success("Password changed — please sign in again.")
                            time.sleep(1.5)
                            sign_out()

            sign_out_button = st.button("Sign out", use_container_width=True)
            sign_out_all_button = st.button(
                "Sign out all devices", use_container_width=True
            )

        if sign_out_button:
            sign_out()
        if sign_out_all_button:
            try:
                client.post("/auth/logout-all")
            finally:
                sign_out()
        st.markdown(
            '<div class="dca-credit">Created by <strong>Himanshu Suthar</strong></div>',
            unsafe_allow_html=True,
        )
    return ready


def handle_api_failure(exc: Exception) -> None:
    if isinstance(exc, PermissionError):
        force_login("Session expired. Please sign in again.")
    else:
        st.error("Could not reach the API — is the backend running?")


def workspace() -> None:
    client: ApiClient = st.session_state.client
    apply_theme()
    sync_browser_auth()
    ready = sidebar(client)
    nav = st.session_state.get("nav", "Chat")
    if nav in {"History & cost", "Users"} and st.session_state.user["role"] != "admin":
        nav = "Chat"
    dca_topbar(nav, ready)
    page_map = {
        "Chat": chat_page,
        "Buddy": buddy_page,
        "Documents": documents_page,
        "History & cost": history_page,
        "Users": users_page,
    }
    page_map.get(nav, chat_page)()


def main() -> None:
    st.set_page_config(
        page_title="Document Intelligence",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    st.session_state.setdefault("client", ApiClient(API_URL))
    st.session_state.setdefault("auth_tokens", None)
    st.session_state.setdefault("auth_synced", None)

    if st.session_state.user is None and st.session_state.get("auth_tokens") != "clear":
        # After a browser reload the cookie jar is gone; rebuild it from the
        # tokens the browser kept (the auto-refresh inside me() rotates them).
        # Skip this after an explicit sign-out so a still-valid access token
        # in the browser copy cannot silently sign the user back in.
        with contextlib.suppress(Exception):
            restore_session()
    if st.session_state.user is None:
        # A 401 without a refresh cookie is normal before the first login.
        with contextlib.suppress(PermissionError, requests.RequestException):
            require_login()
    if st.session_state.user is None:
        login_page()
    else:
        try:
            workspace()
        except PermissionError:
            force_login("Session expired. Please sign in again.")


if __name__ == "__main__":
    main()
