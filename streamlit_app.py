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

    def login(self, email: str, password: str) -> dict:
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
        return (
            self.http.cookies.get("access_token") or "",
            self.http.cookies.get("refresh_token") or "",
        )

    def set_token_cookies(self, access: str, refresh: str) -> None:
        """Reinstall tokens (used when restoring a session after a reload).

        The refresh token is scoped to ``/api/auth`` exactly like the backend
        sets it, so it is only sent to the refresh endpoint.
        """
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
        "bg": "#0b0f1a",
        "sidebar": "#0f1524",
        "border": "#232b40",
        "card": "#131a2a",
        "card_hover": "#182032",
        "text": "#e7eaf3",
        "muted": "#8b96b3",
        "accent": "#4c8dff",
        "accent_text": "#ffffff",
        "input": "#10182a",
        "chip": "#1a2338",
    },
    "light": {
        "bg": "#f5f7fb",
        "sidebar": "#ffffff",
        "border": "#dfe4ee",
        "card": "#ffffff",
        "card_hover": "#f0f3fa",
        "text": "#182033",
        "muted": "#5d6a85",
        "accent": "#2f6bff",
        "accent_text": "#ffffff",
        "input": "#ffffff",
        "chip": "#eef2fa",
    },
}

THEME_CSS_TEMPLATE = """
<style>
    /* app frame */
    .stApp {
        background-color: {bg}; color: {text};
        --primary-color: {accent}; --primary: {accent};
        --text-color: {text}; --background-color: {bg};
    }
    [data-testid="stHeader"] { background-color: {bg} !important; }
    .stApp .block-container { max-width: 1200px; padding-top: 2rem; }

    /* sidebar */
    section[data-testid="stSidebar"] {
        background-color: {sidebar};
        border-right: 1px solid {border};
    }
    section[data-testid="stSidebar"] * { color: {text}; }
    section[data-testid="stSidebar"] hr {
        border-color: {border}; margin: 0.6rem 0;
    }
    section[data-testid="stSidebar"] .stRadio label {
        padding: 6px 10px; border-radius: 8px;
    }
    section[data-testid="stSidebar"] .stRadio label:hover { background: {chip}; }

    /* typography */
    h1, h2, h3, h4 { color: {text} !important; font-weight: 600; }
    p, li, span, .stMarkdown { color: {text}; }
    [data-testid="stCaptionContainer"], .stCaption { color: {muted} !important; }
    a { color: {accent}; }
    code, pre { color: {text} !important; background: {chip} !important;
        border-radius: 6px; }

    /* cards: metrics, chat, forms, expanders */
    div[data-testid="stMetric"] {
        background-color: {card}; border: 1px solid {border};
        border-radius: 12px; padding: 14px 18px;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
    }
    div[data-testid="stMetricLabel"] p { color: {muted} !important; }
    div[data-testid="stMetricValue"] { color: {text} !important; }
    .stChatMessage {
        background-color: {card}; border: 1px solid {border};
        border-radius: 14px;
    }
    div[data-testid="stForm"] {
        background-color: {card}; border: 1px solid {border};
        border-radius: 12px;
    }
    div[data-testid="stExpander"] {
        background-color: {card}; border: 1px solid {border} !important;
        border-radius: 10px;
    }
    details[data-testid="stExpander"] summary { color: {text}; }

    /* inputs */
    .stTextInput input, .stTextArea textarea,
    div[data-basweb="text-input"] input {
        background-color: {input} !important; color: {text} !important;
        border: 1px solid {border} !important; border-radius: 10px;
    }
    div[data-basweb="text-input"] { border-color: {border}; }
    .stSelectbox > div > div, .stMultiSelect > div > div {
        background-color: {input} !important;
        border-color: {border} !important; border-radius: 10px;
    }
    div[data-basweb="selectbox"] > div > div, div[data-basweb="multi-select"] div {
        background-color: {input};
    }
    div[data-testid="stMultiSelect"] span[data-basweb="tag"] {
        background-color: {chip}; color: {text};
        border-radius: 8px;
    }

    /* buttons */
    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
        border-radius: 10px; border: 1px solid {border};
        background-color: {card}; color: {text};
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover {
        background-color: {card_hover}; border-color: {accent};
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        background-color: {accent}; color: {accent_text};
        border-color: {accent};
    }
    .stButton > button[kind="primary"]:hover { filter: brightness(1.08); }

    /* composer bar (ChatGPT style) */
    div[data-testid="stChatInput"] > div {
        background-color: {card}; border: 1px solid {border};
        border-radius: 999px;
    }
    div[data-testid="stChatInput"] textarea {
        background-color: {card} !important; color: {text} !important;
        caret-color: {accent};
    }
    button[data-testid="stChatInputSubmitButton"] {
        background-color: {accent} !important; color: {accent_text} !important;
        border-radius: 999px !important; border: none !important;
    }
    button[data-testid="stChatInputSubmitButton"]:disabled {
        background-color: {chip} !important; color: {muted} !important;
    }
    button[data-testid="stPopoverButton"] {
        background-color: {card} !important;
        border: 1px solid {border} !important; border-radius: 999px !important;
        box-shadow: none !important;
        min-width: 44px !important; height: 40px;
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
        color: {muted} !important; font-size: 1.15rem !important;
    }
    button[data-testid="stPopoverButton"]:hover p,
    button[data-testid="stPopoverButton"]:hover span {
        color: {text} !important;
    }
    button[data-testid="stPopoverButton"]:hover {
        border-color: {accent} !important;
    }
    div[data-testid="stPopoverBody"] {
        background-color: {card}; border: 1px solid {border};
        border-radius: 14px;
    }
    .dca-composer-hint { color: {muted}; font-size: 0.82rem; margin-top: 4px; }

    /* chat user bubble */
    .dca-user-bubble {
        background-color: {accent}; color: {accent_text};
        padding: 10px 16px; border-radius: 16px 16px 4px 16px;
        display: inline-block; max-width: 85%;
        margin-left: auto; line-height: 1.45;
    }
    .dca-assistant-meta {
        color: {muted}; font-size: 0.8rem; margin-top: 6px;
    }

    /* tables & tabs */
    div[data-testid="stDataFrame"] {
        border: 1px solid {border}; border-radius: 12px;
        background-color: {card};
    }
    .stTabs [data-basweb="tab-list"] { gap: 6px; }
    .stTabs [data-basweb="tab"] {
        color: {muted}; border-radius: 8px 8px 0 0;
        padding: 6px 14px;
    }
    .stTabs [aria-selected="true"] { color: {text} !important; }
    .stTabs [data-basweb="tab-highlight"] { background-color: {accent}; }
    div[data-testid="stSpinner"] > div { border-top-color: {accent} !important; }

    /* scrollbars */
    ::-webkit-scrollbar { width: 10px; height: 10px; }
    ::-webkit-scrollbar-thumb { background: {chip}; border-radius: 8px; }
    ::-webkit-scrollbar-thumb:hover { background: {muted}; }
    ::-webkit-scrollbar-track { background: transparent; }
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
    with contextlib.suppress(Exception):
        st.session_state.client.logout()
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
        st.title("Document Intelligence")
        ready = client.backend_ready()
        status_line = "API online" if ready else "API unreachable"
        st.caption(f"{'🟢' if ready else '🔴'} {status_line} · {API_URL}")

    left, center, right = st.columns([1, 2, 1])
    with center:
        st.markdown("## Sign in")
        st.caption(f"Connected to the API at {API_URL}")
        with st.form("login", border=False):
            email = st.text_input("Email", autocomplete="email")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", use_container_width=True)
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
    st.subheader("Chat")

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

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(
                    f'<div class="dca-user-bubble">{message["content"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(message["content"])
                render_citations(message.get("citations", []))
                meta = message.get("meta")
                if meta:
                    st.markdown(
                        f'<div class="dca-assistant-meta">{meta}</div>',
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
    st.markdown(
        f'<div class="dca-composer-hint">{provider_label} · '
        f"{st.session_state.model_name} · {scope_label}</div>",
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
            f'<div class="dca-user-bubble">{question.strip()}</div>',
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
    st.subheader("Documents")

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

    status_icons = {"ready": "✅", "processing": "⏳", "error": "❌", "pending": "🕒"}
    rows = []
    for document in documents:
        row = {
            "id": document["id"],
            "file": document["filename"],
            "status": f"{status_icons.get(document['status'], '•')} {document['status']}",
            "chunks": document["chunk_count"],
            "size": format_bytes(document["size_bytes"]),
            "uploaded": format_timestamp(document["created_at"]),
            "error": document.get("error_message") or "",
        }
        if view_all:
            owner = document.get("owner_email")
            ordered = {"id": row["id"], "owner": owner or "-", **row}
            row = ordered
        rows.append(row)
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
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

    st.subheader("Buddy- AI Assistant")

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
    st.subheader("History & cost")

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
            rows = [
                {
                    "time": format_timestamp(item["created_at"]),
                    "user": item["user_email"],
                    "provider": item["provider"],
                    "model": item["model_name"],
                    "query": item["query"][:80],
                    "in": item["input_tokens"],
                    "out": item["output_tokens"],
                    "sec": f"{item['response_time']:.1f}",
                    "cost": f"{item['estimated_cost']:.6f} {item['cost_currency']}",
                }
                for item in result["items"]
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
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
            st.markdown("**By provider**")
            st.dataframe(
                [
                    {
                        "provider": row["provider"],
                        "queries": row["queries"],
                        "cost": f"{row['estimated_cost']:.6f}",
                        "avg sec": f"{row['average_response_time']:.2f}",
                    }
                    for row in report["by_provider"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        if report["by_user"]:
            st.markdown("**By user**")
            st.dataframe(
                [
                    {
                        "user": row["user_email"],
                        "queries": row["queries"],
                        "cost": f"{row['estimated_cost']:.6f}",
                    }
                    for row in report["by_user"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        if report["daily"]:
            st.markdown("**Daily estimated cost**")
            st.bar_chart(
                {row["date"]: row["estimated_cost"] for row in report["daily"]}
            )


# --------------------------------------------------------------------------
# Users page (administrators)
# --------------------------------------------------------------------------


def users_page() -> None:
    client: ApiClient = st.session_state.client
    st.subheader("Users")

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

    rows = [
        {
            "id": user["id"],
            "email": user["email"],
            "role": user["role"],
            "active": "✅" if user["is_active"] else "🚫",
            "ai": "✅" if user["can_use_ai"] else "—",
            "last login": format_timestamp(user.get("last_login_at")),
        }
        for user in users
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)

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


def sidebar(client: ApiClient) -> None:
    user = st.session_state.user
    with st.sidebar:
        st.title("Document Intelligence")
        ready = client.backend_ready()
        st.caption(
            f"{'🟢' if ready else '🔴'} API {'online' if ready else 'unreachable'}"
        )

        st.divider()
        nav_home = st.radio(
            "Workspace",
            ["Chat", "Buddy", "Documents"]
            + (["History & cost", "Users"] if user["role"] == "admin" else []),
            label_visibility="collapsed",
        )
        st.session_state["nav"] = nav_home

        st.divider()
        with st.expander("Profile", expanded=False):
            st.markdown(f"**{user['email']}**")
            role_label = "Administrator" if user["role"] == "admin" else "Member"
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


def handle_api_failure(exc: Exception) -> None:
    if isinstance(exc, PermissionError):
        force_login("Session expired. Please sign in again.")
    else:
        st.error("Could not reach the API — is the backend running?")


def workspace() -> None:
    client: ApiClient = st.session_state.client
    apply_theme()
    sync_browser_auth()
    sidebar(client)
    nav = st.session_state.get("nav", "Chat")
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

    if st.session_state.user is None:
        # After a browser reload the cookie jar is gone; rebuild it from the
        # tokens the browser kept (the auto-refresh inside me() rotates them).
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
