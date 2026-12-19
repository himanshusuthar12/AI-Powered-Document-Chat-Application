from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.core.security import validate_password_strength

Role = Literal["admin", "user"]
Provider = Literal["local", "openai", "anthropic", "google"]


class StrongPasswordMixin(BaseModel):
    @field_validator("password", check_fields=False)
    @classmethod
    def password_is_strong(cls, value: str) -> str:
        return validate_password_strength(value)


class UserCreate(StrongPasswordMixin):
    email: EmailStr
    password: str
    role: Role = "user"
    can_use_ai: bool = True


class UserUpdate(BaseModel):
    is_active: bool | None = None
    can_use_ai: bool | None = None
    role: Role | None = None


class PasswordReset(StrongPasswordMixin):
    password: str


class ChangePassword(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str

    @field_validator("new_password")
    @classmethod
    def new_password_is_strong(cls, value: str) -> str:
        return validate_password_strength(value)


class UserOut(BaseModel):
    id: int
    email: str
    role: Role
    is_active: bool
    can_use_ai: bool
    last_login_at: datetime | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class DocumentOut(BaseModel):
    id: int
    filename: str
    status: str
    chunk_count: int
    size_bytes: int = 0
    mime_type: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime | None = None
    owner_email: str | None = None

    model_config = ConfigDict(from_attributes=True)


class Citation(BaseModel):
    document_id: str
    filename: str
    chunk_index: int | None = None
    page_number: int | None = None
    section: str | None = None
    excerpt: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    provider: Provider
    model_name: str = Field(min_length=1, max_length=128)
    document_ids: list[int] = Field(default_factory=list, max_length=50)
    # Administrators only: restrict the search to specific users' documents.
    # Ignored (and cleared) for regular accounts.
    owner_ids: list[int] = Field(default_factory=list, max_length=50)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Question cannot be empty")
        return normalized

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        normalized = value.strip()
        if not all(
            character.isalnum() or character in "._:-/" for character in normalized
        ):
            raise ValueError("Model name contains unsupported characters")
        return normalized

    @field_validator("document_ids")
    @classmethod
    def unique_document_ids(cls, value: list[int]) -> list[int]:
        return list(dict.fromkeys(value))


class ChatOut(BaseModel):
    history_id: int
    response: str
    citations: list[Citation]
    provider: str
    model_name: str
    input_tokens: int
    output_tokens: int
    response_time: float
    estimated_cost: float
    cost_currency: str
    usage_estimated: bool


class HistoryItem(BaseModel):
    id: int
    user_id: int
    user_email: str
    query: str
    response: str
    provider: str
    model_name: str
    input_tokens: int
    output_tokens: int
    response_time: float
    estimated_cost: float
    cost_currency: str
    usage_estimated: bool = False
    citations: list[Citation] = Field(default_factory=list)
    created_at: datetime


class HistoryPage(BaseModel):
    items: list[HistoryItem]
    total: int
    page: int
    page_size: int
    pages: int


class ProviderInfo(BaseModel):
    id: str
    label: str
    configured: bool
    models: list[str]


class ProviderList(BaseModel):
    providers: list[ProviderInfo]
    default_provider: str | None = None
    # False when the caller's account cannot use external AI providers: the
    # chat endpoint will then force local retrieval regardless of the request.
    can_use_ai: bool = True


class AnalyticsTotals(BaseModel):
    queries: int
    input_tokens: int
    output_tokens: int
    estimated_cost: float
    average_response_time: float


class ProviderUsage(AnalyticsTotals):
    provider: str


class UserUsage(AnalyticsTotals):
    user_id: int
    user_email: str


class DailyUsage(BaseModel):
    date: str
    queries: int
    input_tokens: int
    output_tokens: int
    estimated_cost: float


class AnalyticsOut(BaseModel):
    period_days: int
    currency: str
    totals: AnalyticsTotals
    by_provider: list[ProviderUsage]
    by_user: list[UserUsage]
    daily: list[DailyUsage]


class Message(BaseModel):
    detail: str


class SessionInfo(BaseModel):
    id: int
    created_at: datetime
    expires_at: datetime
    user_agent: str | None = None
    client_ip: str | None = None
    current: bool = False


class SessionList(BaseModel):
    sessions: list[SessionInfo]


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    provider: str = Field(default="auto", max_length=32)


class TranscriptionOut(BaseModel):
    text: str
    provider: str
    model: str
    seconds: float
    language: str | None = None


class SpeechProvidersOut(BaseModel):
    can_use_ai: bool
    stt: dict[str, Any]
    tts: dict[str, Any]


class BuddyRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    awake: bool = False


class BuddyAction(BaseModel):
    type: str
    url: str
    label: str


class BuddyOut(BaseModel):
    reply: str
    intent: str
    activated: bool
    awake: bool
    sleeping: bool
    action: BuddyAction | None = None
    provider: str
    model: str
    seconds: float


class BuddyStatusOut(BaseModel):
    name: str
    wake_words: list[str]
    skills: list[str]
    can_use_ai: bool
    # Configured providers/models the account may pick for chat replies.
    providers: list[ProviderInfo] = Field(default_factory=list)
    default_provider: str | None = None


class BuddyChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    awake: bool = False
    # Optional chat options: provider/model selection plus document scope.
    provider: Provider | None = None
    model_name: str | None = Field(default=None, max_length=128)
    document_ids: list[int] = Field(default_factory=list, max_length=50)
    # Administrators only (ignored for regular accounts).
    owner_ids: list[int] = Field(default_factory=list, max_length=50)
    # Explicit Document chat mode: every non-skill question searches documents.
    document_mode: bool = False

    @field_validator("message")
    @classmethod
    def normalize_message(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Message cannot be empty")
        return normalized


class BuddyChatOut(BuddyOut):
    citations: list[Citation] = Field(default_factory=list)
    history_id: int | None = None
