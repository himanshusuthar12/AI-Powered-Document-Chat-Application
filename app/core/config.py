"""Application configuration.

All runtime configuration is sourced from environment variables and, for local
development, from the ``.env`` file in the project root
(``AI-Powered Document Chat Application``). Relative storage paths are
resolved against the project root so the application behaves the same
regardless of the working directory it is launched from.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url

API_DIR = Path(__file__).resolve().parents[2]
INSECURE_SECRETS = {
    "replace-with-at-least-32-random-characters",
    "local-development-only-change-this-secret",
    "change-me",
    "secret",
}

DEFAULT_PROVIDER_MODELS: dict[str, list[str]] = {
    "openai": ["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini"],
    "anthropic": ["claude-sonnet-4-5", "claude-haiku-4-5"],
    "google": ["gemini-2.5-flash", "gemini-2.5-pro"],
}


class Settings(BaseSettings):
    """Typed settings with safe development defaults."""

    app_name: str = "Document Intelligence API"
    app_version: str = "1.1.0"
    app_env: str = "development"
    api_prefix: str = "/api"
    docs_enabled: bool = True

    secret_key: str = "local-development-only-change-this-secret"
    database_url: str = "sqlite:///./document_chat.db"
    db_pool_size: int = 10
    db_pool_max_overflow: int = 20
    db_pool_recycle_seconds: int = 1800

    frontend_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    trusted_hosts: str = "localhost,127.0.0.1,testserver"
    https_redirect: bool = False

    access_token_minutes: int = 15
    refresh_token_days: int = 7
    cookie_secure: bool = False
    cookie_samesite: str = "strict"
    cookie_domain: str | None = None

    max_upload_mb: int = 25
    max_request_mb: int = 30
    upload_dir: str = "./uploads"
    vector_dir: str = "./vector_data"
    backup_dir: str = "./backups"
    max_extracted_characters: int = 5_000_000

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_k: int = 5

    llm_timeout_seconds: int = 90
    llm_max_retries: int = 2
    llm_temperature: float = 0.0
    provider_models_json: str = ""
    model_pricing_json: str = "{}"

    # Qdrant vector database. With no QDRANT_URL the app runs an embedded,
    # file-persisted instance under <vector_dir>/qdrant (no server needed).
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "document_chunks"
    qdrant_local_path: str = "./vector_data/qdrant"
    qdrant_auto_backfill: bool = True

    # Speech services (speech-to-text / text-to-speech).
    # "auto" resolves at call time: OpenAI when a key is configured, the
    # free local models otherwise. Explicit values force a provider.
    stt_provider: str = "auto"  # auto | openai | free
    tts_provider: str = "auto"  # auto | openai | elevenlabs | free
    elevenlabs_api_key: str | None = None
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    local_stt_model: str = "tiny"  # faster-whisper size: tiny/base/small/...
    local_tts_model: str = "en_US-amy-medium"  # Piper voice (or facebook/mms-tts-eng)
    voice_models_dir: str = "./voice_models"
    speech_warmup: bool = True

    cost_buffer_amount: float = 0.001
    cost_buffer_type: str = "flat"
    cost_currency: str = "USD"

    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None

    admin_email: str | None = None
    admin_password: str | None = None

    log_json: bool = False
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        # One configuration file for the whole backend: <backend>/.env
        env_file=str(API_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @field_validator("app_env")
    @classmethod
    def validate_environment(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"development", "test", "staging", "production"}:
            raise ValueError("APP_ENV must be development, test, staging or production")
        return normalized

    @field_validator("secret_key")
    @classmethod
    def validate_secret_key(cls, value: str, info) -> str:
        if info.data.get("app_env") == "production" and (
            len(value) < 32 or value.strip().lower() in INSECURE_SECRETS
        ):
            raise ValueError(
                "SECRET_KEY must be a random value of at least 32 characters in production"
            )
        return value

    @field_validator("cookie_samesite")
    @classmethod
    def validate_samesite(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"strict", "lax", "none"}:
            raise ValueError("COOKIE_SAMESITE must be strict, lax or none")
        return normalized

    @field_validator("cost_buffer_type")
    @classmethod
    def validate_buffer_type(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"flat", "percentage"}:
            raise ValueError("COST_BUFFER_TYPE must be flat or percentage")
        return normalized

    @field_validator("chunk_size")
    @classmethod
    def validate_chunk_size(cls, value: int) -> int:
        if value < 200 or value > 8000:
            raise ValueError("CHUNK_SIZE must be between 200 and 8000")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("CHUNK_OVERLAP cannot be negative")
        return value

    @model_validator(mode="after")
    def validate_environment_constraints(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.max_request_mb <= self.max_upload_mb:
            raise ValueError("MAX_REQUEST_MB must be larger than MAX_UPLOAD_MB")
        if self.cookie_samesite == "none" and not self.cookie_secure:
            raise ValueError("COOKIE_SECURE must be true when COOKIE_SAMESITE=none")
        if self.app_env == "production":
            if not self.cookie_secure:
                raise ValueError("COOKIE_SECURE must be true in production")
            if self.database_url.startswith("sqlite"):
                raise ValueError("Use MySQL or another managed database in production")
            if not self.docs_enabled:
                # Explicitly allowed, but avoid silently serving no API docs.
                return self
        return self

    def model_post_init(self, __context: Any) -> None:
        """Normalize SQLite and storage paths without changing application logic."""
        url = make_url(self.database_url)
        if url.get_backend_name() == "sqlite" and url.database not in {
            None,
            "",
            ":memory:",
        }:
            database = Path(url.database)
            if not database.is_absolute():
                database = (API_DIR / database).resolve()
            self.database_url = url.set(database=str(database)).render_as_string(
                hide_password=False
            )

        for field in ("upload_dir", "vector_dir", "backup_dir", "voice_models_dir"):
            path = Path(getattr(self, field)).expanduser()
            if not path.is_absolute():
                path = (API_DIR / path).resolve()
            setattr(self, field, str(path))

    @property
    def cors_origins(self) -> list[str]:
        origins = [
            origin.strip().rstrip("/")
            for origin in self.frontend_origins.split(",")
            if origin.strip()
        ]
        if "*" in origins:
            raise ValueError(
                "FRONTEND_ORIGINS cannot contain * when credentials are enabled"
            )
        return origins

    @property
    def trusted_host_list(self) -> list[str]:
        return [host.strip() for host in self.trusted_hosts.split(",") if host.strip()]

    @property
    def provider_models(self) -> dict[str, list[str]]:
        if not self.provider_models_json.strip():
            return DEFAULT_PROVIDER_MODELS
        try:
            parsed = json.loads(self.provider_models_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"PROVIDER_MODELS_JSON is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("PROVIDER_MODELS_JSON must be a JSON object")
        result: dict[str, list[str]] = {}
        for provider, models in parsed.items():
            if provider not in {"openai", "anthropic", "google"}:
                continue
            if not isinstance(models, list) or not all(
                isinstance(model, str) and model.strip() for model in models
            ):
                raise ValueError(
                    f"Provider '{provider}' must map to a non-empty list of model names"
                )
            result[provider] = [model.strip() for model in models]
        return result or DEFAULT_PROVIDER_MODELS

    @property
    def model_pricing(self) -> dict[str, dict[str, float]]:
        try:
            parsed = json.loads(self.model_pricing_json or "{}")
        except json.JSONDecodeError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        pricing: dict[str, dict[str, float]] = {}
        for key, rates in parsed.items():
            if not isinstance(rates, dict):
                continue
            try:
                pricing[str(key)] = {
                    "input_per_token": float(rates.get("input_per_token", 0)),
                    "output_per_token": float(rates.get("output_per_token", 0)),
                }
            except (TypeError, ValueError):
                continue
        return pricing

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
