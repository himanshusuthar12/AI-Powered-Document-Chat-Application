from functools import lru_cache

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    secret_key: str = "local-development-only-change-this-secret"
    database_url: str = "sqlite:///./document_chat.db"
    frontend_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    access_token_minutes: int = 15
    refresh_token_days: int = 7
    cookie_secure: bool = False
    max_upload_mb: int = 25
    upload_dir: str = "./uploads"
    vector_dir: str = "./vector_data"
    backup_dir: str = "./backups"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    cost_buffer_amount: float = 0.001
    cost_buffer_type: str = "flat"
    cost_currency: str = "USD"
    model_pricing_json: str = "{}"
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None

    model_config = SettingsConfigDict(env_file="../.env", env_file_encoding="utf-8", extra="ignore")

    @field_validator("secret_key")
    @classmethod
    def production_secret_must_be_strong(cls, value: str, info):
        if info.data.get("app_env") == "production" and len(value) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters in production")
        return value

    @model_validator(mode="after")
    def production_requires_secure_cookies(self):
        if self.app_env == "production" and not self.cookie_secure:
            raise ValueError("COOKIE_SECURE must be true in production")
        if self.app_env == "production" and self.database_url.startswith("sqlite"):
            raise ValueError("Use MySQL or another managed database in production")
        return self

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.frontend_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
