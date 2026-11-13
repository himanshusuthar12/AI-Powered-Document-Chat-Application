"""LLM provider discovery and LangChain model factories."""

from __future__ import annotations

from fastapi import HTTPException, status

from app.core.config import settings

PROVIDER_LABELS = {
    "local": "Local retrieval (no LLM)",
    "openai": "OpenAI",
    "anthropic": "Anthropic Claude",
    "google": "Google Gemini",
}
LOCAL_PROVIDER = "local"
LOCAL_MODEL = "semantic-retrieval"


def _api_key(provider: str) -> str | None:
    keys = {
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
        "google": settings.google_api_key,
    }
    value = keys.get(provider)
    return value.strip() if value and value.strip() else None


def is_configured(provider: str) -> bool:
    if provider == LOCAL_PROVIDER:
        return True
    return provider in PROVIDER_LABELS and bool(_api_key(provider))


def providers_payload() -> dict:
    providers = []
    for provider, label in PROVIDER_LABELS.items():
        if provider == LOCAL_PROVIDER:
            configured = True
            models = [LOCAL_MODEL]
        else:
            configured = is_configured(provider)
            models = settings.provider_models.get(provider, [])
        providers.append(
            {
                "id": provider,
                "label": label,
                "configured": configured,
                "models": models,
            }
        )
    default = next(
        (
            item["id"]
            for item in providers
            if item["configured"] and item["id"] != LOCAL_PROVIDER
        ),
        LOCAL_PROVIDER,
    )
    return {"providers": providers, "default_provider": default}


def resolve_model(provider: str, model_name: str) -> str:
    if provider not in PROVIDER_LABELS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Unsupported model provider",
        )
    if provider == LOCAL_PROVIDER:
        return model_name
    if not is_configured(provider):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"{PROVIDER_LABELS[provider]} is not configured on the server",
        )
    allowed = settings.provider_models.get(provider, [])
    if allowed and model_name not in allowed:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Model '{model_name}' is not enabled for {PROVIDER_LABELS[provider]}",
        )
    return model_name


def create_chat_model(provider: str, model_name: str):
    """Dynamically construct a LangChain chat model without leaking credentials."""
    if provider == LOCAL_PROVIDER:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Local retrieval does not use an external chat model",
        )
    resolve_model(provider, model_name)
    api_key = _api_key(provider)
    common = {
        "model": model_name,
        "temperature": settings.llm_temperature,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
    }
    try:
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(api_key=api_key, **common)
        if provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(api_key=api_key, **common)
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(google_api_key=api_key, **common)
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"The server is missing the integration package for {PROVIDER_LABELS[provider]}",
        ) from exc
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail="Unsupported model provider",
    )
