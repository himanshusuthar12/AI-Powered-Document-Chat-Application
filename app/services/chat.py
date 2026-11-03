import json
import time

from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.config import settings
from app.services.vectorstore import search


def _provider_model(provider: str, model_name: str):
    if provider == "openai" and settings.openai_api_key:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model_name, api_key=settings.openai_api_key)
    if provider == "anthropic" and settings.anthropic_api_key:
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model_name, api_key=settings.anthropic_api_key)
    if provider == "google" and settings.google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model_name, google_api_key=settings.google_api_key)
    if provider not in {"openai", "anthropic", "google"}:
        raise HTTPException(status_code=422, detail="Unsupported model provider")
    raise HTTPException(status_code=503, detail=f"{provider.title()} is not configured on the server")


def _usage(result) -> tuple[int, int]:
    usage = getattr(result, "usage_metadata", None) or {}
    if usage:
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    details = getattr(result, "response_metadata", {}).get("token_usage", {})
    return int(details.get("prompt_tokens", 0)), int(details.get("completion_tokens", 0))


def _estimate_cost(provider: str, model_name: str, input_tokens: int, output_tokens: int) -> float:
    try:
        pricing = json.loads(settings.model_pricing_json)
        rates = pricing.get(f"{provider}:{model_name}", {})
        input_rate = float(rates.get("input_per_token", 0))
        output_rate = float(rates.get("output_per_token", 0))
    except (ValueError, TypeError):
        input_rate = output_rate = 0
    cost = input_tokens * input_rate + output_tokens * output_rate
    if settings.cost_buffer_type == "percentage":
        cost += cost * settings.cost_buffer_amount
    else:
        cost += settings.cost_buffer_amount
    return round(cost, 8)


def answer(user_id: int, question: str, provider: str, model_name: str) -> dict:
    started = time.perf_counter()
    sources = search(user_id, question)
    if not sources:
        raise HTTPException(status_code=422, detail="Upload and process a document before asking a question")
    context = "\n\n".join(
        f"[Source: {item.metadata.get('filename', 'document')} | chunk {index + 1}]\n{item.page_content}"
        for index, item in enumerate(sources)
    )
    llm = _provider_model(provider, model_name)
    result = llm.invoke([
        SystemMessage(content="Answer only from the provided document context. If it does not contain the answer, say so. Cite source filenames in the answer."),
        HumanMessage(content=f"Document context:\n{context}\n\nQuestion: {question}"),
    ])
    response = result.content if isinstance(result.content, str) else str(result.content)
    input_tokens, output_tokens = _usage(result)
    if input_tokens == 0:
        input_tokens = max(1, (len(context) + len(question)) // 4)
    if output_tokens == 0:
        output_tokens = max(1, len(response) // 4)
    return {
        "response": response,
        "citations": list({item.metadata.get("document_id", ""): {"document_id": item.metadata.get("document_id", ""), "filename": item.metadata.get("filename", "document")} for item in sources}.values()),
        "provider": provider,
        "model_name": model_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "response_time": round(time.perf_counter() - started, 3),
        "estimated_cost": _estimate_cost(provider, model_name, input_tokens, output_tokens),
        "cost_currency": settings.cost_currency,
    }
