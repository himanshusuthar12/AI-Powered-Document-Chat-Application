from datetime import datetime

import pytest

from app.services import buddy
from app.services.buddy import BuddyError


def test_asleep_ignores_utterance_without_wake_word():
    result = buddy.respond("what time is it", awake=False)
    assert result["intent"] == "ignored"
    assert result["reply"] == ""
    assert result["activated"] is False
    assert result["awake"] is False


def test_wake_word_activates_and_answers_in_one_turn():
    result = buddy.respond("Hey Buddy, what time is it?", awake=False)
    assert result["activated"] is True
    assert result["awake"] is True
    assert result["intent"] == "time"
    assert result["reply"].startswith("It's ")


def test_wake_word_variants_and_standalone_activation():
    for phrase in ("hey buddy", "Hi Buddy!", "hello buddy", "OK Buddy", "Buddy"):
        result = buddy.respond(phrase, awake=False)
        assert result["intent"] == "wake", phrase
        assert result["awake"] is True
        assert result["activated"] is True
        assert "Buddy" in result["reply"]


def test_awake_assistant_answers_without_wake_word():
    woken = buddy.respond("hey buddy, open YouTube", awake=False)
    assert woken["awake"] is True
    assert woken["intent"] == "open_url"
    # Once awake the wake word is optional.
    result = buddy.respond("open GitHub", awake=True)
    assert result["awake"] is True
    assert result["action"]["url"] == "https://github.com"


def test_awake_time_and_date(monkeypatch):
    fixed = datetime(2026, 12, 19, 9, 5)
    monkeypatch.setattr(buddy, "_now", lambda: fixed)
    result = buddy.respond("what is the date", awake=True)
    assert result["intent"] == "date"
    assert result["awake"] is True
    assert "Saturday, December 19, 2026" in result["reply"]
    result = buddy.respond("what time is it", awake=True)
    assert result["intent"] == "time"
    assert "9:05 AM" in result["reply"]


def test_sleep_phrases_dismiss_the_assistant():
    for phrase in ("go to sleep", "sleep", "goodbye", "bye bye", "stop"):
        result = buddy.respond(phrase, awake=True)
        assert result["intent"] == "sleep", phrase
        assert result["sleeping"] is True
        assert result["awake"] is False


def test_calculator_handles_expressions_and_percentages():
    result = buddy.respond("Hey Buddy, calculate 12 * (7 + 3)", awake=False)
    assert result["intent"] == "calculate"
    assert result["reply"] == "The answer is 120."
    result = buddy.respond("what is 15% of 200", awake=True)
    assert result["reply"] == "15% of 200 is 30."
    result = buddy.respond("calculate sqrt(16) + 2^3", awake=True)
    assert result["reply"] == "The answer is 12."


def test_calculator_rejects_unsafe_expressions():
    result = buddy.respond("calculate __import__('os').system('echo hi')", awake=True)
    assert result["intent"] == "calculate"
    assert "120" not in result["reply"]
    assert "couldn't work that out" in result["reply"]


def test_open_website_builds_action():
    result = buddy.respond("Hey Buddy, open YouTube", awake=False)
    assert result["intent"] == "open_url"
    assert result["action"]["url"] == "https://www.youtube.com"
    result = buddy.respond("open example.org", awake=True)
    assert result["action"]["url"] == "https://example.org"


def test_web_search_action():
    result = buddy.respond("search for today's weather", awake=True)
    assert result["intent"] == "search"
    assert "google.com/search" in result["action"]["url"]


def test_wikipedia_lookup_uses_summary(monkeypatch):
    monkeypatch.setattr(
        buddy,
        "_wikipedia_summary",
        lambda topic: (
            "Python is a high-level programming language.",
            "https://en.wikipedia.org/wiki/Python",
            "Python",
        ),
    )
    result = buddy.respond("Hey Buddy, wikipedia Python", awake=False)
    assert result["intent"] == "wikipedia"
    assert "Python is a high-level programming language." in result["reply"]
    assert result["action"]["url"] == "https://en.wikipedia.org/wiki/Python"
    assert result["action"]["label"].startswith("Read on Wikipedia")


def test_smalltalk_identity_help_and_joke():
    assert buddy.respond("Hey Buddy, hello", awake=False)["intent"] == "greeting"
    identity = buddy.respond("who are you", awake=True)
    assert identity["intent"] == "identity"
    assert "Buddy" in identity["reply"]
    help_result = buddy.respond("what can you do", awake=True)
    assert help_result["intent"] == "help"
    assert "Hey Buddy" in help_result["reply"]
    joke = buddy.respond("tell me a joke", awake=True)
    assert joke["intent"] == "joke"
    assert joke["reply"]


def test_unknown_question_without_ai_mode_uses_builtin_message():
    result = buddy.respond(
        "Hey Buddy, write me a poem about clouds", awake=False, can_use_ai=False
    )
    assert result["awake"] is True
    assert result["intent"] == "unknown"
    assert "AI chat" in result["reply"]


def test_unknown_question_uses_llm_when_ai_enabled(monkeypatch):
    monkeypatch.setattr(
        buddy,
        "_llm_reply",
        lambda text: {
            "reply": "Here is a short rhyme about clouds.",
            "provider": "openai",
            "model": "gpt-4o-mini",
        },
    )
    result = buddy.respond(
        "Hey Buddy, write me a poem about clouds", awake=False, can_use_ai=True
    )
    assert result["intent"] == "chat"
    assert result["provider"] == "openai"
    assert result["model"] == "gpt-4o-mini"
    assert result["awake"] is True


def test_empty_message_raises():
    with pytest.raises(BuddyError):
        buddy.respond("   ", awake=True)


def test_buddy_endpoints_require_auth_and_enforce_account_ai_flag(client):
    assert client.get("/api/buddy/status").status_code == 401
    assert (
        client.post("/api/buddy/message", json={"message": "Hey Buddy"}).status_code
        == 401
    )

    login = client.post(
        "/api/auth/login",
        json={"email": "admin@example.com", "password": "Admin-password-123"},
    )
    assert login.status_code == 200
    status_payload = client.get("/api/buddy/status").json()
    assert status_payload["name"] == "Buddy"
    assert "Hey Buddy" in status_payload["wake_words"]
    assert status_payload["can_use_ai"] is True

    ignored = client.post(
        "/api/buddy/message", json={"message": "what time is it", "awake": False}
    ).json()
    assert ignored["intent"] == "ignored"
    assert ignored["awake"] is False
    assert ignored["reply"] == ""

    woken = client.post(
        "/api/buddy/message",
        json={"message": "Hey Buddy, what time is it?", "awake": False},
    ).json()
    assert woken["awake"] is True
    assert woken["activated"] is True
    assert woken["intent"] == "time"

    blank = client.post(
        "/api/buddy/message", json={"message": "   ", "awake": True}
    )
    assert blank.status_code == 422

    client.post("/api/auth/logout")
    login_member = client.post(
        "/api/auth/login",
        json={"email": "member@example.com", "password": "Member-password-123"},
    )
    assert login_member.status_code == 200
    member_status = client.get("/api/buddy/status").json()
    assert member_status["can_use_ai"] is False
    member_reply = client.post(
        "/api/buddy/message",
        json={"message": "Hey Buddy, write a poem about clouds", "awake": False},
    ).json()
    assert member_reply["awake"] is True
    assert member_reply["intent"] == "unknown"
    assert "AI chat" in member_reply["reply"]


# --------------------------------------------------------------------------
# Document chat, voice-controlled API and chat options
# --------------------------------------------------------------------------

import app.api.chat as chat_api  # noqa: E402
from fastapi import HTTPException  # noqa: E402


def _fake_document_answer(provider, model_name, captured=None):
    citations = [
        {
            "document_id": "42",
            "filename": "handbook.pdf",
            "chunk_index": 0,
            "page_number": 3,
            "section": None,
            "excerpt": "Refunds are available within 30 days.",
        }
    ]

    def fake(user, question, prov, model, document_ids=None, owner_ids=None):
        if captured is not None:
            captured.append(
                {
                    "user_id": user.id,
                    "question": question,
                    "provider": prov,
                    "model_name": model,
                    "document_ids": document_ids,
                    "owner_ids": owner_ids,
                }
            )
        return {
            "response": "Refunds are available within 30 days.",
            "citations": citations,
            "provider": prov,
            "model_name": model,
            "input_tokens": 12,
            "output_tokens": 8,
            "response_time": 0.05,
            "estimated_cost": 0.0,
            "cost_currency": "USD",
            "usage_estimated": False,
        }

    return fake


def _login(client, email="admin@example.com", password="Admin-password-123"):
    response = client.post(
        "/api/auth/login", json={"email": email, "password": password}
    )
    assert response.status_code == 200


def test_is_document_query_detection():
    for phrase in (
        "according to my documents, what is the refund policy?",
        "what does the document say about leave?",
        "ask my documents for the project deadline",
        "search the files for onboarding steps",
        "from the uploaded pdf what is the total?",
        "summarize my document",
        "document: what is the warranty period?",
    ):
        assert buddy.is_document_query(phrase), phrase
    for phrase in (
        "what time is it",
        "write me a poem about clouds",
        "open YouTube",
        "tell me a joke",
        "calculate 12 * 7",
    ):
        assert not buddy.is_document_query(phrase), phrase


def test_buddy_status_exposes_providers_and_models(client):
    assert client.get("/api/buddy/status").status_code == 401
    assert (
        client.post("/api/buddy/chat", json={"message": "Hey Buddy"}).status_code == 401
    )
    _login(client)
    payload = client.get("/api/buddy/status").json()
    provider_ids = [item["id"] for item in payload["providers"]]
    assert "local" in provider_ids
    assert payload["default_provider"] in provider_ids
    local = next(item for item in payload["providers"] if item["id"] == "local")
    assert local["models"] == ["semantic-retrieval"]
    assert all(item["models"] for item in payload["providers"])
    assert all(item["configured"] for item in payload["providers"])

    client.post("/api/auth/logout")
    _login(client, "member@example.com", "Member-password-123")
    member = client.get("/api/buddy/status").json()
    assert member["can_use_ai"] is False
    assert [item["id"] for item in member["providers"]] == ["local"]
    assert member["default_provider"] == "local"


def test_buddy_chat_document_question_records_history_and_citations(
    client, monkeypatch
):
    _login(client)
    captured: list[dict] = []
    monkeypatch.setattr(
        chat_api, "answer", _fake_document_answer("local", "semantic-retrieval", captured)
    )
    response = client.post(
        "/api/buddy/chat",
        json={
            "message": "Hey Buddy, according to my documents, what is the refund policy?",
            "awake": False,
            "provider": "local",
            "model_name": "semantic-retrieval",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "document"
    assert body["activated"] is True
    assert body["awake"] is True
    assert body["reply"] == "Refunds are available within 30 days."
    assert body["citations"][0]["filename"] == "handbook.pdf"
    assert body["citations"][0]["page_number"] == 3
    assert body["provider"] == "local"
    assert body["model"] == "semantic-retrieval"
    assert isinstance(body["history_id"], int)
    assert (
        captured[0]["question"] == "according to my documents, what is the refund policy"
    )

    history = client.get("/api/history").json()
    assert history["total"] == 1
    assert history["items"][0]["query"] == captured[0]["question"]
    assert history["items"][0]["provider"] == "local"


def test_buddy_chat_document_mode_uses_selected_model(client, monkeypatch):
    _login(client)
    status = client.get("/api/buddy/status").json()
    external = next(
        (item for item in status["providers"] if item["id"] != "local"), None
    )
    chosen = external or next(
        item for item in status["providers"] if item["id"] == "local"
    )
    provider = chosen["id"]
    model_name = chosen["models"][0]

    captured: list[dict] = []
    monkeypatch.setattr(
        chat_api, "answer", _fake_document_answer(provider, model_name, captured)
    )
    response = client.post(
        "/api/buddy/chat",
        json={
            "message": "Hey Buddy, what is the refund policy?",
            "awake": False,
            "provider": provider,
            "model_name": model_name,
            "document_mode": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "document"
    assert body["provider"] == provider
    assert body["model"] == model_name
    assert captured[0]["provider"] == provider
    assert captured[0]["model_name"] == model_name
    assert captured[0]["question"] == "what is the refund policy"


def test_buddy_chat_defaults_to_status_default_model(client, monkeypatch):
    _login(client)
    status = client.get("/api/buddy/status").json()
    default_provider = status["default_provider"]
    default_item = next(
        item for item in status["providers"] if item["id"] == default_provider
    )
    captured: list[dict] = []
    monkeypatch.setattr(
        chat_api, "answer", _fake_document_answer(default_provider, "", captured)
    )
    response = client.post(
        "/api/buddy/chat",
        json={
            "message": "Hey Buddy, what does my document say about refunds?",
            "awake": False,
            "document_mode": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == default_provider
    assert body["model"] == default_item["models"][0]
    assert captured[0]["provider"] == default_provider
    assert captured[0]["model_name"] == default_item["models"][0]


def test_buddy_chat_ai_disabled_member_is_forced_to_local_retrieval(
    client, monkeypatch
):
    _login(client, "member@example.com", "Member-password-123")
    captured: list[dict] = []
    monkeypatch.setattr(
        chat_api, "answer", _fake_document_answer("local", "semantic-retrieval", captured)
    )
    response = client.post(
        "/api/buddy/chat",
        json={
            "message": "Hey Buddy, what does my document say about leave policy?",
            "awake": False,
            "provider": "openai",
            "model_name": "gpt-4o-mini",
            "document_mode": True,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "document"
    assert body["provider"] == "local"
    assert body["model"] == "semantic-retrieval"
    assert captured[0]["provider"] == "local"
    assert captured[0]["model_name"] == "semantic-retrieval"
    assert captured[0]["user_id"] != 1


def test_buddy_chat_document_failures_are_spoken_replies(client, monkeypatch):
    _login(client)

    def raise_detail(detail, code=422):
        def inner(*args, **kwargs):
            raise HTTPException(status_code=code, detail=detail)

        return inner

    monkeypatch.setattr(
        chat_api,
        "answer",
        raise_detail("Upload and process a document before asking a question"),
    )
    first = client.post(
        "/api/buddy/chat",
        json={
            "message": "Hey Buddy, according to my documents, what is the refund policy?",
            "awake": False,
        },
    )
    assert first.status_code == 200
    body = first.json()
    assert body["intent"] == "document"
    assert "Upload and process a document" in body["reply"]
    assert body["citations"] == []
    assert body["history_id"] is None
    assert body["awake"] is True

    monkeypatch.setattr(
        chat_api,
        "answer",
        raise_detail(
            "No relevant content was found in the selected documents. Try another question or add more sources."
        ),
    )
    second = client.post(
        "/api/buddy/chat",
        json={"message": "what does my document say about warranty?", "awake": True},
    ).json()
    assert second["intent"] == "document"
    assert "couldn't find that in your documents" in second["reply"]

    monkeypatch.setattr(
        chat_api,
        "answer",
        raise_detail("The AI provider could not complete the request", 502),
    )
    third = client.post(
        "/api/buddy/chat",
        json={"message": "what does my document say about warranty?", "awake": True},
    ).json()
    assert third["intent"] == "document"
    assert "Local retrieval" in third["reply"]


def test_buddy_chat_keeps_builtin_skills_wake_and_sleep(client):
    _login(client)
    ignored = client.post(
        "/api/buddy/chat",
        json={"message": "what time is it", "awake": False},
    ).json()
    assert ignored["intent"] == "ignored"
    assert ignored["awake"] is False
    assert ignored["reply"] == ""
    assert ignored["citations"] == []

    opened = client.post(
        "/api/buddy/chat",
        json={"message": "Hey Buddy, open YouTube", "awake": False},
    ).json()
    assert opened["intent"] == "open_url"
    assert opened["action"]["url"] == "https://www.youtube.com"
    assert opened["activated"] is True
    assert opened["awake"] is True
    assert opened["citations"] == []
    assert opened["history_id"] is None

    slept = client.post(
        "/api/buddy/chat", json={"message": "go to sleep", "awake": True}
    ).json()
    assert slept["intent"] == "sleep"
    assert slept["awake"] is False
    assert slept["sleeping"] is True

    woken = client.post(
        "/api/buddy/chat",
        json={"message": "Hey Buddy, what time is it?", "awake": False},
    ).json()
    assert woken["intent"] == "time"
    assert woken["awake"] is True

    client.post("/api/auth/logout")
    _login(client, "member@example.com", "Member-password-123")
    member_skill = client.post(
        "/api/buddy/chat",
        json={"message": "Hey Buddy, calculate 2 + 2", "awake": False},
    ).json()
    assert member_skill["intent"] == "calculate"
    assert member_skill["reply"] == "The answer is 4."


def test_buddy_chat_general_ai_chat_forwards_selected_model(client, monkeypatch):
    _login(client)
    status = client.get("/api/buddy/status").json()
    external = next(
        (item for item in status["providers"] if item["id"] != "local"), None
    )
    provider = external["id"] if external else "local"
    model_name = external["models"][0] if external else "semantic-retrieval"
    captured: list[dict] = []

    def fake_llm(text, provider=None, model_name=None):
        captured.append({"text": text, "provider": provider, "model": model_name})
        return {
            "reply": "Here is a short rhyme about clouds.",
            "provider": provider or "openai",
            "model": model_name or "gpt-4o-mini",
        }

    monkeypatch.setattr(buddy, "_llm_reply", fake_llm)
    response = client.post(
        "/api/buddy/chat",
        json={
            "message": "Hey Buddy, write me a poem about clouds",
            "awake": False,
            "provider": provider,
            "model_name": model_name,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] == "chat"
    assert body["reply"] == "Here is a short rhyme about clouds."
    assert body["citations"] == []
    assert captured[0]["provider"] == provider
    assert captured[0]["model"] == model_name


def test_buddy_chat_validation_and_rbac_errors(client):
    _login(client)
    invalid = client.post(
        "/api/buddy/chat",
        json={
            "message": "what does my document say?",
            "awake": True,
            "provider": "google",
            "model_name": "not-a-real-model",
        },
    )
    assert invalid.status_code == 422
    blank = client.post(
        "/api/buddy/chat", json={"message": "   ", "awake": True, "document_mode": True}
    )
    assert blank.status_code == 422
    unavailable_docs = client.post(
        "/api/buddy/chat",
        json={
            "message": "what does my document say?",
            "awake": True,
            "document_mode": True,
            "document_ids": [999],
        },
    )
    assert unavailable_docs.status_code == 422
    assert "unavailable" in unavailable_docs.json()["detail"]
