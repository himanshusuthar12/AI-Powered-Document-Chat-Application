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
