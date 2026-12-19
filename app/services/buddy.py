"""Buddy — a wake-word activated personal AI assistant.

Buddy brings the classic desktop voice-assistant skill set into the
application as a first-class, browser-friendly agent:

* **Wake word** — ``"Hey Buddy"`` (plus common variants such as ``hi buddy``,
  ``hello buddy``, ``ok buddy`` or a leading ``buddy``) activates the
  assistant. While asleep every other utterance is ignored; once awake it
  answers directly until told to ``"go to sleep"`` / ``"goodbye"``.
* **Built-in skills** — time, date, website launcher, Wikipedia lookup,
  safe calculator, web search, greetings, identity, thanks, jokes and help.
  These are deterministic and work for every account without any API key.
* **AI fallback** — anything else is answered by the configured LLM provider
  when the account's AI mode is enabled. Replies stay short and voice-friendly
  so the hybrid speech engine can speak them quickly.

Wake/sleep state is owned by the caller (the UI keeps it per session) and
every reply reports the resulting state so the client can stay in sync.
"""

from __future__ import annotations

import ast
import logging
import math
import operator
import random
import re
import time
from datetime import datetime
from typing import Any
from urllib.parse import quote, quote_plus

import requests
from langchain_core.messages import HumanMessage, SystemMessage

from app.services.providers import LOCAL_PROVIDER, create_chat_model, providers_payload

logger = logging.getLogger(__name__)

ASSISTANT_NAME = "Buddy"
SKILL_PROVIDER = "builtin"
SKILL_MODEL = "skills"

WAKE_WORDS = ["Hey Buddy", "Hi Buddy", "Hello Buddy", "OK Buddy", "Buddy"]
SKILLS = [
    "Wake word activation (“Hey Buddy”)",
    "Time and date",
    "Wikipedia lookup",
    "Calculator",
    "Open websites and web search",
    "Document chat (answers from uploaded documents)",
    "Jokes",
    "Greetings, identity and help",
    "AI conversation (when AI mode is enabled)",
]


class BuddyError(Exception):
    """Raised when Buddy cannot process a request."""


# --------------------------------------------------------------------------
# Wake word / sleep detection
# --------------------------------------------------------------------------

_WAKE_PREFIX = r"(?:hey|hi|hello|ok|okay|yo|wake\s+up)"
_WAKE_TARGET = r"(?:buddy\s+(?:ai|assistant)|buddy|bud)"
# Anywhere in the utterance — used while asleep so "um, hey buddy ..." works.
_WAKE_ANY_RE = re.compile(
    rf"\b(?:{_WAKE_PREFIX}\s*,?\s*{_WAKE_TARGET}|buddy)\b",
    re.IGNORECASE,
)
# At the start of the utterance — used while awake to strip a fresh "hey buddy".
_WAKE_START_RE = re.compile(
    rf"^\s*(?:(?:{_WAKE_PREFIX}\s*,?\s*{_WAKE_TARGET})|buddy)\b[\s,!?.:;\-]*",
    re.IGNORECASE,
)

_SLEEP_PHRASES = {
    "sleep",
    "go to sleep",
    "go to sleep buddy",
    "sleep now",
    "sleep buddy",
    "stop",
    "stop listening",
    "goodbye",
    "goodbye buddy",
    "bye",
    "bye bye",
    "bye buddy",
    "good night",
    "goodnight",
    "shut down",
    "power off",
    "dismiss",
    "that is all",
    "thats all",
    "you can sleep now",
}
_SLEEP_RE = re.compile(
    r"^(?:go\s+to\s+sleep|good\s*night|bye\s+bye|stop\s+listening)(?:\s+buddy)?$"
)


def normalize(text: str) -> str:
    """Lowercase, drop apostrophes and punctuation, collapse whitespace."""
    lowered = text.lower().replace("'", "").replace("’", "")
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", lowered).split())


def _contains_phrase(norm: str, phrases: tuple[str, ...]) -> bool:
    padded = f" {norm} "
    return any(f" {phrase} " in padded for phrase in phrases)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _now() -> datetime:
    """Current local time (monkeypatched in tests)."""
    return datetime.now()


def _greeting(now: datetime | None = None) -> str:
    hour = (now or _now()).hour
    if hour < 12:
        return "Good morning"
    if hour < 18:
        return "Good afternoon"
    return "Good evening"


def _open_action(url: str, label: str) -> dict:
    return {"type": "open_url", "url": url, "label": label}


def _skill(
    reply: str,
    intent: str,
    *,
    action: dict | None = None,
    provider: str = SKILL_PROVIDER,
    model: str = SKILL_MODEL,
) -> dict:
    return {
        "reply": reply,
        "intent": intent,
        "action": action,
        "provider": provider,
        "model": model,
    }


def _result(
    reply: str,
    intent: str,
    *,
    activated: bool,
    awake: bool,
    sleeping: bool = False,
    action: dict | None = None,
    provider: str = SKILL_PROVIDER,
    model: str = SKILL_MODEL,
    started: float,
) -> dict:
    return {
        "reply": reply,
        "intent": intent,
        "activated": activated,
        "awake": awake,
        "sleeping": sleeping,
        "action": action,
        "provider": provider,
        "model": model,
        "seconds": round(time.perf_counter() - started, 3),
    }


# --------------------------------------------------------------------------
# Website shortcuts
# --------------------------------------------------------------------------

KNOWN_SITES: dict[str, tuple[str, str]] = {
    "youtube": ("YouTube", "https://www.youtube.com"),
    "google": ("Google", "https://www.google.com"),
    "github": ("GitHub", "https://github.com"),
    "wikipedia": ("Wikipedia", "https://www.wikipedia.org"),
    "calculator": ("Calculator", "https://www.calculator.net"),
    "gmail": ("Gmail", "https://mail.google.com"),
    "google maps": ("Google Maps", "https://maps.google.com"),
    "maps": ("Google Maps", "https://maps.google.com"),
    "google drive": ("Google Drive", "https://drive.google.com"),
    "drive": ("Google Drive", "https://drive.google.com"),
    "google docs": ("Google Docs", "https://docs.google.com"),
    "docs": ("Google Docs", "https://docs.google.com"),
    "google sheets": ("Google Sheets", "https://sheets.google.com"),
    "sheets": ("Google Sheets", "https://sheets.google.com"),
    "google translate": ("Google Translate", "https://translate.google.com"),
    "translate": ("Google Translate", "https://translate.google.com"),
    "google news": ("Google News", "https://news.google.com"),
    "chatgpt": ("ChatGPT", "https://chatgpt.com"),
    "openai": ("OpenAI", "https://openai.com"),
    "twitter": ("Twitter / X", "https://x.com"),
    "x": ("Twitter / X", "https://x.com"),
    "linkedin": ("LinkedIn", "https://www.linkedin.com"),
    "reddit": ("Reddit", "https://www.reddit.com"),
    "instagram": ("Instagram", "https://www.instagram.com"),
    "facebook": ("Facebook", "https://www.facebook.com"),
    "whatsapp": ("WhatsApp", "https://www.whatsapp.com"),
    "web whatsapp": ("WhatsApp Web", "https://web.whatsapp.com"),
    "amazon": ("Amazon", "https://www.amazon.com"),
    "netflix": ("Netflix", "https://www.netflix.com"),
    "spotify": ("Spotify", "https://open.spotify.com"),
    "stackoverflow": ("Stack Overflow", "https://stackoverflow.com"),
    "stack overflow": ("Stack Overflow", "https://stackoverflow.com"),
    "medium": ("Medium", "https://medium.com"),
    "pinterest": ("Pinterest", "https://www.pinterest.com"),
    "telegram": ("Telegram", "https://web.telegram.org"),
    "discord": ("Discord", "https://discord.com"),
    "zoom": ("Zoom", "https://zoom.us"),
    "outlook": ("Outlook", "https://outlook.live.com"),
    "yahoo": ("Yahoo", "https://www.yahoo.com"),
    "bing": ("Bing", "https://www.bing.com"),
    "duckduckgo": ("DuckDuckGo", "https://duckduckgo.com"),
    "w3schools": ("W3Schools", "https://www.w3schools.com"),
    "python": ("Python.org", "https://www.python.org"),
}

_OPEN_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+)?"
    r"(?:open|launch|go\s+to|visit|start|show(?:\s+me)?)\s+(.+)$",
    re.IGNORECASE,
)
_DOMAIN_RE = re.compile(
    r"[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.[a-z]{2,}(?:[/?#]\S*)?",
    re.IGNORECASE,
)
_WEB_SEARCH_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+)?"
    r"(?:(?:search|look\s+up)(?:\s+(?:google|the\s+web|the\s+internet))?\s+for"
    r"|(?:search|google)\s+)(.+)$",
    re.IGNORECASE,
)


def _clean_site_target(raw: str) -> str:
    target = raw.strip().strip(" .?!,").lower()
    target = re.sub(r"^the\s+", "", target)
    target = re.sub(r"\s+(?:website|site|webpage|web\s+page|page|app)$", "", target)
    target = re.sub(r"\b(?:please|for\s+me|now)\b", " ", target)
    return " ".join(target.split())


def _handle_open(command: str) -> dict | None:
    match = _OPEN_RE.match(command.strip())
    if not match:
        return None
    target = _clean_site_target(match.group(1))
    if not target:
        return None
    if target in KNOWN_SITES:
        label, url = KNOWN_SITES[target]
        return _skill(
            f"Opening {label}.",
            "open_url",
            action=_open_action(url, f"Open {label}"),
        )
    if _DOMAIN_RE.fullmatch(target):
        return _skill(
            f"Opening {target}.",
            "open_url",
            action=_open_action(f"https://{target}", f"Open {target}"),
        )
    search_url = f"https://www.google.com/search?q={quote_plus(target)}"
    return _skill(
        f"I don't have a shortcut for “{target}”, so I'm opening a Google search for it.",
        "open_url",
        action=_open_action(search_url, f"Search Google for “{target}”"),
    )


def _handle_web_search(command: str) -> dict | None:
    match = _WEB_SEARCH_RE.match(command.strip())
    if not match:
        return None
    query = match.group(1).strip(" ?.!")
    if not query:
        return None
    url = f"https://www.google.com/search?q={quote_plus(query)}"
    short = query if len(query) <= 48 else query[:47].rstrip() + "…"
    return _skill(
        f"Here's a web search for “{query}”.",
        "search",
        action=_open_action(url, f"Search: {short}"),
    )


# --------------------------------------------------------------------------
# Wikipedia lookup
# --------------------------------------------------------------------------

_WIKIPEDIA_HEADERS = {"User-Agent": "BuddyAssistant/1.0 (Document Intelligence app)"}
_WIKIPEDIA_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
_WIKIPEDIA_SEARCH_URL = "https://en.wikipedia.org/w/api.php"


def _wikipedia_search_title(query: str) -> str | None:
    try:
        response = requests.get(
            _WIKIPEDIA_SEARCH_URL,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": 1,
                "format": "json",
            },
            headers=_WIKIPEDIA_HEADERS,
            timeout=8,
        )
        if not response.ok:
            return None
        hits = ((response.json().get("query") or {}).get("search")) or []
        if hits:
            return str(hits[0].get("title") or "").strip() or None
    except (requests.RequestException, ValueError, AttributeError):
        return None
    return None


def _wikipedia_summary(topic: str) -> tuple[str, str, str] | None:
    """Return (extract, page_url, display_title) from English Wikipedia."""
    title = topic.strip()
    if not title:
        return None
    try:
        response = requests.get(
            _WIKIPEDIA_SUMMARY_URL + quote(title.replace(" ", "_"), safe=""),
            headers=_WIKIPEDIA_HEADERS,
            timeout=8,
        )
        if response.status_code == 404:
            found = _wikipedia_search_title(title)
            if not found:
                return None
            response = requests.get(
                _WIKIPEDIA_SUMMARY_URL + quote(found.replace(" ", "_"), safe=""),
                headers=_WIKIPEDIA_HEADERS,
                timeout=8,
            )
        if not response.ok:
            return None
        data = response.json()
        extract = " ".join(str(data.get("extract") or "").split())
        if not extract:
            return None
        page_title = str(data.get("title") or title)
        url = (
            ((data.get("content_urls") or {}).get("desktop") or {}).get("page")
            or f"https://en.wikipedia.org/wiki/{quote(page_title.replace(' ', '_'))}"
        )
        return extract, url, page_title
    except (requests.RequestException, ValueError):
        logger.warning("Wikipedia lookup failed for %r", topic, exc_info=True)
        return None


def _shorten(text: str, *, max_sentences: int = 2, max_chars: int = 420) -> str:
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part]
    picked: list[str] = []
    total = 0
    for sentence in sentences:
        if len(picked) >= max_sentences:
            break
        if total + len(sentence) > max_chars and picked:
            break
        picked.append(sentence)
        total += len(sentence) + 1
    snippet = " ".join(picked).strip()
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return snippet


def _handle_wikipedia(command: str) -> dict | None:
    if not re.search(r"\bwikipedia\b", command, re.IGNORECASE):
        return None
    text = command.strip().strip("?.!").strip()
    topic = ""
    patterns = (
        r"^(?:search|look\s+up|find)\s+(?:on\s+)?wikipedia\s+(?:for\s+)?(.+)$",
        r"^(?:search|look\s+up|find)\s+(.+?)\s+(?:on|in)\s+wikipedia$",
        r"^(?:tell\s+me\s+about|who\s+is|what\s+is)\s+(.+?)\s+(?:on|from|in)\s+wikipedia$",
        r"^(.+?)\s+(?:on|from|in)\s+wikipedia$",
    )
    for pattern in patterns:
        match = re.match(pattern, text, flags=re.IGNORECASE)
        if match:
            topic = match.group(1).strip(" \"'“”")
            break
    if not topic:
        leftover = re.sub(r"\bwikipedia\b", " ", text, flags=re.IGNORECASE)
        leftover = re.sub(
            r"\b(?:please|hey|buddy|search|for|look|up|find|tell|me|about|who|what|is)\b",
            " ",
            leftover,
            flags=re.IGNORECASE,
        )
        topic = " ".join(leftover.split()).strip(" \"'“”?,.")
    if not topic:
        label, url = KNOWN_SITES["wikipedia"]
        return _skill(
            "Opening Wikipedia.",
            "open_url",
            action=_open_action(url, f"Open {label}"),
        )
    found = _wikipedia_summary(topic)
    if found is None:
        return _skill(
            f"I couldn't find a Wikipedia article about “{topic}” right now. "
            "Try a different topic or say “open Wikipedia”.",
            "wikipedia",
        )
    extract, url, title = found
    snippet = _shorten(extract, max_sentences=2, max_chars=420)
    action_label = f"Read on Wikipedia: {title[:56]}" + ("…" if len(title) > 56 else "")
    return _skill(
        f"According to Wikipedia: {snippet}",
        "wikipedia",
        action=_open_action(url, action_label),
    )


# --------------------------------------------------------------------------
# Safe calculator
# --------------------------------------------------------------------------

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MATH_FUNCTIONS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "factorial": math.factorial,
    "pow": pow,
    "min": min,
    "max": max,
}
_MATH_CONSTANTS = {"pi": math.pi, "e": math.e}
_MATH_TRIGGER_RE = re.compile(
    r"^(?:please\s+)?"
    r"(?:calculate|compute|solve|evaluate|work\s+out|what\s+is|whats|how\s+much\s+is)"
    r"\s*(.*)$",
    re.IGNORECASE,
)
_EXPLICIT_MATH_RE = re.compile(
    r"^(?:please\s+)?(?:calculate|compute|solve|evaluate|work\s+out|math)\b",
    re.IGNORECASE,
)
_PERCENT_OF_RE = re.compile(
    r"^(?:what\s+is\s+|whats\s+|calculate\s+|compute\s+)?"
    r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)[?.!]*$",
    re.IGNORECASE,
)
_MATH_SYMBOLS_RE = re.compile(r"[\d\s+\-*/%^().,×÷−]+")
_MATH_WORDS_RE = re.compile(
    r"\b(?:sqrt|sin|cos|tan|log10|log|exp|factorial|abs|round|pow|min|max|pi|e)\b"
)


def _prepare_expression(candidate: str) -> str | None:
    expr = (
        candidate.strip()
        .strip("?.! ")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("^", "**")
    )
    replacements = (
        (r"\bsquare\s+root\s+of\s+([\d.]+)", r"sqrt(\1)"),
        (r"\bsqrt\s+of\s+([\d.]+)", r"sqrt(\1)"),
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\bmultiplied\s+by\b|\btimes\b|(?<=\d)\s*x\s*(?=\d)", "*"),
        (r"\bdivided\s+by\b|\bover\b", "/"),
        (r"\bto\s+the\s+power\s+of\b", "**"),
        (r"\bmod(?:ulo)?\b", "%"),
    )
    for pattern, replacement in replacements:
        expr = re.sub(pattern, replacement, expr, flags=re.IGNORECASE)
    expr = " ".join(expr.split())
    if not expr or not re.search(r"\d", expr):
        return None
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/%().,\s]+", expr):
        return None
    if not _MATH_SYMBOLS_RE.fullmatch(expr) and not _MATH_WORDS_RE.search(expr):
        return None
    return expr


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 256:
            raise ValueError("Exponent is too large")
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _MATH_FUNCTIONS:
            raise ValueError("Unsupported function")
        if node.keywords:
            raise ValueError("Unsupported keyword argument")
        name = node.func.id
        args = [_eval_node(arg) for arg in node.args]
        if name == "factorial":
            if (
                len(args) != 1
                or args[0] < 0
                or args[0] > 170
                or args[0] != int(args[0])
            ):
                raise ValueError("Invalid factorial")
            return math.factorial(int(args[0]))
        return _MATH_FUNCTIONS[name](*args)
    if isinstance(node, ast.Name) and node.id in _MATH_CONSTANTS:
        return _MATH_CONSTANTS[node.id]
    raise ValueError("Unsupported expression")


def _safe_eval(expr: str) -> float | int:
    if len(expr) > 240:
        raise ValueError("Expression is too long")
    result = _eval_node(ast.parse(expr, mode="eval"))
    if isinstance(result, (complex, bool)):
        raise ValueError("Unsupported result")
    value = float(result) if not isinstance(result, (int, float)) else result
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ValueError("Non-finite result")
    if abs(value) > 1e15:
        raise ValueError("Result is too large")
    return result


def _fmt_number(value: float) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value - round(value)) < 1e-9:
            return f"{int(round(value)):,}"
        return f"{value:.6g}"
    return str(value)


def _handle_calculate(command: str) -> dict | None:
    lowered = command.strip().lower()
    percent = _PERCENT_OF_RE.match(lowered)
    if percent:
        base = float(percent.group(1))
        total = float(percent.group(2))
        answer = _fmt_number(base * total / 100)
        return _skill(
            f"{_fmt_number(base)}% of {_fmt_number(total)} is {answer}.",
            "calculate",
        )

    explicit = bool(_EXPLICIT_MATH_RE.match(lowered))
    trigger = _MATH_TRIGGER_RE.match(lowered)
    if trigger is not None:
        candidate = trigger.group(1).strip(" ?.!")
    else:
        if not _MATH_SYMBOLS_RE.fullmatch(lowered.strip(" ?.!")):
            return None
        candidate = lowered.strip(" ?.!")

    if not candidate:
        if explicit:
            return _skill(
                "Opening the calculator for you.",
                "calculate",
                action=_open_action(
                    "https://www.calculator.net", "Open the calculator"
                ),
            )
        return None

    expr = _prepare_expression(candidate)
    if expr is None:
        if explicit:
            return _skill(
                "I couldn't work that out. Try something like “calculate 12 * (7 + 3)”.",
                "calculate",
            )
        return None
    try:
        value = _safe_eval(expr)
    except (ValueError, ZeroDivisionError, OverflowError, SyntaxError, TypeError):
        return _skill(
            "I couldn't work that out. Try something like “calculate 12 * (7 + 3)”.",
            "calculate",
        )
    return _skill(f"The answer is {_fmt_number(value)}.", "calculate")


# --------------------------------------------------------------------------
# Conversational built-in skills
# --------------------------------------------------------------------------

IDENTITY_REPLY = (
    "I'm Buddy, your personal AI assistant. I can tell you the time and date, "
    "look things up on Wikipedia, do quick calculations, open websites, tell a joke, "
    "and chat with you using AI when it's enabled. Say “Hey Buddy” whenever you need me."
)
HELP_REPLY = (
    "Here's what I can do:\n"
    "- **Time and date** — “what time is it?”, “what's the date?”\n"
    "- **Wikipedia** — “wikipedia Python”, “search Wikipedia for black holes”\n"
    "- **Calculator** — “calculate 12 * (7 + 3)”, “15% of 200”\n"
    "- **Open websites** — “open YouTube”, “open github.com”, “open calculator”\n"
    "- **Web search** — “search for today's weather”\n"
    "- **Document chat** — “according to my documents, what is the refund policy?”, "
    "“ask my documents for the project deadline”, or switch Document chat on\n"
    "- **Fun** — “tell me a joke”\n\n"
    "Say **“Hey Buddy”** to wake me and **“go to sleep”** to dismiss me. "
    "While I'm awake you can skip the wake word."
)
JOKES = [
    "Why do programmers prefer dark mode? Because light attracts bugs!",
    "Why did the developer go broke? Because he used up all his cache.",
    "What do you call a fake noodle? An impasta.",
    "Why did the scarecrow win an award? Because he was outstanding in his field!",
    "What do you call a bear with no teeth? A gummy bear!",
    "Why don't scientists trust atoms? Because they make up everything!",
    "Why was the math book sad? Because it had too many problems.",
    "I told my computer I needed a break, and it said: “No problem, I'll go to sleep.”",
]


def _handle_time_date(norm: str) -> dict | None:
    wants_time = norm in {"time", "what time"} or _contains_phrase(
        norm,
        (
            "what time is it",
            "what is the time",
            "whats the time",
            "the time",
            "current time",
            "tell me the time",
            "time now",
            "time right now",
            "got the time",
            "what time it is",
        ),
    )
    wants_date = norm in {
        "date",
        "today",
        "what day",
        "whats today",
        "what is today",
        "todays date",
    } or _contains_phrase(
        norm,
        (
            "what is the date",
            "whats the date",
            "what date is it",
            "the date",
            "todays date",
            "today date",
            "what day is it",
            "what day is today",
            "what is today",
            "whats today",
            "current date",
            "date today",
            "what is the day",
            "what date is today",
        ),
    )
    if not wants_time and not wants_date:
        return None
    now = _now()
    time_text = now.strftime("%I:%M %p").lstrip("0")
    date_text = f"{now.strftime('%A')}, {now.strftime('%B')} {now.day}, {now.year}"
    if wants_time and wants_date:
        return _skill(
            f"Today is {date_text}, and the time is {time_text}.", "datetime"
        )
    if wants_time:
        return _skill(f"It's {time_text}.", "time")
    return _skill(f"Today is {date_text}.", "date")


def _handle_smalltalk(norm: str) -> dict | None:
    if norm in {
        "hi",
        "hello",
        "hey",
        "yo",
        "howdy",
        "greetings",
        "hi there",
        "hello there",
        "hey there",
        "sup",
        "whats up",
    } or re.match(r"^good\s+(?:morning|afternoon|evening)(?:\s+buddy)?$", norm):
        return _skill(f"{_greeting()}! How can I help you today?", "greeting")

    if norm in {
        "how are you",
        "how are you doing",
        "how is it going",
        "hows it going",
        "how do you do",
        "you good",
    }:
        return _skill(
            "I'm doing great, thanks for asking! How can I help you today?",
            "greeting",
        )

    if _contains_phrase(
        norm,
        (
            "who are you",
            "what are you",
            "your name",
            "whats your name",
            "what is your name",
            "tell me your name",
            "introduce yourself",
            "tell me about yourself",
            "what should i call you",
            "who is buddy",
        ),
    ):
        return _skill(IDENTITY_REPLY, "identity")

    if _contains_phrase(
        norm,
        ("thank you", "thanks", "thank u", "thankyou", "thx", "appreciate it", "many thanks"),
    ):
        return _skill(
            "You're welcome! I'm happy to help — just call me anytime.", "thanks"
        )

    if norm in {
        "help",
        "commands",
        "menu",
        "skills",
        "options",
        "what can you do",
        "what can you help with",
        "what can you help me with",
        "what are your skills",
        "what are your commands",
        "list commands",
        "show commands",
        "show your skills",
        "your skills",
    } or _contains_phrase(
        norm,
        ("what can you do", "list your commands", "show your skills", "how do you work"),
    ):
        return _skill(HELP_REPLY, "help")

    if norm == "joke" or _contains_phrase(
        norm, ("tell me a joke", "tell a joke", "say something funny", "make me laugh", "joke")
    ):
        return _skill(random.choice(JOKES), "joke")
    return None


_DOC_TARGET = (
    r"(?:(?:my|the|our|your|uploaded|provided|selected|these|those)\s+)?"
    r"(?:documents?|pdfs?|files?)"
)
_DOC_INTENT_RES = (
    # "ask my documents ...", "search the document for ...", "look in my files"
    re.compile(
        r"\b(?:ask|search|check|look\s+(?:in|at|through)|find\s+(?:in|from)|"
        r"read|scan|extract|pull|get)\b.*\b" + _DOC_TARGET + r"\b",
        re.IGNORECASE,
    ),
    # "according to my documents ...", "from the document ...", "in my file ..."
    re.compile(
        r"\b(?:according\s+to|based\s+on|from|in|inside|within)\b.*\b"
        + _DOC_TARGET
        + r"\b",
        re.IGNORECASE,
    ),
    # "what does the document say about ...", "my document mentions ..."
    re.compile(
        r"\b"
        + _DOC_TARGET
        + r"\b\s*(?:says?|states?|mentions?|contains?|shows?|covers?|about|regarding)\b",
        re.IGNORECASE,
    ),
    # "summarize my document", "explain the uploaded pdf"
    re.compile(
        r"\b(?:summari[sz]e|explain|describe|outline)\b.*\b" + _DOC_TARGET + r"\b",
        re.IGNORECASE,
    ),
    # "document: what is the refund policy?"
    re.compile(r"^\s*(?:documents?|doc)\s*(?:chat)?\s*[:,]\s*\S", re.IGNORECASE),
)


def is_document_query(text: str) -> bool:
    """True when an utterance clearly asks about the user's documents."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return False
    return any(pattern.search(cleaned) for pattern in _DOC_INTENT_RES)


# --------------------------------------------------------------------------
# AI fallback
# --------------------------------------------------------------------------

BUDDY_SYSTEM_PROMPT = (
    "You are Buddy, the user's friendly personal AI assistant inside the "
    "Document Intelligence application. Reply in one to three short, natural "
    "sentences that sound good when read aloud: warm, clear and helpful. "
    "Answer general questions directly. If asked to do something you cannot "
    "do, say so briefly and suggest a built-in skill you have: time, date, "
    "Wikipedia lookups, calculations, opening websites, or jokes. "
    "Never claim to be any other assistant."
)


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    pieces.append(text)
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    pieces.append(text)
        return "\n".join(pieces)
    return str(content)


def _llm_reply(
    text: str,
    provider: str | None = None,
    model_name: str | None = None,
) -> dict | None:
    """Answer a free-form question with the selected provider/model.

    When no explicit selection is supplied (or it is unusable) the configured
    providers are tried in the usual default-first order so a dead key never
    breaks Buddy.
    """
    payload = providers_payload()
    by_id = {item["id"]: item for item in payload["providers"]}
    default = payload.get("default_provider")
    candidates: list[tuple[str, str]] = []

    if provider and provider != SKILL_PROVIDER and provider != LOCAL_PROVIDER:
        selected = by_id.get(provider)
        if selected and selected.get("configured"):
            models = list(selected.get("models") or [])
            chosen = model_name or (models[0] if models else None)
            if chosen and (not models or chosen in models):
                candidates.append((provider, chosen))

    fallback: list[tuple[str, str]] = []
    for item in payload["providers"]:
        item_id = item["id"]
        if item_id == LOCAL_PROVIDER or not item.get("configured"):
            continue
        models = item.get("models") or []
        if models and (item_id, models[0]) not in fallback:
            fallback.append((item_id, models[0]))
    fallback.sort(key=lambda pair: 0 if pair[0] == default else 1)
    for pair in fallback:
        if pair not in candidates:
            candidates.append(pair)

    for candidate_provider, candidate_model in candidates:
        try:
            llm = create_chat_model(candidate_provider, candidate_model)
            result = llm.invoke(
                [
                    SystemMessage(content=BUDDY_SYSTEM_PROMPT),
                    HumanMessage(content=text),
                ]
            )
            reply = _content_to_text(getattr(result, "content", result)).strip()
            if reply:
                return {
                    "reply": reply,
                    "provider": candidate_provider,
                    "model": candidate_model,
                }
        except Exception:
            # A dead key or transient provider failure should never break the
            # assistant: log it and let the next provider (or built-ins) answer.
            logger.warning(
                "Buddy LLM fallback failed via %s", candidate_provider, exc_info=True
            )
    return None


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------


def _dispatch_skill(command: str, norm: str) -> dict | None:
    smalltalk = _handle_smalltalk(norm)
    if smalltalk is not None:
        return smalltalk
    timed = _handle_time_date(norm)
    if timed is not None:
        return timed
    opened = _handle_open(command)
    if opened is not None:
        return opened
    wiki = _handle_wikipedia(command)
    if wiki is not None:
        return wiki
    searched = _handle_web_search(command)
    if searched is not None:
        return searched
    calculated = _handle_calculate(command)
    if calculated is not None:
        return calculated
    return None


def builtin_skill(command: str) -> dict | None:
    """Return the deterministic built-in skill result for a command, if any."""
    raw = " ".join((command or "").split())
    if not raw:
        return None
    return _dispatch_skill(raw, normalize(raw))


def prepare_turn(text: str, awake: bool = False) -> dict:
    """Apply wake/sleep handling and return the turn outcome.

    ``kind`` is one of ``ignored`` (asleep and no wake word), ``wake``
    (greeting only), ``sleep`` (dismiss phrase) or ``command`` (an actionable
    request with the wake word already stripped).
    """
    raw = " ".join((text or "").split())
    if not raw:
        raise BuddyError("No message was provided")

    was_awake = bool(awake)
    activated = False
    command = raw

    if not was_awake:
        wake = _WAKE_ANY_RE.search(command)
        if wake is None:
            return {
                "kind": "ignored",
                "command": "",
                "activated": False,
                "awake": False,
                "was_awake": False,
            }
        activated = True
        command = command[wake.end() :].strip(" \t,.!?:;-")
    else:
        wake = _WAKE_START_RE.match(command)
        if wake is not None:
            activated = True
            command = command[wake.end() :].strip(" \t,.!?:;-")

    if not command:
        return {
            "kind": "wake",
            "command": "",
            "activated": activated,
            "awake": True,
            "was_awake": was_awake,
        }

    norm = normalize(command)
    if norm in _SLEEP_PHRASES or _SLEEP_RE.fullmatch(norm):
        return {
            "kind": "sleep",
            "command": command,
            "activated": activated,
            "awake": False,
            "was_awake": was_awake,
        }

    return {
        "kind": "command",
        "command": command,
        "activated": activated,
        "awake": True,
        "was_awake": was_awake,
    }


def respond(
    text: str,
    awake: bool = False,
    can_use_ai: bool = False,
    provider: str | None = None,
    model_name: str | None = None,
) -> dict:
    """Process one utterance for Buddy.

    When ``awake`` is False only utterances containing the wake word (for
    example "Hey Buddy, what time is it?") are processed; everything else is
    ignored and returns an empty reply with ``intent="ignored"``. The returned
    ``awake`` flag is the state the caller should keep for the next message.
    """
    started = time.perf_counter()
    turn = prepare_turn(text, awake)
    kind = turn["kind"]
    activated = turn["activated"]

    if kind == "ignored":
        return _result("", "ignored", activated=False, awake=False, started=started)

    if kind == "wake":
        if turn["was_awake"]:
            reply = f"I'm right here! {_greeting()} — what can I do for you?"
        else:
            reply = (
                f"{_greeting()}! I'm Buddy, your personal AI assistant. "
                "How can I help you?"
            )
        return _result(reply, "wake", activated=activated, awake=True, started=started)

    if kind == "sleep":
        return _result(
            "Alright, going to sleep. Say “Hey Buddy” when you need me.",
            "sleep",
            activated=activated,
            awake=False,
            sleeping=True,
            started=started,
        )

    command = turn["command"]
    skill = builtin_skill(command)
    if skill is not None:
        return _result(
            skill["reply"],
            skill["intent"],
            activated=activated,
            awake=True,
            action=skill.get("action"),
            provider=skill.get("provider", SKILL_PROVIDER),
            model=skill.get("model", SKILL_MODEL),
            started=started,
        )

    if can_use_ai:
        if provider or model_name:
            llm = _llm_reply(command, provider=provider, model_name=model_name)
        else:
            llm = _llm_reply(command)
        if llm is not None:
            return _result(
                llm["reply"],
                "chat",
                activated=activated,
                awake=True,
                provider=llm["provider"],
                model=llm["model"],
                started=started,
            )
        reply = (
            "I couldn't reach an AI model just now, but I can still help with the time, "
            "Wikipedia lookups, calculations, opening websites, or a joke. Try “help”."
        )
    else:
        reply = (
            "I can't use AI chat on this account, but I can still tell you the time and "
            "date, look anything up on Wikipedia, do quick calculations, open websites "
            "and web searches, and tell a joke. Say “help” to see everything."
        )
    return _result(
        reply,
        "unknown",
        activated=activated,
        awake=True,
        started=started,
    )


def status() -> dict:
    """Static description of the assistant for the status endpoint."""
    return {
        "name": ASSISTANT_NAME,
        "wake_words": list(WAKE_WORDS),
        "skills": list(SKILLS),
    }
