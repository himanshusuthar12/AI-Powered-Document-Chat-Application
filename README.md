# AI-Powered Document Chat Application

A production-ready, private document-intelligence platform: upload documents, have
them indexed into a **Qdrant** vector database, and chat with them through your choice
of LLM providers — or through pure local retrieval, no LLM key required. Includes a
**hybrid speech engine** (Whisper speech-to-text + OpenAI / ElevenLabs / free local
text-to-speech), role-based access control, an admin console, and a polished
Streamlit client with browser-persisted sessions.

---

## Table of contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Project structure](#project-structure)
4. [Quick start](#quick-start)
5. [Configuration reference (.env)](#configuration-reference-env)
6. [Running the app](#running-the-app)
7. [Using the Streamlit UI](#using-the-streamlit-ui)
8. [API reference](#api-reference)
9. [Role-based access control](#role-based-access-control)
10. [Speech services (STT / TTS)](#speech-services-stt--tts)
11. [Buddy personal assistant](#buddy-personal-assistant)
12. [Vector database (Qdrant)](#vector-database-qdrant)
13. [Production checklist](#production-checklist)
14. [Testing & code quality](#testing--code-quality)
15. [Troubleshooting](#troubleshooting)

---

## Features

| Area | What you get |
|---|---|
| **Document ingestion** | PDF, DOCX, XLSX, XLSM upload → text extraction → smart chunking → embeddings → Qdrant |
| **Chat** | Retrieval-augmented answers with citations, per-document scope, processing-time metadata |
| **Providers** | OpenAI, Anthropic, Google Gemini, and a free **local retrieval** mode (no LLM needed) |
| **Speech-to-text** | OpenAI Whisper API, or free offline **faster-whisper** (int8, CPU-optimized) |
| **Text-to-speech** | OpenAI TTS, ElevenLabs turbo, or free offline Hugging Face MMS-VITS |
| **Buddy assistant** | Hands-free, voice-only wake-word assistant: listens, detects speech, answers aloud from time/date, Wikipedia, calculator, websites, jokes **and your uploaded documents**, with voice-controlled document chat, provider/model options and citations |
| **RBAC** | Admins see/manage everything; users see only their own documents; per-account AI-mode switch |
| **Auth** | Argon2 password hashing, JWT access/refresh cookies with rotation & reuse detection, session list, revoke-all |
| **UI** | Streamlit client with an obsidian/indigo glass design: dark/light themes, icon sidebar, ambient grid, stat cards and styled tables, ChatGPT-style composer, browser-persisted login across refresh |
| **Ops** | Rate limiting, security headers, request-ID logging, health endpoints, structured logging, CORS |

---

## Architecture

```mermaid
flowchart LR
    B[Browser<br/>Streamlit UI :8501] -->|cookie auth| API[FastAPI :8002]
    API --> DB[(MySQL / SQLite)]
    API -->|embed + search| Q[(Qdrant<br/>cloud or embedded)]
    API -->|LLM answers| LLM[OpenAI / Anthropic / Google]
    API -->|Whisper STT| S1[OpenAI API]
    API -->|TTS| S2[OpenAI / ElevenLabs]
    API -->|free mode| S3[faster-whisper<br/>+ MMS-VITS local]
    U[User uploads] -->|upload / process| API
```

**Request flow (document chat):**

1. User signs in → the backend sets `access_token` / `refresh_token` HTTP-only cookies.
2. Documents are uploaded and processed: text is chunked, embedded, and stored in
   Qdrant with `owner_id` / `document_id` payload indexes.
3. On each question the API embeds the query, runs a **role-scoped filtered vector
   search** in Qdrant, then either synthesizes an answer with the selected LLM or
   returns the top passages directly (local mode).
4. Every exchange is persisted (history, provider, tokens, cost) for the admin
   analytics console.
5. Speech endpoints convert microphone input → text (STT) and answers → audio (TTS)
   using the same hybrid provider resolution.
6. The **Buddy** assistant runs its built-in skills locally on the server (time,
   Wikipedia, calculator, website launcher) and falls back to the configured LLM
   provider for free-form questions when the account has AI mode enabled.

---

## Project structure

```
AI-Powered Document Chat Application/   ← MAIN directory: everything lives here
├── .env                        # THE configuration file (project root)
├── .env.example                # Template to copy to .env
├── README.md
├── app/
│   ├── api/                    # auth, users, documents, chat, speech, admin routers
│   ├── core/                   # config (.env), database, security, middleware, ratelimit
│   ├── models/                 # SQLAlchemy models (users, documents, queries, sessions…)
│   ├── schemas.py              # Pydantic request/response models
│   ├── services/
│   │   ├── ingestion.py        # extract → chunk → index into Qdrant (+ startup backfill)
│   │   ├── vectorstore.py      # Qdrant client, dynamic collection, RBAC filters
│   │   ├── chat.py             # answer pipeline (retrieval → LLM or local)
│   │   ├── providers.py        # provider registry & availability
│   │   ├── speech.py           # hybrid STT/TTS engine
│   │   └── buddy.py            # Buddy assistant: wake word, built-in skills, document/AI chat
│   ├── ui/
│   │   └── buddy_widget/
│   │       └── index.html      # voice-only Buddy widget (mic, VAD, orb, model options, doc chat, citations, audio playback)
│   └── main.py                 # FastAPI app, lifespan (backfill + speech warmup)
├── streamlit_app.py            # the Streamlit client
├── .streamlit/config.toml      # obsidian dark base theme for Streamlit's own widgets
├── tests/                      # pytest suite
├── alembic/ · migrations/      # DB migrations
├── uploads/ · vector_data/ · backups/ · voice_models/
├── .venv/ · requirements.txt · alembic.ini · pytest.ini
└── AI-Powered DCA-UI/          # optional React frontend (same API, kept as-is)
```

> ⚠️ **Only the project-root `.env` is read** — by the backend
> (`app/core/config.py`) and the Streamlit client (`streamlit_app.py`) alike.
> Do not put configuration files anywhere else.

---

## Quick start

### 1. Prerequisites

- Python 3.11+ (Windows/macOS/Linux)
- A Qdrant instance (cloud free tier works) — or nothing, embedded mode is automatic
- LLM API key(s) — optional; local retrieval works without any

### 2. Configure

Copy the template and fill in your keys — the file must live in the
**project root** (`AI-Powered Document Chat Application/.env`):

```powershell
cd "AI-Powered Document Chat Application"
Copy-Item .env.example .env
```

```env
SECRET_KEY=change-me-to-a-long-random-string
ADMIN_EMAIL=admin@example.com
ADMIN_PASSWORD=Admin-password-123

# LLM providers (optional — leave empty for local-only chat)
OPENAI_API_KEY=
GOOGLE_API_KEY=
ANTHROPIC_API_KEY=

# Qdrant (leave QDRANT_URL empty for the embedded file-based instance)
QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your-qdrant-key
QDRANT_COLLECTION=document_chunks

# Speech (see the speech section below)
ELEVENLABS_API_KEY=
STT_PROVIDER=auto
TTS_PROVIDER=auto
```

### 3. Install & run

Run everything from the project root — there is only one directory:

```powershell
cd "AI-Powered Document Chat Application"
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m alembic upgrade head     # initialize the database
.\.venv\Scripts\python -m uvicorn app.main:app --port 8002   # backend

# second terminal — the UI
.\.venv\Scripts\python -m streamlit run streamlit_app.py     # UI on :8501
```

Open `http://localhost:8501`, sign in with `ADMIN_EMAIL` / `ADMIN_PASSWORD`
(the bootstrap creates the first administrator automatically at startup).

---

## Configuration reference (.env)

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | dev value | JWT signing — **must** be a long random string in production |
| `DATABASE_URL` | SQLite | `mysql+pymysql://user:pass@host/db` for production |
| `ADMIN_EMAIL` / `ADMIN_PASSWORD` | — | Creates/promotes the first administrator at startup |
| `ACCESS_TOKEN_MINUTES` / `REFRESH_TOKEN_DAYS` | 15 / 7 | Cookie lifetimes; refresh rotates on every use |
| `COOKIE_SECURE` / `COOKIE_SAMESITE` | false / strict | Set `COOKIE_SECURE=true` behind HTTPS |
| `FRONTEND_ORIGINS` / `TRUSTED_HOSTS` | localhost values | CORS + host allowlist |
| `MAX_UPLOAD_MB` | 25 | Per-file upload limit |
| `EMBEDDING_MODEL` / `EMBEDDING_DEVICE` | MiniLM-L6-v2 / cpu | Sentence-transformers embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` / `RETRIEVAL_K` | 1000 / 150 / 5 | Chunking & retrieval tuning |
| `PROVIDER_MODELS_JSON` | built-ins | Per-provider model lists (Gemini, etc.) |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` | — | LLM credentials |
| `QDRANT_URL` / `QDRANT_API_KEY` | empty | Empty URL ⇒ embedded file-based Qdrant at `vector_data/qdrant` |
| `QDRANT_COLLECTION` | `document_chunks` | Shared collection for all users (RBAC via payload filters) |
| `QDRANT_AUTO_BACKFILL` | true | Re-index existing ready documents when the collection is empty |
| `STT_PROVIDER` / `TTS_PROVIDER` | auto | `auto` \| `openai` \| `elevenlabs` \| `free` |
| `ELEVENLABS_API_KEY` / `ELEVENLABS_VOICE_ID` | — / Rachel | ElevenLabs TTS |
| `LOCAL_STT_MODEL` | `tiny` | faster-whisper size: `tiny` \| `base` \| `small` … |
| `LOCAL_TTS_MODEL` | `en_US-amy-medium` | Piper voice (or `facebook/mms-tts-eng` for MMS-VITS) |
| `SPEECH_WARMUP` | true | Pre-load local speech models at startup (fast first request) |
| `LOG_JSON` / `LOG_LEVEL` | false / INFO | Logging format & verbosity |

---

## Running the app

| Component | Command | URL |
|---|---|---|
| Backend API | `python -m uvicorn app.main:app --port 8002` | `http://127.0.0.1:8002` (docs at `/api/docs`) |
| Streamlit UI | `python -m streamlit run streamlit_app.py` | `http://localhost:8501` |

On startup the backend:

1. Creates storage directories and verifies the database (runs migrations check).
2. Bootstraps the first admin from `ADMIN_EMAIL`/`ADMIN_PASSWORD` (one-way, never overwritten).
3. Purges expired refresh sessions.
4. **Backfills** all ready documents into Qdrant if the collection is empty
   (skipped when `APP_ENV=test` or `QDRANT_AUTO_BACKFILL=false`).
5. **Warms up** the local speech models in a background thread so the first
   STT/TTS request is fast.

---

## Using the Streamlit UI

- **Interface** — obsidian dark theme with indigo/violet glass surfaces, an
  ambient grid, icon sidebar, top context bar, hero suggestion cards, stat cards
  and styled tables; the **Profile & settings** expander holds the theme switch,
  password change and sign-out actions.
- **Sign in** — sessions survive page refreshes: tokens are mirrored into browser
  cookies and restored automatically on reload. *Sign out* clears them everywhere.
- **Chat** — ChatGPT-style composer. The `＋` popover selects provider, model and
  document scope, plus a `🎙` recorder to ask by voice (transcribed first) and a
  *Speak answers* toggle that reads each reply aloud.
- **Buddy** — a hands-free, **voice-only** personal assistant page (no text box).
  Press *Start Buddy* once and allow the microphone: a glowing voice orb shows
  its state, speech is detected automatically (voice activity detection), and
  every reply is spoken back aloud. Say **“Hey Buddy”** to wake it — it activates
  and answers the same sentence; while awake no wake word is needed. Say
  **“go to sleep”** / **“goodbye”** to dismiss it. Live captions and recent
  exchanges are shown for accessibility, website actions appear as link buttons,
  citation chips list the document sources, and the `＋` composer is not needed.
  Inside the voice widget, **Provider** / **Model** selectors let you switch the
  model (the chosen model drives document chat and AI chat) and the
  **📄 Document chat** toggle answers every question from your uploaded
  documents. You can also trigger document chat by voice without the toggle:
  *“Hey Buddy, according to my documents, what is the refund policy?”*,
  *“ask my documents for the project deadline”*, *“what does my document say
  about leave?”*. The answer is shown with source chips and read aloud. Built-in
  skills: time/date, Wikipedia, calculator, opening websites, web search, jokes,
  help, document chat and AI chat.
- **Documents** — upload, process, re-process, delete. Admins can switch between
  *My documents* and *All users' documents* (owner column shown).
- **History & cost** (admin) — all exchanges with provider, tokens and cost,
  plus aggregated analytics.
- **Users** (admin) — create accounts, toggle **AI mode** (`can_use_ai`), promote
  to admin, reset passwords.
- **Theme** — dark/light toggle in the Profile expander; also `?theme=light` URL param.

---

## API reference

All endpoints are prefixed with `/api` and (except auth) require the auth cookies.

| Method | Endpoint | Who | Purpose |
|---|---|---|---|
| POST | `/auth/register` | public | Create the first account (or per policy) |
| POST | `/auth/login` | public | Sign in (sets auth cookies) |
| POST | `/auth/refresh` | cookie | Rotate tokens |
| POST | `/auth/logout` | any | Revoke the current session |
| GET | `/auth/me` | any | Current profile |
| GET/PATCH/DELETE | `/users…` | admin | Manage accounts (role, `can_use_ai`) |
| GET | `/documents?scope=all&owner_id=` | admin | List documents (admins may widen scope) |
| POST | `/documents/upload` | any | Upload & process a document |
| POST | `/documents/{id}/reprocess` | owner | Re-extract & re-index |
| DELETE | `/documents/{id}` | owner | Delete document + its vectors |
| GET | `/providers` | any | Available chat providers (`can_use_ai` flag included) |
| POST | `/chat` | any | RAG answer (accepts admin `owner_ids` scoping) |
| GET | `/buddy/status` | any | Buddy wake words, skills, `can_use_ai`, plus chat-option `providers` + `default_provider` |
| POST | `/buddy/message` | any | One Buddy utterance (`{message, awake}`) → reply, new awake state, action |
| POST | `/buddy/chat` | any | Voice-controlled Buddy turn with built-in skills, **document chat** and model options (`{message, awake, provider?, model_name?, document_mode?, document_ids?, owner_ids?}`) → reply, citations, `history_id` |
| GET | `/history` | any | Own history; admins see all |
| GET | `/analytics` | admin | Usage, token & cost aggregates |
| GET | `/speech/providers` | any | Resolved STT/TTS providers |
| POST | `/speech/transcribe` | any | Audio file → text (multipart `file`, `provider` form field) |
| POST | `/speech/tts` | any | Text → audio bytes (`{text, provider}` JSON) |
| GET | `/health/live` · `/health/ready` | public | Liveness / readiness |

Interactive docs: **`http://127.0.0.1:8002/api/docs`**.

---

## Role-based access control

| Capability | User (`role=user`) | Admin (`role=admin`) |
|---|---|---|
| Documents visible | Own only | Own + everyone's (`?scope=all`) or a chosen owner |
| Chat search scope | Own documents only | My documents / All users / Specific user (`owner_ids`) |
| LLM providers | Only if `can_use_ai` — otherwise **local retrieval only** | All configured providers |
| Speech providers | Forced to the **free local** models | Auto/OpenAI/ElevenLabs/free |
| Buddy assistant | All built-in skills; document chat via local retrieval; AI chat only if `can_use_ai` | Built-in skills + document chat + AI chat using configured providers/models |
| User management, analytics | — | ✔ |

Enforcement is layered: the UI hides options, the API validates, and Qdrant
queries apply owner filters — a non-admin can never retrieve another user's
vectors even with a hand-crafted request.

---

## Speech services (STT / TTS)

Provider resolution is **hybrid and dynamic** — `auto` picks the best configured
engine at call time; explicit choices are honored when configured; AI-disabled
accounts are always served by the free local models.

| Direction | Priority (auto) | Explicit options | Free fallback |
|---|---|---|---|
| Speech → text | OpenAI (`whisper-1`) → free | `openai`, `free` | **faster-whisper** int8, CPU, single beam + VAD |
| Text → speech | OpenAI (`tts-1`) → ElevenLabs (turbo v2.5) → free | `openai`, **ElevenLabs**, `free` | **Piper ONNX** (offline, ~0.3s warm) with Hugging Face MMS-VITS fallback |

When the caller chooses **auto**, a failing paid provider degrades gracefully to
the next in the chain (OpenAI → ElevenLabs → free local) instead of erroring; an
explicit provider choice surfaces the real error so the key can be fixed.

**Speed engineering**

- Models are loaded **once** and reused; `SPEECH_WARMUP=true` pre-loads them in a
  background thread at startup, so the first request is fast too.
- STT runs CTranslate2 **int8** quantization with `beam_size=1` and VAD filtering —
  typically 1–3s for voice-note-length audio on CPU.
- Free TTS runs **Piper** (ONNX), roughly **0.3–0.5s per sentence** on CPU; voices
  download once from Hugging Face and are cached in `voice_models/`.
- Long text is capped (4,000 chars via API, 1,000 per free synthesis) and the
  MMS fallback splits it into ≤320-character sentence chunks, keeping latency
  low and audio coherent.
- Every response reports its processing time (`seconds` field / `X-Speech-Seconds`
  header) so you can verify performance.

Example:

```bash
curl -X POST http://127.0.0.1:8002/api/speech/tts \
  -H "Content-Type: application/json" \
  -b cookies.txt \
  -d '{"text": "Quarterly revenue grew by fifteen percent.", "provider": "auto"}' \
  --output answer.wav
```

---

## Buddy personal assistant

Buddy is a wake-word activated personal AI assistant built into the app
(`app/services/buddy.py`, `app/api/buddy.py`, **Buddy** page in the Streamlit UI).
The wake/asleep state is kept per UI session and updated by every reply, so the
assistant and UI always stay in sync.

**Wake word** — Buddy sleeps until an utterance contains **“Hey Buddy”** (also
`hi buddy`, `hello buddy`, `ok buddy`, or `buddy` alone). The wake word can be
combined with a request in the same turn: *“Hey Buddy, what time is it?”*
activates Buddy and answers immediately. While awake, messages need no wake
word. Say **“go to sleep”**, **“sleep”**, **“goodbye”**, **“bye”** or **“stop”**
to dismiss Buddy again. Messages sent while asleep are ignored (the UI shows a
hint, and `intent` is `"ignored"`).

| Skill | Example | Output |
|---|---|---|
| Time & date | `Hey Buddy, what time is it?` · `what's the date?` | Local time / date |
| Wikipedia | `Hey Buddy, wikipedia Python` · `search Wikipedia for black holes` | 2-sentence summary + article link |
| Calculator | `Hey Buddy, calculate 12 * (7 + 3)` · `15% of 200` | Safe AST-evaluated answer (no `eval`) |
| Open websites | `Hey Buddy, open YouTube` · `open github.com` | One-click link button (unknown sites → Google search) |
| Web search | `search for today's weather` | Google search link button |
| Small talk | `hello`, `who are you`, `help`, `tell me a joke`, `thanks` | Friendly reply / help menu |
| **Document chat** | `Hey Buddy, according to my documents, what is the refund policy?` · `ask my documents for the project deadline` · or switch **📄 Document chat** on and ask anything | RAG answer from your uploaded documents + citation chips + spoken reply (same pipeline as Chat, recorded in query history) |
| AI chat | `Hey Buddy, write a poem about clouds` | Selected provider/model (only if `can_use_ai`) |

**Document chat & model options** — `POST /api/buddy/chat` extends Buddy turns
with document-grounded answers. Built-in skills still run first, then any
question containing a document phrase (or any question while `document_mode`
is on) goes through the same retrieval pipeline as Chat: RBAC-scoped Qdrant
search, optional LLM answer or free local retrieval, saved to query history,
and returned with `citations` plus `history_id`. The provider/model comes from
the request (`provider`, `model_name`); omit them to use the default from
`/api/buddy/status`, which also lists every configured provider and its models
for the Buddy **Provider** / **Model** selectors. The chosen model is used for
both document chat and free-form AI chat. When document lookup cannot answer
(no ready documents, no matching content, or the LLM provider is unreachable)
Buddy returns a spoken guidance reply with `intent: "document"` and empty
`citations` instead of an HTTP error, so the voice assistant can read it aloud.
Accounts with `can_use_ai=false` see only **Local retrieval** and are forced to
`local / semantic-retrieval` server-side; they can still search their own
documents without any external LLM.

**AI fallback & RBAC** — Built-in skills are deterministic, need no API key and
work for every account, including accounts with AI mode disabled. Unknown
questions go to the selected or best configured LLM provider (same registry as
document chat, ordered by the default provider) only when `can_use_ai=true`; if
the provider fails or no key is configured, Buddy replies with a
built-in-skills suggestion. AI-disabled accounts never reach an external LLM
through Buddy.

**Voice-only interface** — the Buddy page renders a custom Streamlit voice
widget (`app/ui/buddy_widget/index.html`, self-contained HTML/CSS/JS, no external
CDN). It captures the microphone with the browser's Web Audio + MediaRecorder
APIs and detects speech locally (RMS threshold with an adaptive noise floor and
an 850 ms pause detector). Each detected utterance is sent to the Streamlit
backend, which runs **STT → Buddy → TTS** through the hybrid speech API, and the
resulting audio is sent back to the widget and played automatically. The widget
also shows **Provider** and **Model** selects and a **📄 Document chat** toggle;
changes are sent back as component values, stored in the Streamlit session, and
included in every `/api/buddy/chat` turn. There is no text input on this page:
the orb, captions, citation chips and recent-list are display-only, and the
selects/toggle are the only controls.

| Orb state | Meaning |
|---|---|
| 🌙 Sleeping | Microphone is on, listening for the wake word; ambient speech is ignored silently |
| 🎙 Awake | Buddy is listening — speak normally without the wake word |
| 🎙 Hearing you… | Recording your sentence; stops automatically when you pause |
| ✨ Thinking… | Transcribing, thinking and synthesizing the spoken answer |
| 🔊 Speaking… | Playing Buddy's voice reply; listening resumes when it finishes |

The Start button is required once because browsers only allow microphone access
after a user gesture; microphone capture needs `localhost`/`127.0.0.1` or HTTPS
(Chrome, Edge, Firefox or Safari). The main app's browser already grants the
component iframe microphone access; if you use an embedded preview pane that
blocks microphone permissions, open `http://127.0.0.1:8501` in a regular browser
window instead.

```bash
curl -X POST http://127.0.0.1:8002/api/buddy/message \
  -H "Content-Type: application/json" -b cookies.txt \
  -d '{"message": "Hey Buddy, what time is it?", "awake": false}'

# Voice-controlled document chat with an explicit provider/model
curl -X POST http://127.0.0.1:8002/api/buddy/chat \
  -H "Content-Type: application/json" -b cookies.txt \
  -d '{"message": "Hey Buddy, according to my documents, what is the refund policy?", "awake": false, "provider": "local", "model_name": "semantic-retrieval"}'
```

Response fields: `reply`, `intent` (`wake`, `sleep`, `ignored`, `time`, `date`,
`datetime`, `wikipedia`, `calculate`, `open_url`, `search`, `greeting`,
`identity`, `help`, `joke`, `thanks`, `chat`, `document`, `unknown`),
`activated`, `awake`, `sleeping`, `action` (`{type, url, label}` for links),
`provider`, `model`, `seconds`. The `/api/buddy/chat` response adds `citations`
(`document_id`, `filename`, `page_number`, `section`, `excerpt`, …) and
`history_id` (present when the turn was answered from documents; `null` for
skills/failures).

---

## Vector database (Qdrant)

- **One shared collection** (`document_chunks`) for all users; every point's
  payload carries `metadata.owner_id`, `metadata.document_id`, `chunk_index`,
  `filename`, `page_number`, `section`.
- **Dynamic setup** — the collection is created on first use with the vector size
  probed from the live embedding model, and `metadata.owner_id` /
  `metadata.document_id` payload indexes are created idempotently for fast
  filtered search.
- **Modeless switching** — set `QDRANT_URL` for a Qdrant server/cloud; leave it
  empty for the embedded file-persisted instance (no server required).
- **Per-document writes** — upserts replace one document's points (delete-by-
  filter then re-add), so reprocessing a document never rebuilds the whole index.
- **RBAC at query time** — non-admin searches are hard-filtered to
  `owner_id == user.id`; admins may filter by `owner_ids` or search everything.

---

## Production checklist

- [ ] `SECRET_KEY` = 32+ random characters (`python -c "import secrets;print(secrets.token_urlsafe(48))"`)
- [ ] `DATABASE_URL` → managed MySQL (`mysql+pymysql://…`)
- [ ] `COOKIE_SECURE=true` (HTTPS) and correct `COOKIE_SAMESITE`
- [ ] `ADMIN_EMAIL`/`ADMIN_PASSWORD` set (or created and then removed from `.env`)
- [ ] `TRUSTED_HOSTS` limited to your domain(s); `FRONTEND_ORIGINS` to your UI origin
- [ ] Qdrant cloud/server with API key; `QDRANT_AUTO_BACKFILL=false` after the first run
- [ ] Rate limits reviewed (`app/core/ratelimit.py`)
- [ ] `APP_ENV=production` (enforces the above and disables insecure defaults)
- [ ] Run `alembic upgrade head` as a deployment step
- [ ] Serve behind a reverse proxy (nginx/Caddy) with TLS

---

## Testing & code quality

```powershell
cd "AI-Powered Document Chat Application"
.\.venv\Scripts\python -m pytest -q          # test suite (hermetic — no network, no backfill)
.\.venv\Scripts\python -m ruff check app tests streamlit_app.py
.\.venv\Scripts\python -m ruff format app tests streamlit_app.py
```

Tests run with `APP_ENV=test`, which disables the admin bootstrap, Qdrant
backfill, and speech warmup so nothing touches external services.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Keys in `.env` seem ignored | They must be in the **project root** `.env` (`AI-Powered Document Chat Application/.env`) — no other `.env` is read |
| Port 8002 busy | A previous uvicorn instance is running — kill stale `python.exe` processes |
| `422 Upload and process a document…` | The account has no processed documents yet (expected for new users) |
| OpenAI chat returns 401 | The key in root `.env` is invalid — paste a fresh one and restart |
| First STT/TTS request slow | Keep `SPEECH_WARMUP=true`; the first-ever run also downloads model files |
| Login lost on refresh (Streamlit) | Cookies `dca_at`/`dca_rt` must be allowed — don't block third-party cookies for `localhost` |
| HuggingFace download warnings | Harmless; set `HF_TOKEN` to raise rate limits |
