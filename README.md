# AI-Powered Document Chat Application

**Created by Himanshu Suthar**

A private document-intelligence platform: upload PDF/DOCX/XLSX files, index them
into a **local FAISS vector index**, and chat with them through OpenAI, Anthropic,
Google Gemini — or with **local retrieval only**, no LLM key required. It ships
with role-based access control, an admin console, a hybrid speech engine
(Whisper STT + OpenAI/ElevenLabs/Piper TTS), a wake-word **Buddy** voice
assistant, and a polished Streamlit client with persisted sessions.


## Product demo

<div align="center">
  <video src="./assets/demo.mp4" controls muted autoplay loop playsinline width="100%">
    Your browser does not support HTML5 video.
    <a href="./assets/demo.mp4">Open the demo video</a>.
  </video>
</div>

---

## Table of contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Project structure](#project-structure)
4. [Quick start](#quick-start)
5. [Configuration reference](#configuration-reference)
6. [Running the app](#running-the-app)
7. [Using the Streamlit UI](#using-the-streamlit-ui)
8. [API reference](#api-reference)
9. [Role-based access control](#role-based-access-control)
10. [Vector search (FAISS)](#vector-search-faiss)
11. [Speech services (STT / TTS)](#speech-services-stt--tts)
12. [Buddy personal assistant](#buddy-personal-assistant)
13. [Database](#database)
14. [Production checklist](#production-checklist)
15. [Testing & code quality](#testing--code-quality)
16. [Troubleshooting](#troubleshooting)

---

## Features

| Area | What you get |
|---|---|
| **Document ingestion** | PDF, DOCX, XLSX, XLSM upload → text extraction → smart chunking → embeddings → local FAISS index |
| **Chat** | Retrieval-augmented answers with citations, per-document scope and processing-time metadata |
| **Providers** | OpenAI, Anthropic, Google Gemini, and a free **local retrieval** mode (no LLM needed) |
| **Vector store** | Self-contained **FAISS** index persisted under `vector_data/faiss` — no server, no API key |
| **Speech-to-text** | OpenAI Whisper API, or free offline **faster-whisper** (int8, CPU-optimized) |
| **Text-to-speech** | OpenAI TTS, ElevenLabs turbo, or free offline **Piper** (with MMS-VITS fallback) |
| **Buddy assistant** | Hands-free, voice-only wake-word assistant: time/date, Wikipedia, calculator, websites, jokes, **your documents**, with provider/model options and citations |
| **RBAC** | Admins see/manage everything; users see only their own documents; per-account AI switch |
| **Auth** | Argon2 password hashing, JWT access/refresh cookies with rotation & reuse detection, session list, revoke-all |
| **UI** | Streamlit client with an obsidian/indigo glass design: dark/light themes, icon sidebar, stat cards, styled tables, ChatGPT-style composer, browser-persisted login |
| **Ops** | Rate limiting, security headers, request-ID logging, health endpoints, structured logging, CORS |

---

## Architecture

```mermaid
flowchart LR
    B[Browser<br/>Streamlit UI :8501] -->|cookie auth| API[FastAPI :8002]
    API --> DB[(MySQL<br/>users · docs · history)]
    API -->|embed + search| F[(Local FAISS index<br/>vector_data/faiss)]
    API -->|LLM answers| LLM[OpenAI / Anthropic / Google]
    API -->|Whisper STT| S1[OpenAI API]
    API -->|TTS| S2[OpenAI / ElevenLabs]
    API -->|free mode| S3[faster-whisper<br/>+ Piper TTS]
    U[User uploads] -->|upload / process| API
```

**Request flow (document chat):**

1. User signs in → the backend sets `access_token` / `refresh_token` HTTP-only cookies.
2. Uploaded documents are parsed, chunked, embedded, and written to the local FAISS
   index with `owner_id` / `document_id` metadata.
3. On each question the API embeds the query, runs a **role-scoped vector search**
   in FAISS (post-filtered by owner/document), then either synthesizes an answer
   with the selected LLM or returns the top passages directly (local mode).
4. Every exchange is persisted (history, provider, tokens, cost) for analytics.
5. Speech endpoints convert microphone input → text and answers → audio using the
   same hybrid provider resolution.
6. **Buddy** runs built-in skills locally on the server and falls back to the
   configured LLM for free-form questions when the account has AI mode enabled.

---

## Project structure

```
AI-Powered Document Chat Application/     ← main project directory
├── .env                          # local configuration (never commit)
├── .env.example                  # configuration template
├── README.md
├── app/
│   ├── api/                      # auth, users, documents, chat, speech, buddy, admin routers
│   ├── core/                     # config, database, security, middleware, rate limiting
│   ├── models.py                 # SQLAlchemy models (users, documents, chunks, history…)
│   ├── schemas.py                # Pydantic request/response models
│   ├── services/
│   │   ├── ingestion.py          # extract → chunk → index into FAISS (+ startup backfill)
│   │   ├── vectorstore.py        # local FAISS index, persistence, RBAC post-filter
│   │   ├── chat.py               # answer pipeline (retrieval → LLM or local)
│   │   ├── providers.py          # provider registry & availability
│   │   ├── speech.py             # hybrid STT/TTS engine
│   │   └── buddy.py              # wake word, built-in skills, document/AI chat
│   ├── ui/buddy_widget/
│   │   └── index.html            # voice-only Buddy widget (mic, VAD, orb, doc chat, citations)
│   └── main.py                   # FastAPI app, lifespan (backfill + speech warmup)
├── streamlit_app.py              # Streamlit client
├── .streamlit/config.toml        # Streamlit base theme
├── migrations/                   # Alembic migrations (versions/, env.py)
├── tests/                        # pytest suite
├── uploads/                      # stored source files
├── vector_data/faiss/            # persisted FAISS index (index.faiss + index.pkl)
├── backups/ · voice_models/
├── requirements.txt · alembic.ini · pytest.ini · pyproject.toml
└── .venv/                        # local virtual environment
```

> ⚠️ **Only the project-root `.env` is read** — by the backend
> (`app/core/config.py`) and the Streamlit client (`streamlit_app.py`) alike.

---

## Quick start

### 1. Prerequisites

- Python 3.11+
- MySQL 5.7+ (or use SQLite for a quick local run)
- LLM API key(s) — optional; local retrieval works without any
- No vector database server required: FAISS runs in-process

### 2. Configure

Copy the template and fill in your values — the file must live in the
**project root**:

```powershell
cd "AI-Powered Document Chat Application"
Copy-Item .env.example .env
```

```env
SECRET_KEY=change-me-to-a-long-random-string
ADMIN_EMAIL=admin@example.com
ADMIN_PASSWORD=Admin-password-123

# MySQL (recommended) or sqlite:///./document_chat.db for local-only
DATABASE_URL=mysql+pymysql://user:password@host:3306/database

# LLM providers (optional — leave empty for local-only chat)
OPENAI_API_KEY=
GOOGLE_API_KEY=
ANTHROPIC_API_KEY=

# Local vector index (defaults are fine)
FAISS_INDEX_PATH=./vector_data/faiss
FAISS_AUTO_BACKFILL=true

# Speech
STT_PROVIDER=auto
TTS_PROVIDER=auto
```

### 3. Install & run

```powershell
cd "AI-Powered Document Chat Application"
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python -m alembic upgrade head          # create/update the schema
.\.venv\Scripts\python -m uvicorn app.main:app --port 8002   # backend

# second terminal — the UI
.\.venv\Scripts\python -m streamlit run streamlit_app.py     # UI on :8501
```

Open `http://localhost:8501` and sign in with `ADMIN_EMAIL` / `ADMIN_PASSWORD`
(the first administrator is created automatically at startup).

---

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `SECRET_KEY` | dev value | JWT signing — **must** be a long random string in production |
| `DATABASE_URL` | SQLite | `mysql+pymysql://user:pass@host:3306/db` for production |
| `DB_POOL_SIZE` / `DB_POOL_MAX_OVERFLOW` / `DB_POOL_RECYCLE_SECONDS` | 10 / 20 / 1800 | MySQL connection pool tuning |
| `ADMIN_EMAIL` / `ADMIN_PASSWORD` | — | Creates/promotes the first administrator at startup |
| `ACCESS_TOKEN_MINUTES` / `REFRESH_TOKEN_DAYS` | 15 / 7 | Cookie lifetimes; refresh rotates on every use |
| `COOKIE_SECURE` / `COOKIE_SAMESITE` | false / strict | Set `COOKIE_SECURE=true` behind HTTPS |
| `FRONTEND_ORIGINS` / `TRUSTED_HOSTS` | localhost values | CORS + host allowlist |
| `MAX_UPLOAD_MB` / `MAX_REQUEST_MB` | 25 / 30 | Upload and request limits |
| `EMBEDDING_MODEL` / `EMBEDDING_DEVICE` | MiniLM-L6-v2 / cpu | Sentence-transformers embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` / `RETRIEVAL_K` | 1000 / 150 / 5 | Chunking & retrieval tuning |
| `FAISS_INDEX_PATH` | `./vector_data/faiss` | Directory holding `index.faiss` + `index.pkl` |
| `FAISS_AUTO_BACKFILL` | true | Re-index ready documents when the FAISS index is empty |
| `PROVIDER_MODELS_JSON` | built-ins | Per-provider model lists |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `GOOGLE_API_KEY` | — | LLM credentials |
| `STT_PROVIDER` / `TTS_PROVIDER` | auto | `auto` \| `openai` \| `elevenlabs` \| `free` |
| `ELEVENLABS_API_KEY` / `ELEVENLABS_VOICE_ID` | — / Rachel | ElevenLabs TTS |
| `LOCAL_STT_MODEL` | `tiny` | faster-whisper size: `tiny` \| `base` \| `small` … |
| `LOCAL_TTS_MODEL` | `en_US-amy-medium` | Piper voice |
| `SPEECH_WARMUP` | true | Pre-load local speech models at startup |
| `LOG_JSON` / `LOG_LEVEL` | false / INFO | Logging format & verbosity |

---

## Running the app

| Component | Command | URL |
|---|---|---|
| Backend API | `python -m uvicorn app.main:app --port 8002` | `http://127.0.0.1:8002` (docs at `/api/docs`) |
| Streamlit UI | `python -m streamlit run streamlit_app.py` | `http://localhost:8501` |

On startup the backend:

1. Creates storage directories and verifies the database schema.
2. Bootstraps the first admin from `ADMIN_EMAIL`/`ADMIN_PASSWORD` (one-way).
3. Purges expired refresh sessions.
4. **Backfills** ready documents into the local FAISS index when it is empty
   (skipped when `APP_ENV=test` or `FAISS_AUTO_BACKFILL=false`).
5. **Warms up** the local speech models in a background thread.

---

## Using the Streamlit UI

- **Interface** — obsidian dark theme with indigo/violet glass surfaces, an
  ambient grid, icon sidebar, top context bar, hero suggestion cards, stat cards
  and styled tables; the **Profile & settings** expander holds the theme switch,
  password change and sign-out actions.
- **Sign in** — sessions survive page refreshes: tokens are mirrored into browser
  cookies and restored automatically. *Sign out* clears them everywhere.
- **Chat** — ChatGPT-style composer. The `＋` popover selects provider, model and
  document scope, plus a `🎙` recorder to ask by voice and a *Speak answers* toggle.
- **Buddy** — a hands-free, **voice-only** page (no text box). Press *Start Buddy*
  once and allow the microphone; the orb shows its state, speech is detected
  automatically, and replies are spoken aloud. Say **“Hey Buddy”** to wake it and
  **“go to sleep”** / **“goodbye”** to dismiss it. Provider/model selectors and a
  **📄 Document chat** toggle are the only controls. Built-in skills: time/date,
  Wikipedia, calculator, opening websites, web search, jokes, help, document chat
  and AI chat.
- **Documents** — upload, process, re-process, delete. Admins can switch between
  *My documents* and *All users' documents*.
- **History & cost** (admin) — all exchanges with provider, tokens and cost, plus
  aggregated analytics.
- **Users** (admin) — create accounts, toggle **AI mode** (`can_use_ai`), promote
  to admin, reset passwords.
- **Theme** — dark/light toggle in the Profile expander; also `?theme=light`.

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
| GET | `/buddy/status` | any | Wake words, skills, `can_use_ai`, chat-option providers |
| POST | `/buddy/message` | any | One Buddy utterance (`{message, awake}`) → reply, state, action |
| POST | `/buddy/chat` | any | Voice-controlled turn with skills, **document chat** and model options |
| GET | `/history` | any | Own history; admins see all |
| GET | `/analytics` | admin | Usage, token & cost aggregates |
| GET | `/speech/providers` | any | Resolved STT/TTS providers |
| POST | `/speech/transcribe` | any | Audio file → text (multipart `file`, `provider`) |
| POST | `/speech/tts` | any | Text → audio bytes (`{text, provider}`) |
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
| Buddy assistant | All built-in skills; document chat via local retrieval; AI chat only if `can_use_ai` | Built-in skills + document chat + AI chat |
| User management, analytics | — | ✔ |

Enforcement is layered: the UI hides options, the API validates, and FAISS
searches apply an owner/document predicate — a non-admin can never retrieve
another user's chunks even with a hand-crafted request.

---

## Vector search (FAISS)

- **Local, file-persisted index** — `vector_data/faiss/index.faiss` holds the
  vectors and `index.pkl` the document store. No Qdrant server or API key.
- **One shared index** for all users; every chunk stores `owner_id`,
  `document_id`, `chunk_index`, `filename`, `page_number` and `section`.
- **Cosine similarity** — embeddings are L2-normalized and the index uses inner
  product (`IndexFlatIP`), so scores are cosine similarities (higher = closer).
- **Per-document writes** — reprocessing a document deletes only that document's
  vectors, re-adds them, then persists the index; deleting a document removes its
  vectors.
- **RBAC at query time** — FAISS has no server-side filters, so a metadata
  predicate is applied to the candidate results: non-admins match only
  `owner_id == user.id`; admins may filter by `owner_ids` or search everything.
- **Automatic rebuild** — when the index is missing/empty at startup, ready
  documents are re-indexed from the database (`FAISS_AUTO_BACKFILL=true`). You can
  also click *Re-process* on a document at any time.
- **Single-process assumption** — FAISS lives in the backend process; run one
  backend worker, or put `vector_data/` on shared storage and restart after
  changes. For multi-instance deployments use a managed vector database.

---

## Speech services (STT / TTS)

Provider resolution is **hybrid and dynamic** — `auto` picks the best configured
engine at call time; explicit choices are honored when configured; AI-disabled
accounts are always served by the free local models.

| Direction | Priority (auto) | Explicit options | Free fallback |
|---|---|---|---|
| Speech → text | OpenAI (`whisper-1`) → free | `openai`, `free` | **faster-whisper** int8, CPU, VAD |
| Text → speech | OpenAI (`tts-1`) → ElevenLabs → free | `openai`, **ElevenLabs**, `free` | **Piper ONNX** (offline) with MMS-VITS fallback |

When the caller chooses **auto**, a failing paid provider degrades gracefully to
the next in the chain instead of erroring; an explicit provider surfaces the real
error so the key can be fixed.

**Speed engineering**

- Models are loaded **once** and reused; `SPEECH_WARMUP=true` pre-loads them in a
  background thread so the first request is fast too.
- STT uses CTranslate2 **int8** quantization with `beam_size=1` and VAD filtering.
- Free TTS runs **Piper** (ONNX), roughly **0.3–0.5s per sentence** on CPU; voices
  download once and are cached in `voice_models/`.
- Every response reports its processing time (`seconds` / `X-Speech-Seconds`).

```bash
curl -X POST http://127.0.0.1:8002/api/speech/tts \
  -H "Content-Type: application/json" -b cookies.txt \
  -d '{"text": "Quarterly revenue grew by fifteen percent.", "provider": "auto"}' \
  --output answer.wav
```

---

## Buddy personal assistant

Buddy is a wake-word activated assistant (`app/services/buddy.py`,
`app/api/buddy.py`, **Buddy** page in the UI). Wake/asleep state is kept per UI
session and updated by every reply.

**Wake word** — Buddy sleeps until an utterance contains **“Hey Buddy”** (also
`hi buddy`, `hello buddy`, `ok buddy`, or `buddy` alone). The wake word can be
combined with a request: *“Hey Buddy, what time is it?”*. While awake, messages
need no wake word. Say **“go to sleep”**, **“sleep”**, **“goodbye”**, **“bye”** or
**“stop”** to dismiss it. Messages while asleep are ignored (`intent: "ignored"`).

| Skill | Example | Output |
|---|---|---|
| Time & date | `Hey Buddy, what time is it?` | Local time / date |
| Wikipedia | `Hey Buddy, wikipedia Python` | 2-sentence summary + link |
| Calculator | `calculate 12 * (7 + 3)` · `15% of 200` | Safe AST-evaluated answer |
| Open websites | `open YouTube` · `open github.com` | One-click link button |
| Web search | `search for today's weather` | Google search link |
| Small talk | `hello`, `who are you`, `help`, `tell me a joke` | Friendly reply |
| **Document chat** | `according to my documents, what is the refund policy?` | RAG answer + citation chips + spoken reply |
| AI chat | `write a poem about clouds` | Selected provider/model (if `can_use_ai`) |

**Document chat & model options** — `POST /api/buddy/chat` runs built-in skills
first, then any document question (or any question while `document_mode` is on)
goes through the same retrieval pipeline as Chat: RBAC-scoped FAISS search,
optional LLM answer or free local retrieval, saved to query history, and returned
with `citations` plus `history_id`. Provider/model come from the request or the
default from `/api/buddy/status`. When lookup cannot answer, Buddy returns a
spoken guidance reply with `intent: "document"` and empty `citations` instead of
an HTTP error. Accounts with `can_use_ai=false` are forced to
`local / semantic-retrieval` server-side.

**Voice-only interface** — the Buddy page renders a self-contained widget
(`app/ui/buddy_widget/index.html`, no external CDN). It captures the microphone
with Web Audio + MediaRecorder, detects speech locally (RMS threshold, adaptive
noise floor, 850 ms pause detector), and sends each utterance to the Streamlit
backend, which runs **STT → Buddy → TTS**. The returned audio plays
automatically. There is no text input: the orb, captions, citation chips and
recent list are display-only.

| Orb state | Meaning |
|---|---|
| 🌙 Sleeping | Listening for the wake word; ambient speech ignored |
| 🎙 Awake | Listening — speak normally |
| 🎙 Hearing you… | Recording; stops automatically on pause |
| ✨ Thinking… | Transcribing, thinking, synthesizing |
| 🔊 Speaking… | Playing the reply; listening resumes afterwards |

The Start button is required once because browsers only allow microphone access
after a user gesture; microphone capture needs `localhost`/`127.0.0.1` or HTTPS.
If an embedded preview blocks microphone permissions, open
`http://127.0.0.1:8501` in a regular browser window.

```bash
curl -X POST http://127.0.0.1:8002/api/buddy/message \
  -H "Content-Type: application/json" -b cookies.txt \
  -d '{"message": "Hey Buddy, what time is it?", "awake": false}'

curl -X POST http://127.0.0.1:8002/api/buddy/chat \
  -H "Content-Type: application/json" -b cookies.txt \
  -d '{"message": "according to my documents, what is the refund policy?", "awake": true, "provider": "local", "model_name": "semantic-retrieval"}'
```

---

## Database

The backend uses SQLAlchemy and supports **MySQL** (recommended) and **SQLite**
(tests / quick local runs). Alembic owns the schema.

```powershell
# apply migrations (safe to re-run)
.\.venv\Scripts\python -m alembic upgrade head

# check the current revision
.\.venv\Scripts\python -m alembic current
```

For MySQL, set a URL such as:

```env
DATABASE_URL=mysql+pymysql://sql12842872:password@sql12.freesqldatabase.com:3306/sql12842872
DB_POOL_SIZE=10
DB_POOL_MAX_OVERFLOW=20
DB_POOL_RECYCLE_SECONDS=1800
```

If the database is empty, start the backend once: it bootstraps the admin account
and backfills documents into FAISS. Free MySQL hosts may close idle connections;
`pool_pre_ping` plus the pool recycle settings above handle that automatically.

---

## Production checklist

- [ ] `SECRET_KEY` = 32+ random characters (`python -c "import secrets;print(secrets.token_urlsafe(48))"`)
- [ ] `DATABASE_URL` → managed MySQL (`mysql+pymysql://…`)
- [ ] `COOKIE_SECURE=true` (HTTPS) and correct `COOKIE_SAMESITE`
- [ ] `ADMIN_EMAIL`/`ADMIN_PASSWORD` set (remove the password after first start)
- [ ] `TRUSTED_HOSTS` limited to your domain(s); `FRONTEND_ORIGINS` to your UI origin
- [ ] Run a **single backend worker** (FAISS is in-process) or use shared storage
- [ ] Persist `vector_data/faiss/` and `uploads/` on durable storage
- [ ] Rate limits reviewed (`app/core/ratelimit.py`)
- [ ] `APP_ENV=production` (enforces the above and disables insecure defaults)
- [ ] Run `alembic upgrade head` as a deployment step
- [ ] Serve behind a reverse proxy (nginx/Caddy) with TLS

---

## Testing & code quality

```powershell
cd "AI-Powered Document Chat Application"
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m ruff check app tests streamlit_app.py
.\.venv\Scripts\python -m ruff format app tests streamlit_app.py
.\.venv\Scripts\python -m pip check
```

Tests run with `APP_ENV=test`, which disables the admin bootstrap, FAISS
backfill and speech warmup so nothing touches external services.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| MySQL connection fails | Verify `DATABASE_URL`, host/port, and that the database exists. Run `alembic upgrade head`. Free hosts may need a moment to wake up. |
| Keys in `.env` seem ignored | They must be in the **project root** `.env` — no other `.env` is read |
| Port 8002 busy | A previous uvicorn instance is running — kill stale `python.exe` processes |
| Chat returns `503 The vector database could not be searched` | Check the backend log; delete `vector_data/faiss/` and restart to rebuild, or *Re-process* the document |
| Search finds nothing | Confirm the document status is **ready** and belongs to the signed-in user (or use an admin account) |
| `422 Upload and process a document…` | The account has no processed documents yet |
| OpenAI chat returns 401 | The key in root `.env` is invalid — paste a fresh one and restart |
| Provider import error (`ContextOverflowError`, `ModelProfile`) | Mixed LangChain versions — run `pip install -r requirements.txt` then `pip check` |
| First STT/TTS request slow | Keep `SPEECH_WARMUP=true`; the first run also downloads model files |
| Login lost on refresh | Cookies `dca_at`/`dca_rt` must be allowed for `localhost` |
| HuggingFace download warnings | Harmless; set `HF_TOKEN` to raise rate limits |

---

**Created by Himanshu Suthar**
