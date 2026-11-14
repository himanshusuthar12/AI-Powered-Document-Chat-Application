"""Speech endpoints: speech-to-text (Whisper) and text-to-speech.

Providers are resolved dynamically — OpenAI when configured and selected,
ElevenLabs for premium TTS when configured, and free local models
(faster-whisper / Hugging Face MMS) otherwise. Accounts with AI mode
disabled are always served by the free local models.
"""

from __future__ import annotations

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import Response

from app.api.deps import current_user
from app.core.ratelimit import limiter
from app.models import User
from app.schemas import SpeechProvidersOut, TranscriptionOut, TTSRequest
from app.services import speech
from app.services.speech import SpeechError

router = APIRouter(prefix="/speech", tags=["speech"])


@router.get("/providers", response_model=SpeechProvidersOut)
def speech_providers(user: User = Depends(current_user)):
    status_info = speech.speech_status()
    return {"can_use_ai": bool(user.can_use_ai), **status_info}


@router.post("/transcribe", response_model=TranscriptionOut)
@limiter.limit("30/minute")
def transcribe(
    request: Request,
    file: UploadFile = File(...),
    provider: str = Form("auto"),
    user: User = Depends(current_user),
):
    data = file.file.read()
    try:
        result = speech.transcribe(
            data,
            file.filename or "audio.wav",
            provider,
            can_use_ai=bool(user.can_use_ai),
        )
    except SpeechError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    return result


@router.post("/tts")
@limiter.limit("30/minute")
def text_to_speech(
    request: Request,
    payload: TTSRequest,
    user: User = Depends(current_user),
):
    try:
        result = speech.synthesize(
            payload.text, payload.provider, can_use_ai=bool(user.can_use_ai)
        )
    except SpeechError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
        ) from exc
    return Response(
        content=result["audio"],
        media_type=result["mime"],
        headers={
            "X-Speech-Provider": result["provider"],
            "X-Speech-Model": result["model"],
            "X-Speech-Seconds": str(result["seconds"]),
        },
    )
