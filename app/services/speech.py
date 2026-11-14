"""Hybrid speech services: speech-to-text (STT) and text-to-speech (TTS).

Provider selection is dynamic — "auto" resolves at call time to the best
available engine:

* **openai** — Whisper API (``whisper-1``) and OpenAI TTS (``tts-1``), used
  when the caller asks for OpenAI or when ``auto`` finds an OpenAI key.
* **elevenlabs** — ElevenLabs ``eleven_turbo_v2_5`` TTS (fast, low-latency),
  used when explicitly selected or when ``auto`` finds an ElevenLabs key and
  no OpenAI key.
* **free** — offline models, always available and used for accounts with AI
  mode disabled: ``faster-whisper`` (int8 CTranslate2) for STT and the
  Hugging Face ``facebook/mms-tts-eng`` VITS model for TTS.

Models are loaded once and reused for every request; a background warmup at
application startup removes the first-call download/load penalty.
"""

from __future__ import annotations

import io
import logging
import threading
import time
import wave
from typing import Any

import requests

from app.core.config import settings

logger = logging.getLogger(__name__)

STT_PROVIDERS = ("auto", "openai", "free")
TTS_PROVIDERS = ("auto", "openai", "elevenlabs", "free")

OPENAI_STT_MODEL = "whisper-1"
OPENAI_TTS_MODEL = "tts-1"
OPENAI_TTS_VOICE = "alloy"
ELEVENLABS_MODEL = "eleven_turbo_v2_5"

# Free TTS runs locally; short chunks keep latency low and audio coherent.
FREE_TTS_MAX_INPUT = 1000
FREE_TTS_CHUNK = 320

MAX_AUDIO_BYTES = 25 * 1024 * 1024


class SpeechError(Exception):
    """Raised when a speech operation cannot be completed."""


# --------------------------------------------------------------------------
# Lazy model singletons (loaded once, reused forever)
# --------------------------------------------------------------------------

_whisper_model: Any | None = None
_whisper_lock = threading.Lock()

_tts_bundle: tuple[Any, Any] | None = None
_tts_lock = threading.Lock()

_piper_bundle: Any | None = None
_piper_lock = threading.Lock()


def _whisper():
    """faster-whisper model: int8 quantized, CPU, single pass."""
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel

                started = time.perf_counter()
                _whisper_model = WhisperModel(
                    settings.local_stt_model,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=max(2, _cpu_count() // 2),
                )
                logger.info(
                    "Loaded free STT model '%s' in %.1fs",
                    settings.local_stt_model,
                    time.perf_counter() - started,
                )
    return _whisper_model


def _mms_tts():
    """Hugging Face MMS VITS text-to-speech model (free, offline)."""
    global _tts_bundle
    if _tts_bundle is None:
        with _tts_lock:
            if _tts_bundle is None:
                import torch
                from transformers import AutoTokenizer, VitsModel

                started = time.perf_counter()
                name = settings.local_tts_model
                tokenizer = AutoTokenizer.from_pretrained(name)
                model = VitsModel.from_pretrained(name)
                model.eval()
                torch.set_num_threads(max(2, _cpu_count() // 2))
                _tts_bundle = (model, tokenizer)
                logger.info(
                    "Loaded free TTS model '%s' in %.1fs",
                    name,
                    time.perf_counter() - started,
                )
    return _tts_bundle


def _cpu_count() -> int:
    import os

    return os.cpu_count() or 4


def _piper_voice():
    """Piper ONNX voice: near-real-time TTS on CPU.

    Voices are pulled from the Hugging Face ``rhasspy/piper-voices`` repository
    on first use and cached under ``settings.voice_models_dir``. A voice name
    like ``en_US-amy-medium`` maps to ``en/en_US/amy/medium/<name>.onnx``.
    """
    global _piper_bundle
    if _piper_bundle is None:
        with _piper_lock:
            if _piper_bundle is None:
                from pathlib import Path
                from urllib.request import urlretrieve

                from piper import PiperVoice

                name = settings.local_tts_model
                parts = name.split("-")  # e.g. en_US-amy-medium
                if len(parts) != 3:
                    raise SpeechError(
                        f"Unsupported Piper voice '{name}' "
                        "(expected e.g. 'en_US-amy-medium')"
                    )
                language, locale, voice_name, quality = (
                    parts[0].split("_")[0],
                    parts[0],
                    parts[1],
                    parts[2],
                )
                base = (
                    "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
                    f"{language}/{locale}/{voice_name}/{quality}/{name}"
                )
                cache = Path(settings.voice_models_dir)
                cache.mkdir(parents=True, exist_ok=True)
                started = time.perf_counter()
                for suffix in (".onnx", ".onnx.json"):
                    target = cache / f"{name}{suffix}"
                    if not target.exists():
                        urlretrieve(f"{base}{suffix}", target)
                _piper_bundle = PiperVoice.load(
                    str(cache / f"{name}.onnx"),
                    str(cache / f"{name}.onnx.json"),
                    use_cuda=False,
                )
                logger.info(
                    "Loaded free TTS voice '%s' in %.1fs",
                    name,
                    time.perf_counter() - started,
                )
    return _piper_bundle


# --------------------------------------------------------------------------
# Provider resolution (hybrid: best available unless explicitly requested)
# --------------------------------------------------------------------------


def resolve_stt(requested: str) -> str:
    """Resolve an STT request to a concrete provider id."""
    choice = (requested or "auto").strip().lower()
    if choice not in STT_PROVIDERS:
        raise SpeechError(f"Unknown speech-to-text provider '{requested}'")
    if choice == "auto":
        return "openai" if settings.openai_api_key else "free"
    if choice == "openai" and not settings.openai_api_key:
        raise SpeechError("OpenAI speech-to-text is not configured")
    return choice


def resolve_tts(requested: str) -> str:
    """Resolve a TTS request to a concrete provider id."""
    choice = (requested or "auto").strip().lower()
    if choice not in TTS_PROVIDERS:
        raise SpeechError(f"Unknown text-to-speech provider '{requested}'")
    if choice == "auto":
        if settings.openai_api_key:
            return "openai"
        if settings.elevenlabs_api_key:
            return "elevenlabs"
        return "free"
    if choice == "openai" and not settings.openai_api_key:
        raise SpeechError("OpenAI text-to-speech is not configured")
    if choice == "elevenlabs" and not settings.elevenlabs_api_key:
        raise SpeechError("ElevenLabs is not configured (set ELEVENLABS_API_KEY)")
    return choice


def speech_status() -> dict:
    """What is configured and what 'auto' currently resolves to."""
    return {
        "stt": {
            "resolved": resolve_stt("auto"),
            "openai": bool(settings.openai_api_key),
            "free_model": settings.local_stt_model,
        },
        "tts": {
            "resolved": resolve_tts("auto"),
            "openai": bool(settings.openai_api_key),
            "elevenlabs": bool(settings.elevenlabs_api_key),
            "free_model": settings.local_tts_model,
        },
    }


# --------------------------------------------------------------------------
# Speech-to-text
# --------------------------------------------------------------------------


def _openai_transcribe(data: bytes, filename: str) -> dict:
    started = time.perf_counter()
    response = requests.post(
        "https://api.openai.com/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        files={"file": (filename or "audio.wav", data)},
        data={"model": OPENAI_STT_MODEL},
        timeout=settings.llm_timeout_seconds,
    )
    if not response.ok:
        raise SpeechError(f"OpenAI transcription failed: {response.text[:200]}")
    return {
        "text": response.json().get("text", ""),
        "provider": "openai",
        "model": OPENAI_STT_MODEL,
        "seconds": round(time.perf_counter() - started, 2),
    }


def _free_transcribe(data: bytes, filename: str) -> dict:
    started = time.perf_counter()
    model = _whisper()
    segments, info = model.transcribe(
        io.BytesIO(data),
        beam_size=1,
        best_of=1,
        temperature=0.0,
        vad_filter=True,
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return {
        "text": text,
        "provider": "free",
        "model": f"faster-whisper/{settings.local_stt_model}",
        "seconds": round(time.perf_counter() - started, 2),
        "language": getattr(info, "language", None),
    }


def transcribe(data: bytes, filename: str, requested: str, can_use_ai: bool) -> dict:
    """Convert speech audio to text with the resolved provider."""
    if not data:
        raise SpeechError("No audio was provided")
    if len(data) > MAX_AUDIO_BYTES:
        raise SpeechError("Audio file exceeds the 25MB limit")
    provider = resolve_stt(requested)
    if not can_use_ai and provider != "free":
        provider = "free"
    if provider == "openai":
        try:
            return _openai_transcribe(data, filename)
        except SpeechError:
            # 'auto' degrades gracefully to the free offline model when the
            # OpenAI API is unreachable or misconfigured; an explicit 'openai'
            # request surfaces the error so the operator can fix the key.
            if (requested or "auto").strip().lower() == "auto":
                logger.warning(
                    "OpenAI transcription failed; falling back to the free model"
                )
            else:
                raise
    return _free_transcribe(data, filename)


# --------------------------------------------------------------------------
# Text-to-speech
# --------------------------------------------------------------------------


def _openai_tts(text: str) -> dict:
    started = time.perf_counter()
    response = requests.post(
        "https://api.openai.com/v1/audio/speech",
        headers={
            "Authorization": f"Bearer {settings.openai_api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": OPENAI_TTS_MODEL,
            "voice": OPENAI_TTS_VOICE,
            "input": text[:4096],
            "response_format": "mp3",
        },
        timeout=settings.llm_timeout_seconds,
    )
    if not response.ok:
        raise SpeechError(f"OpenAI speech failed: {response.text[:200]}")
    return {
        "audio": response.content,
        "mime": "audio/mpeg",
        "provider": "openai",
        "model": OPENAI_TTS_MODEL,
        "seconds": round(time.perf_counter() - started, 2),
    }


def _elevenlabs_tts(text: str) -> dict:
    started = time.perf_counter()
    response = requests.post(
        (f"https://api.elevenlabs.io/v1/text-to-speech/{settings.elevenlabs_voice_id}"),
        headers={
            "xi-api-key": settings.elevenlabs_api_key or "",
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        },
        json={
            "text": text[:2500],
            "model_id": ELEVENLABS_MODEL,
        },
        timeout=settings.llm_timeout_seconds,
    )
    if not response.ok:
        raise SpeechError(f"ElevenLabs speech failed: {response.text[:200]}")
    return {
        "audio": response.content,
        "mime": "audio/mpeg",
        "provider": "elevenlabs",
        "model": ELEVENLABS_MODEL,
        "seconds": round(time.perf_counter() - started, 2),
    }


def _wav_bytes(samples, sample_rate: int) -> bytes:
    """Encode a float waveform as 16-bit PCM WAV bytes."""
    import numpy as np

    audio = np.clip(samples, -1.0, 1.0)
    pcm = (audio * 32767.0).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def _free_tts(text: str) -> dict:
    """Free TTS: Piper (fast ONNX) by default, Hugging Face MMS-VITS fallback."""
    if settings.local_tts_model.startswith("facebook/"):
        return _mms_tts_synth(text)
    return _piper_tts_synth(text)


def _piper_tts_synth(text: str) -> dict:
    started = time.perf_counter()
    text = text.strip()[:FREE_TTS_MAX_INPUT]
    if not text:
        raise SpeechError("No text was provided")
    voice = _piper_voice()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        voice.synthesize_wav(text, handle)
    return {
        "audio": buffer.getvalue(),
        "mime": "audio/wav",
        "provider": "free",
        "model": settings.local_tts_model,
        "seconds": round(time.perf_counter() - started, 2),
    }


def _mms_tts_synth(text: str) -> dict:
    import torch

    started = time.perf_counter()
    text = text.strip()[:FREE_TTS_MAX_INPUT]
    if not text:
        raise SpeechError("No text was provided")

    # Sentence-aware chunks keep each generation small and fast.
    chunks: list[str] = []
    current = ""
    for part in [p.strip() for p in text.replace("\n", " ").split(".") if p.strip()]:
        sentence = part + "."
        if len(current) + len(sentence) <= FREE_TTS_CHUNK:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)

    model, tokenizer = _mms_tts()
    import numpy as np

    waveform_parts = []
    with torch.no_grad():
        for chunk in chunks:
            inputs = tokenizer(chunk, return_tensors="pt")
            output = model(**inputs)
            waveform_parts.append(output.waveform.squeeze().cpu().numpy())
    merged = (
        np.concatenate(waveform_parts) if len(waveform_parts) > 1 else waveform_parts[0]
    )
    audio = _wav_bytes(merged, model.config.sampling_rate)
    return {
        "audio": audio,
        "mime": "audio/wav",
        "provider": "free",
        "model": settings.local_tts_model,
        "seconds": round(time.perf_counter() - started, 2),
        "chunks": len(chunks),
    }


def synthesize(text: str, requested: str, can_use_ai: bool) -> dict:
    """Convert text to speech audio with the resolved provider.

    When the caller chose 'auto', a failing paid provider degrades to the
    next one (OpenAI → ElevenLabs → free local) instead of erroring.
    """
    if not text or not text.strip():
        raise SpeechError("No text was provided")
    is_auto = (requested or "auto").strip().lower() == "auto"
    provider = resolve_tts(requested)
    if not can_use_ai and provider != "free":
        provider = "free"
    while True:
        try:
            if provider == "openai":
                return _openai_tts(text)
            if provider == "elevenlabs":
                return _elevenlabs_tts(text)
            return _free_tts(text)
        except SpeechError:
            if not is_auto or provider == "free":
                raise
            provider = {
                "openai": "elevenlabs" if settings.elevenlabs_api_key else "free",
                "elevenlabs": "free",
            }[provider]
            logger.warning("TTS provider failed; degrading to '%s'", provider)


# --------------------------------------------------------------------------
# Startup warmup: load the free models in the background so the first
# request after a restart does not pay the download/load cost.
# --------------------------------------------------------------------------


def warmup() -> None:
    """Load free STT and TTS models once. Safe to call in a daemon thread."""

    def _load():
        try:
            _whisper()
        except Exception:
            logger.exception("Free STT warmup failed")
        try:
            _free_tts("Speech models are ready.")
        except Exception:
            logger.exception("Free TTS warmup failed")
        logger.info("Speech warmup complete")

    thread = threading.Thread(target=_load, name="speech-warmup", daemon=True)
    thread.start()
