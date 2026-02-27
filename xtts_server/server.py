import logging
import re
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from TTS.api import TTS

BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR / "tmp"
REF_FR = BASE_DIR / "ref_fr.wav"
REF_ZH = BASE_DIR / "ref_zh.wav"
MAX_TEXT_LENGTH = 500

VOICES: dict[str, dict[str, Any]] = {
    "fr_male": {"language": "fr", "ref_path": BASE_DIR / "ref_fr_male.wav"},
    "fr_female": {"language": "fr", "ref_path": BASE_DIR / "ref_fr_female.wav"},
    "zh": {"language": "zh-cn", "ref_path": BASE_DIR / "ref_zh.wav"},
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("xtts_server")

app = FastAPI(title="XTTS v2 Local Server")


tts: Optional[TTS] = None
_DECODING_KWARGS_SUPPORTED: Optional[bool] = None
_DECODING_KWARGS_WARNING_LOGGED = False
_SPLIT_SENTENCES_KWARG_SUPPORTED: Optional[bool] = None
_SPLIT_SENTENCES_WARNING_LOGGED = False


class TTSRequest(BaseModel):
    text: str
    language: Optional[str] = None
    ref: Optional[str] = None
    voice: Optional[str] = None
    format: str = "wav"
    split_sentences: bool = True
    silence_ms: int = Field(default=120, ge=0, le=1000)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    speed: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    max_chunk_chars: int = Field(default=220, ge=50, le=1000)


class TTSVoiceRequest(BaseModel):
    text: str
    format: str = "wav"
    split_sentences: bool = True
    silence_ms: int = Field(default=120, ge=0, le=1000)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    repetition_penalty: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    speed: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    max_chunk_chars: int = Field(default=220, ge=50, le=1000)


def _resolve_ref(language: str, ref: Optional[str]) -> Path:
    if language == "fr":
        if ref is None or ref == "fr":
            return REF_FR
        raise HTTPException(status_code=400, detail='For language="fr", ref must be "fr" if provided.')

    if language == "zh-cn":
        if ref is None or ref == "zh":
            return REF_ZH
        raise HTTPException(status_code=400, detail='For language="zh-cn", ref must be "zh" if provided.')

    raise HTTPException(status_code=400, detail='Unsupported language. Allowed values: "fr", "zh-cn".')


def _voice_status() -> dict[str, dict[str, Any]]:
    return {
        voice_id: {
            "language": voice_cfg["language"],
            "ref_filename": voice_cfg["ref_path"].name,
            "exists": voice_cfg["ref_path"].exists(),
        }
        for voice_id, voice_cfg in VOICES.items()
    }


def _validate_text_and_format(text: str, output_format: str) -> str:
    normalized_text = (text or "").strip()
    if not normalized_text:
        raise HTTPException(status_code=400, detail="Field 'text' is required and cannot be empty.")
    if len(normalized_text) > MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Text too long: max {MAX_TEXT_LENGTH} characters.",
        )
    if output_format.lower() != "wav":
        raise HTTPException(status_code=400, detail='Unsupported format. Only "wav" is allowed.')
    return normalized_text


def _split_long_chunk(chunk: str, max_chunk_chars: int) -> list[str]:
    chunk = chunk.strip()
    if len(chunk) <= max_chunk_chars:
        return [chunk] if chunk else []

    split_chars = [",", "，", ";", "；", ":", "：", " "]
    pieces: list[str] = []
    remaining = chunk

    while len(remaining) > max_chunk_chars:
        window = remaining[: max_chunk_chars + 1]
        split_idx = -1
        for delimiter in split_chars:
            idx = window.rfind(delimiter)
            if idx > split_idx:
                split_idx = idx

        if split_idx <= 0:
            split_at = max_chunk_chars
        else:
            split_at = split_idx + 1

        piece = remaining[:split_at].strip()
        if piece:
            pieces.append(piece)
        remaining = remaining[split_at:].lstrip()

    if remaining:
        pieces.append(remaining.strip())
    return pieces


def _split_into_sentence_units(text: str) -> list[str]:
    sentence_pattern = re.compile(r".+?(?:[.!?…]|[。？！]|$)", flags=re.DOTALL)
    return [match.strip() for match in sentence_pattern.findall(text) if match.strip()]


def _pack_units(units: list[str], max_chunk_chars: int) -> list[str]:
    chunks: list[str] = []
    current = ""

    for unit in units:
        if len(unit) > max_chunk_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_chunk(unit, max_chunk_chars))
            continue

        if not current:
            current = unit
            continue

        candidate = f"{current} {unit}"
        if len(candidate) <= max_chunk_chars:
            current = candidate
        else:
            chunks.append(current)
            current = unit

    if current:
        chunks.append(current)

    return [chunk for chunk in chunks if chunk]


def _split_text_into_chunks(text: str, max_chunk_chars: int) -> list[str]:
    segments = [segment.strip() for segment in re.split(r"\n+", text) if segment.strip()]

    chunks: list[str] = []
    for segment in segments:
        units = _split_into_sentence_units(segment)
        chunks.extend(_pack_units(units, max_chunk_chars))

    return [chunk for chunk in chunks if chunk]


def _log_chunking_sanity_check() -> None:
    sample = "Bonjour. Comment ça va ? Très bien !"
    chunks = _split_text_into_chunks(sample, max_chunk_chars=80)
    if len(chunks) == 1:
        logger.info("Chunking sanity check passed max_chunk_chars=80 chunks=%s", chunks)
    else:
        logger.warning(
            "Chunking sanity check failed max_chunk_chars=80 expected=1 got=%d chunks=%s",
            len(chunks),
            chunks,
        )


def _trim_silence(
    audio: np.ndarray, sr: int, threshold_db: float = -40.0, pad_ms: int = 50
) -> np.ndarray:
    if audio.size == 0:
        return audio

    frame = max(1, int(sr * 0.02))
    hop = max(1, int(sr * 0.01))
    pad_samples = max(0, int(sr * pad_ms / 1000))

    rms_values: list[float] = []
    start = 0
    while start < len(audio):
        end = min(start + frame, len(audio))
        window = audio[start:end]
        rms = float(np.sqrt(np.mean(window * window)))
        rms_values.append(rms)
        if end == len(audio):
            break
        start += hop

    if not rms_values:
        return audio

    dbfs = 20.0 * np.log10(np.asarray(rms_values, dtype=np.float32) + 1e-9)
    active_frames = np.where(dbfs > threshold_db)[0]
    if active_frames.size == 0:
        return audio

    first_frame = int(active_frames[0])
    last_frame = int(active_frames[-1])
    start_sample = max(0, first_frame * hop - pad_samples)
    end_sample = min(len(audio), last_frame * hop + frame + pad_samples)
    if end_sample <= start_sample:
        return audio
    return audio[start_sample:end_sample]


def _synthesize_chunk_to_file(
    *,
    chunk_text: str,
    language: str,
    ref_path: Path,
    chunk_path: Path,
    decoding_kwargs: dict[str, float],
) -> None:
    global _DECODING_KWARGS_SUPPORTED
    global _DECODING_KWARGS_WARNING_LOGGED
    global _SPLIT_SENTENCES_KWARG_SUPPORTED
    global _SPLIT_SENTENCES_WARNING_LOGGED
    global tts

    if tts is None:
        raise HTTPException(status_code=500, detail="Model is not initialized.")

    base_kwargs = {
        "text": chunk_text,
        "speaker_wav": str(ref_path),
        "language": language,
        "file_path": str(chunk_path),
    }
    decoding_keys = tuple(decoding_kwargs.keys())

    supports_split = _SPLIT_SENTENCES_KWARG_SUPPORTED is not False
    supports_decoding = _DECODING_KWARGS_SUPPORTED is not False

    candidate_kwargs: list[dict[str, Any]] = []
    if supports_split and supports_decoding:
        candidate_kwargs.append({**base_kwargs, "split_sentences": False, **decoding_kwargs})
    if supports_split:
        candidate_kwargs.append({**base_kwargs, "split_sentences": False})
    if supports_decoding:
        candidate_kwargs.append({**base_kwargs, **decoding_kwargs})
    candidate_kwargs.append(base_kwargs)

    tried_signatures: set[tuple[str, ...]] = set()
    last_type_error: Optional[TypeError] = None

    for kwargs in candidate_kwargs:
        signature = tuple(sorted(kwargs.keys()))
        if signature in tried_signatures:
            continue
        tried_signatures.add(signature)
        try:
            tts.tts_to_file(**kwargs)
            _SPLIT_SENTENCES_KWARG_SUPPORTED = "split_sentences" in kwargs
            _DECODING_KWARGS_SUPPORTED = any(key in kwargs for key in decoding_keys)
            return
        except TypeError as exc:
            if "unexpected keyword argument" not in str(exc):
                raise

            last_type_error = exc
            error_text = str(exc)
            if "split_sentences" in error_text:
                if not _SPLIT_SENTENCES_WARNING_LOGGED:
                    logger.warning(
                        "XTTS library does not support split_sentences kwarg; continuing without it."
                    )
                    _SPLIT_SENTENCES_WARNING_LOGGED = True
                _SPLIT_SENTENCES_KWARG_SUPPORTED = False
            elif any(key in error_text for key in decoding_keys):
                if not _DECODING_KWARGS_WARNING_LOGGED:
                    logger.warning(
                        "XTTS library does not support decoding controls; falling back to default decoding kwargs."
                    )
                    _DECODING_KWARGS_WARNING_LOGGED = True
                _DECODING_KWARGS_SUPPORTED = False

    if last_type_error is not None:
        raise last_type_error
    raise RuntimeError("Failed to synthesize chunk with all XTTS invocation fallbacks.")


def _resolve_voice(voice_id: str, status_code: int = 404) -> dict[str, Any]:
    voice_cfg = VOICES.get(voice_id)
    if voice_cfg is None:
        raise HTTPException(
            status_code=status_code,
            detail=f"Unknown voice_id '{voice_id}'. Allowed values: {', '.join(VOICES.keys())}",
        )
    return voice_cfg


def _ensure_ref_exists(ref_path: Path, voice_id: Optional[str] = None) -> None:
    if ref_path.exists():
        return
    if voice_id is not None:
        raise HTTPException(
            status_code=500,
            detail=f"Missing reference file: {ref_path.name} for voice_id={voice_id}",
        )
    raise HTTPException(status_code=500, detail=f"Missing reference file: {ref_path.name}")


def _synthesize_wav(
    text: str,
    output_format: str,
    language: str,
    ref_path: Path,
    voice_id: str,
    split_sentences: bool,
    silence_ms: int,
    temperature: Optional[float],
    top_p: Optional[float],
    repetition_penalty: Optional[float],
    speed: Optional[float],
    max_chunk_chars: int,
) -> Response:
    global tts

    if tts is None:
        raise HTTPException(status_code=500, detail="Model is not initialized.")

    normalized_text = _validate_text_and_format(text, output_format)
    _ensure_ref_exists(ref_path, voice_id if voice_id != "legacy" else None)
    chunks = (
        _split_text_into_chunks(normalized_text, max_chunk_chars=max_chunk_chars)
        if split_sentences
        else [normalized_text]
    )
    if not chunks:
        chunks = [normalized_text]
    logger.info("Packed chunks=%s", chunks)
    logger.info("Request chunking number_of_chunks=%d split_sentences=%s", len(chunks), split_sentences)

    final_temperature = temperature if temperature is not None else 0.35
    final_top_p = top_p if top_p is not None else 0.90
    final_repetition_penalty = repetition_penalty if repetition_penalty is not None else 1.15
    final_speed = speed if speed is not None else 1.0
    decoding_kwargs = {
        "temperature": final_temperature,
        "top_p": final_top_p,
        "repetition_penalty": final_repetition_penalty,
        "speed": final_speed,
    }

    out_path = TMP_DIR / f"{uuid4()}.wav"
    chunk_paths: list[Path] = []

    try:
        chunk_audio: list[np.ndarray] = []
        output_sr: Optional[int] = None
        total_before_trim_s = 0.0
        total_after_trim_s = 0.0

        for idx, chunk in enumerate(chunks):
            chunk_path = TMP_DIR / f"{uuid4()}.wav"
            chunk_paths.append(chunk_path)
            _synthesize_chunk_to_file(
                chunk_text=chunk,
                language=language,
                ref_path=ref_path,
                chunk_path=chunk_path,
                decoding_kwargs=decoding_kwargs,
            )

            data, sr = sf.read(chunk_path, dtype="float32")
            if data.ndim == 2:
                data = data.mean(axis=1)
            if output_sr is None:
                output_sr = sr
            elif sr != output_sr:
                raise RuntimeError(f"Sample rate mismatch across chunks: {output_sr} vs {sr}")
            before_trim_s = len(data) / sr
            trimmed_data = _trim_silence(data.astype(np.float32, copy=False), sr=sr)
            after_trim_s = len(trimmed_data) / sr
            total_before_trim_s += before_trim_s
            total_after_trim_s += after_trim_s
            logger.info(
                "Chunk %d/%d duration_before_trim=%.3fs duration_after_trim=%.3fs",
                idx + 1,
                len(chunks),
                before_trim_s,
                after_trim_s,
            )
            chunk_audio.append(trimmed_data)

        if not chunk_audio:
            raise RuntimeError("No audio chunks were generated.")

        if output_sr is None:
            raise RuntimeError("Sample rate is unavailable for generated audio.")

        silence_samples = int(output_sr * silence_ms / 1000)
        silence = np.zeros(silence_samples, dtype=np.float32)
        merged_audio: list[np.ndarray] = []
        for idx, audio in enumerate(chunk_audio):
            if idx > 0 and silence_samples > 0:
                merged_audio.append(silence)
            merged_audio.append(audio.astype(np.float32, copy=False))

        final_audio = np.concatenate(merged_audio) if merged_audio else np.zeros(1, dtype=np.float32)
        final_audio = _trim_silence(final_audio, sr=output_sr, threshold_db=-45.0, pad_ms=30)
        final_duration_s = len(final_audio) / output_sr
        sf.write(out_path, final_audio, output_sr, subtype="PCM_16")
        wav_bytes = out_path.read_bytes()

        logger.info(
            (
                "Generated audio voice_id=%s language=%s text_len=%d chunks=%d "
                "temperature=%.2f top_p=%.2f repetition_penalty=%.2f speed=%.2f "
                "total_before_trim=%.3fs total_after_trim=%.3fs final_duration=%.3fs output_bytes=%d"
            ),
            voice_id,
            language,
            len(normalized_text),
            len(chunks),
            final_temperature,
            final_top_p,
            final_repetition_penalty,
            final_speed,
            total_before_trim_s,
            total_after_trim_s,
            final_duration_s,
            len(wav_bytes),
        )

        return Response(content=wav_bytes, media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("TTS generation failed")
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {exc}") from exc
    finally:
        for chunk_path in chunk_paths:
            if chunk_path.exists():
                chunk_path.unlink(missing_ok=True)
        if out_path.exists():
            out_path.unlink(missing_ok=True)


@app.on_event("startup")
def startup_event() -> None:
    global tts

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    _log_chunking_sanity_check()

    logger.info("Loading XTTS v2 model into memory...")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    logger.info("XTTS v2 model loaded.")


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "model": "xtts_v2",
        "ref_fr_exists": REF_FR.exists(),
        "ref_zh_exists": REF_ZH.exists(),
        "voices": _voice_status(),
    }


@app.get("/voices")
def voices() -> dict[str, dict[str, Any]]:
    return _voice_status()


@app.post("/tts")
def synthesize(payload: TTSRequest) -> Response:
    if payload.voice:
        voice_cfg = _resolve_voice(payload.voice, status_code=400)
        language = voice_cfg["language"]
        ref_path = voice_cfg["ref_path"]
        voice_id = payload.voice
    else:
        if payload.language is None:
            raise HTTPException(
                status_code=400,
                detail="Field 'language' is required when 'voice' is not provided.",
            )
        language = payload.language
        ref_path = _resolve_ref(language, payload.ref)
        voice_id = "legacy"

    return _synthesize_wav(
        text=payload.text,
        output_format=payload.format,
        language=language,
        ref_path=ref_path,
        voice_id=voice_id,
        split_sentences=payload.split_sentences,
        silence_ms=payload.silence_ms,
        temperature=payload.temperature,
        top_p=payload.top_p,
        repetition_penalty=payload.repetition_penalty,
        speed=payload.speed,
        max_chunk_chars=payload.max_chunk_chars,
    )


@app.post("/tts/{voice_id}")
def synthesize_by_voice(voice_id: str, payload: TTSVoiceRequest) -> Response:
    voice_cfg = _resolve_voice(voice_id, status_code=404)
    return _synthesize_wav(
        text=payload.text,
        output_format=payload.format,
        language=voice_cfg["language"],
        ref_path=voice_cfg["ref_path"],
        voice_id=voice_id,
        split_sentences=payload.split_sentences,
        silence_ms=payload.silence_ms,
        temperature=payload.temperature,
        top_p=payload.top_p,
        repetition_penalty=payload.repetition_penalty,
        speed=payload.speed,
        max_chunk_chars=payload.max_chunk_chars,
    )


# README / Quickstart
#
# 1) Create and activate a virtual environment
#    python3 -m venv .venv
#    source .venv/bin/activate
#
# 2) Install dependencies
#    pip install --upgrade pip
#    pip install TTS fastapi uvicorn soundfile numpy
#
# 3) Ensure reference files are present next to this script
#    xtts_server/ref_fr_male.wav
#    xtts_server/ref_fr_female.wav
#    xtts_server/ref_zh.wav
#
# 4) Run the server
#    uvicorn xtts_server.server:app --host 127.0.0.1 --port 8008
#
# 5) Test with curl
#
# French male:
# curl -X POST http://127.0.0.1:8008/tts/fr_male \
#   -H "Content-Type: application/json" \
#   -d '{"text":"Salut ! Je m\\u0027appelle Alex."}' \
#   --output out_fr.wav
#
# Chinese:
# curl -X POST http://127.0.0.1:8008/tts/zh \
#   -H "Content-Type: application/json" \
#   -d '{"text":"你好！我叫Alex。"}' \
#   --output out_zh.wav
#
# Health:
# curl http://127.0.0.1:8008/health
