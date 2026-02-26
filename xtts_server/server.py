import logging
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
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


class TTSRequest(BaseModel):
    text: str
    language: Optional[str] = None
    ref: Optional[str] = None
    voice: Optional[str] = None
    format: str = "wav"


class TTSVoiceRequest(BaseModel):
    text: str
    format: str = "wav"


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
) -> Response:
    global tts

    if tts is None:
        raise HTTPException(status_code=500, detail="Model is not initialized.")

    normalized_text = _validate_text_and_format(text, output_format)
    _ensure_ref_exists(ref_path, voice_id if voice_id != "legacy" else None)
    out_path = TMP_DIR / f"{uuid4()}.wav"

    try:
        tts.tts_to_file(
            text=normalized_text,
            speaker_wav=str(ref_path),
            language=language,
            file_path=str(out_path),
        )
        wav_bytes = out_path.read_bytes()

        logger.info(
            "Generated audio voice_id=%s language=%s text_len=%d bytes=%d",
            voice_id,
            language,
            len(normalized_text),
            len(wav_bytes),
        )

        return Response(content=wav_bytes, media_type="audio/wav")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("TTS generation failed")
        raise HTTPException(status_code=500, detail=f"TTS generation failed: {exc}") from exc
    finally:
        if out_path.exists():
            out_path.unlink(missing_ok=True)


@app.on_event("startup")
def startup_event() -> None:
    global tts

    TMP_DIR.mkdir(parents=True, exist_ok=True)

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
    )


# README / Quickstart
#
# 1) Create and activate a virtual environment
#    python3 -m venv .venv
#    source .venv/bin/activate
#
# 2) Install dependencies
#    pip install --upgrade pip
#    pip install TTS fastapi uvicorn soundfile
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
