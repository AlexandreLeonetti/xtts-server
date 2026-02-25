import logging
from pathlib import Path
from typing import Optional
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("xtts_server")

app = FastAPI(title="XTTS v2 Local Server")


tts: Optional[TTS] = None


class TTSRequest(BaseModel):
    text: str
    language: str
    ref: Optional[str] = None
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
    }


@app.post("/tts")
def synthesize(payload: TTSRequest) -> Response:
    global tts

    if tts is None:
        raise HTTPException(status_code=500, detail="Model is not initialized.")

    text = (payload.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Field 'text' is required and cannot be empty.")
    if len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Text too long: max {MAX_TEXT_LENGTH} characters.",
        )

    if payload.format.lower() != "wav":
        raise HTTPException(status_code=400, detail='Unsupported format. Only "wav" is allowed.')

    ref_path = _resolve_ref(payload.language, payload.ref)
    if not ref_path.exists():
        raise HTTPException(status_code=500, detail=f"Missing reference file: {ref_path.name}")

    out_path = TMP_DIR / f"{uuid4()}.wav"

    try:
        tts.tts_to_file(
            text=text,
            speaker_wav=str(ref_path),
            language=payload.language,
            file_path=str(out_path),
        )
        wav_bytes = out_path.read_bytes()

        logger.info(
            "Generated audio language=%s text_len=%d ref=%s bytes=%d",
            payload.language,
            len(text),
            ref_path.name,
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
#    xtts_server/ref_fr.wav
#    xtts_server/ref_zh.wav
#
# 4) Run the server
#    uvicorn xtts_server.server:app --host 127.0.0.1 --port 8008
#
# 5) Test with curl
#
# French:
# curl -X POST http://127.0.0.1:8008/tts \
#   -H "Content-Type: application/json" \
#   -d '{"text":"Salut ! Je m\\u0027appelle Alex.","language":"fr"}' \
#   --output out_fr.wav
#
# Chinese:
# curl -X POST http://127.0.0.1:8008/tts \
#   -H "Content-Type: application/json" \
#   -d '{"text":"你好！我叫Alex。","language":"zh-cn"}' \
#   --output out_zh.wav
#
# Health:
# curl http://127.0.0.1:8008/health
