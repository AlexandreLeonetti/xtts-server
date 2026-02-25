# xtts-server
#python version : Python 3.11.14

Local FastAPI server for XTTS v2 voice cloning with two configured reference voices:
- French (`fr`) via `xtts_server/ref_fr.wav`
- Chinese (`zh-cn`) via `xtts_server/ref_zh.wav`

## What this server exposes

- `GET /health`: basic service/model/reference-file status
- `POST /tts`: synthesize speech and return raw WAV bytes (`audio/wav`)

Base URL (default): `http://127.0.0.1:8008`

## Prerequisites

- Python 3.10+ recommended
- `ffmpeg` available on your machine (often required by TTS/audio stack)
- Enough RAM/CPU for XTTS inference
- First run needs internet access to download the XTTS v2 model weights

## Setup

From project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install TTS fastapi uvicorn soundfile
```

## Required reference files

The server expects these files to exist:

- `xtts_server/ref_fr.wav`
- `xtts_server/ref_zh.wav`

If missing, `/tts` will return `500` with `Missing reference file: ...`.

## Run the server

```bash
uvicorn xtts_server.server:app --host 127.0.0.1 --port 8008
```

On startup, the app loads model `tts_models/multilingual/multi-dataset/xtts_v2` into memory.

## Endpoint details

### `GET /health`

Request:

```bash
curl http://127.0.0.1:8008/health
```

Example response:

```json
{
  "ok": true,
  "model": "xtts_v2",
  "ref_fr_exists": true,
  "ref_zh_exists": true
}
```

### `POST /tts`

Request body:

```json
{
  "text": "string, required, max 500 chars",
  "language": "fr | zh-cn",
  "ref": "optional: fr for French, zh for Chinese",
  "format": "optional, only wav is accepted"
}
```

Validation rules enforced by the server:

- `text` must be non-empty after trim
- max text length is `500` characters
- `language` must be exactly `fr` or `zh-cn`
- if `language=fr`, `ref` may be omitted or set to `fr`
- if `language=zh-cn`, `ref` may be omitted or set to `zh`
- `format` must be `wav` (case-insensitive check)

Response:

- `200 OK`
- `Content-Type: audio/wav`
- Body is WAV binary data (save with `--output`)

## curl examples

French:

```bash
curl -X POST http://127.0.0.1:8008/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Salut ! Je m\u0027appelle Alex.","language":"fr"}' \
  --output out_fr.wav
```

Chinese:

```bash
curl -X POST http://127.0.0.1:8008/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"你好！我叫Alex。","language":"zh-cn"}' \
  --output out_zh.wav
```

Explicit `ref` and `format`:

```bash
curl -X POST http://127.0.0.1:8008/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Bonjour tout le monde","language":"fr","ref":"fr","format":"wav"}' \
  --output out.wav
```

Inspect response headers:

```bash
curl -i -X POST http://127.0.0.1:8008/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Salut","language":"fr"}' \
  --output out.wav
```

## Common error responses

- `400 Field 'text' is required and cannot be empty.`
- `400 Text too long: max 500 characters.`
- `400 Unsupported language. Allowed values: "fr", "zh-cn".`
- `400 Unsupported format. Only "wav" is allowed.`
- `400 For language="fr", ref must be "fr" if provided.`
- `400 For language="zh-cn", ref must be "zh" if provided.`
- `500 Model is not initialized.`
- `500 Missing reference file: ref_fr.wav|ref_zh.wav`
- `500 TTS generation failed: ...`

## Operational notes

- The endpoint writes a temporary WAV in `xtts_server/tmp/` and removes it after each request.
- Returned audio is not stored by default (unless your client saves it).
- Keep requests reasonably short for latency and quality; hard limit is 500 chars.
