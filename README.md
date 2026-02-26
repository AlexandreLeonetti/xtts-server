# xtts-server
#python version : Python 3.11.14

Local FastAPI server for XTTS v2 voice cloning with multiple configured voices.

## What this server exposes

- `GET /health`: basic service/model/reference-file status
- `GET /voices`: configured voices and reference file availability
- `POST /tts/{voice_id}`: synthesize with a configured voice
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
pip install TTS fastapi uvicorn soundfile numpy
```

## Required reference files

Place reference WAV files inside `xtts_server/`:

- `xtts_server/ref_fr_male.wav`
- `xtts_server/ref_fr_female.wav`
- `xtts_server/ref_zh.wav`

Voice mapping:

- `fr_male` -> language `fr`, ref `ref_fr_male.wav`
- `fr_female` -> language `fr`, ref `ref_fr_female.wav`
- `zh` -> language `zh-cn`, ref `ref_zh.wav`

Legacy mode (without `voice`) still supports:

- `fr` with `xtts_server/ref_fr.wav`
- `zh-cn` with `xtts_server/ref_zh.wav`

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
  "ref_zh_exists": true,
  "voices": {
    "fr_male": {"language": "fr", "ref_filename": "ref_fr_male.wav", "exists": true},
    "fr_female": {"language": "fr", "ref_filename": "ref_fr_female.wav", "exists": true},
    "zh": {"language": "zh-cn", "ref_filename": "ref_zh.wav", "exists": true}
  }
}
```

### `GET /voices`

Request:

```bash
curl http://127.0.0.1:8008/voices
```

Response shape:

```json
{
  "fr_male": {"language": "fr", "ref_filename": "ref_fr_male.wav", "exists": true},
  "fr_female": {"language": "fr", "ref_filename": "ref_fr_female.wav", "exists": true},
  "zh": {"language": "zh-cn", "ref_filename": "ref_zh.wav", "exists": true}
}
```

### `POST /tts/{voice_id}`

Request body:

```json
{
  "text": "string, required, max 500 chars",
  "format": "optional, only wav is accepted",
  "split_sentences": "optional, default true",
  "silence_ms": "optional, default 120, range [0, 1000]",
  "temperature": "optional, default 0.35, range [0.0, 2.0]",
  "top_p": "optional, default 0.90, range (0.0, 1.0]",
  "repetition_penalty": "optional, default 1.15, range [1.0, 2.0]",
  "speed": "optional, default 1.0, range [0.5, 2.0]",
  "max_chunk_chars": "optional, default 220, range [50, 1000]"
}
```

Supported `voice_id`: `fr_male`, `fr_female`, `zh`

### `POST /tts` (legacy + unified)

Request body:

```json
{
  "text": "string, required, max 500 chars",
  "voice": "optional: fr_male | fr_female | zh",
  "language": "required if voice is absent: fr | zh-cn",
  "ref": "optional: fr for French, zh for Chinese",
  "format": "optional, only wav is accepted",
  "split_sentences": "optional, default true",
  "silence_ms": "optional, default 120, range [0, 1000]",
  "temperature": "optional, default 0.35, range [0.0, 2.0]",
  "top_p": "optional, default 0.90, range (0.0, 1.0]",
  "repetition_penalty": "optional, default 1.15, range [1.0, 2.0]",
  "speed": "optional, default 1.0, range [0.5, 2.0]",
  "max_chunk_chars": "optional, default 220, range [50, 1000]"
}
```

Validation rules enforced by the server:

- `text` must be non-empty after trim
- max text length is `500` characters
- if `voice` is provided, server ignores `language` and `ref` and uses voice mapping
- `language` must be exactly `fr` or `zh-cn`
- if `language=fr`, `ref` may be omitted or set to `fr`
- if `language=zh-cn`, `ref` may be omitted or set to `zh`
- `format` must be `wav` (case-insensitive check)
- if `split_sentences=true`, text is split on sentence boundaries/newlines then synthesized chunk-by-chunk
- chunk boundaries are joined with silence of `silence_ms` milliseconds
- long chunks are hard-split at `max_chunk_chars` (preferring comma/semicolon/space boundaries)
- decoding controls are forwarded when supported by your installed XTTS version (`temperature`, `top_p`, `repetition_penalty`, `speed`)

Response:

- `200 OK`
- `Content-Type: audio/wav`
- Body is WAV binary data (save with `--output`)

## curl examples

`POST /tts/fr_male`:

```bash
curl -X POST http://127.0.0.1:8008/tts/fr_male \
  -H "Content-Type: application/json" \
  -d '{"text":"Salut, je suis la voix masculine française."}' \
  --output out_fr_male.wav
```

`POST /tts/fr_female`:

```bash
curl -X POST http://127.0.0.1:8008/tts/fr_female \
  -H "Content-Type: application/json" \
  -d '{"text":"Bonjour, je suis la voix féminine française."}' \
  --output out_fr_female.wav
```

`POST /tts/zh`:

```bash
curl -X POST http://127.0.0.1:8008/tts/zh \
  -H "Content-Type: application/json" \
  -d '{"text":"你好！我叫Alex。"}' \
  --output out_zh.wav
```

Unified `POST /tts` with `voice`:

```bash
curl -X POST http://127.0.0.1:8008/tts \
  -H "Content-Type: application/json" \
  -d '{"voice":"fr_male","text":"Salut ! Je m\u0027appelle Alex."}' \
  --output out_fr.wav
```

Default request (uses defaults including sentence splitting and decoding controls):

```bash
curl -X POST http://127.0.0.1:8008/tts \
  -H "Content-Type: application/json" \
  -d '{"voice":"fr_female","text":"Bonjour. Comment ça va ? Très bien !"}' \
  --output out_default.wav
```

Request with explicit split/decoding controls:

```bash
curl -X POST http://127.0.0.1:8008/tts \
  -H "Content-Type: application/json" \
  -d '{
    "text":"Bonjour. Comment ça va ? Très bien !",
    "voice":"fr_female",
    "split_sentences":true,
    "silence_ms":120,
    "temperature":0.35,
    "top_p":0.9,
    "repetition_penalty":1.15,
    "speed":1.0,
    "max_chunk_chars":220
  }' \
  --output out_controlled.wav
```

Legacy French:

```bash
curl -X POST http://127.0.0.1:8008/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Salut ! Je m\u0027appelle Alex.","language":"fr"}' \
  --output out_fr.wav
```

Legacy Chinese:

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
- `400 Field 'language' is required when 'voice' is not provided.`
- `400 Unsupported language. Allowed values: "fr", "zh-cn".`
- `400 Unknown voice_id '...'. Allowed values: fr_male, fr_female, zh` (for `/tts` with `voice`)
- `400 Unsupported format. Only "wav" is allowed.`
- `400 For language="fr", ref must be "fr" if provided.`
- `400 For language="zh-cn", ref must be "zh" if provided.`
- `500 Model is not initialized.`
- `500 Missing reference file: <filename>`
- `500 Missing reference file: <filename> for voice_id=<voice_id>`
- `500 TTS generation failed: ...`

## Operational notes

- The endpoint writes a temporary WAV in `xtts_server/tmp/` and removes it after each request.
- Returned audio is not stored by default (unless your client saves it).
- Keep requests reasonably short for latency and quality; hard limit is 500 chars.
