#!/usr/bin/env bash
set -euo pipefail

BASE="http://127.0.0.1:8008"

echo "Health:"
curl -s "$BASE/health" | jq .

echo "Generating fr_male..."
curl -sS -X POST "$BASE/tts/fr_male" \
  -H "Content-Type: application/json" \
  -d '{"text":"Salut ! Je suis Alex. ceci est un Test de voix masculine."}' \
  --output out_fr_male.wav

echo "Generating fr_female..."
curl -sS -X POST "$BASE/tts/fr_female" \
  -H "Content-Type: application/json" \
  -d '{"text":"Salut ! Je suis Alex. ceci est un Test de voix f\u00e9minine."}' \
  --output out_fr_female.wav

echo "Generating zh..."
curl -sS -X POST "$BASE/tts/zh" \
  -H "Content-Type: application/json" \
  -d '{"text":"你好！我叫Alex。中文测试。"}' \
  --output out_zh.wav

echo "Done:"
ls -lh out_fr_male.wav out_fr_female.wav out_zh.wav
