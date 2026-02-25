from TTS.api import TTS

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")

tts.tts_to_file(
    text="Salut ! Je m'appelle Alex. Ceci est un test.",
    speaker_wav="ref.wav",   # put a short 6-10s voice sample here
    language="fr",
    file_path="output.wav",
)

print("Wrote output.wav")
