import gradio as gr
from TTS.api import TTS

tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")  # downloads on first run

def generate(text, ref_audio_path, language):
    tts.tts_to_file(
        text=text,
        speaker_wav=ref_audio_path,   # <- voice cloning
        language=language,
        file_path="output.wav",
    )
    return "output.wav"

gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Text", value="Salut ! Je m'appelle Alex."),
        gr.Audio(type="filepath", label="Reference voice (WAV/MP3, ~6–10s)"),
        gr.Dropdown(choices=["fr", "en", "es", "de", "it", "pt"], value="fr", label="Language"),
    ],
    outputs=gr.Audio(label="Output"),
).launch()
