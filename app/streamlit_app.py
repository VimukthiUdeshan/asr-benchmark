"""Streamlit demo: upload or record audio -> transcript with timestamps.

  streamlit run app/streamlit_app.py
"""
import io
import time

import streamlit as st

from asr.audio import SR, denoise_audio, load_audio
from asr.transcribe import Transcriber

st.set_page_config(page_title="ASR demo", page_icon="🎙️", layout="wide")
st.title("🎙️ Speech-to-Text demo (faster-whisper)")


@st.cache_resource(show_spinner="Loading model (first time downloads it)...")
def get_model(size: str) -> Transcriber:
    return Transcriber(size)


def fmt(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def srt_time(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"


with st.sidebar:
    st.header("Settings")
    size = st.selectbox("Model", ["tiny", "base", "small"], index=2)
    language = st.selectbox("Language", ["en", "auto-detect"])
    use_vad = st.checkbox("Silero VAD (skip silence)", value=False)
    use_denoise = st.checkbox("Noise reduction", value=False)

tab_up, tab_rec = st.tabs(["Upload", "Record"])
with tab_up:
    uploaded = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "flac", "ogg", "webm"])
with tab_rec:
    recorded = st.audio_input("Record from your microphone")

source = uploaded or recorded
if source is not None:
    st.audio(source)
    if st.button("Transcribe", type="primary"):
        audio = load_audio(io.BytesIO(source.getvalue()))  # -> 16 kHz mono float32
        dur = len(audio) / SR
        t0 = time.perf_counter()
        if use_denoise:
            audio = denoise_audio(audio)
        model = get_model(size)
        res = model.transcribe(audio, language=None if language == "auto-detect" else "en", vad=use_vad)
        total = time.perf_counter() - t0

        c1, c2, c3 = st.columns(3)
        c1.metric("Audio length", f"{dur:.1f} s")
        c2.metric("Processing time", f"{total:.2f} s")
        c3.metric("Real-time factor", f"{total / dur:.2f}", help="< 1 = faster than real time")
        st.caption(f"{model.device} / {model.compute_type} / detected language: {res.language}")

        st.subheader("Transcript")
        st.write(res.text or "*(no speech detected)*")
        st.subheader("Segments")
        st.dataframe(
            [{"start": fmt(s.start), "end": fmt(s.end), "text": s.text,
              "no_speech_prob": round(s.no_speech_prob, 2)} for s in res.segments],
            use_container_width=True,
        )
        srt = "\n".join(f"{i}\n{srt_time(s.start)} --> {srt_time(s.end)}\n{s.text}\n"
                        for i, s in enumerate(res.segments, 1))
        st.download_button("Download .srt", srt, file_name="transcript.srt")
