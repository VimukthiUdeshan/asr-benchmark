"""Audio loading + optional denoising.

Loading uses faster-whisper's own decoder (PyAV/ffmpeg bundled), which reads
wav/flac/mp3/m4a/ogg, converts to mono and resamples to 16 kHz float32 in [-1, 1].
That is exactly the format Whisper expects, so we never hand-roll resampling.
"""
from __future__ import annotations

import numpy as np

SR = 16_000


def load_audio(source) -> np.ndarray:
    """Path or file-like object -> mono float32 array at 16 kHz."""
    from faster_whisper.audio import decode_audio

    if not hasattr(source, "read"):
        source = str(source)
    return decode_audio(source, sampling_rate=SR)


def duration_s(audio: np.ndarray) -> float:
    return len(audio) / SR


def denoise_audio(audio: np.ndarray, stationary: bool = True, prop_decrease: float = 1.0) -> np.ndarray:
    """Spectral-gating noise reduction (noisereduce). Classical DSP, not a neural model.

    stationary=True assumes the noise is roughly constant (fan, hiss, hum), estimated
    from the clip itself. It can distort speech, which is why we *measure* its effect.
    """
    import noisereduce as nr

    out = nr.reduce_noise(y=audio, sr=SR, stationary=stationary, prop_decrease=prop_decrease)
    return out.astype(np.float32)
