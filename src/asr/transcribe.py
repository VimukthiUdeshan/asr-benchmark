"""Thin wrapper around faster-whisper: audio array in -> text + timestamped segments out."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

# Silero VAD settings (faster-whisper ships Silero VAD as an ONNX model; no torch needed)
DEFAULT_VAD = {"threshold": 0.5, "min_silence_duration_ms": 500}


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0


@dataclass
class Transcription:
    text: str
    segments: list = field(default_factory=list)
    seconds: float = 0.0  # wall-clock time spent in the model
    language: str = ""


def pick_device() -> tuple[str, str]:
    """CUDA GPU + float16 if available, otherwise CPU + int8 (quantised, fast on laptops)."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


class Transcriber:
    def __init__(self, model_size: str = "small", device: str | None = None,
                 compute_type: str | None = None, cpu_threads: int = 0):
        from faster_whisper import WhisperModel

        auto_dev, auto_ct = pick_device()
        self.model_size = model_size
        self.device = device or auto_dev
        self.compute_type = compute_type or ("float16" if self.device == "cuda" else "int8")
        self.model = WhisperModel(model_size, device=self.device,
                                  compute_type=self.compute_type, cpu_threads=cpu_threads)

    def warmup(self) -> None:
        """First call is slower (lazy init). Run once so it doesn't pollute latency numbers."""
        segments, _ = self.model.transcribe(np.zeros(16000 * 2, dtype=np.float32), language="en")
        list(segments)  # generator is lazy: consume it so the model really runs

    def transcribe(self, audio: np.ndarray, language: str | None = "en", vad: bool = False,
                   vad_params: dict | None = None, beam_size: int = 5, **kwargs) -> Transcription:
        """language=None lets Whisper auto-detect. Extra kwargs go straight to faster-whisper
        (e.g. condition_on_previous_text=False, no_speech_threshold=0.6)."""
        t0 = time.perf_counter()
        segments, info = self.model.transcribe(
            audio, language=language, beam_size=beam_size,
            vad_filter=vad, vad_parameters=(vad_params or DEFAULT_VAD) if vad else None,
            **kwargs,
        )
        # `segments` is a lazy generator: decoding happens while we iterate,
        # so the loop must be inside the timed region.
        segs = [Segment(s.start, s.end, s.text.strip(), s.avg_logprob, s.no_speech_prob)
                for s in segments]
        elapsed = time.perf_counter() - t0
        return Transcription(
            text=" ".join(s.text for s in segs).strip(),
            segments=segs, seconds=elapsed, language=info.language,
        )
