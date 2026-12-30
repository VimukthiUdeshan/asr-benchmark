"""Hallucination demo: what does Whisper say when there is NO speech? Compare with/without VAD.

  python scripts/silence_demo.py --model small
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.noise import pink_noise  # noqa: E402
from asr.transcribe import Transcriber  # noqa: E402

SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    clips = {
        "10 s digital silence": np.zeros(10 * SR, dtype=np.float32),
        "10 s quiet pink noise": 0.01 * pink_noise(10 * SR, rng),
        "10 s loud pink noise": 0.3 * pink_noise(10 * SR, rng),
    }
    t = Transcriber(args.model)
    for name, audio in clips.items():
        for vad in (False, True):
            out = t.transcribe(audio, language="en", vad=vad)
            print(f"{name:24s} VAD={'on ' if vad else 'off'} -> {out.text!r}")


if __name__ == "__main__":
    main()
