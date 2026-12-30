import math

import numpy as np
import soundfile as sf

from asr.audio import SR, load_audio
from asr.noise import mix_at_snr, pink_noise, rms


def test_mix_hits_target_snr():
    rng = np.random.default_rng(0)
    speech = (0.1 * np.sin(2 * np.pi * 220 * np.arange(SR * 3) / SR)).astype(np.float32)
    noise = pink_noise(len(speech), rng)
    for snr in (20, 10, 5):
        noisy = mix_at_snr(speech, noise, snr)
        measured = 20 * math.log10(rms(speech) / rms(noisy - speech))
        assert abs(measured - snr) < 0.5


def test_load_audio_resamples_to_16k_mono(tmp_path):
    t = np.arange(44100 * 2) / 44100
    stereo = np.stack([0.1 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    path = tmp_path / "x.wav"
    sf.write(path, stereo, 44100)
    audio = load_audio(path)
    assert audio.ndim == 1 and audio.dtype == np.float32
    assert abs(len(audio) - 2 * SR) < 200
