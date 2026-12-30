"""Mix noise into speech at a target signal-to-noise ratio (SNR)."""
from __future__ import annotations

import numpy as np


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Synthetic 1/f noise. A fallback; real recorded noise is more convincing."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = freqs[1]
    spec /= np.sqrt(freqs)
    pink = np.fft.irfft(spec, n)
    return (pink / (np.max(np.abs(pink)) + 1e-12)).astype(np.float32)


def fit_noise(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Loop/crop a noise recording to exactly n samples, starting at a random offset."""
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))) + 1)
    start = int(rng.integers(0, len(noise) - n + 1))
    return noise[start : start + n]


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale `noise` so that 20*log10(rms(speech)/rms(noise_scaled)) == snr_db, then add.

    If the sum would clip, both are scaled down together so the SNR is preserved.
    """
    noise = noise[: len(speech)]
    target_noise_rms = rms(speech) / (10 ** (snr_db / 20))
    noisy = speech + noise * (target_noise_rms / rms(noise))
    peak = float(np.max(np.abs(noisy)))
    if peak > 0.99:
        noisy = noisy * (0.99 / peak)
    return noisy.astype(np.float32)
