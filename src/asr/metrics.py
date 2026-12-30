"""WER and timing metrics.

WER = (S + D + I) / N   where N = number of words in the reference.
  S substitutions, D deletions, I insertions, from a word-level edit-distance alignment.
We report CORPUS-level WER (sum of errors / sum of reference words), not the mean of
per-utterance WERs, so long utterances weigh proportionally more.
"""
from __future__ import annotations

import math
from typing import Sequence

import jiwer
import numpy as np


def wer_stats(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    refs, hyps = list(refs), list(hyps)
    if not refs:
        return dict(wer=math.nan, sub=0, dele=0, ins=0, hits=0, n_ref=0)
    out = jiwer.process_words(refs, hyps)
    n = out.hits + out.substitutions + out.deletions
    errors = out.substitutions + out.deletions + out.insertions
    return dict(
        wer=errors / n,
        sub=out.substitutions,
        dele=out.deletions,
        ins=out.insertions,
        hits=out.hits,
        n_ref=n,
    )


def latency_stats(per_utt_seconds: Sequence[float], total_audio_seconds: float) -> dict:
    """Latency per clip, and real-time factor (RTF) = processing time / audio duration.
    RTF < 1 means faster than real time (0.1 = 10x faster)."""
    arr = np.asarray(per_utt_seconds, dtype=float)
    if arr.size == 0:
        return dict(latency_mean_s=math.nan, latency_p95_s=math.nan, rtf=math.nan)
    return dict(
        latency_mean_s=float(arr.mean()),
        latency_p95_s=float(np.percentile(arr, 95)),
        rtf=float(arr.sum() / total_audio_seconds) if total_audio_seconds else math.nan,
    )
