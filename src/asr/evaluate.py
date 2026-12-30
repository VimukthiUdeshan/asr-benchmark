"""Evaluation harness: manifest.jsonl in -> per-utterance rows + summary + group slices out.

Manifest line:  {"id": "...", "audio": "data/...", "reference": "...", <any extra fields>}
Extra fields (speaker, condition, device, environment, ...) can be used to slice results.
The harness knows nothing about where the data came from, so Phase 2 (Sinhala) reuses it as-is.
"""
from __future__ import annotations

import json
import os
import platform
import time
from importlib import metadata
from pathlib import Path

from tqdm import tqdm

from .audio import SR, denoise_audio, load_audio
from .config import resolve
from .metrics import latency_stats, wer_stats
from .normalize import get_normalizer

DEFAULT_GROUP_KEYS = ("condition", "speaker", "device", "environment")


def read_manifest(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_manifest(rows: list[dict], path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "n/a"


def hardware_info(transcriber) -> dict:
    """Latency numbers are meaningless without this."""
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "device": transcriber.device,
        "compute_type": transcriber.compute_type,
        "python": platform.python_version(),
        "faster_whisper": _version("faster-whisper"),
        "ctranslate2": _version("ctranslate2"),
    }


def summarize(rows: list[dict]) -> dict:
    valid = [r for r in rows if r["n_ref"] > 0]
    s = wer_stats([r["ref_norm"] for r in valid], [r["hyp_norm"] for r in valid])
    # WER with NO normalisation at all (just whitespace-trimmed): shows how misleading raw WER is
    raw = [r for r in valid if r["reference"].strip()]
    s["wer_raw"] = wer_stats([r["reference"].strip() for r in raw],
                             [r["hypothesis"].strip() for r in raw])["wer"]
    audio_s = sum(r["duration_s"] for r in rows)
    s.update(latency_stats([r["preprocess_s"] + r["transcribe_s"] for r in rows], audio_s))
    s.update(n_utts=len(rows), n_skipped_empty_ref=len(rows) - len(valid), audio_s=audio_s)
    return s


def group_summaries(rows: list[dict], keys=DEFAULT_GROUP_KEYS) -> dict:
    out = {}
    for key in keys:
        values = sorted({str(r[key]) for r in rows if key in r})
        if len(values) < 2:
            continue
        out[key] = {}
        for v in values:
            sub = [r for r in rows if str(r.get(key)) == v and r["n_ref"] > 0]
            st = wer_stats([r["ref_norm"] for r in sub], [r["hyp_norm"] for r in sub])
            st["n_utts"] = len(sub)
            out[key][v] = st
    return out


def evaluate(manifest, transcriber, *, language: str | None = "en", normalizer: str = "english",
             vad: bool = False, denoise: bool = False, vad_params: dict | None = None,
             limit: int | None = None, show_progress: bool = True) -> dict:
    items = read_manifest(manifest)
    if limit:
        items = items[:limit]
    norm = get_normalizer(normalizer)
    transcriber.warmup()

    rows = []
    for item in tqdm(items, disable=not show_progress, desc=f"{transcriber.model_size}"):
        audio = load_audio(resolve(item["audio"]))  # decoding/resampling is I/O: not timed
        t0 = time.perf_counter()
        if denoise:
            audio = denoise_audio(audio)
        prep_s = time.perf_counter() - t0
        res = transcriber.transcribe(audio, language=language, vad=vad, vad_params=vad_params)
        ref_n, hyp_n = norm(item["reference"]), norm(res.text)
        row = dict(item)
        row.update(
            duration_s=len(audio) / SR, hypothesis=res.text, ref_norm=ref_n, hyp_norm=hyp_n,
            preprocess_s=prep_s, transcribe_s=res.seconds,
            segments=[[round(s.start, 2), round(s.end, 2), s.text] for s in res.segments],
        )
        if ref_n.split():
            w = wer_stats([ref_n], [hyp_n])
            row.update(n_ref=w["n_ref"], sub=w["sub"], dele=w["dele"], ins=w["ins"],
                       wer=w["wer"], errors=w["sub"] + w["dele"] + w["ins"])
        else:
            row.update(n_ref=0, sub=0, dele=0, ins=0, wer=None, errors=0)
        rows.append(row)

    return {
        "config": dict(manifest=str(manifest), model=transcriber.model_size, language=language,
                       normalizer=normalizer, vad=vad, denoise=denoise,
                       vad_params=vad_params if vad else None, limit=limit),
        "hardware": hardware_info(transcriber),
        "summary": summarize(rows),
        "groups": group_summaries(rows),
        "utterances": rows,
    }


def save_results(result: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
