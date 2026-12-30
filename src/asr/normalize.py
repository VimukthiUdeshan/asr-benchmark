"""Text normalisation applied to BOTH reference and hypothesis before computing WER.

Why: LibriSpeech references are UPPERCASE with no punctuation; Whisper outputs
"Hello, world. It's 20 dollars." Without normalisation most "errors" are formatting.

  english -> Whisper's own EnglishTextNormalizer (lowercase, strip punctuation, spelled
             numbers -> digits, British->American spelling, expands contractions, drops fillers).
  basic   -> Whisper's BasicTextNormalizer (language-agnostic: lowercase, strip punctuation
             and symbols; does NOT strip diacritics, which matters for Sinhala in Phase 2).
  simple  -> our own minimal version: lowercase + remove punctuation. Used to show how much
             the choice of normaliser moves the WER.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Callable


def simple_normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s']", " ", text)  # keep apostrophes: "it's" stays one word
    return re.sub(r"\s+", " ", text).strip()


def get_normalizer(name: str) -> Callable[[str], str]:
    if name == "english":
        from whisper_normalizer.english import EnglishTextNormalizer

        return EnglishTextNormalizer()
    if name == "basic":
        from whisper_normalizer.basic import BasicTextNormalizer

        return BasicTextNormalizer()
    if name == "simple":
        return simple_normalize
    if name == "none":
        return lambda s: s.strip()
    raise ValueError(f"Unknown normalizer '{name}'. Use english | basic | simple | none.")
