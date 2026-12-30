"""Paths. Everything in manifests is stored relative to the repo root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MANIFESTS = DATA / "manifests"
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"


def resolve(path) -> Path:
    """Turn a manifest path into an absolute path."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def rel(path) -> str:
    """Path relative to the repo root, POSIX style, for writing into manifests."""
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()
