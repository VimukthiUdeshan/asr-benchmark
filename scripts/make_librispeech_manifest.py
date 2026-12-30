"""Download LibriSpeech splits from OpenSLR and write a seeded random-sample manifest.

  python scripts/make_librispeech_manifest.py --splits test-clean test-other --n 200
"""
import argparse
import random
import sys
import tarfile
import urllib.request
from pathlib import Path

import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.config import DATA, MANIFESTS, rel  # noqa: E402
from asr.evaluate import write_manifest  # noqa: E402

URL = "https://www.openslr.org/resources/12/{split}.tar.gz"
RAW = DATA / "raw"


def download(split: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    tar_path = RAW / f"{split}.tar.gz"
    if tar_path.exists():
        return tar_path
    print(f"Downloading {split} (~350 MB)...")
    with tqdm(unit="B", unit_scale=True, desc=split) as bar:
        def hook(blocks, block_size, total):
            bar.total = total
            bar.update(block_size)
        urllib.request.urlretrieve(URL.format(split=split), tar_path, hook)
    return tar_path


def extract(split: str, tar_path: Path) -> Path:
    out = RAW / "LibriSpeech" / split
    if out.exists():
        return out
    print(f"Extracting {tar_path.name}...")
    with tarfile.open(tar_path) as tf:
        try:
            tf.extractall(RAW, filter="data")
        except TypeError:  # Python < 3.12
            tf.extractall(RAW)
    return out


def collect(split_dir: Path) -> list[tuple[str, str]]:
    items = []
    for trans in sorted(split_dir.rglob("*.trans.txt")):
        for line in trans.read_text(encoding="utf-8").splitlines():
            utt_id, text = line.split(" ", 1)
            items.append((utt_id, text))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test-clean", "test-other"],
                    choices=["dev-clean", "dev-other", "test-clean", "test-other"])
    ap.add_argument("--n", type=int, default=200, help="utterances per split")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delete-archive", action="store_true", help="remove .tar.gz after extracting")
    args = ap.parse_args()

    for split in args.splits:
        tar_path = download(split)
        split_dir = extract(split, tar_path)
        items = collect(split_dir)
        sample = random.Random(args.seed).sample(items, min(args.n, len(items)))
        rows = []
        for utt_id, text in sorted(sample):
            spk, chap, _ = utt_id.split("-")
            path = split_dir / spk / chap / f"{utt_id}.flac"
            rows.append(dict(id=utt_id, audio=rel(path), reference=text, speaker=spk,
                             condition=split, duration_s=round(sf.info(path).duration, 2)))
        out = MANIFESTS / f"librispeech_{split}.jsonl"
        write_manifest(rows, out)
        print(f"{split}: {len(rows)} utts, {sum(r['duration_s'] for r in rows)/60:.1f} min -> {out}")
        if args.delete_archive:
            tar_path.unlink()


if __name__ == "__main__":
    main()
