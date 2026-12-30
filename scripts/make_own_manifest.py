"""Build data/manifests/own.jsonl from data/own/references.csv.

CSV columns: file,speaker,device,environment,reference
 - file: name inside data/own/audio/  (wav/m4a/mp3 all fine)
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.audio import duration_s, load_audio  # noqa: E402
from asr.config import DATA, MANIFESTS, rel  # noqa: E402
from asr.evaluate import write_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA / "own" / "references.csv"))
    ap.add_argument("--audio-dir", default=str(DATA / "own" / "audio"))
    ap.add_argument("--out", default=str(MANIFESTS / "own.jsonl"))
    args = ap.parse_args()

    rows, missing = [], []
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            path = Path(args.audio_dir) / r["file"].strip()
            if not path.exists():
                missing.append(path.name)
                continue
            if not r["reference"].strip():
                print(f"WARNING: empty reference for {path.name}, skipped")
                continue
            rows.append(dict(
                id=path.stem, audio=rel(path), reference=r["reference"].strip(),
                speaker=r["speaker"].strip(), device=r["device"].strip(),
                environment=r["environment"].strip(),
                condition=f"{r['device'].strip()}-{r['environment'].strip()}",
                duration_s=round(duration_s(load_audio(path)), 2),
            ))
    write_manifest(rows, args.out)
    print(f"{len(rows)} clips, {sum(r['duration_s'] for r in rows)/60:.1f} min -> {args.out}")
    if missing:
        print("Missing audio files:", ", ".join(missing))


if __name__ == "__main__":
    main()
