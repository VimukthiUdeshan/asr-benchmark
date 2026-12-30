"""Create noisy copies of a clean manifest at chosen SNRs (a controlled noise experiment).

  python scripts/make_noisy_manifest.py --source librispeech_test-clean --snrs 20 10 5
  python scripts/make_noisy_manifest.py --source librispeech_test-clean --noise-file my_room_noise.wav
Without --noise-file, synthetic pink noise is used (works, but real recorded noise is more convincing).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.audio import SR, load_audio  # noqa: E402
from asr.config import DATA, MANIFESTS, rel, resolve  # noqa: E402
from asr.evaluate import read_manifest, write_manifest  # noqa: E402
from asr.noise import fit_noise, mix_at_snr, pink_noise  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="librispeech_test-clean", help="manifest name or path")
    ap.add_argument("--snrs", type=float, nargs="+", default=[20, 10, 5])
    ap.add_argument("--noise-file", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.source)
    if not src.exists():
        src = MANIFESTS / f"{args.source}.jsonl"
    items = read_manifest(src)
    noise = load_audio(args.noise_file) if args.noise_file else None
    noise_name = Path(args.noise_file).stem if args.noise_file else "pink"

    for snr in args.snrs:
        snr_tag = f"snr{int(snr)}"
        out_dir = DATA / "noisy" / f"{src.stem}_{snr_tag}"
        out_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(args.seed)  # same noise segments for every SNR
        rows = []
        for it in items:
            speech = load_audio(resolve(it["audio"]))
            n = pink_noise(len(speech), rng) if noise is None else fit_noise(noise, len(speech), rng)
            noisy = mix_at_snr(speech, n, snr)
            path = out_dir / f"{it['id']}.wav"
            sf.write(path, noisy, SR, subtype="PCM_16")
            row = dict(it)
            row.update(audio=rel(path), condition=snr_tag, snr_db=snr, noise=noise_name)
            rows.append(row)
        out = MANIFESTS / f"{src.stem}_{snr_tag}.jsonl"
        write_manifest(rows, out)
        print(f"SNR {snr:>4} dB -> {out}")


if __name__ == "__main__":
    main()
