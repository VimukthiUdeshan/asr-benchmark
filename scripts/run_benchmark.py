"""Run the benchmark grid. Each (manifest, model, preprocessing) run is cached as one JSON
file in results/runs/, so re-running only computes what is missing (use --force to redo).

  python scripts/run_benchmark.py --preset models        # tiny/base/small x datasets, no preprocessing
  python scripts/run_benchmark.py --preset preprocess    # small x {none,vad,denoise,vad+denoise}
  python scripts/run_benchmark.py --manifests own --models small --prep none vad --limit 5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.config import MANIFESTS, RUNS  # noqa: E402
from asr.evaluate import evaluate, save_results  # noqa: E402
from asr.transcribe import DEFAULT_VAD, Transcriber  # noqa: E402

PRESETS = {
    "models": dict(
        manifests=["librispeech_test-clean", "librispeech_test-other", "own"],
        models=["tiny", "base", "small"], prep=["none"]),
    "preprocess": dict(
        manifests=["librispeech_test-clean", "librispeech_test-clean_snr10",
                   "librispeech_test-clean_snr5", "own"],
        models=["small"], prep=["none", "vad", "denoise", "vad+denoise"]),
}


def resolve_manifest(name: str) -> Path | None:
    p = Path(name)
    if p.exists():
        return p
    p = MANIFESTS / f"{name}.jsonl"
    return p if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=PRESETS)
    ap.add_argument("--manifests", nargs="+")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--prep", nargs="+", choices=["none", "vad", "denoise", "vad+denoise"])
    ap.add_argument("--language", default="en")
    ap.add_argument("--normalizer", default="english", choices=["english", "basic", "simple", "none"])
    ap.add_argument("--limit", type=int, default=None, help="first N clips only (smoke tests)")
    ap.add_argument("--vad-threshold", type=float, default=DEFAULT_VAD["threshold"])
    ap.add_argument("--vad-min-silence-ms", type=int, default=DEFAULT_VAD["min_silence_duration_ms"])
    ap.add_argument("--out-dir", default=str(RUNS))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = PRESETS.get(args.preset, {})
    manifests = args.manifests or cfg.get("manifests")
    models = args.models or cfg.get("models")
    preps = args.prep or cfg.get("prep") or ["none"]
    if not manifests or not models:
        ap.error("give --preset, or both --manifests and --models")

    vad_params = dict(threshold=args.vad_threshold, min_silence_duration_ms=args.vad_min_silence_ms)
    vad_tag = "" if vad_params == DEFAULT_VAD else f"(th{args.vad_threshold}_sil{args.vad_min_silence_ms})"

    for model in models:
        transcriber = None  # load lazily, once per model
        for m in manifests:
            path = resolve_manifest(m)
            if path is None:
                print(f"[skip] manifest '{m}' not found")
                continue
            for prep in preps:
                use_vad, use_dn = "vad" in prep, "denoise" in prep
                tag = prep.replace("vad", "vad" + vad_tag) if use_vad else prep
                out = Path(args.out_dir) / f"{path.stem}__{model}__{tag}.json"
                if out.exists() and not args.force:
                    print(f"[cached] {out.name}")
                    continue
                if transcriber is None:
                    transcriber = Transcriber(model)
                result = evaluate(path, transcriber, language=args.language,
                                  normalizer=args.normalizer, vad=use_vad, denoise=use_dn,
                                  vad_params=vad_params, limit=args.limit)
                save_results(result, out)
                s = result["summary"]
                print(f"[done] {out.name}: WER {s['wer']*100:.2f}%  RTF {s['rtf']:.3f}  "
                      f"({s['n_utts']} clips on {result['hardware']['device']})")


if __name__ == "__main__":
    main()
