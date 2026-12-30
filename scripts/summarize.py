"""Collect every results/runs/*.json into results/summary.csv, summary.md and groups.md."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.config import RESULTS, RUNS  # noqa: E402

ORDER = {"tiny": 0, "base": 1, "small": 2, "medium": 3}


def main():
    runs = []
    for p in sorted(RUNS.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        c, s, h = r["config"], r["summary"], r["hardware"]
        tag = p.stem.split("__")[-1]
        runs.append(dict(
            dataset=p.stem.split("__")[0], model=c["model"], prep=tag, n_clips=s["n_utts"],
            wer_pct=round(s["wer"] * 100, 2), sub=s["sub"], dele=s["dele"], ins=s["ins"],
            wer_raw_pct=round(s["wer_raw"] * 100, 1), rtf=round(s["rtf"], 3),
            latency_mean_s=round(s["latency_mean_s"], 2), latency_p95_s=round(s["latency_p95_s"], 2),
            device=f"{h['device']}/{h['compute_type']}", file=p.name, groups=r.get("groups", {}),
        ))
    if not runs:
        sys.exit("No runs found in results/runs/. Run scripts/run_benchmark.py first.")
    runs.sort(key=lambda r: (r["dataset"], ORDER.get(r["model"], 9), r["prep"]))

    cols = ["dataset", "model", "prep", "n_clips", "wer_pct", "sub", "dele", "ins",
            "wer_raw_pct", "rtf", "latency_mean_s", "latency_p95_s", "device"]
    with open(RESULTS / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in runs]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    g = []
    for r in runs:
        if r["dataset"] != "own" or not r["groups"]:
            continue
        g.append(f"\n### own / {r['model']} / {r['prep']}\n")
        for key, vals in r["groups"].items():
            g.append(f"**by {key}**\n\n| {key} | clips | WER % |\n|---|---|---|")
            g += [f"| {v} | {st['n_utts']} | {st['wer']*100:.1f} |" for v, st in vals.items()]
            g.append("")
    (RESULTS / "groups.md").write_text("\n".join(g), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {RESULTS/'summary.csv'}, summary.md, groups.md")


if __name__ == "__main__":
    main()
