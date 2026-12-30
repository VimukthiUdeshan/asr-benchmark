"""List the worst utterances of a run and write a CSV you can label by hand.

  python scripts/error_analysis.py results/runs/own__small__none.json --top 20
Fill the empty 'category' column yourself: names | numbers | accent | noise |
hallucination | repetition | disfluency | reference-error | other
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asr.config import RESULTS  # noqa: E402


def suspect_hallucination(r) -> bool:
    n_hyp = len(r["hyp_norm"].split())
    return r["ins"] >= 5 or (r["n_ref"] > 0 and n_hyp > 1.5 * r["n_ref"]) or (r["n_ref"] == 0 and n_hyp > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_json")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()

    run = json.loads(Path(args.run_json).read_text(encoding="utf-8"))
    rows = sorted(run["utterances"], key=lambda r: r["errors"], reverse=True)[: args.top]
    out = RESULTS / f"worst_{Path(args.run_json).stem}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "errors", "wer", "suspect_hallucination", "reference_norm", "hypothesis_norm", "category"])
        for r in rows:
            flag = suspect_hallucination(r)
            w.writerow([r["id"], r["errors"], round(r["wer"] or 0, 3), flag, r["ref_norm"], r["hyp_norm"], ""])
            print(f"\n{r['id']}  errors={r['errors']}  S/D/I={r['sub']}/{r['dele']}/{r['ins']}"
                  f"{'  <-- possible hallucination' if flag else ''}")
            print(f"  REF: {r['ref_norm']}\n  HYP: {r['hyp_norm']}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
