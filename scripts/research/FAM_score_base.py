"""FAM exploratory: score an untrained backbone on every B2 probe (notes/research/FAM_design.md, section 12), with
B's frozen scorer (wf.research.house.run.score_probes), unchanged. No training. Resumes from a partial score file.
The scores are read only by the final analysis.

    python scripts/research/FAM_score_base.py --base SNAPSHOT --name NAME --probes PROBES.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    import torch

    from wf.research.house import run as HR
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--probes", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print("already scored"); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = HR.load_model(a.base)
    model.to(device)
    probes = [json.loads(l) for l in open(a.probes)]
    t0 = time.time()
    HR.score_probes(model, tok, probes, "P", device, out / "scores.jsonl")
    n = sum(1 for _ in open(out / "scores.jsonl"))
    if n != 3 * len(probes):
        sys.exit(f"{n} rows, expected {3 * len(probes)}")
    json.dump({"base": a.base, "name": a.name, "probes_sha": HR.file_sha(a.probes), "rows": n,
               "score_sec": round(time.time() - t0, 1), "git_commit": HR.sh(["git", "rev-parse", "HEAD"])},
              open(out / "meta.json", "w"), indent=1)
    (out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
