"""W9 v2: classifier validation on planted dynamics, near misses and the reduced theory (design note, section 5.3).

    python scripts/research/W9v2_validate_classifier.py [--seeds 200] [--out notes/research/W9v2_analysis]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.iterated import regimes as RG  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "notes" / "research" / "W9v2_analysis"))
    a = ap.parse_args(argv)
    conf = RG.confusion(n_seeds=a.seeds)
    theory = {}
    for K in (6, 8, 10):
        for reg, rs in RG.theory_runs(K).items():
            c = RG.classify_config(rs)
            theory[f"K{K}:{reg}"] = {"label": c["label"], "detail": c["detail"]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "W9v2_classifier_validation.json").write_text(json.dumps({"seeds": a.seeds, "confusion": conf,
                                                                     "theory": theory}, indent=1))
    for k, v in conf.items():
        print(k, {r: round(x, 3) for r, x in v["recall"].items()})
    print(json.dumps(theory, indent=0))


if __name__ == "__main__":
    main()
