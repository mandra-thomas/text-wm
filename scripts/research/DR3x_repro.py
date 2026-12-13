"""DR3x reproduction gate, GPU part: re-score one kept DR3 adapter on its own failed-retry pairs (notes/research/
DR3x_design.md, section 7). Reads only; writes one score file.

    python scripts/research/DR3x_repro.py --base SNAP --adapter DIR/adapter_final_bf16 --probes DR3_PROBES --out OUT.jsonl

The comparison with the stored scores is DR3x_analysis.py repro-gate. B's scorer (DR3's role-parameter copy), all
three task lines, the retry pairs of the LR1 file (300 probes, 900 rows).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    import torch
    from peft import PeftModel

    from wf.research.dr2.run import CKPT_SET_FILTERS
    from wf.research.dr3 import score as SC
    from wf.research.house import run as HR
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--adapter", required=True)
    ap.add_argument("--probes", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    probes = [json.loads(l) for l in open(a.probes)]
    probes = [p for p in probes if p["gen"] == "LR1" and CKPT_SET_FILTERS["retry_pairs"](p)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok, model = HR.load_model(a.base)
    model = PeftModel.from_pretrained(model, a.adapter).to(device)
    out = Path(a.out); out.unlink(missing_ok=True)
    SC.score_probes(model, tok, probes, "P", device, out, roles=SC.ALL_ROLES)
    print(f"scored {sum(1 for _ in open(out))} rows")


if __name__ == "__main__":
    main()
