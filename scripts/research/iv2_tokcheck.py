"""IV2 CPU check with Qwen3-8B's own tokenizer and chat template (no weights): every prompt of every stage encodes
through LS's checks, every role is found, every contrast pair that stage 1 or stage 2 patches is suffix-aligned, and
the prompt lengths that the cost projection uses. Writes notes/research/interp_v2_tokcheck.json.

    HF_HUB_OFFLINE=1 python scripts/research/iv2_tokcheck.py TOKDIR SB_ITEMS_JSONL
TOKDIR holds the Qwen3-8B snapshot's non-weight files; SB_ITEMS_JSONL is the frozen PA-SB evaluation build.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.iv2 import plan as PL  # noqa: E402
from wf.research.iv2 import stages as SG  # noqa: E402
from wf.research.iv2 import stimuli as ST  # noqa: E402
from wf.research.iv2 import tokpos as TP  # noqa: E402
from wf.research.ls.models import ROSTER  # noqa: E402


def main() -> int:
    import numpy as np
    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    spec = ROSTER["qwen3-8b"]
    sb = ST.sb_load(sys.argv[2])
    recs = SG.by_uid(SG.all_records(sb))
    cache: dict = {}
    enc, problems = {}, []
    for u, r in recs.items():
        try:
            enc[u] = TP.encode(tok, spec, r, cache)
        except SystemExit as e:
            problems.append(f"{u}: {e}")
            continue
        if r["set"] == "sb":   # the history block really ends at hist_end (review finding 14)
            c = r["messages"][-1]["content"]
            nxt = c[r["spans"]["hist_end"][1]:]
            if not nxt.startswith(("\n\nKnown state:", "\n\nAction:", "\n\nQuestion:")):
                problems.append(f"{u}: hist_end is not the end of the history block")
        need = ["hist_end"] + (["act_obj", "act_rec"] if r["set"] == "ls" or r["meta"]["query"] in ("O", "FCA") else [])
        if any(x not in enc[u]["pos"] for x in need):
            problems.append(f"{u}: role missing")
    pairs = [(a, b) for _, _, a, b in SG.loc_pairs(recs, sb)]
    for st in ("ls", "sb"):
        pairs += [(j["A"], j["S"]) for j in SG.s2_jobs(recs, st) if j["kind"] == "pair"]
    misaligned = [f"{a}>{b}" for a, b in pairs if a in enc and b in enc
                  and not TP.suffix_aligned(enc[a], enc[b], tuple(PL.SITE_ROLES) + ("hist_end",))]
    shifted = sum(1 for a, b in pairs if a in enc and b in enc and enc[a]["n_tok"] != enc[b]["n_tok"])
    lens = {}
    for st in ("ls", "sb"):
        n = np.array([e["n_tok"] for u, e in enc.items() if recs[u]["set"] == st])
        lens[st] = {"n": int(len(n)), "min": int(n.min()), "mean": float(n.mean()), "max": int(n.max())}
    out = {"transformers": transformers.__version__, "n_prompts": len(recs), "n_problems": len(problems),
           "problems": problems[:20], "n_pairs_checked": len(pairs), "n_misaligned": len(misaligned),
           "misaligned": misaligned[:20], "n_pairs_unequal_length": shifted, "lengths": lens,
           "candidates": {"/".join(k): list(v) for k, v in cache.items()}}
    p = Path(__file__).resolve().parents[2] / "notes" / "research" / "interp_v2_tokcheck.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
