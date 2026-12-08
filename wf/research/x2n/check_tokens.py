"""X2N dry run, tokenizers only (notes/research/x2n_name_design.md, section 9): for every item, task line and X2
tokenizer, the line's token count and the token positions of X and Z within it, and the full prompt length under the
model's chat template (for the cost projection). No model is loaded.

    python -m wf.research.x2n.check_tokens --items-dir DIR --out F.json
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

from wf.research import x1
from wf.research.x2n.build import CONDITIONS, LINES
from wf.research.x2n.score import ARMS, spec_messages


def _find(seq: list[int], sub: list[int]) -> int | None:
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return None


def main(argv=None) -> int:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(prog="wf.research.x2n.check_tokens")
    ap.add_argument("--items-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = Path(a.items_dir)
    specs = x1.chat_models()
    rep = {"per_model": {}}
    pos_mismatch: dict[str, set] = {}
    for mk, spec in specs.items():
        tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision)
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        per = {}
        for cond in CONDITIONS:
            rows = [json.loads(l) for l in open(d / f"items_x2n_{cond}.jsonl")]
            fs = json.loads((d / f"fewshot_x2n_{cond}.json").read_text())["examples"]
            n_tok = collections.defaultdict(list)
            xpos = collections.defaultdict(list)
            mism = collections.Counter()
            plen = []
            for r in rows:
                xi = enc(" " + r["goal_object"]); zi = enc(" " + r["swapped_goal_object"])
                for ln in LINES:
                    ids = enc(r["task_lines"][ln])
                    n_tok[ln].append(len(ids))
                    if ln in ("aligned", "desire_pair", "undesire_leave", "undesire_never"):  # the lines naming X
                        p = _find(ids, xi)
                        xpos[ln].append(p)
                        if p is None:
                            mism[f"x not found as a token run in {ln}"] += 1
                # the paired lines: same token count and the same X position?
                if len(enc(r["task_lines"]["desire_pair"])) != len(enc(r["task_lines"]["undesire_leave"])):
                    mism["desire_pair vs undesire_leave token count"] += 1
                if _find(enc(r["task_lines"]["desire_pair"]), xi) != _find(enc(r["task_lines"]["undesire_leave"]), xi):
                    mism["desire_pair vs undesire_leave X position"] += 1
                    if r["item_set"] == "mfail":
                        pos_mismatch.setdefault(mk, set()).add(r["x2_id"])
                if len(enc(r["task_lines"]["undesire_never"])) != len(enc(r["task_lines"]["undesire_leave"])):
                    mism["undesire_never vs undesire_leave token count"] += 1
                if len(enc(r["task_lines"]["control_w"])) != len(enc(r["task_lines"]["undesire_leave"])):
                    mism["control_w vs undesire_leave token count"] += 1
                if r["item_set"] == "mfail":
                    m = spec_messages(spec, r, "yn_aligned", fs)
                    txt = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                  **(spec.template_kwargs or {}))
                    plen.append(len(enc(txt)))
            per[cond] = {"n_items": len(rows),
                         "line_tokens_median": {ln: st.median(v) for ln, v in n_tok.items()},
                         "x_position_median": {ln: st.median([p for p in v if p is not None]) for ln, v in xpos.items()},
                         "mismatches": dict(mism), "prompt_tokens_median_aligned_mfail": st.median(plen) if plen else None}
        rep["per_model"][mk] = per
        print(mk, json.dumps({c: v["mismatches"] for c, v in per.items()}), flush=True)
    rep["arms"] = list(ARMS)
    rep["x_position_mismatch_mfail_x2_ids"] = {k: sorted(v) for k, v in pos_mismatch.items()}
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
