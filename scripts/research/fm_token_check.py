"""FM tokenizer dry run (CPU, tokenizers only; notes/research/FM_design.md section 8): for every model, cell, item and
line, build the prompt exactly as the scorer does and check
  * the three lines' prompts differ only in their task lines;
  * plain cells: ' Yes' and ' No' are one token each in context, and no special token is inside the text;
  * chat cells: 'Yes' and 'No' are single tokens equal to the template's rendering of that reply (every item);
and record prompt lengths in tokens per cell (for the cost projection). Writes a JSON record.

    python scripts/research/fm_token_check.py --items F --items-sha S --out check_tokens.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys


def main(argv=None) -> int:
    from transformers import AutoTokenizer

    from wf.research import x1
    from wf.research.fm import design as D
    from wf.research.fm import score as S
    from wf.scoring.logodds import LogoddsScorer

    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    items = S.scored(x1.load_items(a.items, a.items_sha))
    specs = x1.chat_models()
    rec, ok = {}, True
    for m in D.MODELS:
        spec = specs[m]
        tok = AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, trust_remote_code=True)
        scorer = LogoddsScorer.for_tokenizer(spec.hf_id, tok, template_kwargs=spec.template_kwargs)
        base_kwargs = dict(scorer.template_kwargs)
        rec[m] = {}
        for c in D.cells_for(m):
            fmt = c["fmt"]
            scorer.template_kwargs = {**base_kwargs, **({"enable_thinking": True} if not fmt.think else {})}
            lens, probs, yes_no = [], [], set()
            for t in items:
                pr = S.prompt_texts(t, fmt, spec.system)
                if not S.lines_differ_only_in_task({k: S._flat(v) for k, v in pr.items()}):
                    probs.append(f"{t['id']}: prompts differ outside the task line")
                for ln, p in pr.items():
                    try:
                        if fmt.wrapper == "plain":
                            ids, y, n = S.plain_ids(tok, p)
                            yes_no.add((y, n))
                            lens.append(len(ids))
                        else:
                            lens.append(int(scorer._encode(p).shape[1]))
                    except SystemExit as e:
                        probs.append(f"{t['id']} {ln}: {e}")
            if fmt.wrapper == "chat":
                old = S.N_TEMPLATE_CHECK
                S.N_TEMPLATE_CHECK = len(items)
                probs += S.template_checks(scorer, spec, items, c)
                S.N_TEMPLATE_CHECK = old
            if fmt.wrapper == "plain" and len(yes_no) != 1:
                probs.append(f"in-context answer ids vary across prompts: {sorted(yes_no)[:5]}")
            rec[m][c["cell"]] = {"fmt": fmt.key(), "n_prompts": len(lens), "mean_tokens": statistics.mean(lens) if lens else None,
                                 "max_tokens": max(lens, default=None), "answer_ids": sorted(yes_no), "n_problems": len(probs),
                                 "problems": probs[:10]}
            ok &= not probs
            print(m, c["cell"], rec[m][c["cell"]]["mean_tokens"], len(probs), flush=True)
    out = {"ok": ok, "items_sha256": a.items_sha, "design_sha256": D.design_sha(), "per_model": rec,
           **x1.provenance()}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("ok", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
