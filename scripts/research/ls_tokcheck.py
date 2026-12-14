"""LS tokenization gate on CPU with each roster model's own tokenizer and chat template (no weights), on every prompt of
the smoke items and the first two practice and evaluation items. Writes notes/research/paperA_ls_tokcheck.json.

    HF_HUB_OFFLINE=1 python scripts/research/ls_tokcheck.py TOKDIR
TOKDIR holds, per model, the snapshot's non-weight files copied from the ICE cache (folder models--<org>--<name>).
Needs transformers 5.23.0 (serve2's version); torch is not needed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.ls import build as B  # noqa: E402
from wf.research.ls import encode as E  # noqa: E402
from wf.research.ls.models import QWEN_ON, ROSTER  # noqa: E402


def main() -> int:
    import transformers
    from transformers import AutoTokenizer

    root = Path(sys.argv[1])
    items = B.items_for("smoke") + B.items_for("practice")[:2] + B.items_for("evaluation")[:2]
    prompts = [m for it in items for _, m in B.unit_prompts(it, B.ARMS)]
    out = {"transformers": transformers.__version__, "n_items": len(items), "models": {}}
    for tag, spec in ROSTER.items():
        tok = AutoTokenizer.from_pretrained(root / ("models--" + spec.hf_id.replace("/", "--")))
        g = E.gate(tok, spec, prompts)
        rec = {k: g[k] for k in ("ok", "n_prompts", "n_problems", "problems", "candidates", "candidate_text",
                                 "prompt_tokens_max", "prompt_tokens_mean")}
        if tag == "qwen3.8-27b":       # the reasoning condition's rendering
            ids, text = E.render(tok, spec, prompts[0])
            _, on = E.render(tok, spec, prompts[0], enable_thinking=True)
            te = tok.convert_tokens_to_ids("</think>")
            rec["thinking_on_ends_with_open_block"] = on.endswith(QWEN_ON)
            rec["thinking_off_ends_with_close_block_and_one_token"] = ids[-2] == te
        out["models"][tag] = rec
        print(tag, rec["ok"], rec["n_problems"], rec["candidate_text"], flush=True)
    Path("notes/research/paperA_ls_tokcheck.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if all(r["ok"] for r in out["models"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
