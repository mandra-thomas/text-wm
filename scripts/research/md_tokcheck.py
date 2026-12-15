"""MD tokenization gate on CPU with every model's own tokenizer and template (no weights), on every prompt of one item
per partition plus a second evaluation item. Writes notes/research/md_tokcheck.json.
    python scripts/research/md_tokcheck.py TOKDIR [tag,tag,...]      # transformers 5.23.0"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import transformers  # noqa: E402

from wf.research.ls import encode as E  # noqa: E402
from wf.research.ls.models import ROSTER  # noqa: E402
from wf.research.md import build as B  # noqa: E402

its = [B.items_for(p)[0] for p in ("calibration", "practice")] + B.items_for("evaluation")[:2]
prompts = []
for it in its:
    p = B.part_of(it)
    prompts += [B.messages(it, u, B.PLACEHOLDER) for u in B.units(p)] + [B.gen_messages(it, c, B.chan_of(p)) for c in B.gen_cells(p)]
OUT = ROOT / "notes/research/md_tokcheck.json"
out = {"prompt_sha256": B.G._hash(prompts), "transformers": transformers.__version__, "n_items": len(its), "models": {}}
for tag in (sys.argv[2].split(",") if len(sys.argv) > 2 else ROSTER):
    spec = ROSTER[tag]
    tok = transformers.AutoTokenizer.from_pretrained(Path(sys.argv[1]) / ("models--" + spec.hf_id.replace("/", "--")))
    g = E.gate(tok, spec, prompts)
    out["models"][tag] = {k: g[k] for k in ("ok", "n_prompts", "n_problems", "problems", "candidate_text", "prompt_tokens_max", "prompt_tokens_mean")}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(tag, out["models"][tag], flush=True)
sys.exit(0 if all(r["ok"] for r in out["models"].values()) else 1)
