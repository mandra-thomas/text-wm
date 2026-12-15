"""BG tokenization gate on CPU with every model's own tokenizer and template (no weights), on every prompt of one item per
partition plus six evaluation items. Writes notes/research/bg_tokcheck.json.
    python scripts/research/bg_tokcheck.py TOKDIR      # as scripts/research/ls_tokcheck.py; transformers 5.23.0"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import transformers  # noqa: E402

from wf.research.bg import build as B  # noqa: E402
from wf.research.ls import encode as E  # noqa: E402
from wf.research.ls.models import ROSTER  # noqa: E402

its = [B.items_for(p)[0] for p in ("smoke", "calibration", "practice")] + B.items_for("evaluation")[:6]
prompts = [m for it in its for _, m in B.unit_prompts(it)]
out = {"transformers": transformers.__version__, "n_items": len(its), "models": {}}
for tag, spec in ROSTER.items():
    tok = transformers.AutoTokenizer.from_pretrained(Path(sys.argv[1]) / ("models--" + spec.hf_id.replace("/", "--")))
    g = E.gate(tok, spec, prompts)
    out["models"][tag] = {k: g[k] for k in ("ok", "n_prompts", "n_problems", "problems", "candidate_text", "prompt_tokens_max", "prompt_tokens_mean")}
    print(tag, out["models"][tag], flush=True)
(ROOT / "notes/research/bg_tokcheck.json").write_text(json.dumps(out, indent=1) + "\n")
sys.exit(0 if all(r["ok"] for r in out["models"].values()) else 1)
