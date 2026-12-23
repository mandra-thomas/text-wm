"""CLX TextCraft proposer (pilot): upstream observation in, one-line actions out, no thinking.

Sampling and caching follow ds_pa/llm_proposer.py: one greedy completion plus sampled completions (temperature 0.8,
top-p 0.95), seeded by a hash of (episode seed, canonical history), cached per history so identical histories give
identical lists in every arm (common random numbers). The pilot draws 1 greedy + 11 sampled in two seeded chunks
(7, then 4): the 8-sample list (greedy + chunk 0) is exactly what an 8-sample design with chunk-0 seeding draws, and
the 12-sample list extends it. The proposer sees only the observation text; it never reads the inventory or labels.
"""
from __future__ import annotations

import hashlib
import os
import random
import time
from collections import Counter
from typing import Any

from wf.research.clx import grammar as G
from wf.research.ds.models import QWEN_OFF, ROSTER, Spec, render
from wf.textcraft.prompts import AGENT_FORMAT_SENTENCE, AGENTGYM_INSTRUCTION

ONE_LINE = "Reply with your next action only, on a single line, with no explanation.\n"
assert AGENT_FORMAT_SENTENCE in AGENTGYM_INSTRUCTION
SYSTEM = AGENTGYM_INSTRUCTION.replace(AGENT_FORMAT_SENTENCE, ONE_LINE).strip()
NEXT = "Next action:"
CHUNKS = (7, 4)
TEMPERATURE, TOP_P, MAX_NEW = 0.8, 0.95, 40
CAP = 5

PROPOSERS: dict[str, Spec] = {
    "gemma4-31b-it": ROSTER["gemma4-31b-it"],
    "qwen3-32b": Spec("qwen3-32b", "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137", "stronger",
                      "local", 76, template_kwargs={"enable_thinking": False}, gen_ending=QWEN_OFF, params_b=32.8),
    "qwen3.8-27b": ROSTER["qwen3.8-27b"],
}
ORDER = ("gemma4-31b-it", "qwen3-32b", "qwen3.8-27b")


def messages(observation_text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"{observation_text}\n\n{NEXT}"}]


def history_key(history: list[tuple[str, str]]) -> str:
    return "\x1e".join(f"{a}\x1f{o}" for a, o in history)


def chunk_seed(ep_seed: int, history: list[tuple[str, str]], j: int) -> int:
    h = hashlib.blake2b(f"{ep_seed}\x1d{history_key(history)}\x1dchunk{j}".encode(), digest_size=8)
    return int.from_bytes(h.digest(), "little") % (2**31 - 1)


def rank(parsed: list[str | None], greedy_first: bool = True) -> list[str]:
    """Unique canonical actions: greedy first (if parsed), then by frequency, then first appearance."""
    ok = [(i, p) for i, p in enumerate(parsed) if p is not None]
    cnt = Counter(p for _, p in ok)
    first: dict[str, int] = {}
    for i, p in ok:
        first.setdefault(p, i)
    g = parsed[0] if greedy_first and parsed and parsed[0] is not None else None
    return sorted(cnt, key=lambda a: (0 if a == g else 1, -cnt[a], first[a]))


class Proposer:
    def __init__(self, tag: str, mock: bool = False):
        self.tag = tag
        self.spec = PROPOSERS[tag]
        self.mock = mock
        self._tok = self._model = None
        self.info: dict[str, Any] = {}

    def load(self) -> None:
        if self.mock or self._model is not None:
            return
        import torch
        import transformers
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.spec.hf_id, revision=self.spec.revision)
        if self.spec.model_class == "image_text_to_text":
            from transformers import AutoModelForImageTextToText as Cls
        else:
            from transformers import AutoModelForCausalLM as Cls
        self._model, li = Cls.from_pretrained(self.spec.hf_id, revision=self.spec.revision, device_map="cuda",
                                              dtype=torch.bfloat16, output_loading_info=True)
        self._model.eval()
        import re
        unexpected = [k for k in (li.get("unexpected_keys") or [])
                      if not (self.spec.unexpected_keys_allowed and re.search(self.spec.unexpected_keys_allowed, k))]
        missing = list(li.get("missing_keys") or [])
        off = [n for n, p in self._model.named_parameters() if p.device.type != "cuda"]
        if missing or unexpected or off:
            raise RuntimeError(f"{self.tag}: load check failed missing={missing[:5]} unexpected={unexpected[:5]} "
                               f"off_gpu={off[:5]}")
        loaded = getattr(self._model.config, "_commit_hash", None)
        if loaded is not None and loaded != self.spec.revision:
            raise RuntimeError(f"{self.tag}: loaded {loaded}, pinned {self.spec.revision}")
        dev = torch.cuda.get_device_properties(0)
        self.info = {"commit_hash": loaded, "torch": torch.__version__, "transformers": transformers.__version__,
                     "gpu_name": dev.name, "gpu_uuid": str(getattr(dev, "uuid", "")),
                     "cuda": torch.version.cuda, "driver": os.environ.get("CLXP_DRIVER", ""),
                     "gpu_total_mib": dev.total_memory // 2**20}

    def _generate(self, ids: list[int], n: int, sample: bool, seed: int) -> list[str]:
        import torch
        tok, mdl = self._tok, self._model
        inp = torch.tensor([ids], dtype=torch.long, device="cuda").expand(n, -1)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        kw = dict(do_sample=True, temperature=TEMPERATURE, top_p=TOP_P, top_k=0) if sample else dict(do_sample=False)
        if sample:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        with torch.inference_mode():
            out = mdl.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=MAX_NEW,
                               pad_token_id=pad, **kw)
        return [tok.decode(out[i, len(ids):], skip_special_tokens=True) for i in range(n)]

    def sample(self, observation_text: str, ep_seed: int, history: list[tuple[str, str]],
               valid_hint: list[str] | None = None) -> dict[str, Any]:
        """Raw 12 completions (greedy, chunk 0 x7, chunk 1 x4) with their canonical parses and the ranked lists."""
        t0 = time.time()
        seeds = [chunk_seed(ep_seed, history, j) for j in range(len(CHUNKS))]
        if self.mock:
            rng = random.Random(seeds[0])
            pool = list(valid_hint or ["inventory"]) + ["Thought: I should think", "get one log"]
            raw = [rng.choice(pool) for _ in range(1 + sum(CHUNKS))]
            ntok = 0
        else:
            ids, text = render(self._tok, self.spec, messages(observation_text))
            if self.spec.gen_ending and not text.endswith(self.spec.gen_ending):
                raise SystemExit(f"{self.tag}: prompt ends with {text[-60:]!r}, expected {self.spec.gen_ending!r}")
            ntok = len(ids)
            raw = self._generate(ids, 1, False, 0)
            for j, n in enumerate(CHUNKS):
                raw += self._generate(ids, n, True, seeds[j])
        parsed = [G.parse(r) for r in raw]
        return {"raw": raw, "parsed": parsed, "seeds": seeds, "prompt_tokens": ntok,
                "list8": rank(parsed[:8]), "list12": rank(parsed), "wall_s": round(time.time() - t0, 3)}
