"""MX model access: answer tokens, one unpadded sequence per pass, answer logits in float32, and the numerics record. Part of the
practice lock (score.py GATE_FILES): changing it after practice voids the practice gate."""
from __future__ import annotations

import statistics as st
import time

from wf.research.ls import encode as E
from wf.research.ls.score import load_model

CONTEXT = {"olmo2-7b-instruct": 4096}


class Scorer:
    """lp(first answer), lp(second answer) at the next position; float32 head."""

    def __init__(self, spec):
        import torch

        self.spec = spec
        t0 = time.time()
        self.tok, self.model, self.load_info = load_model(spec)
        self.load_s = time.time() - t0
        cfg = getattr(self.model.config, "text_config", self.model.config)
        if getattr(cfg, "final_logit_softcapping", None):
            raise SystemExit(f"{spec.tag}: final logit soft-capping is not implemented in the float32 head")
        self.head = self.model.get_output_embeddings()
        self.W = self.head.weight.detach().float()
        self.bias = None if getattr(self.head, "bias", None) is None else self.head.bias.detach().float()
        self.scale = getattr(cfg, "logits_scaling", None)
        if self.scale not in (None, 1, 1.0):
            raise SystemExit(f"{spec.tag}: scaled logits are not implemented in the float32 head")
        self.torch = torch
        self.cands: dict[str, int] = {}

    def tokens(self, sample: list[list[dict]]) -> dict:
        """LS's tokenization gate (reply token as the template writes it), here for Yes, No, A and B, on every prompt of
        the sample; the ids must not depend on the prompt."""
        seen: dict[str, set[int]] = {w: set() for w in ("Yes", "No", "A", "B")}
        n_tok = []
        for m in sample:
            for w in seen:
                seen[w].add(E.reply_token(self.tok, self.spec, m, w))
            n_tok.append(len(E.encode(self.tok, self.spec, m, (0, 1))[0]))
        bad = {w: sorted(s) for w, s in seen.items() if len(s) != 1}
        if bad or len({min(s) for s in seen.values()}) != 4:
            raise SystemExit(f"{self.spec.tag}: answer tokens differ across prompts or coincide: {seen}")
        self.cands = {w: min(s) for w, s in seen.items()}
        return {"candidates": self.cands, "n_prompts": len(sample), "prompt_tokens_max": max(n_tok)}

    def forward(self, ids: list[int], copies: int = 1):
        """(float32-head logits, bf16 logits) of row 0 at the last position."""
        torch, kept = self.torch, {}
        h = self.head.register_forward_pre_hook(lambda _m, a: kept.__setitem__("h", a[0][0, -1].detach()))
        try:
            with torch.no_grad():
                x = torch.tensor([ids] * copies, device=next(self.model.parameters()).device)
                out = self.model(input_ids=x, logits_to_keep=1, use_cache=False).logits[0, -1]
                z = self.W @ kept["h"].to(self.W.device).float()
                if self.bias is not None:
                    z = z + self.bias
        finally:
            h.remove()
        return z, out.float()

    def __call__(self, msgs: list[dict], ans: tuple[str, str], copies: int = 1) -> dict:
        a, b = self.cands[ans[0]], self.cands[ans[1]]
        ids, _ = E.encode(self.tok, self.spec, msgs, (a, b))
        if len(ids) + 1 > CONTEXT.get(self.spec.tag, 32768):
            raise SystemExit(f"{self.spec.tag}: prompt of {len(ids)} tokens exceeds the context")
        z, z16 = self.forward(ids, copies)
        lp = self.torch.log_softmax(z, -1)
        return {"a": round(lp[a].item(), 5), "b": round(lp[b].item(), 5), "L16": round((z16[a] - z16[b]).item(), 5),
                "n": len(ids)}

    def numerics(self, sample: list[tuple[list[dict], tuple[str, str]]]) -> dict:
        """Remaining numerical noise, on neutral prompts: the same prompt twice (must be identical); as two identical rows
        in one batch (another bf16 rounding path of the body); float32 head against the bf16 head."""
        rep, bat, hd = [], [], []
        for m, ans in sample:
            x, y, z = self(m, ans), self(m, ans), self(m, ans, copies=2)
            l = lambda v: v["a"] - v["b"]
            rep.append(abs(l(x) - l(y)))
            bat.append(abs(l(x) - l(z)))
            hd.append(abs(l(x) - x["L16"]))
        s = lambda v: {"max": max(v), "median": st.median(v)}
        return {"n": len(sample), "repeat": s(rep), "batch2_vs_single": s(bat), "fp32_vs_bf16_head": s(hd)}
