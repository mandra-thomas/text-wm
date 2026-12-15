"""One forward pass, two readouts (design section 6).

Every prompt is scored alone, as one unpadded sequence, so a score does not depend on what else was scored. From the
same pass two log-probability vectors of the next token are read:

  lp16  the frozen path of PA-SB and natcons: the model's own bf16 logits at the last position, then a float32 log-softmax;
  lp32  the same last hidden state (the output head's input) cast to float32 and multiplied by the head's weights in
        float32, then a float32 log-softmax. It removes the rounding of the bf16 logits (steps of 0.125 to 0.25 nats at
        the usual logit sizes); it does not remove rounding inside the network.
"""
from __future__ import annotations

import math


class Head:
    """Captures the output head's input of each pass; `read(ids)` returns (lp16, lp32) as float32 tensors."""

    def __init__(self, model):
        self.model = model
        self.head = model.get_output_embeddings()
        if self.head is None or not hasattr(self.head, "weight"):
            raise SystemExit("the model has no linear output head: refused")
        cfg = model.config
        cfg = getattr(cfg, "text_config", None) or cfg
        if getattr(cfg, "final_logit_softcapping", None) or getattr(cfg, "logits_scaling", 1.0) not in (None, 1.0):
            raise SystemExit("this model transforms its logits after the head: the float32 readout would differ: refused")
        self.W = self.head.weight.detach().float()
        b = getattr(self.head, "bias", None)
        self.b = None if b is None else b.detach().float()
        self._h = None
        self.hook = self.head.register_forward_pre_hook(self._keep)

    def _keep(self, module, args):
        self._h = args[0][0, -1].detach()

    def read(self, ids: list[int]):
        import torch

        with torch.no_grad():
            self._h = None
            x = torch.tensor([ids], device=self.W.device)
            logits = self.model(input_ids=x, use_cache=False).logits[0, -1].float()
            if self._h is None:
                raise RuntimeError("the output head was not called")
            z = self.W @ self._h.float()
            if self.b is not None:
                z = z + self.b
            return torch.log_softmax(logits, dim=-1), torch.log_softmax(z, dim=-1)

    def close(self):
        self.hook.remove()
        self.W = self.b = self._h = None


def pair(lp, a: int, b: int) -> dict:
    """log p of the two answer tokens and their difference."""
    x, y = float(lp[a]), float(lp[b])
    return {"lp_first": x, "lp_second": y, "L": x - y, "mass": math.exp(x) + math.exp(y)}


def noop_logodds(lp, noop: int) -> dict:
    """natcons's observation readout, log(1 - P(Nothing)) - log P(Nothing). The complement is summed over the other
    tokens, so it stays finite when P(Nothing) rounds to 1 in float32 (natcons's own formula gives its -1000 sentinel
    there)."""
    import torch

    rest = lp.clone()
    rest[noop] = -math.inf
    a, b = float(torch.logsumexp(rest, dim=0)), float(lp[noop])
    return {"lp_first": a, "lp_second": b, "L": a - b, "mass": 1.0}
