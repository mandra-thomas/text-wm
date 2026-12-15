"""CL2 scorer: one unpadded sequence at a time, answer logits in fp32 (notes/research/CL2_design.md, section 5).

    L = log p(Yes | prompt) - log p(No | prompt),   mass = p(Yes) + p(No)

at the first reply position. There is no batched path and no prefix cache, so every arm's prompts take the same numerical
path. The final hidden state is caught at the input of the output head, cast to fp32 and multiplied by the head in
fp32 (the rule of IV2 b41748a and RO dd59d95); in "fp32" precision the whole model runs in fp32 as well (the released
bf16 weights cast up, which is exact). Roster, revisions, tokenization gate and node-local weights are CL's copies of LS's
(`wf.research.cl.models`, `encode`, `weights`).

`second_path` scores a prompt as the shorter row of a right-padded pair, the disturbance that CL's batched path put on
every score. It is used only to measure numerical noise on neutral prompts.
"""
from __future__ import annotations

import math
import re
import time

from wf.research.cl import encode as E
from wf.research.cl.models import ROSTER


class Scorer:
    def __init__(self, tag: str, precision: str, device: str = "cuda"):
        import torch
        import transformers
        assert precision in ("fp32", "bf16")
        self.spec, self.tag, self.precision, self.torch = ROSTER[tag], tag, precision, torch
        self.tok = transformers.AutoTokenizer.from_pretrained(self.spec.hf_id, revision=self.spec.revision)
        cls = transformers.AutoModelForCausalLM if self.spec.model_class == "causal" else \
            transformers.AutoModelForImageTextToText
        t0 = time.time()
        self.model, info = cls.from_pretrained(
            self.spec.hf_id, revision=self.spec.revision, device_map=device, output_loading_info=True,
            attn_implementation="sdpa", dtype=torch.float32 if precision == "fp32" else torch.bfloat16)
        self.model.eval()
        allow = self.spec.unexpected_keys_allowed
        unexpected = [k for k in (info.get("unexpected_keys") or []) if not (allow and re.search(allow, k))]
        missing = list(info.get("missing_keys") or [])
        off = [n for n, p in self.model.named_parameters() if p.device.type != "cuda"]
        self.load_report = {"missing": missing[:10], "unexpected": unexpected[:10], "off_gpu": off[:10],
                            "precision": precision, "attn": "sdpa", "load_sec": time.time() - t0,
                            "torch": torch.__version__, "transformers": transformers.__version__}
        if missing or unexpected or off:
            raise SystemExit(f"{tag}: loading report not clean: {self.load_report}")
        self._attach()
        self.cands = None
        self.stats = {"prompts": 0, "sec": 0.0, "tokens": 0}

    def _attach(self) -> None:
        head = self.model.get_output_embeddings()
        cfg = getattr(self.model.config, "text_config", None) or self.model.config
        if getattr(cfg, "final_logit_softcapping", None):
            raise SystemExit(f"{self.tag}: this head caps its logits; not supported here")
        self._W = head.weight.detach().float()
        self._b = None if getattr(head, "bias", None) is None else head.bias.detach().float()
        self._h = None
        self.device = head.weight.device

        def catch(_m, args):
            self._h = args[0]
        if not getattr(self, "_hook", None):
            self._hook = head.register_forward_pre_hook(catch)

    def to_bf16(self) -> None:
        """Cast the parameters (not the rotary buffers) down to bf16, in place: the smoke's precision comparison."""
        for p in self.model.parameters():
            p.data = p.data.to(self.torch.bfloat16)
        self.precision = "bf16"
        self.torch.cuda.empty_cache()
        self._attach()

    # ------------------------------------------------------------------------------------ prompts

    def ids(self, msgs: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **self.spec.template_kwargs)
        if self.spec.gen_ending and not text.endswith(self.spec.gen_ending):
            raise SystemExit(f"{self.tag}: generation prompt does not end with the pinned ending")
        return E._ids(self.tok(text, add_special_tokens=False))

    def tokenization_gate(self, sample: list[list[dict]]) -> dict:
        g = E.gate(self.tok, self.spec, sample)
        mism = 0
        if g["ok"]:
            self.cands = tuple(g["candidates"])
            mism = sum(E.encode(self.tok, self.spec, m, self.cands)[0] != self.ids(m) for m in sample)
        g["fast_path_mismatches"] = int(mism)
        g["ok"] = bool(g["ok"] and mism == 0)
        return g

    # ------------------------------------------------------------------------------------ scores

    def _read(self, h) -> tuple[float, float]:
        z = self._W @ h.float()
        if self._b is not None:
            z = z + self._b
        lp = self.torch.log_softmax(z, dim=-1)
        a, b = lp[self.cands[0]].item(), lp[self.cands[1]].item()
        return round(a - b, 6), round(math.exp(a) + math.exp(b), 6)

    def score_ids(self, seq: list[int], with_model_logits: bool = False):
        torch = self.torch
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([seq], device=self.device), logits_to_keep=1, use_cache=False)
            r = self._read(self._h[0, -1])
            if with_model_logits:
                z = out.logits[0, -1].float()
                r = r + (float(z[self.cands[0]] - z[self.cands[1]]),)
        return r

    def score(self, msgs_list: list[list[dict]]) -> list[tuple[float, float]]:
        assert self.cands is not None, "run the tokenization gate first"
        t0 = time.time()
        seqs = [self.ids(m) for m in msgs_list]
        out = [self.score_ids(s) for s in seqs]
        self.stats["prompts"] += len(seqs)
        self.stats["tokens"] += sum(map(len, seqs))
        self.stats["sec"] += time.time() - t0
        return out

    def own_logits_difference(self, msgs_list: list[list[dict]]) -> float:
        """Largest |L from the fp32 head - the model's own logit difference|: a check that the head was read correctly."""
        d = [self.score_ids(self.ids(m), True) for m in msgs_list]
        return max(abs(x[0] - x[2]) for x in d)

    def second_path(self, msgs_list: list[list[dict]], extra: int = 40) -> list[tuple[float, float]]:
        torch = self.torch
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        out = []
        with torch.no_grad():
            for m in msgs_list:
                s = self.ids(m)
                longer = s + s[-extra:]
                ids = torch.tensor([s + [pad] * extra, longer], device=self.device)
                att = torch.tensor([[1] * len(s) + [0] * extra, [1] * len(longer)], device=self.device)
                self.model(input_ids=ids, attention_mask=att, use_cache=False)
                out.append(self._read(self._h[0, len(s) - 1]))
        return out

    def peak_gb(self) -> float:
        return self.torch.cuda.max_memory_allocated() / 2 ** 30
