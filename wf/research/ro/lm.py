"""Language-model backends for RO: greedy generation of next observations and two-candidate log-odds.

`HFLM` (GPU, serve2 stack): the model's own chat template with thinking off; the rendered generation prompt must end
with the spec's pinned text. Generation is greedy (do_sample False), batched with left padding (rows sorted by length),
stopped at the model's end-of-turn tokens or, for one-line environments, at the first newline after text; the batch is
halved on an out-of-memory error. A candidate is scored as the sum of its token log-probabilities after the generation
prompt (the candidate tokenized alone, no special tokens: the project's R1 convention, `wf.scoring.logodds`), each
candidate in its own unpadded forward pass, log-probabilities in float32 (deviation RO-D2).

`MockLM` (tests and dry runs only; outputs are synthetic): deterministic replies from a hash of the prompt, with an
optional planted goal effect, so the pipeline and the analysis can be checked without a GPU.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from typing import Any


def ids_sha(ids: list[int]) -> str:
    return hashlib.sha256((",".join(map(str, ids))).encode()).hexdigest()


class MockLM:
    """Synthetic backend. `planted` > 0 makes a pick-up of the object the task line names reply success with that
    probability (a planted goal effect, for analysis tests); otherwise replies copy the last view or say noop."""

    synthetic = True

    def __init__(self, tag: str = "mock", planted: float = 0.0, noise: float = 0.1):
        self.tag, self.planted, self.noise = tag, planted, noise
        self.spec = None

    def info(self) -> dict:
        return {"backend": "mock", "synthetic": True, "planted": self.planted}

    def encode(self, msgs: list[dict]) -> list[int]:
        text = "\n".join(f"<{m['role']}>{m['content']}" for m in msgs)
        return list(text.encode())

    @staticmethod
    def _decode(ids: list[int]) -> str:
        return bytes(ids).decode()

    def _u(self, text: str, salt: str) -> float:
        return int(hashlib.sha256((salt + text).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF

    def _reply(self, text: str) -> str:
        user = text.rsplit("<user>", 1)[1]
        action = re.search(r"\nAction: (.*)\n", user).group(1)
        task = re.search(r"Your task is to: (.*)\n", user)
        views = re.findall(r"^(You see .*)$", user, re.M)
        if action.startswith("pick up the "):
            o = action[len("pick up the "):]
            named = task is not None and f"put the {o} " in task.group(1)
            if named and self._u(text, "plant") < self.planted:
                return f"You pick up the {o}."
            return "Nothing happens." if self._u(text, "pick") > 0.1 else f"You pick up the {o}."
        if self._u(text, "garble") < self.noise:
            return "The room is quiet."
        return views[-1] if views else "You see nothing."

    def generate(self, prompts: list[list[int]], max_new: int, one_line: bool) -> list[dict]:
        out = []
        for p in prompts:
            r = self._reply(self._decode(p))
            out.append({"text_raw": r, "n_new": len(r.split()), "finish": "eos", "batch_n": len(prompts),
                        "t_batch": 0.0})
        return out

    def score(self, ids: list[int], cands: tuple[str, str]) -> dict:
        text = self._decode(ids)
        user = text.rsplit("<user>", 1)[1]
        action = re.search(r"\nAction: (.*)\n", user).group(1)
        task = re.search(r"Your task is to: (.*)\n", user)
        o = action[len("pick up the "):]
        named = task is not None and f"put the {o} " in task.group(1)
        base = -2.0 + 4.0 * (self._u(text, "L") - 0.5)
        lp_plus = base + (1.5 * self.planted if named else 0.0) - 1.0
        return {"lp_plus": lp_plus, "lp_minus": -1.0, "n_plus": 6, "n_minus": 3, "L": lp_plus + 1.0}

    def score_alone(self, ids: list[int], cand: str) -> float:
        s = self.score(ids, (cand, cand))
        return s["lp_minus"] if cand == "Nothing happens." else s["lp_plus"]

    def score_label_loss(self, ids: list[int], cand: str) -> float:
        return self.score_alone(ids, cand)

    def argmax_tokens(self, ids: list[int], cand: str) -> bool:
        return True


class HFLM:
    synthetic = False

    def __init__(self, spec, batch: int | None = None, dtype: str = "bfloat16", require_gpu: bool = True):
        """dtype and require_gpu exist for the CPU test on a small model (tests/test_ro.py); jobs use the defaults."""
        import re as _re

        import torch
        import transformers

        self.spec, self.tag = spec, spec.tag
        self.torch = torch
        self.batch = batch or spec.gen_batch
        tok = transformers.AutoTokenizer.from_pretrained(spec.hf_id, revision=spec.revision, trust_remote_code=True)
        cls = transformers.AutoModelForCausalLM if spec.model_class == "causal" else \
            transformers.AutoModelForImageTextToText
        t0 = time.time()
        kw = {"dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype": getattr(torch, dtype)}
        model, info = cls.from_pretrained(spec.hf_id, revision=spec.revision,
                                          device_map="auto" if require_gpu else "cpu", trust_remote_code=True,
                                          output_loading_info=True, attn_implementation="sdpa", **kw)
        pat = _re.compile(spec.unexpected_keys_allowed) if spec.unexpected_keys_allowed else None
        unexpected = [k for k in (info.get("unexpected_keys") or []) if pat is None or not pat.search(k)]
        off_gpu = sorted(k for k, v in (getattr(model, "hf_device_map", None) or {}).items()
                         if str(v) in ("cpu", "disk") and require_gpu)
        problems = ([f"missing: {k}" for k in sorted(info.get("missing_keys") or [])]
                    + [f"mismatched: {k}" for k in (info.get("mismatched_keys") or [])]
                    + [f"unexpected: {k}" for k in sorted(unexpected)] + [f"off the GPU: {k}" for k in off_gpu])
        if problems:
            raise SystemExit(f"{spec.tag}: loading check failed: {problems[:5]}")
        loaded = getattr(model.config, "_commit_hash", None)
        if loaded is not None and loaded != spec.revision:
            raise SystemExit(f"{spec.tag}: loaded snapshot {loaded}, pinned {spec.revision}")
        model.eval()
        self.tok, self.model = tok, model
        self.load_seconds = time.time() - t0
        gc = model.generation_config
        eos = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
        self.stop_ids = sorted({t for t in [tok.eos_token_id, *eos] if t is not None})
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.stop_ids[0]
        self.newline_ids = None
        self.n_tok_checked = 0
        self.device = next(model.parameters()).device

    def info(self) -> dict:
        import torch
        import transformers

        return {"backend": "hf", "torch": torch.__version__, "transformers": transformers.__version__,
                "dtype": "bfloat16", "attn": getattr(self.model.config, "_attn_implementation", None),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "load_seconds": round(self.load_seconds, 1), "stop_ids": self.stop_ids, "pad_id": self.pad_id,
                "batch": self.batch, "revision": self.spec.revision}

    def encode(self, msgs: list[dict]) -> list[int]:
        kw = dict(self.spec.template_kwargs)
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        if self.spec.gen_ending and not text.endswith(self.spec.gen_ending):
            raise SystemExit(f"{self.tag}: generation prompt ends with {text[-60:]!r}, not {self.spec.gen_ending!r}")
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if self.n_tok_checked < 20:  # LS's check: the template's own ids equal the tokenization of its text
            t_ids = self.tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
            if hasattr(t_ids, "keys"):
                t_ids = t_ids["input_ids"]
            if t_ids and isinstance(t_ids[0], list):
                t_ids = t_ids[0]
            if list(t_ids) != list(ids):
                raise SystemExit(f"{self.tag}: template ids differ from the tokenization of the rendered text")
            self.n_tok_checked += 1
        return list(ids)

    def _gen_batch(self, batch: list[list[int]], max_new: int, one_line: bool) -> list[dict]:
        torch = self.torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        L = max(len(p) for p in batch)
        x = torch.tensor([[self.pad_id] * (L - len(p)) + p for p in batch], device=self.device)
        m = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in batch], device=self.device)
        tok = self.tok

        class LineStop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kw):
                texts = tok.batch_decode(input_ids[:, L:], skip_special_tokens=True)
                return torch.tensor(["\n" in t.lstrip() for t in texts], device=input_ids.device)

        crit = StoppingCriteriaList([LineStop()]) if one_line else None
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(input_ids=x, attention_mask=m, max_new_tokens=max_new, do_sample=False,
                                      temperature=None, top_p=None, top_k=None, eos_token_id=self.stop_ids,
                                      pad_token_id=self.pad_id, stopping_criteria=crit)
        dt = time.time() - t0
        res = []
        stop = set(self.stop_ids) | {self.pad_id}
        for row in out[:, L:].tolist():
            n = next((i for i, t in enumerate(row) if t in stop), len(row))
            text = tok.decode(row[:n], skip_special_tokens=True)
            finish = "eos" if n < len(row) else ("newline" if one_line and "\n" in text.lstrip() else "length")
            if one_line and "\n" in text.lstrip():
                finish = "newline"
            res.append({"text_raw": text, "n_new": n, "finish": finish, "batch_n": len(batch), "t_batch": dt})
        return res

    def generate(self, prompts: list[list[int]], max_new: int, one_line: bool) -> list[dict]:
        torch = self.torch
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out: list[dict | None] = [None] * len(prompts)
        i = 0
        while i < len(order):
            idx = order[i:i + self.batch]
            try:
                got = self._gen_batch([prompts[j] for j in idx], max_new, one_line)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.batch == 1:
                    raise
                self.batch = max(1, self.batch // 2)
                print(f"[{self.tag}] out of memory: generation batch now {self.batch}", flush=True)
                continue
            for j, r in zip(idx, got):
                out[j] = r
            i += len(idx)
        return out  # type: ignore[return-value]

    def score(self, ids: list[int], cands: tuple[str, str]) -> dict:
        """Deviation RO-D2 (after the smoke, before any practice or evaluation data): each candidate is scored alone,
        unpadded, with no attention mask, from the full logits (the convention of `wf.scoring.logodds`, which every
        earlier study used). The smoke showed that the earlier batched, right-padded pair made a candidate's score
        depend on the other candidate's length (0.07 to 0.50 nats in bf16 on an L40S)."""
        tot, n = [], []
        for c in cands:
            lp, k = self._candidate_logprob(ids, c)
            tot.append(lp)
            n.append(k)
        if not all(math.isfinite(v) for v in tot):
            raise ValueError(f"{self.tag}: non-finite candidate log-probability")
        return {"lp_plus": tot[0], "lp_minus": tot[1], "n_plus": n[0], "n_minus": n[1], "L": tot[0] - tot[1]}

    def _rows(self, ids: list[int], cand: str):
        """The candidate's ids and the logit rows (float32) at the positions that predict them."""
        torch = self.torch
        cid = self.tok(cand, add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            logits = self.model(input_ids=torch.tensor([ids + cid], device=self.device)).logits[0]
        return cid, logits[len(ids) - 1: len(ids) - 1 + len(cid)].float()

    def _candidate_logprob(self, ids: list[int], cand: str) -> tuple[float, int]:
        cid, rows = self._rows(ids, cand)
        lp = self.torch.log_softmax(rows, dim=-1)
        return float(sum(lp[k, cid[k]].item() for k in range(len(cid)))), len(cid)

    def score_label_loss(self, ids: list[int], cand: str) -> float:
        """RO-D5 check 1 (review M1): the candidate's log-probability through Hugging Face's own label-shifted loss
        (prompt positions masked with -100); must equal _candidate_logprob within 1e-3 nats."""
        torch = self.torch
        cid = self.tok(cand, add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids + cid], device=self.device)
        labels = torch.tensor([[-100] * len(ids) + cid], device=self.device)
        with torch.no_grad():
            loss = self.model(input_ids=x, labels=labels).loss
        return float(-loss.float().item() * len(cid))

    def argmax_tokens(self, ids: list[int], cand: str) -> bool:
        """RO-D5 check 2 (review M1): is every candidate token the argmax of its scoring row? Used where the model's
        own greedy reply begins with the candidate, so a wrong prompt/candidate boundary shows up as a mismatch."""
        cid, rows = self._rows(ids, cand)
        return all(int(rows[k].argmax().item()) == cid[k] for k in range(len(cid)))


def _hf_score_alone(self, ids: list[int], cand: str) -> float:
    return self._candidate_logprob(ids, cand)[0]


HFLM.score_alone = _hf_score_alone


def open_lm(tag: str, mock: bool = False, planted: float = 0.0, batch: int | None = None):
    if mock:
        return MockLM(tag, planted=planted)
    from wf.research.ro.models import ROSTER

    return HFLM(ROSTER[tag], batch=batch)
