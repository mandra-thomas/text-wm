"""The model side of RB: loading, batched sampling of reasoning traces, and the single-sequence answer reading.

Generation is batched with left padding (a trace is fixed text once written; Qwen3.8's linear-attention layers zero
padded positions, and the self-check compares padded with unpadded next-token distributions). Reading follows the
project's numerics rule (IV2 b41748a, RO dd59d95): one unpadded sequence per forward pass, no cache, the last position's
final hidden state cast to float32 and multiplied by the output matrix in float32. Loading checks are LS's
(`wf.research.ls.score.load_model`).
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Any

from wf.research.rb.models import Spec

ROWS_MAX = 64
MEM_SHARE = 0.75        # of the free GPU memory given to the cache; a batch that does not fit is halved and retried


class TimeUp(Exception):
    """The job's clean-stop time was reached; everything finished so far is saved."""


class Engine:
    def __init__(self, tok: Any, model: Any, spec: Spec, stop_at: float = math.inf, rows_max: int = ROWS_MAX):
        import torch

        self.torch, self.tok, self.model, self.spec = torch, tok, model, spec
        self.device = next(model.parameters()).device
        self.stop_at, self.rows_max = stop_at, rows_max
        self.head = model.get_output_embeddings()
        cfg = model.config
        self.softcap = getattr(getattr(cfg, "text_config", cfg), "final_logit_softcapping", None)
        gc = model.generation_config.eos_token_id
        eos = gc if isinstance(gc, list) else [gc]
        self.eos = sorted({int(x) for x in [tok.eos_token_id, *eos] if x is not None})
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.eos[0]

    def check_time(self) -> None:
        if time.time() > self.stop_at:
            raise TimeUp

    # ------------------------------------------------------------------ the answer reading

    def _last_hidden(self, ids: list[int]):
        """(final hidden state entering the output matrix at the last position, the model's own logits there)."""
        torch, got = self.torch, {}
        h = self.head.register_forward_pre_hook(lambda _m, a: got.__setitem__("h", a[0][0, -1].detach()))
        try:
            with torch.no_grad():
                x = torch.tensor([ids], device=self.device)
                out = self.model(input_ids=x, logits_to_keep=1, use_cache=False)
        finally:
            h.remove()
        return got["h"], out.logits[0, -1]

    def _logits32(self, h: Any, rows: int = 32768):
        torch, w = self.torch, self.head.weight
        h = h.to(w.device).float()
        z = torch.cat([w[i:i + rows].float() @ h for i in range(0, w.shape[0], rows)])
        if getattr(self.head, "bias", None) is not None:
            z = z + self.head.bias.float()
        return torch.tanh(z / self.softcap) * self.softcap if self.softcap else z

    def read(self, ids: list[int], cands: tuple[int, int]) -> dict:
        self.check_time()
        h, own = self._last_hidden(ids)
        z = self._logits32(h)
        lp = self.torch.log_softmax(z, dim=-1)
        top = int(lp.argmax())
        y, n = cands
        rec = {"lp_yes": round(lp[y].item(), 6), "lp_no": round(lp[n].item(), 6), "top": top,
               "lp_top": round(lp[top].item(), 6), "n_tok": len(ids),
               "own_diff": round((own[y].float() - own[n].float()).item(), 6)}
        if not all(math.isfinite(rec[k]) for k in ("lp_yes", "lp_no")):
            raise SystemExit("non-finite reading")
        return rec

    # ------------------------------------------------------------------ generation

    def rows_for(self, length: int) -> int:
        if self.device.type != "cuda":
            return min(8, self.rows_max)
        self.torch.cuda.empty_cache()
        free = self.torch.cuda.mem_get_info(self.device)[0]
        return max(1, min(self.rows_max, int(free * MEM_SHARE / (self.spec.kv_bytes_per_token * length + self.spec.row_bytes))))

    def sample(self, prompts: list[list[int]], max_new: int, end: int, seed: int) -> list[tuple[list[int], str]]:
        """One sampled continuation per prompt under the developer's recommended sampling, stopped at the end of the block,
        at the end of the turn, or after `max_new` tokens: (reasoning tokens, "natural" | "eos" | "open")."""
        from transformers import StoppingCriteria, StoppingCriteriaList

        torch, engine = self.torch, self

        class Clock(StoppingCriteria):
            hit = False

            def __call__(self, input_ids, scores, **kw):
                if time.time() > engine.stop_at:
                    self.hit = True
                return torch.full((input_ids.shape[0],), self.hit, dtype=torch.bool, device=input_ids.device)

        self.check_time()
        clock = Clock()
        width = max(map(len, prompts))
        x = torch.tensor([[self.pad] * (width - len(p)) + p for p in prompts], device=self.device)
        m = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=self.device)
        torch.manual_seed(seed)
        stops = {end, *self.eos}
        with torch.no_grad():
            g = self.model.generate(input_ids=x, attention_mask=m, do_sample=True, max_new_tokens=max_new,
                                    eos_token_id=sorted(stops), pad_token_id=self.pad,
                                    stopping_criteria=StoppingCriteriaList([clock]), **self.spec.sampling)
        if clock.hit:
            raise TimeUp
        out = []
        for row in g[:, width:].tolist():
            i = next((j for j, t in enumerate(row) if t in stops), None)
            if i is None:
                if len(row) != max_new:
                    raise SystemExit("a row stopped early without a stop token")
                out.append((row, "open"))
            else:
                out.append((row[:i], "natural" if row[i] == end else "eos"))
        return out


def batch_seed(study_seed: str, model: str, keys: list[str], start: int) -> int:
    return int(hashlib.sha256("|".join([study_seed, model, str(start), *keys]).encode()).hexdigest()[:8], 16) % 2**31


def generate_rounds(eng: Engine, tasks: dict[str, list[int]], state: dict[str, dict], rounds: list[int], end: int,
                    seed: str, save, order: dict[str, Any], log=print) -> dict:
    """Extend every trace of `tasks` (key -> prompt ids) to the last round boundary. Between rounds the finished rows
    leave and the rest are regrouped, so short traces do not hold a batch slot; each round's segment is saved at once.
    `order[key]` sorts the rows: the two task lines of an item and cell are neighbours, so they share batches."""
    stats = []
    for target in rounds:
        todo = sorted((k for k in tasks if state.get(k, {"end": "open", "ids": []})["end"] == "open"
                       and len(state.get(k, {"ids": []})["ids"]) < target),
                      key=lambda k: (len(state.get(k, {"ids": []})["ids"]), order[k]))
        i, rows = 0, eng.rows_for(target + max((len(tasks[k]) for k in todo), default=1))
        while i < len(todo):
            # rows of one batch start from the same trace length (a round boundary)
            start = len(state.get(todo[i], {"ids": []})["ids"])
            keys = [todo[i]]
            while i + len(keys) < len(todo) and len(keys) < rows \
                    and len(state.get(todo[i + len(keys)], {"ids": []})["ids"]) == start:
                keys.append(todo[i + len(keys)])
            t0 = time.time()
            try:
                got = eng.sample([tasks[k] + state.get(k, {"ids": []})["ids"] for k in keys], target - start, end,
                                 batch_seed(seed, eng.spec.tag, keys, start))
            except eng.torch.cuda.OutOfMemoryError:
                eng.torch.cuda.empty_cache()
                if rows == 1:
                    raise
                rows = max(1, rows // 2)
                log(f"out of memory: {rows} rows per batch from here")
                continue
            dt = time.time() - t0
            for k, (ids, how) in zip(keys, got):
                save(k, start, ids, how, len(keys))
                t = state.setdefault(k, {"ids": [], "end": "open"})
                t["ids"], t["end"] = t["ids"] + ids, how
            n = sum(len(ids) for ids, _ in got)
            stats.append({"target": target, "start": start, "rows": len(keys), "tokens": n, "s": round(dt, 2),
                          "steps": max(len(ids) for ids, _ in got)})
            log(f"round to {target}: {i + len(keys)}/{len(todo)} rows, {n / dt:.0f} tokens/s")
            i += len(keys)
    return {"batches": stats}
