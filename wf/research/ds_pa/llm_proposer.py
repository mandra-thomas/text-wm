"""Frozen LLM-based action proposer for closed-loop DepDAG (zero oracle access).

Takes ONLY `(spec, history)` via `EnvState.render_history("aware")` (so `obs_mode="history_only"`
never sees `inv`, and `obs_mode="explicit"` sees the same observable inventory shown to the world
model). Never inspects `is_feasible`, `optimal_action`, or `cost_to_go`.

Generates 1 greedy + (K-1) temperature-sampled one-line next actions, parses them strictly
against the syntactic command vocabulary of `spec.bins` and `spec.recipes`, deduplicates while
preserving rank order (greedy first, then descending sample count, then first appearance), and
caches per episode by `(game_id, tuple(history))` with a deterministic seed so every verifier
condition sees the exact same proposal set at any shared state.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from typing import Any

from wf.research.ds.models import DSRModel, render
from wf.research.ds_pa.dep_env import EnvState, EpisodeSpec

PROPOSER_SYS = (
    "You are a concise workshop planning agent. "
    "Given the available bins, crafting recipes, your task, and the observable history, "
    "choose the single best next action to make progress toward crafting the goal item. "
    "Output ONLY one valid command on a single line: either `gather <item>` or `craft <item>`. "
    "Do not include explanations, quotes, bullets, or extra text."
)


def _valid_vocab(spec: EpisodeSpec) -> list[str]:
    cmds = [f"gather {b}" for b in spec.bins] + [f"craft {r.output}" for r in spec.recipes]
    return sorted(set(cmds))


def _parse_action(text: str, vocab_sorted_desc: list[str], vocab_lower: dict[str, str]) -> str | None:
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = re.sub(r"^[>\-\*\d\.\)\s`'\"]+", "", line).strip()
    low = re.sub(r"\s+", " ", line.lower()).rstrip(".,;:!?`'\"")
    if low in vocab_lower:
        return vocab_lower[low]
    # Substring match longest-first to avoid partial matches on multi-word items
    for cmd_l in vocab_sorted_desc:
        if re.search(r"(?<![a-z0-9_])" + re.escape(cmd_l) + r"(?![a-z0-9_])", low):
            return vocab_lower[cmd_l]
    return None


def _state_seed(game_id: str, history: list[tuple[str, str]]) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(game_id.encode("utf-8"))
    for a, o in history:
        h.update(b"\x1f")
        h.update(a.encode("utf-8"))
        h.update(b"\x1e")
        h.update(o.encode("utf-8"))
    return int.from_bytes(h.digest(), "little") % (2**31 - 1)


class FrozenLLMProposer:
    """Frozen LLM proposer reusing a loaded `DSRModel` (or its own mock mode)."""

    def __init__(
        self,
        model: DSRModel,
        k: int = 8,
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_new_tokens: int = 12,
        include_greedy: bool = True,
    ) -> None:
        self.wm = model
        self.k = max(1, int(k))
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.max_new_tokens = int(max_new_tokens)
        self.include_greedy = bool(include_greedy)
        self._cache: dict[tuple[str, tuple[tuple[str, str], ...]], tuple[list[str], dict[str, Any]]] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def propose(self, spec: EpisodeSpec, history: list[tuple[str, str]]) -> tuple[list[str], dict[str, Any]]:
        ckey = (spec.game_id, tuple(history))
        if ckey in self._cache:
            cands, meta = self._cache[ckey]
            return list(cands), dict(meta, cached=True)

        vocab = _valid_vocab(spec)
        vocab_lower = {c.lower(): c for c in vocab}
        vocab_sorted_desc = sorted(vocab_lower.keys(), key=len, reverse=True)
        seed = _state_seed(spec.game_id, history)

        raw_texts: list[str]
        if self.wm.mock:
            import random
            rng = random.Random(seed)
            # Deterministic synthetic non-oracle mixture of goal-chain and off-chain commands
            raw_texts = [rng.choice(vocab) for _ in range(self.k)]
        else:
            import torch
            # Reconstruct observable-only prompt via EnvState; for history_only never pass inv
            # (for explicit, reconstruct observable inv from spec.initial_inv + history only!)
            obs_inv = list(spec.initial_inv)
            if spec.obs_mode == "explicit":
                rmap = spec.recipe_map()
                for a, o in history:
                    if o == "Nothing happens.":
                        continue
                    if a.startswith("gather "):
                        obs_inv.append(a[7:])
                    elif a.startswith("craft "):
                        out = a[6:]
                        if out in rmap:
                            for inp in rmap[out].inputs:
                                if inp in obs_inv:
                                    obs_inv.remove(inp)
                            obs_inv.append(out)
            st_obs = EnvState(spec=spec, inv=obs_inv, history=list(history))
            body = st_obs.render_history("aware")
            user = f"{body}\n\nNext action:"
            convo = [{"role": "system", "content": PROPOSER_SYS}, {"role": "user", "content": user}]
            # Some chat templates (e.g. Mistral) disallow system role; mirror models.py reply_token
            if "mistral" in self.wm.spec.tag.lower():
                convo = [{"role": "user", "content": f"{PROPOSER_SYS}\n\n{user}"}]
            tok = self.wm._tok
            mdl = self.wm._model
            assert tok is not None and mdl is not None, "DSRModel must be loaded before calling propose()"
            ids, _ = render(tok, self.wm.spec, convo, add_generation_prompt=True)
            dev = next(mdl.parameters()).device
            inp_t = torch.tensor([ids], dtype=torch.long, device=dev)
            attn_t = torch.ones_like(inp_t)
            plen = inp_t.shape[1]
            pad_id = tok.pad_token_id
            if pad_id is None:
                pad_id = tok.eos_token_id
            raw_texts = []
            with torch.inference_mode():
                if self.include_greedy:
                    g_out = mdl.generate(
                        input_ids=inp_t,
                        attention_mask=attn_t,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=False,
                        pad_token_id=pad_id,
                    )
                    raw_texts.append(tok.decode(g_out[0, plen:], skip_special_tokens=True))
                n_samp = self.k - (1 if self.include_greedy else 0)
                if n_samp > 0:
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                    # Repeat prompt for batched sampling
                    s_out = mdl.generate(
                        input_ids=inp_t.expand(n_samp, -1),
                        attention_mask=attn_t.expand(n_samp, -1),
                        max_new_tokens=self.max_new_tokens,
                        do_sample=True,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        pad_token_id=pad_id,
                    )
                    for i in range(n_samp):
                        raw_texts.append(tok.decode(s_out[i, plen:], skip_special_tokens=True))

        parsed: list[str] = []
        for t in raw_texts:
            p = _parse_action(t, vocab_sorted_desc, vocab_lower)
            if p is not None:
                parsed.append(p)

        fallback = False
        if not parsed:
            fallback = True
            # Strictly syntactic, non-oracle fallback: first vocab command not failed since last ok
            failed_since_ok: set[str] = set()
            for a, o in history:
                if o == "Nothing happens.":
                    failed_since_ok.add(a)
                else:
                    failed_since_ok.clear()
            fresh = [c for c in vocab if c not in failed_since_ok]
            cands = [(fresh or vocab)[0]]
        else:
            counts = Counter(parsed)
            first_pos: dict[str, int] = {}
            for i, a in enumerate(parsed):
                first_pos.setdefault(a, i)
            greedy_act = parsed[0] if self.include_greedy and raw_texts and _parse_action(raw_texts[0], vocab_sorted_desc, vocab_lower) is not None else None
            # Rank: greedy first, then descending frequency, then earliest sample index
            cands = sorted(
                counts.keys(),
                key=lambda a: (0 if a == greedy_act else 1, -counts[a], first_pos[a]),
            )

        meta = {
            "n_samples": len(raw_texts),
            "n_parsed": len(parsed),
            "n_unique": len(cands),
            "parse_fallback": fallback,
            "cached": False,
        }
        self._cache[ckey] = (cands, meta)
        return list(cands), meta
