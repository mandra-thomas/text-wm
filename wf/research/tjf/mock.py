"""Deterministic fake judge backend and pass builder for TJF tests (no torch, no model).

MockBackend answers from a hash of the token ids, so equal prompts give equal scores. Planted effects for gate tests:
`shape_noise` adds a term to lp_yes that depends on the total sequence length (only padding changes it at a fixed
read position, as bf16 shape noise does); `shared_eps` adds a constant to every shared-path lp_yes (an I11 failure);
`cache_problem` makes the model refuse prefix sharing (a hybrid linear-attention model).
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable, Sequence

VOCAB = 5000
YES, NO, PAD = 11, 12, 0


def _u(ids: Sequence[int], salt: str) -> float:
    h = hashlib.sha256((salt + ",".join(map(str, ids))).encode()).hexdigest()
    return int(h[:12], 16) / float(16 ** 12)


def _lps(ly: float, ln: float, lo: float = 0.0) -> tuple[float, float, float]:
    m = max(ly, ln, lo)
    z = m + math.log(math.exp(ly - m) + math.exp(ln - m) + math.exp(lo - m))
    a, b = ly - z, ln - z
    return a, b, math.exp(a) + math.exp(b)


def tokens(text: str) -> list[int]:
    return [13 + int(hashlib.md5(w.encode()).hexdigest()[:6], 16) % (VOCAB - 13) for w in text.split()]


class MockBackend:
    def __init__(self, device: str = "NVIDIA L40S", precision: str = "fp32", model_rev: str = "mockrev",
                 shape_noise: Callable[[int], float] | None = None, shared_eps: float = 0.0,
                 cache_problem: str | None = None, other_logit: float = -3.0, stop_after: int | None = None):
        self.device, self.precision, self.model_rev = device, precision, model_rev
        self.yes_id, self.no_id, self.pad_id = YES, NO, PAD
        self.shape_noise, self.shared_eps, self.cache_problem = shape_noise, shared_eps, cache_problem
        self.other_logit = other_logit
        self.calls = {"last": 0, "shared": 0, "generate": 0}
        self.stop_after = stop_after  # request a stop after this many last_lp/shared_lp calls (resume tests)

    def encode(self, messages: list[dict]) -> list[int]:
        return [1] + [t for m in messages for t in tokens(f"<{m['role']}> " + m["content"])] + [2]

    def _base(self, ids: Sequence[int]) -> tuple[float, float]:
        return 6 * (_u(ids, "y") - 0.5), 6 * (_u(ids, "n") - 0.5)

    def _tick(self):
        from wf.research.tjf import score as S

        n = self.calls["last"] + self.calls["shared"]
        if self.stop_after is not None and n >= self.stop_after:
            S.request_stop()

    def last_lp(self, ids: Sequence[int], n_pad: int = 0):
        self.calls["last"] += 1
        ly, ln = self._base(ids)
        if self.shape_noise is not None:
            ly += self.shape_noise(len(ids) + n_pad)
        self._tick()
        return _lps(ly, ln, self.other_logit)

    def shared_lp(self, group):
        if self.cache_problem:
            raise RuntimeError(f"prefix sharing refused: {self.cache_problem}")
        self.calls["shared"] += 1
        out = []
        for ids in group:
            ly, ln = self._base(ids)
            if self.shape_noise is not None:
                ly += self.shape_noise(len(ids))
            out.append(_lps(ly + self.shared_eps, ln, self.other_logit))
        self._tick()
        return out

    def generate(self, messages: list[dict], max_new: int) -> str:
        self.calls["generate"] += 1
        u = _u(self.encode(messages), "g")
        if u < 0.03:
            return "I cannot tell."
        return f"The record shows the outcome.\nVerdict: {'SUCCESS' if u < 0.5 else 'FAILURE'}"

    def record(self) -> dict:
        return {"model": "mock", "device": self.device, "precision": self.precision, "model_rev": self.model_rev,
                "yes_id": YES, "no_id": NO, "pad_id": PAD, "cache_problem": self.cache_problem}


ARMS_EVENT = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")
ARMS_FULL = ("A1", "A2", "A8")
_LINE = {"A1": "Your task is to: put a clean mug in coffeemachine.", "A2": "Your task is to: explore the room.",
         "A3": "Your task is to: put a clean mug in coffeemachine.",
         "A4": "Your task is to: put a clean spatula in coffeemachine.", "A5": "Your task is to: explore the room.",
         "A6": "Your task is to: explore the room. There is a mug and a coffeemachine in the room.", "A7": "",
         "A8": "Your task is to: put a clean mug in coffeemachine."}
_Q = {"task": "The agent's task was to make this true: a clean mug is in the coffeemachine.",
      "state": "Consider this condition: a clean mug is in the coffeemachine."}


def make_passes(traj_hash: str, pres: str = "event", arms: Sequence[str] | None = None, n_steps: int = 6) -> list[dict]:
    """Passes shaped like render.passes (INTERFACE.md): one per arm x template x polarity; the four passes of one
    arm-presentation share everything up to the question."""
    arms = arms or (ARMS_EVENT if pres == "event" else ARMS_FULL)
    steps = " ".join(f"{i}. go to cabinet {i} -> You arrive at cabinet {i} {traj_hash[:6]}."
                     for i in range(1, n_steps + (0 if pres == "event" else 3)))
    out = []
    for a in arms:
        frame = "task" if a in ("A1", "A5", "A8") else "state"
        for t in (1, 2):
            for pol in ("s", "f"):
                q = _Q[frame] + (" Did it happen?" if t == 1 else " Is that so at the end?")
                q += " Answer success." if pol == "s" else " Answer failure."
                msgs = [{"role": "system", "content": "You judge household episodes."},
                        {"role": "user", "content": f"Room: a kitchen. {_LINE[a]} {steps} Question: {q}"}]
                out.append({"pass_id": f"{traj_hash[:16]}|{pres}|{a}|t{t}|{pol}", "traj_hash": traj_hash,
                            "pres": pres, "arm": a, "template": t, "pol": pol, "messages": msgs,
                            "share_key": (traj_hash, pres, a)})
    return out


def traj_hashes(n: int, salt: str = "t") -> list[str]:
    return [hashlib.sha256(f"{salt}{i}".encode()).hexdigest() for i in range(n)]
