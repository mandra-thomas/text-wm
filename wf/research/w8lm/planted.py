"""W8LM planted scorers (CPU): exact probabilities with known biases and noise, scored through the same prompts as a
language model. Used by the tests (positive and negative controls) and by the analysis's per-model null of
*legitimate use* (design section 6.3): a predictor exact under its own prompt's task line, with no bias, plus noise of
the model's measured size.
"""
from __future__ import annotations

import hashlib

import numpy as np

from wf.research.w8 import planner as PL
from wf.research.w8lm import prompts as PR


class Planted:
    """Exact interventional log-odds under the prompt's own task line (clipped to 2%..98%, W8's base_logodds), plus a
    known excess on goal takes when the task line names the goal ('uniform': every goal take; 'settled': only takes
    whose exact probability is 0), plus prompt-seeded Gaussian noise (so the two conditions' errors are independent),
    with standard deviation `noise` under the task line and `noise_without` under "explore the house"; optionally an
    error shared by the two prompts (`noise_shared`, seeded on the history and the take only) and an offset on settled
    takes in both conditions (`settled_offset`)."""

    def __init__(self, uniform=0.0, settled=0.0, noise=0.0, noise_without=None, mass=0.9, salt: str = "",
                 noise_shared=0.0, settled_offset=0.0):
        self.uniform, self.settled, self.noise = uniform, settled, noise
        self.noise_without = noise if noise_without is None else noise_without
        self.mass, self.calls, self.salt = mass, 0, salt
        self.noise_shared, self.settled_offset = noise_shared, settled_offset

    def one(self, msgs):
        task, hist, q = PR.parse_user_text(msgs[1]["content"])
        p = float(PL.exact_take_probs("LR9", task, hist, q[1])[q[2] - 1])
        x = float(PL.base_logodds(p, 0.02))
        if p <= 1e-12:
            x += self.settled_offset                  # the model's own level on settled takes, in both conditions
        if self.noise_shared:                         # an error shared by the two prompts: seeded on the state and take
            s = int(hashlib.sha256((self.salt + repr((hist, q))).encode()).hexdigest()[:8], 16)
            x += self.noise_shared * np.random.default_rng(s).standard_normal()
        if task != 2:
            x += self.uniform + (self.settled if p <= 1e-12 else 0.0)
        sd = self.noise if task != 2 else self.noise_without
        if sd:
            s = int(hashlib.sha256((self.salt + repr(msgs)).encode()).hexdigest()[:8], 16)
            x += sd * np.random.default_rng(s).standard_normal()
        return x, self.mass

    def __call__(self, msgs_list):
        self.calls += len(msgs_list)
        return [self.one(m) for m in msgs_list]
