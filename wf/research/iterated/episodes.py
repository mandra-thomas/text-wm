"""Training episodes whose learning targets can differ from the recorded history (W9's selection and state controls).

TrainEpisode extends the frozen house Episode with
  train_from   only steps at or after this index are learning targets; earlier steps are context;
  targets      the reply to learn at each step, when it differs from the reply recorded in the history.
"""
from __future__ import annotations

from dataclasses import dataclass

from wf.research.house import world as W


@dataclass
class TrainEpisode(W.Episode):
    train_from: int = 0
    targets: list | None = None


def training_transitions(ep):
    """Yield (history before the step, action, reply to learn, chooser) for every learning target of an episode."""
    start, targets = getattr(ep, "train_from", 0), getattr(ep, "targets", None)
    hist = []
    for t, st in enumerate(ep.steps):
        if t >= start:
            yield list(hist), st.action, (st.obs if targets is None else targets[t]), st.chooser
        hist.append((st.action, st.obs))
