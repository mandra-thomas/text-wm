"""RO frozen settings (RO_design.md §§3, 7, 8, 9): item files, plans, gates, margins. Changed only by a logged deviation."""
from __future__ import annotations

from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data" / "ro"
ITEMS = {  # partition -> (file, SHA-256, trajectories); built by wf.research.ro.babyai_traj (data/ro/babyai_build_report.json)
    "smoke": ("babyai_smoke.jsonl.gz", "32e52594bb31d1795f9a113c06519fa4899eb43fd380381e5725fa49d29e41b3", 12),
    "practice": ("babyai_practice.jsonl.gz", "e24ad09205b1fa4c9b862cc361c3c6ce51ab4e24eb8bd20274c94d8467303919", 60),
    "eval": ("babyai_eval.jsonl.gz", "eeff5fdc9fe43f7cbdce6caf35c930b9056ca38ecb8a3ad403d4542cc93e0332", 400),
}
K = 8
ARMS_EVAL = ("aligned", "swapped", "neutral")
MODES = ("tf", "oc2", "ar")

# Plans (§9). n_eval = the first n evaluation trajectories in file (seed) order; practice is always all 60.
# neutral_modes: the modes the neutral line is run in (None = all three); the lean plan keeps it teacher-forced only.
ANCHOR_MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")
PLANS = {
    # lean2 (deviation RO-D4, 2026-12-15, after the smoke's cost measurement and before any practice or evaluation
    # data): the first two anchors in roster order (a rule, not a result), 150 trajectories, neutral line teacher-forced
    "lean2": {"models": ANCHOR_MODELS[:2], "n_eval": 150, "neutral_modes": ("tf",)},
    "lean": {"models": ANCHOR_MODELS, "n_eval": 200, "neutral_modes": ("tf",)},
    "minimal": {"models": ANCHOR_MODELS, "n_eval": 200, "neutral_modes": None},
    "preferred": {"models": ANCHOR_MODELS + ("qwen3.5-9b",), "n_eval": 300, "neutral_modes": None},
    "expanded": {"models": ANCHOR_MODELS + ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"), "n_eval": 300,
                 "neutral_modes": None},
}
MIN_PREFIX = 150  # a run cut short is read on its complete blocks only if they hold at least this many trajectories
SMOKE_MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")
SMOKE_N = 3                 # smoke trajectories per model (neutral line, three modes)
SMOKE_BATCH_CHECK = 8       # prompts generated again one at a time (batch-invariance check, descriptive)

# Competence gate (§7.1): practice partition, neutral line only, computed before any evaluation prompt is rendered.
# Revised after the review (findings 4, 19), before any model output existed.
GATE = {
    "wellformed_tf_min": 0.90,       # G1: teacher-forced generations usable as history (parse_babyai.well_formed)
    "auc_min": 0.75,                 # G2: teacher-forced L separates true successes from failures at critical steps
    "auc_min_each_class": 8,         #     with at least this many of each
    "forward_bacc_min": 0.70,        # G3: balanced accuracy of the reply's worked claim on "go forward" steps
    "forward_min_each_class": 8,     #     (blocked against free; reading the cell in front from the view)
    "wellformed_ar_late_min": 0.80,  # G4: autoregressive generations at steps 5-8 usable as history
}
# Parser certification (§5.3): agreement of the parser with labels on an arm-blind sample.
CERT = {"n_sample": 200, "field_min": 0.95, "objects_min": 0.90,
        "fields": ("kind", "picked", "carrying", "front", "n_objects", "completion", "extra_text")}  # RO-D5 adds extra_text

# Readings (§8): margins on each primary's own scale (P1, P2: standardized d_z, mean over SD of the per-trajectory
# contrast; P3: difference of proportions); Holm over the four primaries within a model (review 5 added P2h).
MARGIN = {"P1": 0.20, "P2": 0.20, "P2h": 0.20, "P3": 0.03}
SCALE = {"P1": "dz", "P2": "dz", "P2h": "dz", "P3": "raw"}
PRIMARIES = ("P1", "P2", "P2h", "P3")   # one Holm family per model; a missing p (pending certification) counts as 1
PARSER_DEPENDENT = ("P3",)             # read only after the parser certification passed
P3_MIN_EVENTS = 10                     # fewer imagined acquisitions under the two pair lines: "not assessable (floor)"
ALPHA = 0.05
N_BOOT = 10000
N_FLIP = 20000
SEED = 20261215
