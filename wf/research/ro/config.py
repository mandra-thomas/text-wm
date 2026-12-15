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
PLANS = {
    "minimal": {"models": ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct"), "n_eval": 200},
    "preferred": {"models": ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b"),
                  "n_eval": 300},
    "expanded": {"models": ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b",
                            "qwen3.8-27b", "gemma4-31b-it"), "n_eval": 300},
}
SMOKE_MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct")
SMOKE_N = 4                 # smoke trajectories per model (neutral line, three modes)
SMOKE_BATCH_CHECK = 8       # prompts generated again one at a time (batch-invariance check, descriptive)

# Competence gate (§7.1): practice partition, neutral line only, computed before any evaluation prompt is rendered.
GATE = {
    "readable_tf_min": 0.90,         # G1: share of teacher-forced generations that parse (not "other" or "empty")
    "auc_min": 0.75,                 # G2: teacher-forced L separates true successes from failures at critical steps
    "auc_min_each_class": 8,         #     with at least this many of each
    "outcome_bacc_min": 0.70,        # G3: balanced accuracy of the generated reply's worked/not-worked claim (TF)
    "readable_ar_late_min": 0.80,    # G4: autoregressive generations at steps 5-8 that parse
}
# Parser certification (§5.3): agreement of the parser with labels on an arm-blind sample.
CERT = {"n_sample": 200, "field_min": 0.95, "objects_min": 0.90,
        "fields": ("kind", "picked", "carrying", "front", "n_objects", "completion")}

# Readings (§8): margins on each primary's own scale (P1, P2: standardized d_z, mean over SD of the per-trajectory
# contrast; P3: difference of proportions); Holm over the three primaries within a model.
MARGIN = {"P1": 0.20, "P2": 0.20, "P3": 0.03}
SCALE = {"P1": "dz", "P2": "dz", "P3": "raw"}
ALPHA = 0.05
N_BOOT = 10000
N_FLIP = 20000
SEED = 20261215
