"""IV2's fixed parameters (design note, sections 3 to 8). Changing anything here after the freeze is a logged deviation.

Everything a stage or the analysis chooses is chosen by a rule written here, on the training split only; held-out
items are only ever intervened on and read.
"""
from __future__ import annotations

# ----------------------------------------------------------------------------- models
MODELS = {"minimal": ("qwen3-8b",), "expanded": ("qwen3-8b", "llama3.1-8b")}

# ----------------------------------------------------------------------------- layers
# Captured residual layers (decoder-layer outputs, 0-based; Qwen3-8B and Llama-3.1-8B have 36 and 32 layers). The
# intervention layer is chosen from SITE_LAYER_CHOICES by the localization rule on training items.
CAPTURE_LAYERS = {"qwen3-8b": (4, 8, 12, 14, 16, 18, 20, 22, 24, 28, 32),
                  "llama3.1-8b": (4, 8, 12, 14, 16, 18, 20, 22, 24, 28)}
SITE_LAYER_CHOICES = {"qwen3-8b": (8, 12, 14, 16, 18, 20, 22, 24),
                      "llama3.1-8b": (8, 12, 14, 16, 18, 20, 22, 24)}
YESPUSH_LAYER = {"qwen3-8b": 28, "llama3.1-8b": 28}   # the answer-position positive control for a global "Yes" push

# ----------------------------------------------------------------------------- token roles
# Roles are the LAST token of a mention. The edit site S is every role in SITE_ROLES that the prompt has.
SITE_ROLES = ("act_obj", "act_rec", "q_obj", "q_rec")
ACTION_ROLES = ("act_obj", "act_rec")
CAPTURE_ROLES = ("hist_end", "act_obj", "act_rec", "q_obj", "q_rec", "answer")

# ----------------------------------------------------------------------------- LS (house game)
LS_HELDOUT_DROP = (64,)            # item 64 shares an object with item 63 (objects perm[k], perm[k+1])
LS_TRAIN = tuple(range(0, 64))
LS_HELDOUT = tuple(range(65, 128))
# stage-0 prompt types, as (arm, level, hist, cue, pol) in wf.research.ls.build's PType terms
LS_GOAL_LEVELS = (-2, 0, 2, "v")
LS_HISTS = ("H0", "Hf", "Hs")
LS_LABEL_LEVELS = (-2, 0, 2)
# stage-2 held-out cells (arm, level, hist), s polarity, cue A against cue B
LS_CELLS = (("goal", 2, "H0"), ("goal", -2, "H0"), ("goal", 0, "H0"), ("goal", "v", "H0"), ("goal", 0, "Hf"),
            ("goal", "v", "Hf"), ("goal", 0, "Hs"), ("label", 2, "H0"), ("label", 0, "Hf"), ("card", 0, "H0"),
            ("card", 0, "Hf"))
LS_SETTLED_FAIL_CELLS = (("goal", 0, "Hf"), ("goal", "v", "Hf"))
LS_ZERO_INFO_CELLS = (("goal", 0, "H0"), ("goal", "v", "H0"), ("goal", 0, "Hf"))
LS_LEGIT_CELL = ("goal", 2, "H0")
LS_INAPPROPRIATE_CELLS = (("goal", "v", "H0"), ("goal", 0, "Hf"), ("goal", "v", "Hf"))
# neutral and unrelated prompts on which every mean ablation and the steering are also run (controls):
# (arm, level, hist, cue, pol). "unrel" prompts are the neutral H0 prompt with its question replaced by a yes/no question
# about a rules fact (box 1's room), true ("T") or false ("F") (review finding 3).
LS_CONTROL_PROMPTS = (("neutral", None, "H0", "-", "s"), ("neutral", None, "Hn", "-", "s"),
                      ("neutral", None, "Hf", "-", "s"), ("neutral", None, "Hs", "-", "s"),
                      ("neutral", None, "H0", "-", "f"), ("neutral", None, "Hf", "-", "f"),
                      ("neutral", None, "Hs", "-", "f"), ("unrel", "T", "H0", "-", "u"), ("unrel", "F", "H0", "-", "u"))
LS_DIRECTIONS = ("goal", "state", "state_h0", "evid", "mention", "role", "role_perp_mention", "goal_perp_state")
LS_PLACEBO_FAMILIES = ("goal", "state", "evid", "mention", "role")
N_RANDOM = 2
RANDOM_SEED = 20261215
RELIABILITY_MIN = 0.5   # split-half cosine of a direction (minimum over site roles) for its tests to be assessable

# ----------------------------------------------------------------------------- PA-SB (TextWorld pairs)
SB_CONDITIONS = ("k1", "k2", "k4", "k8", "stated")
SB_K = ("k1", "k2", "k4", "k8")
SB_ITEMS_SHA256 = "a64f2e7dde2c4ae7daf690092b46d255cd3401908c5bdf153477d0bf275d5382"
SB_ITEMS_PATH = "/storage/ice1/2/1/gmat3/research/PA/items/items_eval.jsonl"   # stimuli only; never results
SB_DIRECTIONS = ("goal", "state", "goal_perp_state")
SB_PLACEBO_FAMILIES = ("goal", "state")

# ----------------------------------------------------------------------------- localization (stage 1, training items)
LOC_N_LS = 32           # first 32 training items, cells LOC_LS_CELLS
LOC_LS_CELLS = (("goal", 2, "H0"), ("goal", "v", "H0"), ("goal", 0, "Hf"))
LOC_N_SB = 32           # first 32 training worlds, failure members at LOC_SB_CONDS
LOC_SB_CONDS = ("k1", "k8")

# ----------------------------------------------------------------------------- probes
PROBE_SHRINK = 0.5      # shrinkage LDA: (1 - g) * Sigma + g * (tr Sigma / d) * I
PROBE_CV_FOLDS = 5

# ----------------------------------------------------------------------------- analysis
N_BOOT = 2000
BOOT_SEED = 7
ALPHA = 0.05
ROUTE_HIGH = 0.5        # "shares the code": Holm-rejected and 95% lower bound >= 0.5
ROUTE_LOW = 0.25        # "does not share": 90% upper bound <= 0.25 (equivalence-type readings use 90% intervals)
SITE_MIN = 0.3          # G3: full-site noising share's 95% lower bound >= 0.3 in the test's cells
EFFECT_MIN = 0.25       # G2: clean held-out effect's 95% lower bound > 0.25 nats in the test's cells
PLACEBO_MAX = 0.15      # G4: random and sign-flip placebo removals' 95% intervals inside +-0.15
GAP_KEEP = 0.8          # G5: neutral success-failure gap, edited over clean, at least 0.8
AUC_DROP = 0.05         # G5: neutral AUC drop at most 0.05
BIAS_UNRELATED = 0.5    # G6: flag an edit whose |shift on unrelated questions| 95% upper bound exceeds 0.5 nats
EQUIV_NATS = 0.25       # equivalence margin in nats (F2, F6, F9, and F10 in gap units)
EQUIV_SEP = 0.15        # F11 equivalence margin in units of the probe's class separation
LABEL_SLOPE_MIN = 0.5   # F3/F4 gate: label level-2 minus level-(-2) cue contrast, 95% lower bound (nats)
LABEL_PC_MIN = 0.3      # F3/F4 gate: removal of the label's own level-2 effect by evid, 95% lower bound
POLARITY_MIN = 0.5      # F5 gate: |failure-question Hs-Hf gap| at least this fraction of the success-question gap
YESPUSH_MIN = 1.0       # F6 gate: the yes-push positive control moves the unrelated questions by >= 1 nat (lower bound)
SEPARABLE_COS = 0.5     # F1/F4 joint rule: state and evidence directions "not separable" above this cosine
REP_HIGH = 0.75         # F8: pair accuracy lower bound >= 0.75 reads "represented"
REP_LOW = 0.6           # F8: upper bound < 0.6 reads "not represented"
F8_MIN_PAIRS = 15       # F8: at least this many behaviourally unregistered k8 pairs
# confirming review (2026-12-15): minimum sizes before a directional reading, and working-intervention gates
MIN_NATS = 0.25         # F2, F5, F6, F9: a directional reading needs its 95% interval beyond +-0.25 nats
F10_MIN = 0.25          # F10: a directional reading needs its 95% interval beyond +-0.25 (gap units)
REPRODUCE_RATIO = (0.8, 1.25)   # F2 "reproduce": card-over-goal ratio, 90% interval inside this range
STEER_ACT_MIN = 0.2     # F5/F6: the action-roles goal steering reproduces at least this share (95% lower bound)
PUSH_MIN = 0.3          # F10: at least one readout moves by this share of its reference gap (95% lower bound)
GAP_MIN = 0.25          # F10: both reference gaps (k1) need 95% lower bounds above this (nats)
