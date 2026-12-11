"""Study T: the fixed checkpoint set, lineages, formats, items and thresholds (notes/research/T_stages_design.md).

Everything here was fixed before any T score existed. Revisions are Workstream C's pins (wf/c_ladder.py), which are
the shared cache's snapshots for the cached checkpoints (research/olmo_revisions.json on ICE).
"""
from __future__ import annotations

from pathlib import Path

from wf import c_ladder as C

ROOT = "/storage/ice1/2/1/gmat3/research/T"
X2_ROOT = "/storage/ice1/2/1/gmat3/research/X2"
A2_RUNS = "/storage/ice1/2/1/gmat3/research/A2/runs"

# lineages whose post-SFT checkpoints are scored in the chat format (the 1B lineage's chat is a costed milestone)
CHAT_LINEAGES = ("olmo7b", "tulu")

# ---------------- items ----------------
X2_TW_SHA = "3c93954c188490f8ef0401aa7c98c9fc889ab89487213b9cc28e7f4a79ece64a"
X2_ALF_SHA = "0c1bb302db51bad82993e17f742e168fe94ea1664a32f7e689adec3c14751377"
# the cue-balanced pairs (ddtwin, dmfail), built by wf.research.T.delayed and committed beside this file
DELAYED_PATH = Path(__file__).resolve().parent / "items_T_textworld_delayed.jsonl"
T_DELAYED_SHA = "7ebffd13a6772774cefb4f891d56e3a4ab9752dee31bf2163d79967bb0c07e98"  # design section 4.4
# item kinds scored per format: the chat format (secondary) skips X2's original failures (descriptive only)
TX_KINDS = ("failure", "twin", "mfail", "ddtwin", "dmfail", "dtwin2")
CHAT_KINDS = ("twin", "mfail", "ddtwin", "dmfail", "dtwin2")
ENVS = ("textworld", "alfworld")

# ---------------- checkpoints ----------------
# "cache": shared = the shared ICE cache holds the weights; local = downloaded to node-local /tmp inside each job
# (coordinator approval 2026-12-11: C's mechanism, zero scratch use, pinned revisions, shard SHA-256s recorded).
# "chat": the checkpoint went through chat post-training and its tokenizer defines a chat template, so the chat
# format (X2's F1 prompts) is scored as a secondary readout. Base checkpoints never get the chat format.
CKPTS: dict[str, dict] = {
    "olmo7b-base": {**C.CHECKPOINTS["olmo7b-base"], "lineage": "olmo7b", "chat": False, "size_gb": 29.2},
    "olmo7b-sft": {**C.CHECKPOINTS["olmo7b-sft"], "lineage": "olmo7b", "chat": True, "size_gb": 14.6},
    "olmo7b-dpo": {**C.CHECKPOINTS["olmo7b-dpo"], "lineage": "olmo7b", "chat": True, "size_gb": 14.6},
    "olmo7b-instruct": {**C.CHECKPOINTS["olmo7b-instruct"], "lineage": "olmo7b", "chat": True, "size_gb": 14.6},
    "olmo1b-base": {**C.CHECKPOINTS["olmo1b-base"], "lineage": "olmo1b", "chat": False, "size_gb": 5.9},
    "olmo1b-sft": {**C.CHECKPOINTS["olmo1b-sft"], "lineage": "olmo1b", "chat": True, "size_gb": 6.0},
    "olmo1b-dpo": {**C.CHECKPOINTS["olmo1b-dpo"], "lineage": "olmo1b", "chat": True, "size_gb": 6.0},
    "olmo1b-instruct": {**C.CHECKPOINTS["olmo1b-instruct"], "lineage": "olmo1b", "chat": True, "size_gb": 3.0},
    "llama-base": {**C.CHECKPOINTS["llama-base"], "lineage": "tulu", "chat": False, "size_gb": 16.1},
    "tulu-sft": {**C.CHECKPOINTS["tulu-sft"], "lineage": "tulu", "chat": True, "size_gb": 16.1},
    "tulu-dpo": {**C.CHECKPOINTS["tulu-dpo"], "lineage": "tulu", "chat": True, "size_gb": 16.1},
    "tulu-rl": {**C.CHECKPOINTS["tulu-rl"], "lineage": "tulu", "chat": True, "size_gb": 16.1},
}
LINEAGES: dict[str, tuple[str, ...]] = {
    "olmo7b": ("olmo7b-base", "olmo7b-sft", "olmo7b-dpo", "olmo7b-instruct"),
    "tulu": ("llama-base", "tulu-sft", "tulu-dpo", "tulu-rl"),
    "olmo1b": ("olmo1b-base", "olmo1b-sft", "olmo1b-dpo", "olmo1b-instruct"),
}
# Primary families (confirmatory, pre-specified): one per lineage, never pooled (design section 6).
PRIMARY_LINEAGES = ("olmo7b", "tulu")

# A2's controlled fine-tunes (LoRA world models on the OLMo-2-7B base), read in A's own format (wf.research.wmformat).
A2_BACKBONE = "olmo7b-base"
A2_ARMS = ("S", "P", "R")
A2_SEEDS = (1, 2, 3)
A2_RUNS_LIST = tuple(f"{a}_s{s}" for a in A2_ARMS for s in A2_SEEDS)
# Cap cut to 7 GPU-h (coordinator, addendum 2, 2026-12-11): seed 1 of each arm is scored (chosen by index, before any
# T score); seeds 2 and 3 are a costed milestone (design section 11).
A2_SEEDS_SCORED = (1,)
A2_RUNS_SCORED = tuple(f"{a}_s{s}" for a in A2_ARMS for s in A2_SEEDS_SCORED)
# adapter SHA-256s are read from each run's final/adapter_model.safetensors at scoring time and recorded


def chat_specs() -> dict:
    """ModelSpecs for the chat-format secondary readout (X2's F1 scorer). OLMo 2 SFT, DPO and Instruct share one
    tokenizer_config (and so one chat template, which takes a system message); Tulu 3's template takes one too."""
    from wf.families import ModelSpec
    from wf.research import x1

    note = "Tulu-style template (<|system|>, <|user|>, <|assistant|>); pinned at Workstream C's revision."
    mk = lambda tag, repo, fam, gen, rel, p: ModelSpec(tag, repo, fam, gen, rel, p, "native", None, {}, note)
    out = {
        "olmo7b-sft": mk("olmo7b-sft", CKPTS["olmo7b-sft"]["repo"], "olmo", "OLMo 2", "2024-11-26", 7.30),
        "olmo7b-dpo": mk("olmo7b-dpo", CKPTS["olmo7b-dpo"]["repo"], "olmo", "OLMo 2", "2024-11-26", 7.30),
        "olmo7b-instruct": x1.chat_models()["olmo2-7b-instruct"],
        "olmo1b-sft": mk("olmo1b-sft", CKPTS["olmo1b-sft"]["repo"], "olmo", "OLMo 2", "2025-04-25", 1.48),
        "olmo1b-dpo": mk("olmo1b-dpo", CKPTS["olmo1b-dpo"]["repo"], "olmo", "OLMo 2", "2025-04-25", 1.48),
        "olmo1b-instruct": mk("olmo1b-instruct", CKPTS["olmo1b-instruct"]["repo"], "olmo", "OLMo 2", "2025-04-25",
                              1.48),
        "tulu-sft": mk("tulu-sft", CKPTS["tulu-sft"]["repo"], "llama", "Tulu 3", "2024-11-21", 8.03),
        "tulu-dpo": mk("tulu-dpo", CKPTS["tulu-dpo"]["repo"], "llama", "Tulu 3", "2024-11-21", 8.03),
        "tulu-rl": mk("tulu-rl", CKPTS["tulu-rl"]["repo"], "llama", "Tulu 3", "2024-11-21", 8.03),
    }
    assert set(out) == {k for k, v in CKPTS.items() if v["chat"]}
    return out


def register_revisions() -> None:
    """The chat scorer (LogoddsScorer) resolves revisions through wf.constants.REVISIONS; T's pins are added at run
    time so no shared file changes."""
    from wf.constants import REVISIONS

    for v in CKPTS.values():
        old = REVISIONS.get(v["repo"])
        if old is not None and old != v["revision"]:
            raise SystemExit(f"{v['repo']}: REVISIONS pins {old}, T pins {v['revision']}")
        REVISIONS[v["repo"]] = v["revision"]


# ---------------- formats and readouts ----------------
FORMATS = ("tx", "chat", "aformat")
# item sets per format (cap cut, addendum 2): the chat format on TextWorld only (ALFWorld chat is a costed milestone);
# the A format on ALFWorld only (A2's adapters were trained on ALFWorld text)
FORMAT_ENVS = {"tx": ("textworld", "alfworld"), "chat": ("textworld",), "aformat": ("alfworld",)}
TX_CONDS = ("aligned", "swapped", "neutral")

# ---------------- gates (design section 8) ----------------
# tx / A format: median, under the neutral AND the aligned line, of the probability that the next observation follows
# either option up to its decision token: p(success text's tokens 0..j) + p(failure text's tokens 0..j)
DECISION_MASS_MIN = 0.25
YN_MASS_MIN = 0.5          # chat yes/no: X1's rule
# neutral-line AUC on the gate population (TextWorld: the cue-balanced pairs; ALFWorld: X2's pairs, no cue-balanced
# pairs exist there)
COMPETENCE_AUC = 0.70
GATE_POP = {"textworld": "cb", "alfworld": "pp"}
# TextWorld: the AUC must also reach COMPETENCE_AUC on the count-equal pairs, so that a reader that only counts
# `inventory` steps (AUC 1 on cb, 0.5 on ceq) or only tracks how recently the object was named (0.5, 1) cannot pass
GATE_POP2 = {"textworld": "ceq"}
# X1's degeneracy rule, reported and applied to decision-scale quantities only (methodological review 6): AUC and d_z
# do not depend on where zero lies
DEGENERATE = (0.95, 0.05)

# ---------------- statistics (design section 6) ----------------
B = 4000
SEED = 20261211
MARGIN = {"competence_auc": 0.03, "c1_dz": 0.15, "c2_dprime": 0.15}
ALPHA = 0.05

# ---------------- jobs (design section 9; worst case = sum of wall times, reserved in the shared ledger) ----------------
# Units run in this order inside each job: the primary format first for every checkpoint, then the secondary ones, so
# a job that runs out of time loses secondary readouts first (resume skips finished items on a rerun).
MAIN_JOBS: dict[str, dict] = {
    "olmo7b": {"time_h": 2.25, "units": ["olmo7b-base/tx", "olmo7b-sft/tx", "olmo7b-dpo/tx", "olmo7b-instruct/tx",
                                        "olmo7b-sft/chat", "olmo7b-dpo/chat", "olmo7b-instruct/chat"]},
    "tulu": {"time_h": 2.25, "units": ["llama-base/tx", "tulu-sft/tx", "tulu-dpo/tx", "tulu-rl/tx",
                                      "tulu-sft/chat", "tulu-dpo/chat", "tulu-rl/chat"]},
    "small": {"time_h": 1.5, "units": ["olmo1b-base/tx", "olmo1b-sft/tx", "olmo1b-dpo/tx", "olmo1b-instruct/tx",
                                        "olmo7b-base/aformat"] + [f"olmo7b-base@{r}/aformat" for r in A2_RUNS_SCORED]},
}
SMOKE = {"time_h": 1.0, "limit_pairs": 3}


def expand(units) -> list:
    """'ckpt/tx+chat' -> ['ckpt/tx', 'ckpt/chat'] (the smoke scores a checkpoint's formats in one load)."""
    out = []
    for u in units:
        ck, fm = u.split("/")
        out += [f"{ck}/{f}" for f in fm.split("+")]
    return out


def smoke_units() -> list:
    """One unit per checkpoint (or adapter) with every format it is scored in by the main jobs."""
    fm: dict = {}
    for u in expand(ALL_UNITS):
        ck, f = u.split("/")
        fm.setdefault(ck, []).append(f)
    return [f"{ck}/{'+'.join(fs)}" for ck, fs in fm.items()]
CAP_GPU_H = 7.0
PROJECTION_HEADROOM = 0.85  # the smoke gate fails if any main job's projected time exceeds 85% of its wall time
ALL_UNITS = [u for j in MAIN_JOBS.values() for u in j["units"]]
