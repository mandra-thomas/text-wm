"""SIcal training recipes, seeds and run order (SIcal design, sections 3 and 8). Pure Python.

Every recipe is SI2's natural arm (`wf.research.si2.run2` with --arm N: OLMo-2-0425-1B base, LoRA rank 32 on all linear
layers, batch 64, two epochs, warm-up and cosine schedule, SI2's logging mixture, which is SI2c's level L2) with at most
one setting changed:

  R0  SI2's natural arm unchanged: learning rate 0.001, 20,000 episodes, 626 optimizer steps
  RL  the learning rate doubled to 0.002; 20,000 episodes, 626 steps
  RT  twice the training: 40,000 episodes (the first 20,000 are R0's own episodes), 1,250 steps; learning rate 0.001

RT is the candidate recipe whose reliability is judged (the pre-specified primary). R0 and RL are diagnostic arms.
"""
from __future__ import annotations

RECIPES = {
    "R0": {"lr": 1e-3, "n_train": 20000},
    "RL": {"lr": 2e-3, "n_train": 20000},
    "RT": {"lr": 1e-3, "n_train": 40000},
}
WORDS = {
    "R0": "SI2's natural arm unchanged (learning rate 0.001, 20,000 episodes, 626 steps)",
    "RL": "learning rate doubled to 0.002 (20,000 episodes, 626 steps)",
    "RT": "twice the training (40,000 episodes, 1,250 steps; learning rate 0.001)",
}
FIXED = {"epochs": 2, "bs": 64, "lora_r": 32, "max_len": 512, "n_val": 1000, "dtype": "bfloat16"}
CANDIDATE = "RT"
SEEDS = {"RT": (41, 42, 43, 44, 45, 46), "R0": (41, 42, 43, 44), "RL": (41, 42, 43)}
SMOKE_SEED = 941
SMOKE = {"n_train": 300, "n_val": 60, "per_stratum": 5, "equiv_n": 20}
EQUIV_N = 120               # probes of F1 (20 per stratum) re-scored with SI2's own scorer in every full run (ne_U only)
# worker A runs the candidate's six seeds; worker B the diagnostic arms, interleaved so that a time cut loses the
# least: the last run of each list is the one whose loss costs least
ORDER = {"A": [("RT", s) for s in SEEDS["RT"]],
         "B": [("R0", 41), ("RL", 41), ("R0", 42), ("RL", 42), ("R0", 43), ("RL", 43), ("R0", 44)]}
# SI2's logging constants (SI2c level L2); a run refuses to start if the logging policy module differs
L2 = {"CT_SHARE": 0.6, "CHECK_P": 0.5, "PERSIST_P": 0.5, "CT_CHECK_P": 0.5, "EPS": 0.2, "N_STEPS": 6}


def logging_constants() -> dict:
    from wf.research.si2 import logging_policy as LP
    return {k: getattr(LP, k) for k in L2}


def check_logging() -> None:
    cur = logging_constants()
    if cur != L2:
        raise RuntimeError(f"logging policy constants {cur} differ from SI2's {L2}: refused")


DRY_CPU = {"n_train": 16, "n_val": 8, "bs": 8, "dtype": "float32"}     # CPU dry run of the code paths only


def recipe(name: str, smoke: bool = False, dry_cpu: bool = False) -> dict:
    if name not in RECIPES:
        raise ValueError(f"unknown recipe {name}")
    r = {**FIXED, **RECIPES[name], "recipe": name}
    if smoke:
        r.update(n_train=SMOKE["n_train"], n_val=SMOKE["n_val"])
    if dry_cpu:
        if not smoke:
            raise ValueError("the CPU dry run is a smoke run")
        r.update(DRY_CPU, dry_cpu=True)
    return r
