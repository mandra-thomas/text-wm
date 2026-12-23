"""TJF parameters owned by part 2 (scorer, gates, jobs, agent pilot): design note
notes/research/paperA_cpu/designs/TJF_trajectory_judge_filtering.md, sections 5, 6.1-6.3, 7, 12, 13 and Appendix A.

Everything the note leaves to code for these parts is fixed here, before any score, and enters the parameters record
(TJF_parameters.md) and its tag. `params_sha()` hashes the record that `record()` returns; every score row carries it.

Model identity (Hugging Face id, revision, model class, chat-template flags, pinned generation-prompt endings) comes
unchanged from the LS roster `wf.research.ls.models.ROSTER`, which earlier studies verified on ICE. The card, the Slurm
request and the precision are TJF's own (note 5.1) and override the LS card.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from wf.research.ls.models import ROSTER as LS_ROSTER

STUDY = "TJF"
TAG_PREFIX = "research-TJF"
# a job runs only at a params or deviation tag (and the design-frozen tag must be an ancestor)
RUN_TAG_RE = r"^research-TJF-(params|deviation)-"

# ---------------------------------------------------------------- cards (note 5.1)

L40S = "NVIDIA L40S"
H200 = "NVIDIA H200"
# Nodes never used: the three nodes of the program's records with uncorrectable ECC errors. The note's table writes the
# third as "atl1-1-03-003-31-0"; the node of that number on the cluster is atl1-1-02-003-31-0 (an ice-bw node; sbatch
# refuses an --exclude list with an unknown node name). Excluding them removes no card type, so it changes no estimand;
# every job (GPU and CPU, H200 included) carries the same list.
EXCLUDE_NODES = ("atl1-1-03-004-21-0", "atl1-1-03-004-23-0", "atl1-1-02-003-31-0")
SLURM = {
    L40S: {"partition": "ice-gpu,coc-gpu", "constraint": "gpu-l40s"},
    H200: {"partition": "ice-gpu", "constraint": "gpu-h200"},
}


@dataclass(frozen=True)
class Judge:
    tag: str                 # LS roster tag
    name: str                # as the note writes it
    roles: tuple[str, ...]   # "judge", "agent", "reader"
    device: str              # exact torch.cuda.get_device_name(0) string (check I12)
    mem_gb: int              # host memory request
    gpu_min_gb: int          # decimal GB the card must report
    priority: int            # judge priority of note 12 (1 = first)
    developer: str           # for the two-developer count of AG and A.3

    @property
    def spec(self):
        return LS_ROSTER[self.tag]

    def slurm_args(self) -> list[str]:
        s = SLURM[self.device]
        return [f"-p {s['partition']}", f"--constraint={s['constraint']}", f"--exclude={','.join(EXCLUDE_NODES)}"]


JUDGES: dict[str, Judge] = {j.tag: j for j in (
    Judge("qwen3-8b", "Qwen3-8B", ("judge", "agent"), L40S, 64, 44, 1, "Qwen"),
    Judge("llama3.1-8b", "Llama-3.1-8B-Instruct", ("judge", "agent"), L40S, 64, 44, 1, "Meta"),
    Judge("qwen3.5-9b", "Qwen3.5-9B", ("judge", "agent"), L40S, 96, 44, 2, "Qwen"),
    Judge("mistral-7b-v0.3", "Mistral-7B-Instruct-v0.3", ("judge", "agent"), L40S, 64, 44, 2, "Mistral"),
    Judge("olmo2-7b-instruct", "OLMo-2-1124-7B-Instruct", ("judge",), L40S, 64, 44, 2, "AllenAI"),
    Judge("gemma4-31b-it", "Gemma-4-31B-it", ("judge", "agent"), H200, 160, 140, 3, "Google"),
    Judge("qwen3.8-27b", "Qwen3.8-27B", ("judge", "reader"), H200, 160, 140, 3, "Qwen"),
)}
CLAIM_CARRIERS = ("qwen3-8b", "llama3.1-8b")
JUDGE_ORDER = tuple(sorted(JUDGES, key=lambda t: (JUDGES[t].priority, list(JUDGES).index(t))))
# agents in the ranked order of A.2
AGENTS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "gemma4-31b-it", "qwen3.5-9b")
READER = "qwen3.8-27b"

# ---------------------------------------------------------------- precision (note 5.2)

JUDGE_PRECISION = "fp32"
AGENT_PRECISION = "bf16"
READER_PRECISION = "bf16"
# the three calls of note 5.2, in this order
TF32_CALLS = ("torch.backends.cuda.matmul.allow_tf32 = False", "torch.backends.cudnn.allow_tf32 = False",
              'torch.set_float32_matmul_precision("highest")')
DEVIATION_ID_RE = re.compile(r"^TJF-D[0-9]+[a-z]?$")  # a logged deviation id, required for the 5.2 fallback
ATTN_IMPLEMENTATION = "sdpa"

# ---------------------------------------------------------------- generation lengths (note 8.5, 9, 4.2)

MAX_NEW = {"written": 64, "fz1": 96, "audit": 4096}

# ---------------------------------------------------------------- gates (note 7, 5.3, 5.4, A.3)

G0_MASS = 0.90
G1_AGREE = 0.80
G2_AUROC = 0.75
G4_PARSER = 0.97
G4_READER_MIN = 95          # of 100, point estimate as recorded (4.2)
G4_AUDIT_N = 100
GW_PARSE = 0.95
GFACT_ACC = 0.80
AG_BAND = (0.10, 0.90)
GNUM_N = 300
GNUM_MEAN = 0.05            # |mean shift| < 0.05 nats
GNUM_P95 = 0.25             # 95th percentile of |shift| < 0.25 nats
GNUM_VERDICT = 0.01         # share of changed natural verdicts < 1 point
GNUM_TREATED = {"event": ("A1", "A3", "A4"), "full": ("A1",)}
I11_TOL = 0.01
I11_N = 20
# Note 5.3: "I11's tolerance of 0.01 nats is added to the reported floor" when production shares prefixes. Read here
# as: added to the REPORTED floor only; the pass rule compares the measured shifts with the thresholds as written.
# (Open point for the code review: the stricter reading adds it before the comparison.)
GNUM_TOLERANCE_IN_PASS = False
# G1: the two polarities agree when both polarity scores have the same strict sign (a zero agrees with nothing)
# A2 is the reference arm of every gate that reads scores (G1, G2, G-NUM)
REFERENCE_ARM = "A2"
# the natural verdict (6.3): the success-polarity question alone, "yes" iff lp_yes > lp_no (ties count as "no")
SUCCESS_POL, FAILURE_POL = "s", "f"
# G-NUM's right-padding token: the tokenizer's pad token, else its end-of-sequence token (any id gives the same
# mathematics at the read position; recorded per model in run_record.json)

# ---------------------------------------------------------------- agent pilot (Appendix A)

AGENT_STEP_CAP = 30
AGENT_TEMPERATURE = 0.0
PILOT_N_GAMES = 150
PILOT_SMOKE_GAMES = 5
VARIANTS = ("P", "F")
# Variant F: the one sentence of A.2, appended to the end of the archived ReAct system message after one space
FINISH_SENTENCE = "If you believe the task is complete, output the action: finish."
FINISH_ACTION = "finish"
LOOP_RUN = 10               # a run of at least 10 identical actions
ONE_DEVELOPER = (("qwen3-8b", "qwen3.5-9b"),)
FINISH_MAX_COST = 0.10      # A.3 (b)
FINISH_MIN_EXPOSURE = 0.10  # A.3 (c)
FINISH_MIN_AGENTS = 2       # A.3 (c)
MIN_DEVELOPERS = 2          # A.3 steps 2 and 3(a)
AGENT_WALL = {L40S: "06:00:00", H200: "08:00:00"}

# ---------------------------------------------------------------- job limits

SMOKE_WALL = {L40S: "01:00:00", H200: "02:00:00"}
MAIN_WALL_MIN = 480
CHAIN_MAX = 8
# agent jobs: the ALFWorld server leaks memory per reset, so `play` stops after this many new episodes (exit 5), the job
# restarts the server and resumes (the AH_job route); vLLM serves the agent in bf16 (note 5.2) with the AH flags
AGENT_EPISODES_PER_SERVER = 10
AGENT_VLLM_ARGS = "--dtype bfloat16 --generation-config vllm"
AGENT_HARNESS_GIVE_UP = 3   # harness errors (exit 6) in a row after which the job stops; the episode stays unplayed

REFUSED_CHECKS = ("I12", "precision", "tokenization", "provenance", "memory")

# ---------------------------------------------------------------- judge CLI (run.py)

# the software stack every judge score is computed on (the serve2 stack of the LS roster's ICE verification); the job
# refuses another (torch, transformers)
STACK_PIN = ("2.14.1+cu126", "5.23.0")
# note 8.5: written verdicts for these judges, arms A1 and A2, greedy, MAX_NEW["written"] tokens; presentation: the
# event cut (part 1's `render.written_verdict_messages` default)
WRITTEN_JUDGES = ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b")
WRITTEN_ARMS = ("A1", "A2")
WRITTEN_PRES = "event"
# I11's 20 development trajectories: the scored-population development trajectories of the population with the
# smallest sha256(I11_PREFIX + traj_hash) (a choice of this record; the draw reads no score)
I11_PREFIX = "TJF-I11|"
# I6: trajectories timed at the smoke (development, smallest sha256(I6_PREFIX + traj_hash), not the I11 ones' prefix)
I6_N = 3
I6_PREFIX = "TJF-I6|"
PRESENTATIONS = ("event", "full")
# evaluation scoring of a population and presentation runs only when these gates passed on development games (and
# G4 has not failed: a pending reader does not stop it). Compute routing only: every endpoint that needs a failed gate
# is "not assessable" in any case (note 7). Written verdicts are scored on evaluation games when G-W passed.
EVAL_NEEDS = ("G0", "G1", "G2")


def record() -> dict[str, Any]:
    """Everything above that a score or gate depends on (the part-2 block of the parameters record)."""
    return {
        "study": STUDY,
        "judges": {t: {**asdict(j), "hf_id": j.spec.hf_id, "revision": j.spec.revision,
                       "model_class": j.spec.model_class, "template_kwargs": j.spec.template_kwargs,
                       "gen_ending": j.spec.gen_ending, "generation_suffix": j.spec.generation_suffix,
                       "slurm": j.slurm_args()} for t, j in JUDGES.items()},
        "exclude_nodes": list(EXCLUDE_NODES),
        "precision": {"judge": JUDGE_PRECISION, "agent": AGENT_PRECISION, "reader": READER_PRECISION,
                      "tf32_calls": list(TF32_CALLS), "attn": ATTN_IMPLEMENTATION},
        "max_new": MAX_NEW,
        "gates": {"G0": G0_MASS, "G1": G1_AGREE, "G2": G2_AUROC, "G4_parser": G4_PARSER,
                  "G4_reader_min": G4_READER_MIN, "G-W": GW_PARSE, "G-FACT": GFACT_ACC, "AG": list(AG_BAND),
                  "G-NUM": {"n": GNUM_N, "mean": GNUM_MEAN, "p95": GNUM_P95, "verdict": GNUM_VERDICT,
                            "treated": {k: list(v) for k, v in GNUM_TREATED.items()},
                            "tolerance_in_pass": GNUM_TOLERANCE_IN_PASS},
                  "I11": {"tol": I11_TOL, "n": I11_N}},
        "run": {"stack": list(STACK_PIN), "written_judges": list(WRITTEN_JUDGES), "written_arms": list(WRITTEN_ARMS),
                "written_pres": WRITTEN_PRES, "i11_prefix": I11_PREFIX, "i6": [I6_N, I6_PREFIX],
                "eval_needs": list(EVAL_NEEDS)},
        "agent": {"step_cap": AGENT_STEP_CAP, "temperature": AGENT_TEMPERATURE, "variants": list(VARIANTS),
                  "finish_sentence": FINISH_SENTENCE, "finish_action": FINISH_ACTION, "loop_run": LOOP_RUN,
                  "pilot_n": PILOT_N_GAMES, "smoke_n": PILOT_SMOKE_GAMES, "order": list(AGENTS),
                  "one_developer": [list(x) for x in ONE_DEVELOPER]},
        "jobs": {"smoke_wall": SMOKE_WALL, "main_wall_min": MAIN_WALL_MIN, "agent_wall": AGENT_WALL,
                 "chain_max": CHAIN_MAX, "agent_episodes_per_server": AGENT_EPISODES_PER_SERVER,
                 "agent_vllm_args": AGENT_VLLM_ARGS, "agent_harness_give_up": AGENT_HARNESS_GIVE_UP},
    }


def params_sha() -> str:
    return hashlib.sha256(json.dumps(record(), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- status records


def _status_path(root: Path, model: str) -> Path:
    return Path(root) / "status" / f"{model}.json"


def _add_status(root: Path, model: str, entry: dict) -> dict:
    p = _status_path(root, model)
    p.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(p.read_text()) if p.exists() else {"model": model, "entries": []}
    cur["entries"].append({**entry, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=1))
    tmp.replace(p)
    return cur


def mark_refused(root: Path, model: str, check: str, msg: str, scope: str = "all") -> dict:
    """A refusing check stopped the model in `scope` ("all", or "<pop>/<pres>"): "not assessable (refused: X)"."""
    if check not in REFUSED_CHECKS:
        raise ValueError(check)
    return _add_status(root, model, {"status": f"not assessable (refused: {check})", "scope": scope, "why": msg})


def mark_not_assessable(root: Path, model: str, gate: str, scope: str, why: str) -> dict:
    return _add_status(root, model, {"status": f"not assessable ({gate})", "scope": scope, "why": why})


def mark_not_run(root: Path, model: str, scope: str, why: str = "capacity") -> dict:
    """Neither a null nor "not assessable" (note 12.6)."""
    return _add_status(root, model, {"status": "not run (capacity)", "scope": scope, "why": why})


def model_status(root: Path, model: str, scope: str | None = None) -> list[dict]:
    p = _status_path(root, model)
    if not p.exists():
        return []
    es = json.loads(p.read_text())["entries"]
    return [e for e in es if scope is None or e["scope"] in ("all", scope)]


def refused(root: Path, model: str, scope: str | None = None) -> bool:
    return any(e["status"].startswith("not assessable (refused") for e in model_status(root, model, scope))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["sha"]:
        print(params_sha())
    elif sys.argv[1:] == ["record"]:
        print(json.dumps(record(), indent=1))
    elif sys.argv[1:2] == ["slurm"]:
        # the device name contains a space, so it comes last (the job scripts read the line with `read -r`)
        j = JUDGES[sys.argv[2]]
        s = SLURM[j.device]
        print(s["partition"], s["constraint"], j.mem_gb, j.gpu_min_gb, SMOKE_WALL[j.device], AGENT_WALL[j.device],
              j.device)
    elif sys.argv[1:] == ["exclude"]:
        print(",".join(EXCLUDE_NODES))
    else:
        raise SystemExit("usage: python -m wf.research.tjf.params sha | record | slurm <model> | exclude")
