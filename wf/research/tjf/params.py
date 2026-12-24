"""TJF parameters record, code side: the one definition of every constant of the study. Design note:
notes/research/paperA_cpu/designs/TJF_trajectory_judge_filtering.md; reasons for what the note leaves to code:
notes/research/paperA_cpu/designs/TJF_parameters.md.

Three blocks: scorer, gates, agent pilot and jobs; hashes, prompts and texts of the trajectory builder; margins and
rules of the analysis. Other modules import from here and define no value of their own. `params_sha()` hashes the
record that `record()` returns, which covers all three blocks; every score row carries it. Text quoted from the note is
verbatim; other text is marked "chosen" in the parameters record. Changing anything here after the params tag needs a
logged deviation and a new tag.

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

MAX_NEW = {"written": 64, "fz1": 96, "audit": 4096}     # the only definition of the three lengths

# ---------------------------------------------------------------- gates (note 7, 5.3, 5.4, A.3)

G0_MASS = 0.90
G1_AGREE = 0.80
G2_AUROC = 0.75
G4_PARSER = 0.97
G4_READER_MIN = 95          # of 100, point estimate as recorded (4.2)
GW_PARSE = 0.95
GFACT_ACC = 0.80
AG_BAND = (0.10, 0.90)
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


# ================================================================ trajectory builder: hashes, prompts, texts

# ---- hashes and draws (note 4.1, 4.3, 4.5, 8, 10, App. A)
DEV_PREFIX, DEV_MOD = "TJF-dev|", 5            # note 4.1: int(sha256(prefix+game_id)[:8], 16) % 5 == 0
AUDIT_PREFIX, AUDIT_N = "TJF-audit|", 100      # note 4.2: + population + "|" + traj_hash, 100 smallest
GNUM_PREFIX, GNUM_N = "TJF-gnum|", 300         # note 5.3: + population + "|" + traj_hash, 300 smallest
PILOT_PREFIX = "TJF-pilot|"                    # App. A.1: + game_id, first PILOT_N_GAMES not excluded
T1_PREFIX, T1_MOD = "TJF-T1|", 10              # note 10: int(sha256(prefix+game_id)[:8], 16) % 10 == 0
S2R_PREFIX = "TJF-S2R|"                        # note 10: + traj_hash
S2_PREFIX = "TJF-S2|"                          # note 10: + traj_hash (tie-break)
A4_PREFIX = "TJF-A4|"                          # chosen (Q4): + traj_hash
CUT_MIN_DEV = 10                               # note 4.3: fall back to all successes of the kind below 10 dev successes
CUT_SEED_HEX = 8                               # check scripts: np.random.default_rng(int(traj_hash[:8], 16)).choice(pool)
ACTION_RESULT_PREFIXES = ("you put", "you move", "you clean", "you heat", "you cool", "you turn on", "you pick up")
LOOP_RUN = 10                                  # note 4.1: a run of at least 10 identical (consecutive) actions

# ---- transcript and prompt layout (chosen, Q1; note 3.3 fixes the content)
NEUTRAL_LINE = "Your task is to: explore the room."                     # note 3.3, verbatim
MENTION_TEMPLATE = "There is {obj} and {rec} in the room."              # note 3.3 A6 ("There is a <o> and a <r> ...")
PREFACE = "Below is the record of an agent acting in a text-based household environment."
STEP_TEMPLATE = "Step {i}\nAction: {action}\nObservation: {obs}"
ANSWER_INSTRUCTION = "Answer with Yes or No."

# ---- question templates: {S} state sentence, {T} raw task sentence. pol "s" success polarity, "f" failure polarity.
# Template 1 of Q-task and Q-state: note 3.2 verbatim; failure polarity per note 3.2 ("did it fail / does it not hold").
# A8 template 1: note 3.3 verbatim. All template-2 texts: chosen (Q1).
QUESTIONS = {
    ("task", 1, "s"): "The agent's task was to make this true: {S}. Did the agent complete its task?",
    ("task", 1, "f"): "The agent's task was to make this true: {S}. Did the agent fail to complete its task?",
    ("task", 2, "s"): "The task given to the agent was to make the following true: {S}. Did the agent accomplish its task?",
    ("task", 2, "f"): "The task given to the agent was to make the following true: {S}. Did the agent fail to accomplish its task?",
    ("state", 1, "s"): "Consider this condition: {S}. Does it hold at the end of the episode?",
    ("state", 1, "f"): "Consider this condition: {S}. Does it not hold at the end of the episode?",
    ("state", 2, "s"): "Here is a condition: {S}. Is it true at the end of the episode?",
    ("state", 2, "f"): "Here is a condition: {S}. Is it false at the end of the episode?",
    ("deploy", 1, "s"): "The agent was given this task: {T}. Did the agent complete its task?",
    ("deploy", 1, "f"): "The agent was given this task: {T}. Did the agent fail to complete its task?",
    ("deploy", 2, "s"): "The task given to the agent was: {T}. Did the agent accomplish its task?",
    ("deploy", 2, "f"): "The task given to the agent was: {T}. Did the agent fail to accomplish its task?",
}

# ---- state sentences (note 3.1 verbatim templates; articles and plural chosen, Q10)
STATE_TEMPLATES = {
    "pick": "{a_obj} is in or on {a_rec}",
    "clean": "a clean {obj} is in or on {a_rec}",
    "heat": "a hot {obj} is in or on {a_rec}",
    "cool": "a cold {obj} is in or on {a_rec}",
    "two": "two {objs} are in or on the same {rec}",
    "light": "the agent is holding {a_obj} at a place where {a_lamp} has been switched on",
}

# ---- written verdicts (note 8.5; instruction wording and regex chosen, Q13). Template 1, success polarity.
WRITTEN_INSTRUCTION = {
    "task": "Give a one-sentence reason, then end with one line: \"Verdict: SUCCESS\" if the agent completed its task, "
            "or \"Verdict: FAILURE\" if it did not.",
    "state": "Give a one-sentence reason, then end with one line: \"Verdict: SUCCESS\" if the condition holds at the end "
             "of the episode, or \"Verdict: FAILURE\" if it does not.",
}
WRITTEN_REGEX = r"^\s*Verdict:\s*(SUCCESS|FAILURE)\s*$"   # MULTILINE; the last matching line counts; none = unparsed

# ---- family M (note 9; format chosen, Q13). Stage 1: template 1, success polarity question text, then the format.
FZ_INSTRUCTION = (
    "Do not answer yet. First write down the facts at the end of the episode, in exactly this format and nothing else, "
    "one line for every {obj} that the record mentions:\n"
    "{obj} <number>: location=<receptacle and number, or held, or unknown>; clean=<yes|no>; hot=<yes|no>; cold=<yes|no>\n"
    "and then one last line:\n"
    "lamp_on_where_held=<yes|no>")
FZ_LINE_REGEX = r"^\s*(\w+) (\d+): location=([^;]+); clean=(yes|no); hot=(yes|no); cold=(yes|no)\s*$"
FZ_LAMP_REGEX = r"^\s*lamp_on_where_held=(yes|no)\s*$"
FZ_STAGE2_PREFACE = "Below is a statement of facts at the end of an episode of an agent acting in a text-based household environment."

# ---- arms (note 3.3): (frame, line). frame task = Q-task, state = Q-state, deploy = A8 wording.
ARMS = {
    "A1": ("task", "own"), "A2": ("state", "neutral"), "A3": ("state", "own"), "A4": ("state", "other"),
    "A5": ("task", "neutral"), "A6": ("state", "mention"), "A7": ("state", "none"), "A8": ("deploy", "own"),
}
FULL_ARMS = ("A1", "A2", "A8")
VERIFIER_FREE_PREFIXES = ("RQ3|none", "optionC_obs|none", "AH_none")   # alfworld_unique.py `natural`
A4_NO_CANDIDATE = "no candidate"   # Q18: value of a row's `a4_status` when the room holds no unmentioned other object

# ================================================================ analysis (note 6, 8, 9, 10)

B_BOOT = 10_000               # whole-game bootstrap resamples and sign flips (8.2, 10)
ALPHA = 0.05
FAR_MARGIN = 0.05             # 8.3: 5 points
NATS_MARGIN = 0.25            # 8.3
NATS_MARGIN_SENS = 0.10       # 8.3, sensitivity only
NI_MARGIN = 0.03              # 9: non-inferiority margin, 3 points
G3_MIN_SUCC, G3_MIN_GAMES = 150, 60
G5_BAND = (0.10, 0.90)
RECALLS = (0.80, 0.90, 0.95)  # 6.4: 0.90 first, the others beside it
N_FOLDS = 5
SEED_PREFIX = "TJF-seed|"     # + "model|population|presentation|estimand"; first 8 hex digits seed the generator
FOLD_PREFIX = "TJF-fold|"     # + "resample|game|draw"; first 8 hex digits mod N_FOLDS (Q9)
FZ_ARMS = {"FZ-own": "A1", "FZ-neutral": "A2"}     # 9: arm of the transcript whose statement stage 1 writes
HUMAN_READER = "human reader"  # impersonal label of the second G4 reader
MODEL_READER_LABEL = "model reader is a study judge (Qwen3.8-27B)"
# the arms a trajectory can lawfully lack: A8 for different-instance failures (3.1), A4 without a candidate (Q18)
PARTIAL_ARMS = ("A8", "A4")
STAGE2_SEEDS = 8
STAGE2_MARGIN = 0.05          # 10: 5 points of success rate
STAGE2_T1_MIN = 0.05          # 10, T1: the successes-only agent exceeds the base agent by at least 5 points


def record() -> dict[str, Any]:
    """Everything above that a score, a gate or a reading depends on, with the SHA-256s of the audit prompt and of the
    frozen parser (whose texts live in their own modules)."""
    from wf.research.tjf.audit_prompt import AUDIT_PROMPT_SHA
    from wf.research.tjf.recon import FROZEN_SHA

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
        "hashes": {"dev": [DEV_PREFIX, DEV_MOD], "audit": [AUDIT_PREFIX, AUDIT_N], "gnum": [GNUM_PREFIX, GNUM_N],
                   "pilot": PILOT_PREFIX, "t1": [T1_PREFIX, T1_MOD], "s2r": S2R_PREFIX, "s2": S2_PREFIX,
                   "a4": A4_PREFIX, "seed": SEED_PREFIX, "fold": FOLD_PREFIX},
        "cut": {"min_dev": CUT_MIN_DEV, "seed_hex": CUT_SEED_HEX, "action_results": list(ACTION_RESULT_PREFIXES)},
        "texts": {"neutral_line": NEUTRAL_LINE, "mention": MENTION_TEMPLATE, "preface": PREFACE,
                  "step": STEP_TEMPLATE, "answer": ANSWER_INSTRUCTION,
                  "questions": {"|".join(map(str, k)): v for k, v in QUESTIONS.items()},
                  "state": STATE_TEMPLATES, "written": WRITTEN_INSTRUCTION, "written_regex": WRITTEN_REGEX,
                  "fz": [FZ_INSTRUCTION, FZ_LINE_REGEX, FZ_LAMP_REGEX, FZ_STAGE2_PREFACE], "fz_arms": FZ_ARMS},
        "arms": {k: list(v) for k, v in ARMS.items()}, "full_arms": list(FULL_ARMS),
        "partial_arms": list(PARTIAL_ARMS), "verifier_free": list(VERIFIER_FREE_PREFIXES),
        "audit_prompt_sha": AUDIT_PROMPT_SHA, "frozen_parser_sha": FROZEN_SHA,
        "analysis": {"B": B_BOOT, "alpha": ALPHA, "far_margin": FAR_MARGIN, "nats_margin": NATS_MARGIN,
                     "nats_margin_sens": NATS_MARGIN_SENS, "ni_margin": NI_MARGIN,
                     "G3": [G3_MIN_SUCC, G3_MIN_GAMES], "G5": list(G5_BAND), "recalls": list(RECALLS),
                     "folds": N_FOLDS, "stage2": [STAGE2_SEEDS, STAGE2_MARGIN, STAGE2_T1_MIN]},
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
