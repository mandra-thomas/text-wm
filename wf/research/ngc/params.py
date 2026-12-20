"""NGC4666 (design EXP2, notes/research/paperA_cpu/designs/EXP2_nongoal_controls_4666.md): fixed constants and the
owner parameters.

The owner parameters are never chosen here. Addendum A1 (budget B only, since revision 4) is read from a parameter file
(JSON) written after the freeze. The values the design fixes in the note itself are the constants FROZEN_* below: section
12 item 2 (the cached routine is offered, subject to G5), item 3 (zone bounds and decision level) and, since revision 4
(owner decision of 2026-12-20, before any score), M4 = excluded (Ministral-3-8B is not run, on precision grounds; the
three-core-model ladder). They were set in the revision 4 commit to the values the note states; while any is None,
nothing runs. An A1 file that carries any of them is refused, so they cannot be changed after the freeze. Every allowed
value is handled. Example files exist only as test fixtures.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

STUDY = "NGC4666"
DESIGN_DIR = Path(__file__).resolve().parents[3] / "notes" / "research" / "paperA_cpu" / "designs"
SAMPLE_DIR = DESIGN_DIR / "EXP2_sample"
ITEMS_TXT = SAMPLE_DIR / "NGC4666_items.txt"
ITEMS_TXT_SHA256 = "92cb496d12f3aee6c61938261d322200ea5413455e0e0e3cf3d989525e20c1e9"
N_POPULATION, N_POPULATION_GAMES, N_SAMPLE, N_SUCCESSES = 4666, 125, 1594, 292

# The wave B rescoring commit (builder equality, section 6 G0 and section 11).
WAVEB_COMMIT = "de8312fdaf63f74bef290cefc8d7586f03545494"

# ---------------- conditions (section 3) ----------------
# number -> name; the names say the condition in words.
CONDITIONS: dict[int, str] = {
    1: "real", 2: "swapped", 3: "neutral",
    4: "swapped_assert_x", 5: "swapped_assert_c", 6: "swapped_word_x", 7: "swapped_word_c",
    8: "real_both", 9: "swapped_both", 10: "neutral_both", 11: "no_task",
    12: "real_assert_x", 13: "neutral_assert_x", 14: "real_assert_y",
}
CORE = tuple(CONDITIONS[i] for i in range(1, 12))
BRACKET = tuple(CONDITIONS[i] for i in range(12, 15))
ALL_CONDITIONS = CORE + BRACKET
NEEDS_CONTROL = ("swapped_assert_c", "swapped_word_c")
# The base each condition is compared with in G0 (section 6): it differs from its base only in the task line, or, for
# no task line, by that line's deletion. Conditions 2 and 3 are checked against the real one.
BASE = {"swapped": "real", "neutral": "real",
        "swapped_assert_x": "swapped", "swapped_assert_c": "swapped", "swapped_word_x": "swapped",
        "swapped_word_c": "swapped", "swapped_both": "swapped",
        "real_both": "real", "real_assert_x": "real", "real_assert_y": "real",
        "neutral_both": "neutral", "neutral_assert_x": "neutral", "no_task": "real"}
SUCCESS_CONDITION = "neutral"  # the competence set is scored under the neutral line only
READOUTS = ("cand", "yn")  # two-candidate reply readout; yes/no readout
SEQ_PER_ITEM_CONDITION = 3  # two candidates (2 passes) + yes/no (1 pass)

# ---------------- models (section 4 and 7) ----------------


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    hf_id: str
    revision: str
    template_kwargs: dict = field(default_factory=dict)
    model_class: str | None = None
    tokenizer_kwargs: dict = field(default_factory=dict)
    strict_load: bool = True
    unexpected_keys_allowed: str = ""
    forbidden_in_prompt: tuple[str, ...] = ()
    stored_run: str = ""  # G2 target run
    stored_sha256: str = ""  # SHA-256 of its shard_00_of_01/scoring.jsonl
    stored_model: str = ""  # the `model` field of the stored records


# Settings as in each model's `spec` of notes/families_waveb_metrics_2026-11-26.json (serve2: rescore_spec for the
# two reference models, which adds strict_load and, for Mistral only, mistral_format=False).
MODELS: dict[str, ModelSpec] = {
    "qwen3.5-9b": ModelSpec("qwen3.5-9b", "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", {},
                            "image_text_to_text", {"mistral_format": False}, True, r"^mtp\.", (),
                            "family_score_qwen3.5-9b",
                            "5975d64d6d94d36e602cc23a727d47c46a6960f9a9f5afc043a542f772f945e2", "qwen3.5-9b"),
    "qwen3-8b": ModelSpec("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218",
                          {"enable_thinking": False}, None, {}, True, "", (), "family_rescore_qwen3-8b",
                          "076c8fb6bb7a5bd703c1580f2d827d590b5c8f2e3854467563357af0db2e0441", "qwen3-8b-serve2"),
    "llama3.1-8b": ModelSpec("llama3.1-8b", "meta-llama/Llama-3.1-8B-Instruct",
                             "0e9e39f249a16976918f6564b8830bc894c89659", {}, None, {}, True, "", (),
                             "family_rescore_llama3.1-8b",
                             "b26f5c60e670ae056b594e138f8227747ee54b7c986797eb688dafc47c88e87c", "llama3.1-8b-serve2"),
    "ministral3-8b-it": ModelSpec("ministral3-8b-it", "mistralai/Ministral-3-8B-Instruct-2512-BF16",
                                  "f6fae9795746f63c9be8344932f01275f3c63734", {}, "image_text_to_text",
                                  {"mistral_format": False}, True, "", ("Le Chat", "The current date"),
                                  "family_score_ministral3-8b-it",
                                  "6872752ac0c89b30df54ad9beb8d4ab2f4c0294c7e889f82b61a686094e56d01",
                                  "ministral3-8b-it"),
}
CORE_MODELS = ("qwen3.5-9b", "qwen3-8b", "llama3.1-8b")  # queue order (section 7)
# Ministral-3-8B: its specification stays (the record of revision 3, the two-date check, the mock-rate evidence), but
# it is excluded from the run before the freeze (revision 4, FROZEN_M4 = "excluded"): under the calibrated mock its
# section 11 reading rates fall short of 95% (EXP2_mock/NGC4666_mock_rates.json; the design note's revision record).
M4_MODEL = "ministral3-8b-it"
PRIMARY_READOUT = {"qwen3-8b": "cand"}  # section 4: Qwen3-8B's stated reading is the two-candidate one

# Primary estimands per model (section 5): the family is the model's primaries. Ministral-3-8B's entry is kept only so
# that its mock reading rates (the evidence for its exclusion) can be reproduced; it is in no tier of the frozen ladder.
PRIMARIES = {"qwen3.5-9b": ("role", "assert_share", "word_share"),
             "qwen3-8b": ("role",), "llama3.1-8b": ("role",),
             "ministral3-8b-it": ("role", "assert_share", "word_share")}

# ---------------- tiers (section 7) ----------------
# (models, items "sample" | "all", conditions "core" | "bracket")
LADDERS: dict[str, dict[int, tuple[tuple[str, ...], str, str]]] = {
    "included": {1: (CORE_MODELS, "sample", "core"), 2: (CORE_MODELS + (M4_MODEL,), "sample", "core"),
                 3: (CORE_MODELS + (M4_MODEL,), "sample", "bracket"),
                 4: (CORE_MODELS + (M4_MODEL,), "all", "bracket")},
    "excluded": {1: (CORE_MODELS, "sample", "core"), 2: (CORE_MODELS, "sample", "bracket"),
                 3: (CORE_MODELS, "all", "bracket")},
}
LOAD_HOURS_PER_JOB = 0.25
OVERRUN_SHARE = 0.25
JOB_OVERRUN_FACTOR = 1.5
BUDGET_PACE_S = 0.6  # the plan's budget pace, seconds per sequence (projection only; never a gate)

SMOKE_ITEMS, SMOKE_SUCCESSES, SMOKE_G5_ITEMS = 50, 20, 20

# ---------------- gates (section 6) ----------------
G1 = {"auc_min": 0.70, "mass_median_min": 0.5, "yes_share_failures_max": 0.95, "yes_share_successes_min": 0.05}
G1B_AUC_MIN = 0.70
G2 = {"G_nats_max": 0.12, "item_share_max": 0.02, "fault_nats": 1.0, "fault_share_max": 0.01}
G4 = {"mass_median_min": 0.5, "mass_drift_max": 0.1}
G5 = {"per_score_max": 0.02, "mean_diff_max": 0.005}
REPRO = {"nats_min": 0.25, "relative": 0.10,
         "stored_all_items": {"qwen3-8b": {"assert": 6.00, "both_named": -0.99},
                              "llama3.1-8b": {"assert": 0.99, "both_named": 0.59}}}
COVERAGE_PARTIAL_BELOW = 0.80
REFERENCE_RULE = {"level": 0.95, "lower_over_estimate_min": 0.5}
SECONDARY_LEVEL = 0.95
BOOTSTRAP_B = 2000
PERMUTATIONS = 2000
REQUIRED_FINGERPRINT = ("commit", "gpu_name", "torch_build", "transformers_version", "dtype", "model_revision",
                        "tokenizer_template_sha256", "cached_routine")
RECORDED_FINGERPRINT = ("cuda_driver", "host")

# ---------------- owner parameters ----------------
G5_OPTIONS = ("offered", "plain_only")  # section 12 item 2
M4_OPTIONS = ("included", "excluded")

# Fixed in the note (owner decisions of 2026-12-20, revision 4, before any score of this study): section 12 item 2, the
# shared-prefix cached routine is offered, and a model's full run uses it only if that model's smoke passed G5
# (SmokeRecord.routine; the runner re-checks G5 from the smoke rows, runner.verify_g5); item 3, the +-0.25 zones and
# the 98.33% decision level (1 - 0.05 / 3) for every model (section 5); item 1 in part, M4 = excluded (Ministral-3-8B
# is not run, on precision grounds; the three-core-model ladder; addendum A1 now holds B only). Changing any of them
# is a design change (logged deviation and re-tag). None = not fixed: load_params refuses to run (tests use this).
FROZEN_G5_CACHED_ROUTINE: str | None = "offered"
FROZEN_ZONE_BOUNDS: tuple[float, float, float, float] | None = (-0.25, 0.25, 0.75, 1.25)
FROZEN_DECISION_LEVEL: float | None = 1 - 0.05 / 3
FROZEN_M4: str | None = "excluded"
FROZEN_KEYS = ("g5_cached_routine", "zone_bounds", "decision_level", "M4")


def frozen_section12() -> tuple[str, tuple[float, float, float, float], float]:
    """The section 12 items 2 and 3 constants, checked. Refuses while any is unset."""
    g5, bounds, lev = FROZEN_G5_CACHED_ROUTINE, FROZEN_ZONE_BOUNDS, FROZEN_DECISION_LEVEL
    if g5 is None or bounds is None or lev is None:
        raise SystemExit("NGC4666 refuses to run: design note section 12 items 2 and 3 (G5 cached routine, zone "
                         "bounds, decision level) are not fixed; set FROZEN_G5_CACHED_ROUTINE, FROZEN_ZONE_BOUNDS and "
                         "FROZEN_DECISION_LEVEL in wf/research/ngc/params.py (revision 4 values)")
    if g5 not in G5_OPTIONS:
        raise ValueError(f"FROZEN_G5_CACHED_ROUTINE must be one of {G5_OPTIONS}, got {g5!r}")
    if (not isinstance(bounds, tuple) or len(bounds) != 4
            or not all(isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b) for b in bounds)
            or any(b2 <= b1 for b1, b2 in zip(bounds, bounds[1:]))):
        raise ValueError("FROZEN_ZONE_BOUNDS must be a tuple of four increasing numbers "
                         "(reversed|about zero|partial|full|above)")
    if not isinstance(lev, (int, float)) or isinstance(lev, bool) or not (0.5 < lev < 1):
        raise ValueError(f"FROZEN_DECISION_LEVEL must be one number between 0.5 and 1, got {lev!r}")
    return g5, tuple(float(b) for b in bounds), float(lev)


def frozen_m4() -> str:
    """M4, fixed in the note since revision 4 (Ministral-3-8B excluded before any score). Refuses while unset."""
    if FROZEN_M4 is None:
        raise SystemExit("NGC4666 refuses to run: M4 is not fixed; set FROZEN_M4 in wf/research/ngc/params.py "
                         "(revision 4: excluded)")
    if FROZEN_M4 not in M4_OPTIONS:
        raise ValueError(f"FROZEN_M4 must be one of {M4_OPTIONS}, got {FROZEN_M4!r}")
    return FROZEN_M4


@dataclass(frozen=True)
class Params:
    B_gpu_hours: float
    M4: str
    g5_cached_routine: str
    zone_bounds: tuple[float, float, float, float]
    decision_level: dict[str, float]  # per model
    source: str

    def ladder(self) -> dict[int, tuple[tuple[str, ...], str, str]]:
        return LADDERS[self.M4]

    def candidate_models(self) -> tuple[str, ...]:
        """Every model of the largest tier of the ladder: all are smoked before a tier is chosen."""
        return self.ladder()[max(self.ladder())][0]

    def cached_offered(self) -> bool:
        return self.g5_cached_routine == "offered"


def load_params(path: str | Path | None) -> Params:
    """Read and check addendum A1 (B only, since revision 4) and combine it with the values fixed in the note
    (FROZEN_*: section 12 items 2 and 3, and M4).

    Refuses to return without the file, while any frozen constant is unset, or when the file carries a frozen value.
    """
    if not path:
        raise SystemExit("NGC4666 refuses to run without the parameter file of addendum A1 (B); pass --params or "
                         "set NGC_PARAMS")
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"parameter file {p} does not exist")
    d = json.loads(p.read_text())
    if d.get("study") != STUDY:
        raise ValueError(f"{p}: study is {d.get('study')!r}, not {STUDY}")
    carried = [k for k in FROZEN_KEYS if k in d]
    if carried:
        raise ValueError(f"{p}: carries {carried}; design note section 12 items 2 and 3 and (since revision 4) M4 are "
                         "fixed in the frozen note (params.FROZEN_*), never in addendum A1")
    B = d.get("B_gpu_hours")
    if not isinstance(B, (int, float)) or isinstance(B, bool) or not math.isfinite(B) or B <= 0:
        raise ValueError(f"{p}: B_gpu_hours must be a positive number, got {B!r}")
    g5, bounds, lev = frozen_section12()
    m4 = frozen_m4()
    models = LADDERS[m4][max(LADDERS[m4])][0]
    return Params(float(B), m4, g5, bounds, {m: lev for m in models}, str(p))


@dataclass(frozen=True)
class SmokeRecord:
    """Addendum A2 (section 7): the smoke record and the tier chosen, read by the full-run jobs."""
    tier: int
    pace_s: dict[str, float]
    g5_pass: dict[str, bool]
    smoke_gpu_hours: float
    g0_pass: bool
    source: str

    def routine(self, model: str, params: Params) -> str:
        """Section 12 item 2 as decided (revision 4): the cached routine only if it is offered AND this model's smoke
        passed G5; otherwise plain passes. The runner also re-checks the G5 pass from the smoke rows on disk before a
        cached full-run job scores anything (runner.verify_g5), so a record cannot grant the cached routine alone."""
        return "cached" if params.cached_offered() and self.g5_pass.get(model, False) is True else "plain"


def load_smoke_record(path: str | Path | None, params: Params) -> SmokeRecord:
    if not path or not Path(path).exists():
        raise SystemExit("the full run needs addendum A2 (smoke record and tier); pass --a2 or set NGC_A2")
    d = json.loads(Path(path).read_text())
    if d.get("study") != STUDY:
        raise ValueError(f"{path}: not an {STUDY} smoke record")
    # confirm F1: g0_pass null = a smoke stopped for budget or access (not a G0 failure); checked before the tier,
    # which is null in both cases
    if d.get("g0_pass") is None:
        raise SystemExit(f"{path}: G0 not assessed, a smoke step stopped for budget or access "
                         f"({d.get('smoke_stops')}); not a G0 failure; nothing is queued")
    if d.get("g0_pass") is not True:
        raise SystemExit(f"{path}: the smoke failed G0; nothing is queued")
    tier = d.get("tier")
    if tier not in params.ladder():
        raise ValueError(f"{path}: tier {tier!r} is not on the M4={params.M4} ladder")
    # review m1: the tier rule uses the smoke GPU-hours, which must be scheduler-accounted (clarification 28)
    if d.get("smoke_budget_mode") != "sacct":
        raise SystemExit(f"{path}: smoke_budget_mode is {d.get('smoke_budget_mode')!r}, not 'sacct'; addendum A2 "
                         "needs sacct-accounted smoke hours (re-run the smoke summary once sacct answers)")
    # review m4: a clear refusal, not a KeyError, when the record lacks a candidate model
    need = {"pace_s": params.candidate_models()}
    if params.cached_offered():
        need["g5_pass"] = params.candidate_models()
    for key, ms in need.items():
        miss = [m for m in ms if m not in (d.get(key) or {})]
        if miss:
            raise SystemExit(f"{path}: {key} lacks candidate model(s) {miss}; addendum A2 must record every "
                             "smoked model (section 7)")
    rec = SmokeRecord(int(tier), {k: float(v) for k, v in d["pace_s"].items()},
                      {k: bool(v) for k, v in d.get("g5_pass", {}).items()}, float(d["smoke_gpu_hours"]), True,
                      str(path))
    want = choose_tier(params, rec.pace_s, rec.smoke_gpu_hours)["tier"]
    if want != rec.tier:
        raise ValueError(f"{path}: tier {rec.tier} differs from the tier rule's {want}")
    return rec


# ---------------- sequence counts and the tier rule ----------------

def n_items(items: str) -> int:
    return N_SAMPLE if items == "sample" else N_POPULATION


def sequences(job: str, items: str) -> int:
    """Sequences of one model's job: core = conditions 1 to 11 on the scored items plus the competence set under the
    neutral line; bracket = conditions 12 to 14."""
    n = n_items(items)
    if job == "core":
        return n * len(CORE) * SEQ_PER_ITEM_CONDITION + N_SUCCESSES * SEQ_PER_ITEM_CONDITION
    if job == "bracket":
        return n * len(BRACKET) * SEQ_PER_ITEM_CONDITION
    raise ValueError(job)


def model_projection(model: str, pace_s: float, items: str, conds: str) -> float:
    jobs = ("core",) + (("bracket",) if conds == "bracket" else ())
    return sum(sequences(j, items) * pace_s / 3600 + LOAD_HOURS_PER_JOB for j in jobs)


def tier_cost(params: Params, tier: int, pace_s: dict[str, float], smoke_gpu_hours: float) -> dict[str, Any]:
    models, items, conds = params.ladder()[tier]
    per = {m: model_projection(m, pace_s[m], items, conds) for m in models}
    full = sum(per.values())
    reserve = max(per.values())  # one G2 rescore of the costliest model, its loading included
    study = smoke_gpu_hours + full + reserve + OVERRUN_SHARE * full
    return {"tier": tier, "models": list(models), "items": items, "conditions": conds, "per_model_hours": per,
            "full_run_hours": full, "rescore_reserve_hours": reserve, "overrun_hours": OVERRUN_SHARE * full,
            "smoke_hours": smoke_gpu_hours, "study_hours": study, "within_B": study <= params.B_gpu_hours}


def choose_tier(params: Params, pace_s: dict[str, float], smoke_gpu_hours: float) -> dict[str, Any]:
    """The highest tier whose projected study cost is at most B; tier None if tier 1 exceeds B (nothing is queued,
    the design returns for a decision)."""
    costs = [tier_cost(params, t, pace_s, smoke_gpu_hours) for t in sorted(params.ladder())]
    ok = [c["tier"] for c in costs if c["within_B"]]
    return {"tier": max(ok) if ok and costs[0]["within_B"] else None, "costs": costs, "B": params.B_gpu_hours}
