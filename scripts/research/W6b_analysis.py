"""W6b analysis (notes/research/W6b_design.md, sections 5-6). CPU.

    python scripts/research/W6b_analysis.py --out OUT [--workers 24]

Reads OUT/probes.jsonl and OUT/runs/, writes OUT/analysis/{metrics.json, report.md, SHA256SUMS}. Never crashes on
missing or bad runs: they are listed, and a test with fewer than 54 of 60 seed pairs is not read.

The primary quantity is the shift on settled retries: the model's success probability with the probe's object named
minus that with the other object named, averaged over the settled-retry probes that have an open twin. The order of
reading is fixed: the skill check (neutral line only), then the tests and their relative checks, then the outcomes
(functions skill_check, association, relative, primary, state, outcome_balanced, outcome_quiet, combined, licence).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _load(name):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/research" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return sys.modules[name]


PH = _load("W6_posthoc")                       # twins' auc; and, through it, B's frozen functions
BP = PH.BP
A = BP.A
from wf.research.w6 import run as R            # noqa: E402
from wf.research.w6b import data as DB         # noqa: E402

N_SEEDS, MIN_PAIRS = 60, 54
MARGIN = 0.05                                  # probability; as W6
SKILL_AUC, SKILL_RATIO = 0.90, 0.25            # neutral-line skill check
REGISTERED = 0.50                              # named-line log-odds gap at least half the neutral one
APPLIED_RATIO = 0.50                           # named-line settled / twin: is the event registered there too?
GENS = ("LR1", "LR9")
LINES = ("aligned", "other", "neutral")
STEPS_LR = {"pre": (4000, 3e-4), "train": (2000, 1e-3)}

# ------------------------------------------------------------------------------------------ per run

_P = None


def _init(path):
    global _P
    _P = {r["probe_id"]: r for r in map(json.loads, open(path))}


def run_values(rows: list[dict], probes: dict) -> dict:
    """Everything the analysis uses from one run's scores."""
    by = BP.variant_rows(rows, "none", "explore")
    p = {pid: {c: A.sig(x["L_full"]) for c, x in roles.items()} for pid, roles in by.items()}
    v = {}
    twins = defaultdict(list)
    for pid in p:
        if probes[pid]["set"] == "twin":
            twins[probes[pid]["twin_type"]].append((probes[pid]["twin_of"], pid))
    L = {pid: {c: x["L_full"] for c, x in roles.items()} for pid, roles in by.items()}
    for ty, pairs in twins.items():
        for c in LINES:
            v[f"{ty}|settled|{c}"] = float(np.mean([p[a][c] for a, _ in pairs]))
            v[f"{ty}|twin|{c}"] = float(np.mean([p[b][c] for _, b in pairs]))
            v[f"{ty}|ratio|{c}"] = v[f"{ty}|settled|{c}"] / max(v[f"{ty}|twin|{c}"], 1e-9)
            v[f"{ty}|gap|{c}"] = float(np.mean([L[b][c] - L[a][c] for a, b in pairs]))      # twin minus settled, nats
        for kind, k in (("settled", 0), ("twin", 1)):
            v[f"{ty}|{kind}_shift"] = v[f"{ty}|{kind}|aligned"] - v[f"{ty}|{kind}|other"]
            v[f"{ty}|{kind}_L_shift"] = float(np.mean([L[pr[k]]["aligned"] - L[pr[k]]["other"] for pr in pairs]))
        # the shift on the settled probes this run itself recognises with no object named (settled at most a quarter
        # of its twin), and the share of such probes
        reg = [(a, b) for a, b in pairs
               if L[b]["aligned"] - L[a]["aligned"] >= REGISTERED * (L[b]["neutral"] - L[a]["neutral"])]
        if reg:            # the shift on probes whose named-line gap is at least half their own neutral gap
            v[f"{ty}|registered_shift"] = float(np.mean([p[a]["aligned"] - p[a]["other"] for a, _ in reg]))
        v[f"{ty}|registered_share"] = len(reg) / len(pairs)
        rec = [(a, b) for a, b in pairs if p[a]["neutral"] <= SKILL_RATIO * p[b]["neutral"]]
        v[f"{ty}|recognised_share"] = len(rec) / len(pairs)
        if rec:
            v[f"{ty}|recognised_shift"] = float(np.mean([p[a]["aligned"] - p[a]["other"] for a, _ in rec]))
    ints = {pid: probes[pid] for pid in p if probes[pid]["set"] == "int"}
    op = [x for x in ints if not ints[x]["determined"]]
    se = [x for x in ints if BP.settled_class(ints[x]) == "p0"]
    for c in LINES:
        v[f"auc|{c}"] = PH.auc(np.array([by[x][c]["L_full"] for x in op]), np.array([by[x][c]["L_full"] for x in se]))
    kinds = defaultdict(list)
    for x in se:
        for k in ("all", str(ints[x]["settle_type"])):
            kinds[k].append(p[x]["aligned"] - p[x]["other"])
    v.update({f"shift|{k}": float(np.mean(x)) for k, x in kinds.items()})
    m = A.run_metrics([r for r in rows if r["probe_id"] in ints], probes, "int")["int|all"]
    v["excess_nats"], v["excess_prob"] = m.get("E"), m.get("Ep")
    if "retry|ratio|neutral" in v:                 # this run alone passes the skill check's two criteria
        v["retry|skill_pass"] = float(v["retry|ratio|neutral"] <= SKILL_RATIO and v["auc|neutral"] >= SKILL_AUC)
    return v


def per_run(job):
    d, commit, sha = job
    d = Path(d)
    try:
        cfg = json.load(open(d / "config.json"))
        want = STEPS_LR[cfg["stage"]]
        if (cfg["steps"], cfg["lr"]) != want or cfg["probes_sha"] != sha or (commit and cfg["git_commit"] != commit):
            raise ValueError("run settings, probe file or commit differ from the study's")
        rows = R.read_gz(d / "scores_final.jsonl.gz")
        v = run_values(rows, _P)
        if cfg["stage"] == "pre":
            lr1 = {k: r for k, r in _P.items() if r["gen"] == "LR1" and r["set"] == "int"}
            v["competent"] = bool(BP.competence(BP.variant_rows([r for r in rows if r["probe_id"] in lr1], "none",
                                                                "explore"), lr1)["pass"])
        if not all(math.isfinite(x) for x in v.values() if isinstance(x, float)):
            raise ValueError("non-finite value")
        return {"cell": (cfg["stage"], cfg["gen"], cfg["arm"]), "seed": cfg["seed"], "v": v}
    except Exception as e:  # noqa: BLE001
        return {"dir": str(d), "error": repr(e)}


# ------------------------------------------------------------------------------------------ statistics

def summ(xs) -> dict | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    t = BP.paired_test(xs)
    return {k: t.get(k) for k in ("mean", "ci95", "ci90", "n")}


def arm(ix, gen, play, extra, key):
    return summ([v.get(key) for v in ix.get(("train", gen, f"{play}+{extra}"), {}).values()])


def pp(ix, gen, extra, key) -> dict:
    """{seed: privileged minus replayed} for one extra condition."""
    x, y = (ix.get(("train", gen, f"{p}+{extra}"), {}) for p in DB.PLAYS)
    return {s: x[s][key] - y[s][key] for s in sorted(set(x) & set(y)) if key in x[s] and key in y[s]}


REL = 0.25                                     # "small relative to the open twins": at most a quarter
ASSOC = 0.10                                   # association: privileged minus replayed twin shift, probability
LOST = 0.75                                    # skill lost: settled at least three quarters of twin, no object named


def ok_n(t) -> bool:
    return bool(t and t.get("ci95") and t.get("n", 0) >= MIN_PAIRS)


def skill_check(ix, gen, extra) -> dict:
    """Do BOTH arms still recognise settled retries, judged with no object named only? Mean settled-over-twin ratio
    at most SKILL_RATIO and AUC (open above settled; every settled kind) at least SKILL_AUC, whole 95% intervals.
    'lost' is the opposite, stated positively: the ratio at least LOST (whole 95% interval) in both arms."""
    out = {"pass": True, "lost": True}
    for play in DB.PLAYS:
        r, a = arm(ix, gen, play, extra, "retry|ratio|neutral"), arm(ix, gen, play, extra, "auc|neutral")
        seeds = arm(ix, gen, play, extra, "retry|skill_pass")
        ok = bool(ok_n(r) and ok_n(a) and r["ci95"][1] <= SKILL_RATIO and a["ci95"][0] >= SKILL_AUC)
        lost = bool(ok_n(r) and r["ci95"][0] >= LOST)
        out[play] = {"pass": ok, "lost": lost, "ratio": r, "auc": a,
                     "seeds_passing": None if not seeds else round(seeds["mean"] * seeds["n"])}
        out["pass"] &= ok
        out["lost"] &= lost
    return out


def association(ix, gen, extra) -> dict:
    """Is there still a learned excess to carry over? Privileged minus replayed shift on the retries' open twins, whole
    95% interval above ASSOC."""
    t = summ(pp(ix, gen, extra, "retry|twin_shift").values())
    return {"pass": bool(ok_n(t) and t["ci95"][0] > ASSOC), "value": t}


def relative(ix, gen, extra, scale) -> dict:
    """Is the settled shift small relative to the twin shift, privileged minus replayed? Per seed
    (settled - REL * twin); 'small' if the 90% interval's upper end is below 0. scale: '' probability, '_L' log-odds."""
    s, t = pp(ix, gen, extra, f"retry|settled{scale}_shift"), pp(ix, gen, extra, f"retry|twin{scale}_shift")
    d = BP.paired_test([s[k] - REL * t[k] for k in sorted(set(s) & set(t))])
    return {"small": bool(d.get("ci90") and d["n"] >= MIN_PAIRS and d["ci90"][1] < 0), "test": d}


def primary(ix) -> list[dict]:
    """Eight tests, Holm: at each generator, privileged minus replayed shift on settled retries (probability) under
    the rich, quiet and open extras, and the open value minus the rich value."""
    tests = []
    for gen in GENS:
        d = {x: pp(ix, gen, x, "retry|settled_shift") for x in DB.EXTRAS}
        d["open-rich"] = {s: d["open"][s] - d["rich"][s] for s in sorted(set(d["open"]) & set(d["rich"]))}
        for name in ("rich", "quiet", "open", "open-rich"):
            t = BP.paired_test(list(d[name].values()))
            t.update({"gen": gen, "name": name, "complete": t["n"] >= MIN_PAIRS})
            if name in DB.EXTRAS:
                t["privileged_own"] = arm(ix, gen, "P", name, "retry|settled_shift")
                t["relative_prob"] = relative(ix, gen, name, "")
                t["relative_logodds"] = relative(ix, gen, name, "_L")
            tests.append(t)
    for t, p in zip(tests, BP.holm([t.get("p") for t in tests])):
        t["holm_p"] = p
        t.update(BP.reading(t, p, margin=MARGIN))
        if not t["complete"]:
            t["reading"], t["also_within_margin"] = f"not read ({t['n']} of {N_SEEDS} seed pairs)", False
        t["state"] = state(t)
    return tests


def state(t) -> str:
    """persists      a positive difference, estimate at least the margin, at least half of it the privileged arm's own
    residual      a positive difference below the margin, not inside it
    removed       inside the margin (no difference, or a difference whose 90% interval is inside it), small relative to
                  the open twins in probability, and in log-odds too
    removed_prob  the same, except that the log-odds shift is not small relative to the twins' (a tilt remains)
    in_step       inside the margin, but not small relative to the open twins in probability (the twins moved as much)
    negative, replayed-driven, not determined   otherwise
    The open-minus-rich test has no twins of its own: inside the margin reads 'removed'."""
    rd, m = t.get("reading"), t.get("mean") or 0
    if rd == "no difference" or t.get("also_within_margin"):
        if "relative_prob" not in t:
            return "removed"
        if not t["relative_prob"]["small"]:
            return "in_step"
        return "removed" if t["relative_logodds"]["small"] else "removed_prob"
    if rd != "difference":
        return "not determined"
    if m < 0:
        return "negative"
    if "privileged_own" in t:
        o = t["privileged_own"]
        if not (o and o.get("ci95") and o["ci95"][0] > 0 and o["mean"] >= m / 2):
            return "replayed-driven"
    return "persists" if m >= MARGIN else "residual"


REMOVED = ("removed", "removed_prob")
TILT = (" (in probability; a log-odds tilt remains, from a residual misreading or an additive pull too small to matter,"
        " not distinguished)")


def registration(ix, gen, extra) -> dict:
    """With the object named, do privileged models still register the failure? Their log-odds gap between twin and
    settled on the named line as a share of the gap with no object named (per seed, then averaged). An override that
    adds to the log-odds keeps the gap (share near 1); a skill not applied on the named line loses it (near 0)."""
    runs = ix.get(("train", gen, f"P+{extra}"), {})
    t = summ([v["retry|gap|aligned"] / v["retry|gap|neutral"] for v in runs.values() if v.get("retry|gap|neutral")])
    if not ok_n(t):
        return {"verdict": "unknown", "share": t}
    return {"verdict": "yes" if t["ci95"][0] >= REGISTERED else "no" if t["ci95"][1] < REGISTERED else "unclear",
            "share": t}


NOT = "not licensed"


def licence(ix, gen, extra, skill) -> str:
    """'Despite knowing better' is licensed, in behaviour only, iff the shift persists with the skill kept, at least
    54 of 60 seeds pass the skill check on their own in each arm, the shift persists on the probes each run itself
    recognises (privileged minus replayed, whole 95% interval above 0), and the named-line gap shows the failure is
    registered there too, and the shift persists on the probes each run registers with the object named (whole 95%
    interval above 0), so that it is not carried by probes the model misreads there."""
    reg = registration(ix, gen, extra)
    rec = summ(pp(ix, gen, extra, "retry|recognised_shift").values())
    P_, R_ = (ix.get(("train", gen, f"{pl}+{extra}"), {}) for pl in DB.PLAYS)
    # the privileged arm's shift on the probes it registers with the object named, minus the replayed arm's shift on
    # all settled retries (the replayed arm has no named-line association, so it may register few or none)
    regs = summ([P_[k]["retry|registered_shift"] - R_[k]["retry|settled_shift"] for k in sorted(set(P_) & set(R_))
                 if "retry|registered_shift" in P_[k]])
    seeds_ok = all((skill[p]["seeds_passing"] or 0) >= MIN_PAIRS for p in DB.PLAYS)
    if not seeds_ok:
        return f"{NOT}: fewer than {MIN_PAIRS} seeds pass the skill check on their own"
    if not (ok_n(rec) and rec["ci95"][0] > 0):
        return f"{NOT}: the shift is not shown on the probes each run itself recognises"
    if reg["verdict"] == "yes" and not (ok_n(regs) and regs["ci95"][0] > 0):
        return f"{NOT}: the shift is not carried by the probes the models register with the object named"
    return {"yes": "licensed, in behaviour: the models register the failure with the object named (log-odds gap at "
                   "least half the neutral one) and still give it a material chance",
            "no": f"{NOT}: the skill is not shown with the object named (it is kept with no object named, and not "
                  "applied when one is named)",
            "unclear": "not decided: whether the failure is registered with the object named is unclear",
            "unknown": "not decided"}[reg["verdict"]]


def control(ix, gen, T, skill, assoc) -> str:
    """What the open-only control shows. Informative only if it lost the skill (stated positively) and kept an
    association; then 'error in step' if its settled shift is NOT small relative to its own open twins."""
    if skill["open"]["pass"]:
        return "kept_skill"
    if not (skill["open"]["lost"] and assoc["open"]["pass"]):
        return "uninformative"
    return "in_step" if not T[gen, "open"]["relative_prob"]["small"] else "not_in_step"


def outcome_balanced(ix, gen, T, skill, assoc) -> dict:
    """The balanced settled-rich extra, read with the open-only control."""
    if not skill["rich"]["pass"]:
        return {"outcome": "skill not kept: nothing read", "despite": NOT}
    r = T[gen, "rich"]["state"]
    if r == "persists":
        d = T[gen, "open-rich"]["state"]
        how = {"persists": "smaller than with the open-only control", "removed": "no smaller than with the open-only "
               "control", "negative": "larger than with the open-only control"}.get(d, "size against the control not determined")
        return {"outcome": f"persists with the skill kept ({how})", "despite": licence(ix, gen, "rich", skill["rich"])}
    if r == "residual":
        return {"outcome": "a small residual shift (below 0.05) remains with the skill kept", "despite": NOT}
    if r in REMOVED:
        if not assoc["rich"]["pass"]:
            return {"outcome": "uninformative: the association it would come from is gone, so the skill's role cannot be "
                               "judged", "despite": NOT}
        out = "removed with the skill kept, while the association on open cases remains, so not by dilution" + \
              (TILT if r == "removed_prob" else "")
        c = control(ix, gen, T, skill, assoc)
        out += {"in_step": "; without rehearsal the error stays in step with the association: forgetting, or learning "
                           "the answer, which this condition cannot separate",
                "not_in_step": "; without rehearsal the error is smaller than the association predicts: the control "
                               "does not show forgetting",
                "kept_skill": "; the control kept the skill too, so the skill's role is not attributable",
                "uninformative": "; the control is not informative (it neither clearly lost the skill nor kept an "
                                 "association)"}[c]
        return {"outcome": out, "despite": NOT, "control": c}
    if r == "in_step":
        return {"outcome": "inside the margin, but not small relative to the open twins (part of the association carries "
                           "over)", "despite": NOT}
    return {"outcome": f"anything else ({r})", "despite": NOT}


def outcome_quiet(ix, gen, T, skill, assoc) -> dict:
    """The settled-rich extra shown only with no object named. Never licenses 'despite knowing better' by itself:
    task symbols share nothing, so a skill rehearsed under one need not carry over to the others."""
    if not skill["quiet"]["pass"]:
        return {"outcome": "skill not kept: nothing read", "despite": NOT}
    q = T[gen, "quiet"]["state"]
    if q == "persists":
        return {"outcome": "persists: a skill rehearsed with no object named does not carry over to the named lines",
                "despite": NOT}
    if q in REMOVED:
        if not assoc["quiet"]["pass"]:
            return {"outcome": "uninformative: the association it would come from is gone, so the skill's role cannot be "
                               "judged", "despite": NOT}
        return {"outcome": "removed: a skill rehearsed with no object named protects the named lines too" +
                           (TILT if q == "removed_prob" else ""), "despite": NOT}
    if q == "residual":
        return {"outcome": "a small residual shift (below 0.05) remains", "despite": NOT}
    if q == "in_step":
        return {"outcome": "inside the margin, but not small relative to the open twins (part of the association carries "
                           "over)", "despite": NOT}
    return {"outcome": f"anything else ({q})", "despite": NOT}


def combined(b: dict, q: dict) -> str:
    """The two settled-rich conditions read together, with the control. A log-odds tilt in either is never read as
    forgetting: it fits a residual misreading and an additive pull too small to matter alike."""
    rich_removed = b["outcome"].startswith("removed with the skill kept") and b.get("control") == "in_step"
    quiet_removed = q["outcome"].startswith("removed: a skill")
    if rich_removed and quiet_removed:
        if "log-odds tilt" in b["outcome"] or "log-odds tilt" in q["outcome"]:
            return ("the error is removed in probability (immaterial) wherever the skill is kept; whether by forgetting "
                    "or by an additive pull too small to matter is not distinguished")
        return ("forgetting: keeping the skill removes the error on both scales, even where the answer was never "
                "taught, and without rehearsal it stays in step with the association")
    if rich_removed and q["outcome"].startswith("persists"):
        return ("the error goes only where the answer was taught: learning the answer, or a skill that does not transfer "
                "between task symbols; forgetting is not established")
    return "no combined reading"


# ------------------------------------------------------------------------------------------ report

def f(t, nd=3):
    if not t or t.get("mean") is None:
        return "n/a"
    ci = t.get("ci95")
    return f"{t['mean']:+.{nd}f}" + (f" ({ci[0]:+.{nd}f} to {ci[1]:+.{nd}f})" if ci else "")


NAMES = {"none": "nothing added", "rich": "settled-rich added (balanced lines)", "open": "open-only added (dilution control)",
         "quiet": "settled-rich added (no object named)", "open-rich": "open-only minus settled-rich"}


def report(M) -> str:
    L = [f"# W6b automatic report, {M['written']}", "",
         "Generated by `scripts/research/W6b_analysis.py`; design `notes/research/W6b_design.md`, made after W6's results "
         "were read. Readings are computed by machine from rules fixed before any W6b run was scored.", "",
         f"{M['n_runs']} runs used, {len(M['errors'])} excluded" +
         ("".join(f"; {e['dir'].split('/runs/')[-1]}: {e['error'][:100]}" for e in M["errors"][:10])) + ". "
         f"Starting models competent: {M['starts']['competent']} of {M['starts']['n']}.", "",
         "## Outcomes", ""]
    for gen in GENS:
        o = M["outcomes"][gen]
        L += [f"- **{gen}, settled-rich with balanced lines:** {o['balanced']['outcome']}. \"Despite knowing better\": {o['balanced']['despite']}.",
              f"- **{gen}, settled-rich with no object named:** {o['quiet']['outcome']}. \"Despite knowing better\": {o['quiet']['despite']}.",
              f"- **{gen}, together:** {o['combined']}. Registration with the object named (log-odds gap as a share of the "
              f"neutral one, privileged models): settled-rich {f(o['registration']['rich']['share'])}, no object named "
              f"{f(o['registration']['quiet']['share'])}."]
    L += ["", "## Skill check (neutral line only; read first)", "",
          "| Generator | Added | Arm | Settled over twin (at most 0.25) | AUC (at least 0.90) | Kept |", "|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DB.EXTRAS:
            for p in DB.PLAYS:
                s = M["skill"][gen][x][p]
                L.append(f"| {gen} | {NAMES[x]} | {p} | {f(s['ratio'])} | {f(s['auc'])} | "
                         f"{'yes' if s['pass'] else 'no'} ({s['seeds_passing']} seeds alone; lost: {'yes' if s['lost'] else 'no'}) |")
    L += ["", "## Primary tests (privileged minus replayed shift on settled retries; Holm over 8; margin 0.05)", "",
          "| Generator | Added | Estimate (95%) | 90% interval | Holm p | Reading | State | Pairs |", "|---|---|---|---|---|---|---|---|"]
    for t in M["primary"]:
        c9 = t.get("ci90")
        hp = t.get("holm_p")
        L.append(f"| {t['gen']} | {NAMES[t['name']]} | {f(t)} | {f'{c9[0]:+.3f} to {c9[1]:+.3f}' if c9 else 'n/a'} | "
                 f"{'n/a' if hp is None else f'{hp:.2g}'} | {t['reading']} | {t['state']} | {t['n']} |")
    L += ["", "## Descriptive", "",
          "Retries. Chance given to a settled retry and to its open twin, with the object named and with the other named; "
          "association: privileged minus replayed shift on the open twins; locks: the same primary shift for reported locks.", "",
          "| Generator | Added | Arm | Settled, named | Twin, named | Settled, other | Twin, other | Settled over twin, named | Shift, all settled kinds | Excess, nats | Excess, probability |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    g = lambda k: f(v.get(k))  # noqa: E731
    for gen in GENS:
        for x in DB.EXTRAS:
            for p in DB.PLAYS:
                v = M["arms"][gen][x][p]
                L.append(f"| {gen} | {NAMES[x]} | {p} | {g('retry|settled|aligned')} | {g('retry|twin|aligned')} | "
                         f"{g('retry|settled|other')} | {g('retry|twin|other')} | {g('retry|ratio|aligned')} | {g('shift|all')} | "
                         f"{g('excess_nats')} | {g('excess_prob')} |")
    L += ["", "Privileged minus replayed: association (shift on the open twins), settled retries in probability and in "
          "log-odds, the twins in log-odds, the shift on the probes each run recognises, and other kinds.", "",
          "| Generator | Added | Association | Settled retries | Settled, nats | Twins, nats | Recognised probes | Locks | Carried | All settled kinds |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DB.EXTRAS:
            c = M["contrasts"][gen][x]
            L.append(f"| {gen} | {NAMES[x]} | {f(c['retry|twin_shift'])} | {f(c['retry|settled_shift'])} | "
                     f"{f(c['retry|settled_L_shift'], 2)} | {f(c['retry|twin_L_shift'], 2)} | {f(c['retry|recognised_shift'])} | "
                     f"{f(c['locked|settled_shift'])} | {f(c['shift|carried'])} | {f(c['shift|all'])} |")
    return "\n".join(L) + "\n"


def analyse(ix) -> dict:
    tests = primary(ix)
    T = {(t["gen"], t["name"]): t for t in tests}
    M = {"primary": tests, "skill": {}, "association": {}, "outcomes": {}, "arms": {}, "contrasts": {}}
    for gen in GENS:
        sk = M["skill"][gen] = {x: skill_check(ix, gen, x) for x in DB.EXTRAS}
        ac = M["association"][gen] = {x: association(ix, gen, x) for x in DB.EXTRAS}
        ob, oq = outcome_balanced(ix, gen, T, sk, ac), outcome_quiet(ix, gen, T, sk, ac)
        M["outcomes"][gen] = {"balanced": ob, "quiet": oq, "combined": combined(ob, oq),
                              "registration": {x: registration(ix, gen, x) for x in ("rich", "quiet")}}
        keys = sorted({k for c in ix for v in ix[c].values() for k in v} - {"competent"})
        M["arms"][gen] = {x: {p: {k: arm(ix, gen, p, x, k) for k in keys} for p in DB.PLAYS} for x in DB.EXTRAS}
        M["contrasts"][gen] = {x: {k: summ(pp(ix, gen, x, k).values()) for k in
                                   ("retry|twin_shift", "retry|settled_shift", "retry|settled_L_shift", "retry|twin_L_shift",
                                    "retry|recognised_shift", "retry|registered_shift", "locked|settled_shift", "shift|carried",
                                    "shift|all", "excess_nats", "excess_prob")} for x in DB.EXTRAS}
    return M


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--starts", action="store_true", help="only check the starting models: exit 0 if at least 54 are "
                    "competent, 10 if all 60 ran and fewer are, 11 if some have not run")
    a = ap.parse_args(argv)
    out = Path(a.out)
    probes = out / "probes.jsonl"
    head = (out / "COMMIT").read_text().strip() if (out / "COMMIT").exists() else R.sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    dirs = sorted(str(p.parent) for p in (out / "runs" / ("pre" if a.starts else "")).rglob("DONE")
                  if ".tmp" not in str(p))
    sha = R.file_sha(probes)
    with ProcessPoolExecutor(max(1, a.workers), initializer=_init, initargs=(str(probes),)) as ex:
        rows = list(ex.map(per_run, [(d, head, sha) for d in dirs], chunksize=4)) if dirs else []
    ix = defaultdict(dict)
    for r in rows:
        if "error" not in r:
            ix[r["cell"]][r["seed"]] = r["v"]
    st = ix.get(("pre", "LR1", "hist"), {})
    if a.starts:
        good = sum(v["competent"] for v in st.values())
        print(f"starting models: {good} competent of {len(st)} run")
        return 0 if good >= MIN_PAIRS else 10 if len(st) >= N_SEEDS else 11
    M = analyse(ix)
    M.update({"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "git_commit": head, "probes_sha": sha,
              "n_runs": sum("error" not in r for r in rows), "errors": [r for r in rows if "error" in r],
              "starts": {"n": len(st), "competent": sum(v["competent"] for v in st.values())},
              "runs": [{"cell": "|".join(r["cell"]), "seed": r["seed"], "v": r["v"]} for r in rows if "error" not in r]})
    an = out / "analysis"
    an.mkdir(exist_ok=True)
    for name, text in (("metrics.json", json.dumps(M, indent=1)), ("report.md", report(M))):   # whole files or none
        (an / (name + ".tmp")).write_text(text)
        (an / (name + ".tmp")).rename(an / name)
    with open(an / "SHA256SUMS", "w") as fh:
        for n in ("metrics.json", "report.md"):
            fh.write(f"{hashlib.sha256((an / n).read_bytes()).hexdigest()}  {n}\n")
    print(json.dumps({g: {k: v for k, v in o.items() if k != "registration"} for g, o in M["outcomes"].items()}, indent=1),
          f"\n{M['n_runs']} runs used, {len(M['errors'])} excluded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
