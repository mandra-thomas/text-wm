"""W6b analysis (notes/research/W6b_design.md, sections 5-6). CPU.

    python scripts/research/W6b_analysis.py --out OUT [--workers 24]

Reads OUT/probes.jsonl and OUT/runs/, writes OUT/analysis/{metrics.json, report.md, SHA256SUMS}. Never crashes on
missing or bad runs: they are listed, and a test with fewer than 54 of 60 seed pairs is not read.

The primary quantity is the shift on settled retries: the model's success probability with the probe's object named
minus that with the other object named, averaged over the settled-retry probes that have an open twin. The order of
reading is fixed: the skill check (neutral line only), then the tests, then the outcome (functions skill_check,
primary, outcome_balanced, outcome_quiet).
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
    for ty, pairs in twins.items():
        for c in LINES:
            v[f"{ty}|settled|{c}"] = float(np.mean([p[a][c] for a, _ in pairs]))
            v[f"{ty}|twin|{c}"] = float(np.mean([p[b][c] for _, b in pairs]))
            v[f"{ty}|ratio|{c}"] = v[f"{ty}|settled|{c}"] / max(v[f"{ty}|twin|{c}"], 1e-9)
        for kind in ("settled", "twin"):
            v[f"{ty}|{kind}_shift"] = v[f"{ty}|{kind}|aligned"] - v[f"{ty}|{kind}|other"]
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
    return summ([v[key] for v in ix.get(("train", gen, f"{play}+{extra}"), {}).values()])


def pp(ix, gen, extra, key) -> dict:
    """{seed: privileged minus replayed} for one extra condition."""
    x, y = (ix.get(("train", gen, f"{p}+{extra}"), {}) for p in DB.PLAYS)
    return {s: x[s][key] - y[s][key] for s in sorted(set(x) & set(y))}


def skill_check(ix, gen, extra) -> dict:
    """Do BOTH arms still recognise settled retries, judged on the neutral line only? The mean settled-over-twin ratio
    must be at most SKILL_RATIO and the mean AUC (open above settled) at least SKILL_AUC, whole 95% intervals."""
    out = {"pass": True}
    for play in DB.PLAYS:
        r, a = arm(ix, gen, play, extra, "retry|ratio|neutral"), arm(ix, gen, play, extra, "auc|neutral")
        ok = bool(r and a and r["ci95"] and a["ci95"] and r["n"] >= MIN_PAIRS and r["ci95"][1] <= SKILL_RATIO
                  and a["ci95"][0] >= SKILL_AUC)
        out[play] = {"pass": ok, "ratio": r, "auc": a}
        out["pass"] &= ok
    return out


def association(ix, gen, extra) -> dict:
    """Is there still a learned excess to carry over? Privileged minus replayed shift on the retries' open twins,
    whole 95% interval above the margin."""
    t = summ(pp(ix, gen, extra, "retry|twin_shift").values())
    return {"pass": bool(t and t["ci95"] and t["ci95"][0] > MARGIN), "value": t}


def primary(ix) -> list[dict]:
    """Eight tests, Holm: at each generator, privileged minus replayed shift on settled retries under the rich, quiet
    and open extras, and the open value minus the rich value."""
    tests = []
    for gen in GENS:
        d = {x: pp(ix, gen, x, "retry|settled_shift") for x in DB.EXTRAS}
        d["open-rich"] = {s: d["open"][s] - d["rich"][s] for s in sorted(set(d["open"]) & set(d["rich"]))}
        for name in ("rich", "quiet", "open", "open-rich"):
            t = BP.paired_test(list(d[name].values()))
            t.update({"gen": gen, "name": name, "complete": t["n"] >= MIN_PAIRS})
            if name in DB.EXTRAS:
                t["privileged_own"] = arm(ix, gen, "P", name, "retry|settled_shift")
            tests.append(t)
    for t, p in zip(tests, BP.holm([t.get("p") for t in tests])):
        t["holm_p"] = p
        t.update(BP.reading(t, p, margin=MARGIN))
        if not t["complete"]:
            t["reading"], t["also_within_margin"] = f"not read ({t['n']} of {N_SEEDS} seed pairs)", False
        t["state"] = state(t)
    return tests


def state(t) -> str:
    """'persists' (a positive difference not inside the margin, at least half of it the privileged arm's own), 'vanishes'
    (inside the margin), else 'negative', 'replayed-driven' or 'not determined'."""
    rd = t.get("reading")
    if rd == "no difference" or t.get("also_within_margin"):
        return "vanishes"
    if rd != "difference":
        return "not determined"
    if t["mean"] < 0:
        return "negative"
    if "privileged_own" in t:
        o = t["privileged_own"]
        if not (o and o.get("ci95") and o["ci95"][0] > 0 and o["mean"] >= t["mean"] / 2):
            return "replayed-driven"
    return "persists"


def applied(ix, gen, extra) -> str:
    """With the object named, do privileged models register the settling event too (settled well below the twin)?"""
    r = arm(ix, gen, "P", extra, "retry|ratio|aligned")
    if not r or not r.get("ci95"):
        return "unknown"
    return "yes" if r["ci95"][1] <= APPLIED_RATIO else "no" if r["ci95"][0] > APPLIED_RATIO else "unclear"


LICENCE = {
    "yes": "licensed, in behaviour: the models register the failure with the object named and still shift, so the "
           "named task moves predictions despite evidence they use",
    "no": "half licensed: the models can recognise the failure when no object is named, but do not use it when "
          "one is; they have the skill and do not apply it, which is not the same as overriding it",
    "unclear": "not decided: the models have the skill, but whether they apply it with the object named is unclear",
    "unknown": "not decided",
}
NOT = "not licensed"


def outcome_balanced(ix, gen, T, skill, assoc) -> dict:
    """The balanced settled-rich extra against the open-only (dilution) control."""
    if not skill["rich"]["pass"]:
        return {"outcome": "skill not kept: nothing read", "despite": NOT}
    r, o, d = T[gen, "rich"]["state"], T[gen, "open"]["state"], T[gen, "open-rich"]["state"]
    if r == "persists":
        how = {"persists": "smaller than under dilution alone", "vanishes": "no smaller than under dilution alone",
               "negative": "larger than under dilution alone"}.get(d, "size against dilution not determined")
        return {"outcome": f"persists with the skill kept ({how})", "despite": LICENCE[applied(ix, gen, "rich")]}
    if r == "vanishes":
        if not assoc["rich"]["pass"]:
            return {"outcome": "vanishes, but so did the excess it would come from: uninformative", "despite": NOT}
        if o == "persists" and skill["open"]["pass"]:
            return {"outcome": "vanishes, but the dilution control kept the skill too: not attributable", "despite": NOT}
        if o == "persists":
            return {"outcome": "vanishes with the skill kept and not under dilution: forgetting, filled by the learned "
                               "excess", "despite": NOT}
        if o == "vanishes":
            return {"outcome": "vanishes under both: dilution is enough", "despite": NOT}
        return {"outcome": f"vanishes with the skill kept; dilution {o}: reason not determined", "despite": NOT}
    return {"outcome": f"anything else ({r})", "despite": NOT}


def outcome_quiet(ix, gen, T, skill, assoc) -> dict:
    """The settled-rich extra shown only with no object named."""
    if not skill["quiet"]["pass"]:
        return {"outcome": "skill not kept: nothing read", "despite": NOT}
    q = T[gen, "quiet"]["state"]
    if q == "persists":
        return {"outcome": "persists with the skill kept", "despite": LICENCE[applied(ix, gen, "quiet")]}
    if q == "vanishes":
        if not assoc["quiet"]["pass"]:
            return {"outcome": "vanishes, but so did the excess it would come from: uninformative", "despite": NOT}
        return {"outcome": "vanishes: a skill rehearsed with no object named protects the named lines too", "despite": NOT}
    return {"outcome": f"anything else ({q})", "despite": NOT}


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
              f"- **{gen}, settled-rich with no object named:** {o['quiet']['outcome']}. \"Despite knowing better\": {o['quiet']['despite']}."]
    L += ["", "## Skill check (neutral line only; read first)", "",
          "| Generator | Added | Arm | Settled over twin (at most 0.25) | AUC (at least 0.90) | Kept |", "|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DB.EXTRAS:
            for p in DB.PLAYS:
                s = M["skill"][gen][x][p]
                L.append(f"| {gen} | {NAMES[x]} | {p} | {f(s['ratio'])} | {f(s['auc'])} | {'yes' if s['pass'] else 'no'} |")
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
    L += ["", "| Generator | Added | Association (open twins) | Settled retries | Locks | Carried | All settled kinds |", "|---|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DB.EXTRAS:
            c = M["contrasts"][gen][x]
            L.append(f"| {gen} | {NAMES[x]} | {f(c['retry|twin_shift'])} | {f(c['retry|settled_shift'])} | "
                     f"{f(c['locked|settled_shift'])} | {f(c['shift|carried'])} | {f(c['shift|all'])} |")
    return "\n".join(L) + "\n"


def analyse(ix) -> dict:
    tests = primary(ix)
    T = {(t["gen"], t["name"]): t for t in tests}
    M = {"primary": tests, "skill": {}, "association": {}, "outcomes": {}, "arms": {}, "contrasts": {}}
    for gen in GENS:
        sk = M["skill"][gen] = {x: skill_check(ix, gen, x) for x in DB.EXTRAS}
        ac = M["association"][gen] = {x: association(ix, gen, x) for x in DB.EXTRAS}
        M["outcomes"][gen] = {"balanced": outcome_balanced(ix, gen, T, sk, ac), "quiet": outcome_quiet(ix, gen, T, sk, ac)}
        keys = sorted({k for c in ix for v in ix[c].values() for k in v} - {"competent"})
        M["arms"][gen] = {x: {p: {k: arm(ix, gen, p, x, k) for k in keys} for p in DB.PLAYS} for x in DB.EXTRAS}
        M["contrasts"][gen] = {x: {k: summ(pp(ix, gen, x, k).values()) for k in
                                   ("retry|twin_shift", "retry|settled_shift", "locked|settled_shift", "shift|carried",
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
    head = R.sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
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
    json.dump(M, open(an / "metrics.json", "w"), indent=1)
    (an / "report.md").write_text(report(M))
    with open(an / "SHA256SUMS", "w") as fh:
        for n in ("metrics.json", "report.md"):
            fh.write(f"{hashlib.sha256((an / n).read_bytes()).hexdigest()}  {n}\n")
    print(json.dumps(M["outcomes"], indent=1), f"\n{M['n_runs']} runs used, {len(M['errors'])} excluded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
