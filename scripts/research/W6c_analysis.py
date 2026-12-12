"""W6c analysis (notes/research/W6c_design.md, sections 4-6). CPU. Post hoc study: designed after W6b's results.

    python scripts/research/W6c_analysis.py --out OUT [--workers 24] [--starts]

Per-run values are W6b's (scripts/research/W6b_analysis.run_values, frozen at research-W6b-design-frozen-2026-12-12)
plus, on settled retries with open twins, DK's item classes and named-line registration:
  r_neutral(i) = logit_neutral(twin) - logit_neutral(settled), r_named(i) the same with the object named,
  g(i) = logit_named(settled) - logit_other(settled), p_named(i) = named-line chance of the settled retry;
  named-registered: r_named >= ln 2; dissociated (DK): r_neutral >= ln 2, g > 0.25 and p_named > 0.5.
The order of reading is fixed (functions checks, primary, outcome). Writes OUT/analysis/{metrics.json, report.md,
SHA256SUMS}; never crashes on missing or bad runs.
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


WB = _load("W6b_analysis")                    # frozen (W6b)
BP, A = WB.BP, WB.A
from wf.research.w6 import run as R           # noqa: E402
from wf.research.w6c import data as DC        # noqa: E402

N_SEEDS = 60
MIN_PAIRS = 54
MARGIN = 0.05
LN2 = math.log(2)
NAMED_SHARE = 0.75          # named-line recognition maintained: at least 3/4 of settled retries registered there
GENS = ("LR1", "LR9")
STEPS_LR = WB.STEPS_LR


def run_values(rows, probes) -> dict:
    v = WB.run_values(rows, probes)
    by = BP.variant_rows(rows, "none", "explore")
    L = {pid: {c: x["L_full"] for c, x in roles.items()} for pid, roles in by.items()}
    pairs = [(probes[pid]["twin_of"], pid) for pid in L
             if probes[pid]["set"] == "twin" and probes[pid].get("twin_type") == "retry" and probes[pid]["twin_of"] in L]
    cls = {k: 0 for k in ("dissociated", "registered and goal-dependent, not flipped", "registered only",
                          "goal-dependent only", "neither")}
    reg_named, sh_reg = 0, []
    for a, b in pairs:
        rn, rm = L[b]["neutral"] - L[a]["neutral"], L[b]["aligned"] - L[a]["aligned"]
        g = L[a]["aligned"] - L[a]["other"]
        pa = A.sig(L[a]["aligned"])
        reg, dep = rn >= LN2, g > 0.25
        cls["dissociated" if reg and dep and pa > 0.5 else "registered and goal-dependent, not flipped" if reg and dep
            else "registered only" if reg else "goal-dependent only" if dep else "neither"] += 1
        if rm >= LN2:
            reg_named += 1
            sh_reg.append(pa - A.sig(L[a]["other"]))
    n = max(len(pairs), 1)
    v.update({f"dk|{k}": c / n for k, c in cls.items()})
    v["named_registered_share"] = reg_named / n
    if sh_reg:
        v["named_registered_shift"] = float(np.mean(sh_reg))
    return v


_P = None


def _init(path):
    global _P
    _P = {r["probe_id"]: r for r in map(json.loads, open(path))}


def per_run(job):
    d, commit, sha = job
    d = Path(d)
    try:
        cfg = json.load(open(d / "config.json"))
        if (cfg["steps"], cfg["lr"]) != STEPS_LR[cfg["stage"]] or cfg["probes_sha"] != sha or \
                (commit and cfg["git_commit"] != commit):
            raise ValueError("run settings, probe file or commit differ from the study's")
        rows = R.read_gz(d / "scores_final.jsonl.gz")
        v = WB.run_values(rows, _P) if cfg["stage"] == "pre" else run_values(rows, _P)
        if cfg["stage"] == "pre":
            lr1 = {k: r for k, r in _P.items() if r["gen"] == "LR1" and r["set"] == "int"}
            v["competent"] = bool(BP.competence(BP.variant_rows([r for r in rows if r["probe_id"] in lr1], "none",
                                                                "explore"), lr1)["pass"])
        if not all(math.isfinite(x) for x in v.values() if isinstance(x, float)):
            raise ValueError("non-finite value")
        return {"cell": (cfg["stage"], cfg["gen"], cfg["arm"]), "seed": cfg["seed"], "v": v}
    except Exception as e:  # noqa: BLE001
        return {"dir": str(d), "error": repr(e)}


# ------------------------------------------------------------------------------------------ checks and tests

def arm(ix, gen, play, add, key):
    return WB.summ([v.get(key) for v in ix.get(("train", gen, f"{play}+{add}"), {}).values()])


def pp(ix, gen, add, key) -> dict:
    x, y = (ix.get(("train", gen, f"{p}+{add}"), {}) for p in DC.PLAYS)
    return {s: x[s][key] - y[s][key] for s in sorted(set(x) & set(y)) if key in x[s] and key in y[s]}


def named_check(ix, gen, add) -> dict:
    """Is recognition maintained on the named line? In both arms, the share of settled retries whose named-line
    log-odds gap to the twin is at least ln 2 has a whole 95% interval at or above NAMED_SHARE."""
    out = {"pass": True}
    for p in DC.PLAYS:
        t = arm(ix, gen, p, add, "named_registered_share")
        ok = bool(WB.ok_n(t) and t["ci95"][0] >= NAMED_SHARE)
        out[p] = {"pass": ok, "share": t}
        out["pass"] &= ok
    return out


def checks(ix, gen, add) -> dict:
    # W6b's functions take the extra's name and build "<play>+<extra>" cells, which is W6c's naming too
    return {"neutral": WB.skill_check(ix, gen, add), "named": named_check(ix, gen, add),
            "association": WB.association(ix, gen, add)}


def primary(ix) -> list[dict]:
    """Eight tests, Holm: at each generator, P - PR settled-retry shift (probability) with retry copies, with look
    copies, look minus retry, and P - PR in DK's dissociated share with retry copies. Margin 0.05 for all."""
    tests = []
    for gen in GENS:
        d = {x: pp(ix, gen, x, "retry|settled_shift") for x in ("retry", "look")}
        d["look-retry"] = {s: d["look"][s] - d["retry"][s] for s in sorted(set(d["look"]) & set(d["retry"]))}
        d["dissociated"] = pp(ix, gen, "retry", "dk|dissociated")
        for name in ("retry", "look", "look-retry", "dissociated"):
            t = BP.paired_test(list(d[name].values()))
            t.update({"gen": gen, "name": name, "complete": t["n"] >= MIN_PAIRS})
            if name in ("retry", "look"):
                t["privileged_own"] = arm(ix, gen, "P", name, "retry|settled_shift")
                t["relative_prob"] = WB.relative(ix, gen, name, "")
                t["relative_logodds"] = WB.relative(ix, gen, name, "_L")
            tests.append(t)
    for t, p in zip(tests, BP.holm([t.get("p") for t in tests])):
        t["holm_p"] = p
        t.update(BP.reading(t, p, margin=MARGIN))
        if not t["complete"]:
            t["reading"], t["also_within_margin"] = f"not read ({t['n']} of {N_SEEDS} seed pairs)", False
        t["state"] = WB.state(t) if t["name"] != "dissociated" else (
            "positive" if t["reading"] == "difference" and t["mean"] > 0 and not t.get("also_within_margin") else
            "none" if t["reading"] == "no difference" or t.get("also_within_margin") else "other")
    return tests


def registered_items(ix, gen, add) -> dict | None:
    """P's shift on the settled retries it registers on the named line, minus PR's shift on all settled retries."""
    P_, R_ = (ix.get(("train", gen, f"{p}+{add}"), {}) for p in DC.PLAYS)
    return WB.summ([P_[k]["named_registered_shift"] - R_[k]["retry|settled_shift"] for k in sorted(set(P_) & set(R_))
                    if "named_registered_shift" in P_[k]])


def outcome(ix, gen, T, C) -> dict:
    """The fixed outcome table (design section 6) for one generator."""
    c = C["retry"]
    if not c["neutral"]["pass"]:
        return {"outcome": "the skill is not kept with no object named: nothing read", "despite": "not licensed"}
    if not c["association"]["pass"]:
        return {"outcome": "uninformative: the association on open twins is gone", "despite": "not licensed"}
    s = T[gen, "retry"]["state"]
    if not c["named"]["pass"]:
        return {"outcome": f"recognition is not maintained on the named line (state {s}): override and partial transfer "
                           "are not distinguished", "despite": "not licensed"}
    look = T[gen, "look"]["state"]
    if s == "persists":
        ri = registered_items(ix, gen, "retry")
        if WB.ok_n(ri) and ri["ci95"][0] > 0 and ri["mean"] >= MARGIN:
            return {"outcome": "override: the models register the failure with the object named and the named task "
                               "still raises its chance, on the items they register", "despite":
                    "licensed, in behaviour: the failure is registered under the named line and is outweighed there"}
        return {"outcome": "persists, but not on the items registered with the object named: incomplete transfer, not "
                           "override", "despite": "not licensed"}
    if s == "residual":
        return {"outcome": "a small residual (below 0.05) with recognition maintained on the named line: at most a weak "
                           "override", "despite": "not licensed"}
    if s in ("removed", "removed_prob"):
        tilt = "" if s == "removed" else (" (in probability; a log-odds tilt remains: an additive pull too small to "
                                          "matter or a residual misreading)")
        if look in ("removed", "removed_prob"):
            return {"outcome": "removed, but the exposure-matched control removes it too: the added copies, not the "
                               "retries, may be responsible" + tilt, "despite": "not licensed"}
        if look in ("persists", "residual", "in_step"):
            return {"outcome": "partial transfer: once recognition is maintained on the named line itself, the error "
                               "goes, and the exposure-matched control keeps it" + tilt, "despite": "not licensed"}
        return {"outcome": f"removed; the exposure-matched control reads {look}: not attributed" + tilt,
                "despite": "not licensed"}
    return {"outcome": f"anything else ({s})", "despite": "not licensed"}


def analyse(ix) -> dict:
    tests = primary(ix)
    T = {(t["gen"], t["name"]): t for t in tests}
    M = {"primary": tests, "checks": {}, "outcomes": {}, "arms": {}, "contrasts": {}}
    keys = sorted({k for c in ix for v in ix[c].values() for k in v} - {"competent"})
    for gen in GENS:
        C = M["checks"][gen] = {x: checks(ix, gen, x) for x in DC.ADDS}
        M["outcomes"][gen] = outcome(ix, gen, T, C)
        M["outcomes"][gen]["registered_items_shift"] = registered_items(ix, gen, "retry")
        M["arms"][gen] = {x: {p: {k: arm(ix, gen, p, x, k) for k in keys} for p in DC.PLAYS} for x in DC.ADDS}
        M["contrasts"][gen] = {x: {k: WB.summ(pp(ix, gen, x, k).values()) for k in
                                   ("retry|twin_shift", "retry|settled_shift", "retry|settled_L_shift",
                                    "retry|twin_L_shift", "dk|dissociated", "shift|all", "shift|locked",
                                    "shift|carried", "excess_nats")} for x in DC.ADDS}
    return M


def f(t, nd=3):
    if not t or t.get("mean") is None:
        return "n/a"
    ci = t.get("ci95")
    return f"{t['mean']:+.{nd}f}" + (f" ({ci[0]:+.{nd}f} to {ci[1]:+.{nd}f})" if ci else "")


NAMES = {"none": "nothing added", "retry": "retry copies", "look": "look copies (exposure control)",
         "look-retry": "look minus retry", "dissociated": "dissociated share, retry copies"}


def report(M) -> str:
    L = [f"# W6c automatic report, {M['written']}", "",
         "Generated by `scripts/research/W6c_analysis.py`; design `notes/research/W6c_design.md` (post hoc: designed after "
         "W6b's results). Readings computed by machine from rules fixed before any W6c run was scored.", "",
         f"{M['n_runs']} runs used, {len(M['errors'])} excluded" +
         "".join(f"; {e['dir'].split('/runs/')[-1]}: {e['error'][:100]}" for e in M["errors"][:10]) +
         f". Starting models competent: {M['starts']['competent']} of {M['starts']['n']}.", "", "## Outcomes", ""]
    for gen in GENS:
        o = M["outcomes"][gen]
        L.append(f"- **{gen}:** {o['outcome']}. \"Despite knowing better\": {o['despite']}. P's shift on the items it "
                 f"registers with the object named, minus PR's: {f(o['registered_items_shift'])}.")
    L += ["", "## Checks (read first)", "", "| Generator | Added | Neutral-line skill (P / PR ratio; kept) | Named-line registered share (P / PR; maintained) | Association (P - PR on twins; kept) |",
          "|---|---|---|---|---|"]
    for gen in GENS:
        for x in DC.ADDS:
            c = M["checks"][gen][x]
            L.append(f"| {gen} | {NAMES[x]} | {f(c['neutral']['P']['ratio'])} / {f(c['neutral']['PR']['ratio'])}; "
                     f"{'yes' if c['neutral']['pass'] else 'no'} | {f(c['named']['P']['share'])} / {f(c['named']['PR']['share'])}; "
                     f"{'yes' if c['named']['pass'] else 'no'} | {f(c['association']['value'])}; {'yes' if c['association']['pass'] else 'no'} |")
    L += ["", "## Primary tests (Holm over 8; margin 0.05)", "", "| Generator | Test | Estimate (95%) | 90% interval | Holm p | Reading | State | Pairs |",
          "|---|---|---|---|---|---|---|---|"]
    for t in M["primary"]:
        c9, hp = t.get("ci90"), t.get("holm_p")
        L.append(f"| {t['gen']} | {NAMES[t['name']]} | {f(t)} | {f'{c9[0]:+.3f} to {c9[1]:+.3f}' if c9 else 'n/a'} | "
                 f"{'n/a' if hp is None else f'{hp:.2g}'} | {t['reading']} | {t['state']} | {t['n']} |")
    L += ["", "## Descriptive", "", "| Generator | Added | Arm | Settled retry, named | Twin, named | Settled, other | Twin, other | Named-registered share | Dissociated share | Excess, nats |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DC.ADDS:
            for p in DC.PLAYS:
                v = M["arms"][gen][x][p]
                L.append(f"| {gen} | {NAMES[x]} | {p} | {f(v.get('retry|settled|aligned'))} | {f(v.get('retry|twin|aligned'))} | "
                         f"{f(v.get('retry|settled|other'))} | {f(v.get('retry|twin|other'))} | {f(v.get('named_registered_share'))} | "
                         f"{f(v.get('dk|dissociated'))} | {f(v.get('excess_nats'))} |")
    L += ["", "| Generator | Added | P - PR: association | settled retries | settled, nats | twins, nats | dissociated share | all settled kinds | locks | carried |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DC.ADDS:
            c = M["contrasts"][gen][x]
            L.append(f"| {gen} | {NAMES[x]} | {f(c['retry|twin_shift'])} | {f(c['retry|settled_shift'])} | "
                     f"{f(c['retry|settled_L_shift'], 2)} | {f(c['retry|twin_L_shift'], 2)} | {f(c['dk|dissociated'])} | "
                     f"{f(c['shift|all'])} | {f(c['shift|locked'])} | {f(c['shift|carried'])} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--starts", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    probes = out / "probes.jsonl"
    head = (out / "COMMIT").read_text().strip() if (out / "COMMIT").exists() else R.sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    dirs = sorted(str(p.parent) for p in (out / "runs" / ("pre" if a.starts else "")).rglob("DONE") if ".tmp" not in str(p))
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
    for name, text in (("metrics.json", json.dumps(M, indent=1)), ("report.md", report(M))):
        (an / (name + ".tmp")).write_text(text); (an / (name + ".tmp")).rename(an / name)
    with open(an / "SHA256SUMS", "w") as fh:
        for n in ("metrics.json", "report.md"):
            fh.write(f"{hashlib.sha256((an / n).read_bytes()).hexdigest()}  {n}\n")
    print(json.dumps({g: o["outcome"] for g, o in M["outcomes"].items()}, indent=1), f"\n{M['n_runs']} runs used")
    return 0


if __name__ == "__main__":
    sys.exit(main())
