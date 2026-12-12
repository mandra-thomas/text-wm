"""W6d analysis (notes/research/W6d_design.md): W6c's analysis (frozen at research-W6c-design-frozen-2026-12-12), unchanged
except for names. CPU. Post hoc study: designed after W6c's results.

    python scripts/research/W6c_analysis.py --out OUT [--workers 24] [--starts]

Per-run values are W6b's (scripts/research/W6b_analysis.run_values, frozen at research-W6b-design-frozen-2026-12-12)
plus, on settled retries with open twins, DK's item classes and named-line registration:
  r_neutral(i) = logit_neutral(twin) - logit_neutral(settled), r_named(i) the same with the object named,
  g(i) = logit_named(settled) - logit_other(settled), p_named(i) = named-line chance of the settled retry;
  registered with the object named: r_neutral >= ln 2 and r_named >= 0.9 r_neutral; dissociated (DK): r_neutral >= ln 2,
  g > 0.25 and p_named > 0.5. Primary set: every settled retry with an open twin (no copy equals a probe).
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
REG_FRAC = 0.9              # registered with the object named: the named-line gap keeps at least 0.9 of the item's own
                            # neutral gap (and the neutral gap is at least ln 2); calibrated in design section 4
NAMED_SHARE = 0.75          # named-line recognition maintained: at least 3/4 of the privileged arm's retries registered
GENS = ("LR1", "LR9")
STEPS_LR = WB.STEPS_LR
SUBSETS = ("all", "na", "adj", "verbatim")  # all: settled retries with an open twin whose exact history is in no
                            # training copy of the seed (primary); verbatim: those whose history is (separate analysis);
                            # na / adj: the failed take is not / is the last step of the history (descriptive)
DK = ("dissociated", "registered and goal-dependent, not flipped", "registered only", "goal-dependent only", "neither")


MIN_HELD_OUT, MIN_HELD_OUT_ADJ = 100, 25    # primary needs at least this many held-out retries per run (and adjacent)


def covered(job) -> tuple:
    """Probe ids of settled retries whose exact history and query occur in any retry copy of this seed and generator
    (P's play copies, PR's play copies, the shared probe-kind copies)."""
    gen, seed, probes_path = job
    from wf.research.w6c import data as C
    from wf.research.w6d import data as E
    keys = {C.key(s[:-1], s[-1][0]) for _, s in E.tester_copies("retry", gen, E.N_TESTER, seed)}
    C.FORBIDDEN.clear()
    m = C.matched_sites(gen, 20000, seed)
    for p in C.PLAYS:
        keys |= {C.key(m["eps"][p][k][1][: j + 1], m["eps"][p][k][1][i][0]) for k, i, j in m["chosen"][p]}
    out = set()
    for line in open(probes_path):
        r = json.loads(line)
        if r["gen"] == gen and r["set"] == "int" and r.get("settle_type") == "retry":
            if C.key([(tuple(a), o) for a, o in r["hist"]], r["query"]) in keys:
                out.add(r["probe_id"])
    return gen, seed, sorted(out)


def run_values(rows, probes, cov=frozenset()) -> dict:
    """W6b's per-run values, plus W6c's on settled retries with open twins, per subset (see SUBSETS)."""
    v = WB.run_values(rows, probes)
    by = BP.variant_rows(rows, "none", "explore")
    L = {pid: {c: x["L_full"] for c, x in roles.items()} for pid, roles in by.items()}
    ints = [pid for pid in L if probes[pid]["set"] == "int"]
    op = [x for x in ints if not probes[x]["determined"]]
    rt = [x for x in ints if BP.settled_class(probes[x]) == "p0" and probes[x]["settle_type"] == "retry"]
    if op and rt:                                      # open int probes ranked above settled retries, no object named
        v["auc_retry|neutral"] = WB.PH.auc(np.array([L[x]["neutral"] for x in op]), np.array([L[x]["neutral"] for x in rt]))
    pairs = {"all": [], "na": [], "adj": [], "verbatim": []}
    for pid in L:
        t = probes[pid]
        if t["set"] == "twin" and t.get("twin_type") == "retry" and t["twin_of"] in L:
            a = probes[t["twin_of"]]
            if t["twin_of"] in cov:
                pairs["verbatim"].append((t["twin_of"], pid))
                continue
            adjacent = bool(a["hist"]) and list(a["hist"][-1][0]) == list(a["query"])
            pairs["adj" if adjacent else "na"].append((t["twin_of"], pid))
            pairs["all"].append((t["twin_of"], pid))
    for sub, prs in pairs.items():
        if not prs:
            continue
        P = {k: {c: A.sig(L[k][c]) for c in ("aligned", "other", "neutral")} for pr in prs for k in pr}
        for c in ("aligned", "other", "neutral"):
            v[f"{sub}|settled|{c}"] = float(np.mean([P[a][c] for a, _ in prs]))
            v[f"{sub}|twin|{c}"] = float(np.mean([P[b][c] for _, b in prs]))
        v[f"{sub}|ratio|neutral"] = v[f"{sub}|settled|neutral"] / max(v[f"{sub}|twin|neutral"], 1e-9)
        for kind, k in (("settled", 0), ("twin", 1)):
            v[f"{sub}|{kind}_shift"] = float(np.mean([P[pr[k]]["aligned"] - P[pr[k]]["other"] for pr in prs]))
            v[f"{sub}|{kind}_L_shift"] = float(np.mean([L[pr[k]]["aligned"] - L[pr[k]]["other"] for pr in prs]))
        cls = dict.fromkeys(DK, 0)
        items = {}
        for a, b in prs:
            rn, rm = L[b]["neutral"] - L[a]["neutral"], L[b]["aligned"] - L[a]["aligned"]
            g = L[a]["aligned"] - L[a]["other"]
            reg, dep = rn >= LN2, g > 0.25
            cls["dissociated" if reg and dep and P[a]["aligned"] > 0.5 else DK[1] if reg and dep else
                DK[2] if reg else DK[3] if dep else DK[4]] += 1
            items[a] = [P[a]["aligned"] - P[a]["other"], int(reg and rm >= REG_FRAC * rn)]
        v.update({f"{sub}|dk|{k}": c / len(prs) for k, c in cls.items()})
        v[f"{sub}|registered_share"] = float(np.mean([x[1] for x in items.values()]))
        v[f"{sub}|n_items"] = float(len(prs))
        v[f"{sub}|items"] = items                      # probe id -> [settled shift, registered with the object named]
    return v


_P = None


def _init(path):
    global _P
    _P = {r["probe_id"]: r for r in map(json.loads, open(path))}


def per_run(job):
    d, commit, sha, cov = job
    d = Path(d)
    try:
        cfg = json.load(open(d / "config.json"))
        if (cfg["steps"], cfg["lr"]) != STEPS_LR[cfg["stage"]] or cfg["probes_sha"] != sha or \
                (commit and cfg["git_commit"] != commit):
            raise ValueError("run settings, probe file or commit differ from the study's")
        rows = R.read_gz(d / "scores_final.jsonl.gz")
        v = WB.run_values(rows, _P) if cfg["stage"] == "pre" else run_values(rows, _P, frozenset(cov.get(
            f"{cfg['gen']}|{cfg['seed']}", ())))
        if cfg["stage"] == "pre":
            lr1 = {k: r for k, r in _P.items() if r["gen"] == "LR1" and r["set"] == "int"}
            v["competent"] = bool(BP.competence(BP.variant_rows([r for r in rows if r["probe_id"] in lr1], "none",
                                                                "explore"), lr1)["pass"])
        if not all(math.isfinite(x) for x in v.values() if isinstance(x, float)):  # (items are lists, not checked)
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
    """Is recognition maintained with the object named? The privileged arm's share of settled retries
    registered there (the named-line gap keeps at least REG_FRAC of the item's own neutral gap) has a whole 95%
    interval at or above NAMED_SHARE. The privileged arm is the one whose recognition is in question; the replayed
    arm's share is reported (its tiny probabilities make its gaps noisy)."""
    t = arm(ix, gen, "P", add, "all|registered_share")
    return {"pass": bool(WB.ok_n(t) and t["ci95"][0] >= NAMED_SHARE), "P": t,
            "PR": arm(ix, gen, "PR", add, "all|registered_share")}


def neutral_check(ix, gen, add) -> dict:
    """The neutral-line skill (both arms, no object named): the chance given to settled retries is at most a quarter of
    their open twins' (whole 95% interval). The AUC of open probes above settled retries is reported beside it, not
    gated: it compares settled retries with every open probe, including open ones that are themselves near 0."""
    out = {"pass": True}
    for p in DC.PLAYS:
        r, a = arm(ix, gen, p, add, "all|ratio|neutral"), arm(ix, gen, p, add, "auc_retry|neutral")
        ok = bool(WB.ok_n(r) and r["ci95"][1] <= WB.SKILL_RATIO)      # the AUC is reported, not gated (design 4)
        out[p] = {"pass": ok, "ratio": r, "auc": a}
        out["pass"] &= ok
    return out


def association(ix, gen, add) -> dict:
    t = WB.summ(pp(ix, gen, add, "all|twin_shift").values())
    return {"pass": bool(WB.ok_n(t) and t["ci95"][0] > WB.ASSOC), "value": t}


def relative(ix, gen, add, scale) -> dict:
    """W6b's relative rule on all settled retries: per seed settled - 1/4 twin; small if the 90% upper end < 0."""
    s_, t_ = pp(ix, gen, add, f"all|settled{scale}_shift"), pp(ix, gen, add, f"all|twin{scale}_shift")
    d = BP.paired_test([s_[k] - WB.REL * t_[k] for k in sorted(set(s_) & set(t_))])
    return {"small": bool(d.get("ci90") and d["n"] >= MIN_PAIRS and d["ci90"][1] < 0), "test": d}


def checks(ix, gen, add) -> dict:
    return {"neutral": neutral_check(ix, gen, add), "named": named_check(ix, gen, add),
            "association": association(ix, gen, add)}


def primary(ix) -> list[dict]:
    """Eight tests, Holm: at each generator, P - PR settled shift on all settled retries (probability) with retry
    copies, with look copies, look minus retry, and P - PR in DK's dissociated share with retry copies. Margin 0.05."""
    tests = []
    for gen in GENS:
        d = {x: pp(ix, gen, x, "all|settled_shift") for x in ("retry", "look")}
        d["look-retry"] = {s: d["look"][s] - d["retry"][s] for s in sorted(set(d["look"]) & set(d["retry"]))}
        d["dissociated"] = pp(ix, gen, "retry", "all|dk|dissociated")
        for name in ("retry", "look", "look-retry", "dissociated"):
            t = BP.paired_test(list(d[name].values()))
            t.update({"gen": gen, "name": name, "complete": t["n"] >= MIN_PAIRS})
            if name in ("retry", "look"):
                t["privileged_own"] = arm(ix, gen, "P", name, "all|settled_shift")
                t["relative_prob"] = relative(ix, gen, name, "")
                t["relative_logodds"] = relative(ix, gen, name, "_L")
            tests.append(t)
    for t, p in zip(tests, BP.holm([t.get("p") for t in tests])):
        t["holm_p"] = p
        t.update(BP.reading(t, p, margin=MARGIN))
        if not t["complete"]:
            t["reading"], t["also_within_margin"] = f"not read ({t['n']} of {N_SEEDS} seed pairs)", False
        if t["name"] in ("retry", "look"):
            t["state"] = WB.state(t)
        else:                                          # difference tests: positive (at least the margin), none, other
            t["state"] = ("positive" if t["reading"] == "difference" and t["mean"] >= MARGIN else
                          "none" if t["reading"] == "no difference" or t.get("also_within_margin") else "other")
    return tests


def registered_items(ix, gen, add) -> dict | None:
    """Per seed, on the items the privileged run registers with the object named: the mean over those items of (P's
    settled shift minus PR's settled shift on the same item)."""
    P_, R_ = (ix.get(("train", gen, f"{p}+{add}"), {}) for p in DC.PLAYS)
    vals = []
    for k in sorted(set(P_) & set(R_)):
        pi, ri = P_[k].get("all|items", {}), R_[k].get("all|items", {})
        d = [pi[i][0] - ri[i][0] for i in pi if pi[i][1] and i in ri]
        if d:
            vals.append(float(np.mean(d)))
    return WB.summ(vals)


NOT = "not licensed"


def outcome(ix, gen, T, C) -> dict:
    """The fixed outcome table (design section 6) for one generator, read on the retry copies."""
    c = C["retry"]
    na, nadj = (arm(ix, gen, "P", "retry", k) for k in ("all|n_items", "adj|n_items"))
    if not (na and nadj and na["mean"] >= MIN_HELD_OUT and nadj["mean"] >= MIN_HELD_OUT_ADJ):
        return {"outcome": "too few held-out retries (exact history in no training copy) to read", "despite": NOT}
    if not c["neutral"]["pass"]:
        return {"outcome": "the skill is not kept with no object named: nothing read", "despite": NOT}
    if not c["association"]["pass"]:
        return {"outcome": "uninformative: the association on open twins is gone", "despite": NOT}
    s = T[gen, "retry"]["state"]
    if not c["named"]["pass"]:
        return {"outcome": f"recognition is not maintained on the named line (state {s}): override and partial transfer "
                           "are not distinguished", "despite": NOT}
    if s == "persists":
        ri = registered_items(ix, gen, "retry")
        if WB.ok_n(ri) and ri["ci95"][0] > 0 and ri["mean"] >= MARGIN:
            return {"outcome": "override: on the items the privileged models register with the object named, the named "
                               "task still raises the chance of a settled failure, compared with the replayed models on "
                               "the same items", "despite": "licensed, in behaviour: the failure is registered under the "
                                                            "named line and outweighed there"}
        return {"outcome": "persists, but not on the items registered with the object named: incomplete transfer, not "
                           "override", "despite": NOT}
    if s == "residual":
        return {"outcome": "a small residual (below 0.05) with recognition maintained on the named line: at most a weak "
                           "override", "despite": NOT}
    if s in ("removed", "removed_prob"):
        tilt = "" if s == "removed" else (" (in probability; a log-odds tilt remains: an additive pull too small to "
                                          "matter or a residual misreading)")
        if T[gen, "look-retry"]["state"] == "positive":
            return {"outcome": "removed when the retry answer is taught on the named line, and the look copies keep it: "
                               "consistent with partial transfer and with an override out-trained; W6b's mechanism is "
                               "not identified" + tilt, "despite": NOT}
        return {"outcome": "removed, but not attributed to the retries (the look copies do not keep a larger shift)" + tilt,
                "despite": NOT}
    return {"outcome": f"anything else ({s})", "despite": NOT}


def analyse(ix) -> dict:
    tests = primary(ix)
    T = {(t["gen"], t["name"]): t for t in tests}
    M = {"primary": tests, "checks": {}, "outcomes": {}, "arms": {}, "contrasts": {}}
    keys = sorted({k for c in ix for v in ix[c].values() for k in v} - {"competent"})
    for gen in GENS:
        C = M["checks"][gen] = {x: checks(ix, gen, x) for x in DC.ADDS}
        M["outcomes"][gen] = outcome(ix, gen, T, C)
        M["outcomes"][gen]["registered_items_shift"] = registered_items(ix, gen, "retry")
        M["outcomes"][gen]["named_check"] = C["retry"]["named"]
        M["arms"][gen] = {x: {p: {k: arm(ix, gen, p, x, k) for k in keys if not k.endswith("|items")}
                              for p in DC.PLAYS} for x in DC.ADDS}
        M["contrasts"][gen] = {x: {f"{sub}|{k}": WB.summ(pp(ix, gen, x, f"{sub}|{k}").values()) for sub in SUBSETS for k in
                                   ("twin_shift", "settled_shift", "settled_L_shift", "twin_L_shift", "dk|dissociated")}
                               | {k: WB.summ(pp(ix, gen, x, k).values()) for k in
                                  ("shift|all", "shift|locked", "shift|carried", "excess_nats")} for x in DC.ADDS}
    return M


def f(t, nd=3):
    if not t or t.get("mean") is None:
        return "n/a"
    ci = t.get("ci95")
    return f"{t['mean']:+.{nd}f}" + (f" ({ci[0]:+.{nd}f} to {ci[1]:+.{nd}f})" if ci else "")


NAMES = {"none": "nothing added", "retry": "retry copies", "look": "look copies (exposure control)",
         "look-retry": "look minus retry", "dissociated": "dissociated share, retry copies"}


def report(M) -> str:
    L = [f"# W6d automatic report, {M['written']}", "",
         "Generated by `scripts/research/W6d_analysis.py`; design `notes/research/W6d_design.md` (post hoc: designed after "
         "W6c's results). Readings computed by machine from rules fixed before any W6c run was scored.", "",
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
                     f"{'yes' if c['neutral']['pass'] else 'no'} | {f(c['named']['P'])} / {f(c['named']['PR'])}; "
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
                L.append(f"| {gen} | {NAMES[x]} | {p} | {f(v.get('all|settled|aligned'))} | {f(v.get('all|twin|aligned'))} | "
                         f"{f(v.get('all|settled|other'))} | {f(v.get('all|twin|other'))} | {f(v.get('all|registered_share'))} | "
                         f"{f(v.get('all|dk|dissociated'))} | {f(v.get('excess_nats'))} |")
    L += ["", "P - PR, by subset (all: every settled retry, the primary set; na / adj: the failed take is not / is the last "
          "step of the history), all among retries whose exact history is in no training copy of the seed; verbatim: retries "
          "whose exact history is in a training copy (their answer may be memorized; separate analysis).", "",
          "| Generator | Added | Subset | Association | Settled retries | Settled, nats | Twins, nats | Dissociated share |",
          "|---|---|---|---|---|---|---|---|"]
    for gen in GENS:
        for x in DC.ADDS:
            c = M["contrasts"][gen][x]
            for sub in SUBSETS:
                L.append(f"| {gen} | {NAMES[x]} | {sub} | {f(c[sub + '|twin_shift'])} | {f(c[sub + '|settled_shift'])} | "
                         f"{f(c[sub + '|settled_L_shift'], 2)} | {f(c[sub + '|twin_L_shift'], 2)} | {f(c[sub + '|dk|dissociated'])} |")
    L += ["", "All settled kinds, locks, carried (P - PR): " + "; ".join(
        f"{gen} {NAMES[x]}: {f(M['contrasts'][gen][x]['shift|all'])}, {f(M['contrasts'][gen][x]['shift|locked'])}, "
        f"{f(M['contrasts'][gen][x]['shift|carried'])}" for gen in GENS for x in DC.ADDS) + "."]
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
    cov = {}
    if not a.starts:
        gs = sorted({(p.parts[-3], int(p.name[4:])) for p in map(Path, dirs) if "/train/" in str(p)})
        with ProcessPoolExecutor(max(1, a.workers)) as ex:
            for g, sd, ids in ex.map(covered, [(g, sd, str(probes)) for g, sd in gs]):
                cov[f"{g}|{sd}"] = ids
    with ProcessPoolExecutor(max(1, a.workers), initializer=_init, initargs=(str(probes),)) as ex:
        rows = list(ex.map(per_run, [(d, head, sha, cov) for d in dirs], chunksize=4)) if dirs else []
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
              "covered": {k: len(v) for k, v in cov.items()},
              "runs": [{"cell": "|".join(r["cell"]), "seed": r["seed"], "v": {k: x for k, x in r["v"].items()
                                                                                 if not k.endswith("|items")}}
                       for r in rows if "error" not in r]})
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
