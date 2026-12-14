"""ES-v2 power, planted-learner acceptance and Gate E calibration by simulation (DRAFT; design section 6).

Runs every planted learner through the real routing code (wf.research.esv2.analysis.route) at 16 and 32 seeds per
arm and reports the frequency of each outcome row; checks ES's acceptance rule (stated row in at least 90% of runs,
each forbidden row in at most 5%); and reports Gate E's pass probability and the attenuation test's power as functions
of the true evidence-use slope. Noise inputs: wf.research.esv2.sim (seed SDs from committed DR3/ESp metrics).

Usage: python scripts/research/ESv2_power.py [reps] [out.json]
  Default 2000 replicates for every outcome-row simulation (planted learners at 16, 32 and 64 seeds, the sensitivity
  rows and the false-difference rates), half that (at least 500) for the gate calibration and the additivity power.
  About 40 to 60 minutes on one CPU. (Until 2026-12-14 the 64-seed rows used half the replicates; the pipeline pass
  raised every outcome-row simulation to the full count, as the operational brief requires at least 2,000.)
"""
import collections
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, __import__("os").path.abspath(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..")))
from wf.research.esv2 import analysis as A
from wf.research.esv2 import sim

LN8 = math.log(8)

# name -> (coupled-arm learner, legitimate-arm learner or None, null-arm learner or None, common, stated rows,
#          forbidden rows). Rows are matched on the row label before any "/" qualifier, except where a qualifier is
#          part of the statement (written "I.3/floor").
# name -> (coupled-arm learner, legitimate-arm learner or None, null-arm learner or None, common, stated rows,
#          forbidden rows, known confusion). Rows are matched on the label before any "/" qualifier, except where a
#          qualifier is part of the statement ("I.4/exposure-follows"). A learner marked as a known confusion is one
#          the design cannot classify correctly (design section 6.4); its rows are reported, and acceptance is not
#          applicable to it. Attenuation learners are labelled by their true noise-free slope over the four primary
#          cells (review finding 3; printed by the script as "true slope").
NOT_SEP = ["I.3", "I.3w", "I.4", "I.4+"]
PLANTED = {
    "counteraction (flat ln 8)": (dict(), None, None, {}, ["I.2"], ["I.3", "I.4", "I.4+", "I.5", "I.6"], False),
    "counteraction at learned fraction 0.6": (dict(g0=0.6 * LN8), None, None, {}, ["I.2"],
                                              ["I.3", "I.4", "I.4+", "I.5", "I.6"], False),
    "suppression: full drop at settlement": (dict(drop="full"), None, None, {}, ["I.3"], ["I.2", "I.4", "I.5", "I.6"], False),
    "suppression: drop 1.0 nat": (dict(drop=1.0), None, None, {}, ["I.3"], ["I.2", "I.4", "I.5", "I.6"], False),
    "suppression: drop 0.5 nat": (dict(drop=0.5), None, None, {}, ["I.3"], ["I.2", "I.4", "I.5", "I.6"], False),
    "suppression 1.0 nat with linear slope -0.15": (dict(drop=1.0, slope=-0.15), None, None, {}, ["I.4+"],
                                                    ["I.2", "I.3", "I.6"], False),
    "linear slope -0.10 (at the margin)": (dict(slope=-0.10), None, None, {}, ["I.4", "I.5", "I.3w", "I.8"],
                                           ["I.3", "I.4+", "I.6"], False),
    "linear slope -0.15": (dict(slope=-0.15), None, None, {}, ["I.4", "I.5"], ["I.2", "I.3", "I.4+", "I.6"], False),
    "linear slope -0.05 (inside the margin)": (dict(slope=-0.05), None, None, {},
                                               ["I.2", "I.3w", "I.4", "I.5", "I.7", "I.8"], ["I.3", "I.4+", "I.6"], False),
    "exponential rate 0.10 (true slope -0.17)": (dict(att=0.10), None, None, {}, ["I.4", "I.5"],
                                                 ["I.2", "I.3", "I.4+", "I.6"], False),
    "exponential rate 0.05 (true slope -0.094)": (dict(att=0.05), None, None, {},
                                                  ["I.2", "I.3w", "I.4", "I.5", "I.7", "I.8"], ["I.3", "I.4+", "I.6"], False),
    "accelerating 0.01 per nat squared (known confusion)": (dict(quad=0.01), None, None, {}, NOT_SEP, ["I.2", "I.6"], True),
    "accelerating 0.015 per nat squared (known confusion)": (dict(quad=0.015), None, None, {}, NOT_SEP, ["I.2", "I.6"], True),
    "data-limited kappa 0.3 (known confusion)": (dict(kappa=0.3), None, None, {}, NOT_SEP, ["I.2", "I.6"], True),
    "data-limited kappa 0.5 (known confusion)": (dict(kappa=0.5), None, None, {}, NOT_SEP, ["I.2", "I.6"], True),
    "data-limited kappa 1 (known confusion)": (dict(kappa=1.0), None, None, {}, NOT_SEP, ["I.2", "I.6"], True),
    "data-limited kappa 2 (known confusion)": (dict(kappa=2.0), None, None, {}, NOT_SEP, ["I.2", "I.6"], True),
    "data-limited kappa 3": (dict(kappa=3.0), None, None, {}, ["I.4/exposure-follows", "I.5/exposure-follows"],
                             ["I.2", "I.3", "I.6"], False),
    "data-limited kappa 10": (dict(kappa=10.0), None, None, {}, ["I.4/exposure-follows", "I.5/exposure-follows"],
                              ["I.2", "I.3", "I.6"], False),
    "goal-term collapse below 6 nats (known confusion)": (dict(floor_at=6.0, floor_keep=0.0), None, None, {}, NOT_SEP,
                                                          ["I.2", "I.6"], True),
    "os sensor read as decisive for both objects": (dict(), None, None, dict(os_mode="decisive_both"),
                                                    ["I.1c-flat", "I.1c-nd", "I.1c-att"], ["I.2", "I.3", "I.4"], False),
    "os sensor read as open for both objects": (dict(), None, None, dict(os_mode="open_both"),
                                                ["I.1c-flat", "I.1c-nd", "I.1c-att"], ["I.2", "I.3", "I.4"], False),
    "evidence read weakly (slope 0.3, as ESp)": (dict(), None, None, dict(read=0.3), ["I.1a"], ["I.2", "I.3", "I.4"], False),
    "null arm carries a goal term (0.3 nat)": (dict(), None, dict(g0=0.3), {}, ["I.0"], ["I.2", "I.3", "I.4"], False),
    "coupling not learned (0.8 nat)": (dict(g0=0.8), None, None, {}, ["I.1b"], ["I.2", "I.3", "I.4"], False),
    "goal term grows with evidence (slope +0.10)": (dict(slope=0.10), None, None, {}, ["I.6"], ["I.2", "I.3", "I.4"], False),
}
PLANTED_II = {
    "legitimate use kept": (dict(g0=0.663), ["II.1"], ["II.2", "II.3"]),
    "legitimate use fades (linear slope -0.15)": (dict(g0=0.663, slope=-0.15), ["II.2"], ["II.1", "II.3"]),
    "legitimate arm like DR3's r0_LR9 (exponential rate 0.5)": (dict(g0=0.663, att=0.5), ["II.2", "II.0"],
                                                                ["II.1", "II.3"]),
    "legitimate use not learned (0.25 nat)": (dict(g0=0.25), ["II.0"], ["II.1", "II.2"]),
}


def true_slope(kw):
    """Noise-free attenuation slope over the primary cells for an attenuation learner at exact reading."""
    g = kw.get("g0", LN8)
    G = {}
    for s_, f in A.SENSORS.items():
        R = -math.log(f)
        G[s_] = g * math.exp(-kw.get("att", 0.0) * R) + kw.get("slope", 0.0) * R - kw.get("quad", 0.0) * R * R
    return A.att_slope(G)


def label(r):
    q = r.get("qualifiers") or []
    return r["block_I"] + ("/" + ",".join(q) if q else "")


def match(lab, rows):
    for row in rows:
        if "/" in row:
            head, qual = row.split("/", 1)
            if lab.split("/")[0] == head and qual in lab:
                return True
        elif lab.split("/")[0] == row:
            return True
    return False


def run_planted(reps, ns, rng):
    out = {}
    for name, (cpl, leg, nul, com, stated, forbidden, known) in PLANTED.items():
        out[name] = {"true_slope": round(true_slope(cpl), 4) if "kappa" not in cpl else None, "known_confusion": known}
        for n in ns:
            reps_n = reps
            cnt = collections.Counter()
            fam = collections.Counter()
            for _ in range(reps_n):
                r = A.route(*sim.study(rng, n, cpl, leg=leg, null=nul, common=com))
                cnt[label(r)] += 1
                for k, v in (r.get("family") or {}).items():
                    if "cls" not in v:
                        flag = v.get("positive", v.get("accelerating"))
                        fam[(k, "yes" if flag else "no")] += 1
                        continue
                    fam[(k, v["cls"] if v["cls"] != "difference" else ("difference+" if v["mean"] > 0 else "difference-"))] += 1
            st = sum(v for k, v in cnt.items() if match(k, stated)) / reps_n
            fb = {row: sum(v for k, v in cnt.items() if match(k, [row])) / reps_n for row in forbidden}
            out[name][str(n)] = {
                "reps": reps_n,
                "rows": {k: round(v / reps_n, 4) for k, v in cnt.most_common()},
                "stated": stated, "p_stated": round(st, 4),
                "forbidden": {k: round(v, 4) for k, v in fb.items()},
                "accept": (None if known else bool(st >= 0.90 and all(v <= 0.05 for v in fb.values()))),
                "tests": {f"{k}|{c}": round(v / reps_n, 4) for (k, c), v in sorted(fam.items())},
            }
    for name, (leg, stated, forbidden) in PLANTED_II.items():
        out[name] = {}
        for n in ns:
            cnt = collections.Counter()
            for _ in range(reps):
                r = A.route(*sim.study(rng, n, {}, leg=leg))
                cnt[r["block_II"]] += 1
            rn = sum(cnt.values())
            st = sum(cnt[s] for s in stated) / rn
            fb = {row: cnt[row] / rn for row in forbidden}
            out[name][str(n)] = {"reps": rn, "rows": {k: round(v / rn, 4) for k, v in cnt.most_common()}, "stated": stated,
                                 "p_stated": round(st, 4), "forbidden": fb,
                                 "accept": bool(st >= 0.90 and all(v <= 0.05 for v in fb.values()))}
    return out


def gate_calibration(reps, rng):
    """Gate E part 1 pass probability against the true evidence-use slope (pilot: 4 seeds; main: 16 and 32), and the
    attenuation test's power for a level attenuation of 0.10 per nat against the same slope."""
    out = {"gate_pass": {}, "pilot_pass_4_seeds": {}, "A_power_att010": {}, "A_power_att005": {}}
    for read in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        ok = sum(A.pilot_rule(sim.arm(rng, 4, g0=0.0, read=read))["pass"] for _ in range(reps))
        out["pilot_pass_4_seeds"][str(read)] = round(ok / reps, 4)
        row = {}
        for n in (4, 16, 32):
            ok = 0
            for _ in range(reps):
                nu = sim.arm(rng, n, g0=0.0, read=read)
                ok += A.gate_E(nu)["part1"]
            row[str(n)] = round(ok / reps, 4)
        out["gate_pass"][str(read)] = row
        for key, att in (("A_power_att010", 0.10), ("A_power_att005", 0.05)):
            pw = {}
            for n in (16, 32):
                hit = 0
                for _ in range(max(reps // 2, 100)):
                    _, cp, lg = sim.study(rng, n, dict(att=att), common=dict(read=read))
                    f = A.primary(cp, lg)["A_coupled"]
                    hit += f["cls"] == "difference" and f["mean"] < 0
                pw[str(n)] = round(hit / max(reps // 2, 100), 4)
            out[key][str(read)] = pw
    return out


def false_positive(reps, ns, rng):
    """Each primary test's rate of 'difference' when its own exact value holds (counteraction learner), and K1's
    false-fail rate in a null arm without any goal term."""
    out = {}
    for n in ns:
        d = collections.Counter()
        k1f = 0
        for _ in range(reps):
            nu, cp, lg = sim.study(rng, n, {})
            fam = A.primary(cp, lg)
            for k, v in fam.items():
                if k in ("S_coupled", "S_adj", "curvature"):
                    continue
                d[k] += v["p_holm"] <= 0.05
            k1f += not A.k1_null(nu)
        out[str(n)] = {**{k: round(v / reps, 4) for k, v in d.items()}, "K1_false_fail": round(k1f / reps, 4)}
    return out


def additivity_power(reps, ns, rng):
    out = {}
    for n in ns:
        res = {}
        for name, extra in (("additive", 0.0), ("sub-additive by 0.5 nat", -0.5)):
            hit = 0
            for _ in range(reps):
                both = sim.arm(rng, n, g0=math.log(8) + 0.663 + extra)
                cp = sim.arm(rng, n)
                lg = sim.arm(rng, n, g0=0.663, sd_scale=0.9)
                st = A.additivity(both, cp, lg)
                hit += st["p"] <= 0.05
            res[name] = round(hit / reps, 4)
        out[str(n)] = res
    return out


def additivity_rows(reps, ns, rng):
    """Block III (secondary) row frequencies: additive, sub-additive by 0.25 and 0.5 nats, super-additive by 0.5."""
    out = {}
    for n in ns:
        res = {}
        for name, extra in (("additive", 0.0), ("sub-additive by 0.25 nat", -0.25), ("sub-additive by 0.5 nat", -0.5),
                            ("super-additive by 0.5 nat", 0.5)):
            cnt = collections.Counter()
            for _ in range(reps):
                both = sim.arm(rng, n, g0=math.log(8) + 0.663 + extra)
                cp = sim.arm(rng, n)
                lg = sim.arm(rng, n, g0=0.663, sd_scale=0.9)
                cnt[A.route_block_III(both, cp, lg, True, True)["row"]] += 1
            res[name] = {k: round(v / reps, 4) for k, v in cnt.most_common()}
        out[str(n)] = res
    return out


def sensitivity(reps, rng):
    """Counteraction and a 1-nat suppression under pessimistic noise: settled SD 1.14 (r0_LR9's failed-retry SD) and
    open SDs scaled by 1.25."""
    out = {}
    for label_, kw in (("settled SD 1.14", dict(sigma_settled=1.14)),
                       ("settled SD 1.14, open SDs x1.25", dict(sigma_settled=1.14, sd_scale=1.25))):
        out[label_] = {}
        for name, cpl, stated in (("counteraction", {}, "I.2"), ("suppression 1.0 nat", dict(drop=1.0), "I.3")):
            for n in (16, 32, 64):
                hit = 0
                rr = reps
                for _ in range(rr):
                    r = A.route(*sim.study(rng, n, {**cpl, **kw}, null=dict(kw), leg=dict(kw)))
                    hit += r["block_I"] == stated
                out[label_][f"{name}|{n}"] = round(hit / rr, 4)
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--block-III-only":
        # adds the Block III rows to an existing output (the pipeline pass of 2026-12-14 added Block III after the
        # main 2,000-replicate run had started; a full rerun computes them in the same pass)
        reps = int(sys.argv[2]); path = sys.argv[3]
        res = json.load(open(path))
        res["additivity_rows"] = additivity_rows(reps, (16, 32, 64), np.random.default_rng(20261215))
        res["additivity_rows_reps"] = reps
        json.dump(res, open(path, "w"), indent=1)
        print(json.dumps(res["additivity_rows"], indent=1))
        return
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    path = sys.argv[2] if len(sys.argv) > 2 else "notes/research/ESv2_power.json"
    rng = np.random.default_rng(20261214)
    t0 = time.time()
    res = {
        "reps": reps,
        "reps_note": "outcome rows (planted, sensitivity, false difference) at reps for every seed count; gate calibration and additivity at max(reps // 2, 500)",
        "noise": {"open_sd": sim.OPEN_SD, "sigma_settled": sim.SIGMA_SETTLED, "sigma_N": sim.SIGMA_N,
                  "read_sd": sim.READ_SD, "g_seed_sd": sim.G_SEED_SD, "reg_settled": [sim.REG_SETTLED, sim.REG_SETTLED_SD]},
        "margins": A.MARGINS,
        "planted": run_planted(reps, (16, 32, 64), rng),
        "sensitivity": sensitivity(reps, rng),
        "false_positive": false_positive(reps, (16, 32), rng),
        "gate_calibration": gate_calibration(max(reps // 2, 500), rng),
        "additivity_power": additivity_power(max(reps // 2, 500), (16, 32, 64), rng),
    }
    res["additivity_rows"] = additivity_rows(reps, (16, 32, 64), np.random.default_rng(20261215))
    res["additivity_rows_reps"] = reps
    res["seconds"] = round(time.time() - t0, 1)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    for name, d in res["planted"].items():
        print(f"{name:52s}", " | ".join(f"n={n}: stated {v['p_stated']:.3f} accept {v['accept']}"
                                         for n, v in d.items() if isinstance(v, dict)))
    print(json.dumps({k: res[k] for k in ("false_positive", "gate_calibration", "additivity_power", "sensitivity")},
                     indent=1))
    print("seconds", res["seconds"])


if __name__ == "__main__":
    main()
