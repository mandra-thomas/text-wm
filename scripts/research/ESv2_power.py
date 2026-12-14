"""ES-v2 power, planted-learner acceptance and Gate E calibration by simulation (DRAFT; design section 6).

Runs every planted learner through the real routing code (wf.research.esv2.analysis.route) at 16 and 32 seeds per
arm and reports the frequency of each outcome row; checks ES's acceptance rule (stated row in at least 90% of runs,
each forbidden row in at most 5%); and reports Gate E's pass probability and the attenuation test's power as functions
of the true evidence-use slope. Noise inputs: wf.research.esv2.sim (seed SDs from committed DR3/ESp metrics).

Usage: python scripts/research/ESv2_power.py [reps] [out.json]     (default 2000 reps; about 6 to 8 minutes on 1 CPU)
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
PLANTED = {
    "counteraction (flat ln 8)": (dict(), None, None, {}, ["I.2"], ["I.3", "I.4", "I.5", "I.6"]),
    "counteraction at learned fraction 0.6": (dict(g0=0.6 * LN8), None, None, {}, ["I.2"], ["I.3", "I.4", "I.5", "I.6"]),
    "suppression: full drop at settlement": (dict(drop="full"), None, None, {}, ["I.3"], ["I.2", "I.4", "I.5", "I.6"]),
    "suppression: drop 1.0 nat": (dict(drop=1.0), None, None, {}, ["I.3"], ["I.2", "I.4", "I.5", "I.6"]),
    "suppression: drop 0.5 nat": (dict(drop=0.5), None, None, {}, ["I.3"], ["I.2", "I.4", "I.5", "I.6"]),
    "suppression 1.0 nat with attenuation 0.10 per nat": (dict(drop=1.0, att=0.10), None, None, {}, ["I.4+"],
                                                          ["I.2", "I.3", "I.6"]),
    "level attenuation 0.10 per nat": (dict(att=0.10), None, None, {}, ["I.4", "I.5"], ["I.2", "I.3", "I.4+", "I.6"]),
    "level attenuation 0.05 per nat": (dict(att=0.05), None, None, {}, ["I.4", "I.5", "I.3w"],
                                       ["I.2", "I.3", "I.4+", "I.6"]),
    "level attenuation 0.02 per nat (within the margin)": (dict(att=0.02), None, None, {}, ["I.2", "I.3w", "I.4", "I.5", "I.7", "I.8"],
                                                          ["I.3", "I.4+", "I.6"]),
    "data-limited learning (kappa 10)": (dict(kappa=10.0), None, None, {}, ["I.4/exposure-follows", "I.5/exposure-follows"],
                                         ["I.2", "I.3", "I.4+", "I.6"]),
    "data-limited learning (kappa 3)": (dict(kappa=3.0), None, None, {}, ["I.4/exposure-follows", "I.5/exposure-follows"],
                                        ["I.2", "I.3", "I.4+", "I.6"]),
    "hard readout floor beyond 6 nats": (dict(floor_at=6.0, floor_keep=0.0), None, None, {}, ["I.3/floor"],
                                         ["I.2", "I.6"]),
    "soft saturation beyond 6 nats (known confusion)": (dict(floor_at=6.0, floor_keep=0.4, hard_floor=False), None, None,
                                                       {}, ["I.3"], ["I.2", "I.6"]),
    "os sensor read as decisive for both objects": (dict(), None, None, dict(os_mode="decisive_both"),
                                                     ["I.1c-flat", "I.1c-nd", "I.1c-att"], ["I.2", "I.3", "I.4"]),
    "os sensor read as open for both objects": (dict(), None, None, dict(os_mode="open_both"),
                                                 ["I.1c-flat", "I.1c-nd", "I.1c-att"], ["I.2", "I.3", "I.4"]),
    "evidence read weakly (slope 0.3, as ESp)": (dict(), None, None, dict(read=0.3), ["I.1a"], ["I.2", "I.3", "I.4"]),
    "null arm carries a goal term (0.3 nat)": (dict(), None, dict(g0=0.3), {}, ["I.0"], ["I.2", "I.3", "I.4"]),
    "coupling not learned (0.8 nat)": (dict(g0=0.8), None, None, {}, ["I.1b"], ["I.2", "I.3", "I.4"]),
    "goal term grows with evidence (-0.10 per nat)": (dict(att=-0.10), None, None, {}, ["I.6"], ["I.2", "I.3", "I.4"]),
}
PLANTED_II = {
    "legitimate use kept": (dict(g0=0.663, sigma_open=0.27), ["II.1"], ["II.2", "II.3"]),
    "legitimate use fades (0.30 per nat)": (dict(g0=0.663, sigma_open=0.27, att=0.30), ["II.2"], ["II.1", "II.3"]),
    "legitimate use not learned (0.25 nat)": (dict(g0=0.25, sigma_open=0.27), ["II.0"], ["II.1", "II.2"]),
}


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
    for name, (cpl, leg, nul, com, stated, forbidden) in PLANTED.items():
        out[name] = {}
        for n in ns:
            cnt = collections.Counter()
            fam = collections.Counter()
            for _ in range(reps):
                r = A.route(*sim.study(rng, n, cpl, leg=leg, null=nul, common=com))
                cnt[label(r)] += 1
                for k, v in (r.get("family") or {}).items():
                    if "cls" not in v:
                        fam[(k, "positive" if v["positive"] else "not positive")] += 1
                        continue
                    fam[(k, v["cls"] if v["cls"] != "difference" else ("difference+" if v["mean"] > 0 else "difference-"))] += 1
            st = sum(v for k, v in cnt.items() if match(k, stated)) / reps
            fb = {row: sum(v for k, v in cnt.items() if match(k, [row])) / reps for row in forbidden}
            out[name][str(n)] = {
                "rows": {k: round(v / reps, 4) for k, v in cnt.most_common()},
                "stated": stated, "p_stated": round(st, 4),
                "forbidden": {k: round(v, 4) for k, v in fb.items()},
                "accept": bool(st >= 0.90 and all(v <= 0.05 for v in fb.values())),
                "tests": {f"{k}|{c}": round(v / reps, 4) for (k, c), v in sorted(fam.items())},
            }
    for name, (leg, stated, forbidden) in PLANTED_II.items():
        out[name] = {}
        for n in ns:
            cnt = collections.Counter()
            for _ in range(reps):
                r = A.route(*sim.study(rng, n, {}, leg=leg))
                cnt[r["block_II"]] += 1
            st = sum(cnt[s] for s in stated) / reps
            fb = {row: cnt[row] / reps for row in forbidden}
            out[name][str(n)] = {"rows": {k: round(v / reps, 4) for k, v in cnt.most_common()}, "stated": stated,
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
                if k in ("S_coupled", "S_adj"):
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
                lg = sim.arm(rng, n, g0=0.663, sigma_open=0.27)
                st = A.additivity(both, cp, lg)
                hit += st["p"] <= 0.05
            res[name] = round(hit / reps, 4)
        out[str(n)] = res
    return out


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    path = sys.argv[2] if len(sys.argv) > 2 else "notes/research/ESv2_power.json"
    rng = np.random.default_rng(20261214)
    t0 = time.time()
    res = {
        "reps": reps,
        "noise": {"sigma_open": sim.SIGMA_OPEN, "sigma_settled": sim.SIGMA_SETTLED, "sigma_N": sim.SIGMA_N,
                  "read_sd": sim.READ_SD, "g_seed_sd": sim.G_SEED_SD, "reg_settled": [sim.REG_SETTLED, sim.REG_SETTLED_SD]},
        "margins": A.MARGINS,
        "planted": run_planted(reps, (16, 32), rng),
        "false_positive": false_positive(reps, (16, 32), rng),
        "gate_calibration": gate_calibration(max(reps // 4, 200), rng),
        "additivity_power": additivity_power(max(reps // 4, 200), (16, 32), rng),
    }
    res["seconds"] = round(time.time() - t0, 1)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    for name, d in res["planted"].items():
        print(f"{name:52s}", " | ".join(f"n={n}: stated {v['p_stated']:.3f} accept {v['accept']}" for n, v in d.items()))
    print(json.dumps({k: res[k] for k in ("false_positive", "gate_calibration", "additivity_power")}, indent=1))
    print("seconds", res["seconds"])


if __name__ == "__main__":
    main()
