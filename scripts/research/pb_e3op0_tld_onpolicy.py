"""PB-E3-OP0, section 6 (post hoc, descriptive): TLD M10's observed R on B2's stored on-policy probe sets, from the
stored per-probe scores, beside the exact source-posterior (episode mixture) and step-mixture R on the same probes.
Method fixed in notes/research/PB_E3OP0_prediction_record.md section 6 before any score was opened. CPU, seconds.

    python scripts/research/pb_e3op0_tld_onpolicy.py --root $R --pred notes/research/PB_E3_analysis/OP0/predictions_op0.json \
        --out notes/research/PB_E3_analysis/OP0/tld_onpolicy_observed.json

Does not change TLD's frozen reading. Every score file is checked against its archive manifest before use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = list(range(3, 15))
GENS = ("LR1", "LR9")
SETS = {"RAND": "int", "B2_onpol_P": "onpol_P", "B2_onpol_S": "onpol_S", "B2_onpol_PR": "onpol_PR"}
ARMS = ("S", "P", "M10")


def manifest(path: Path) -> dict:
    out = {}
    for line in open(path):
        h, f = line.split(None, 1)
        out[f.strip().lstrip("./")] = h
    return out


def load(path: Path, want: str) -> dict:
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == want, path
    out = {}
    for line in b.decode().splitlines():
        r = json.loads(line)
        if r.get("tag_mode", "none") == "none":
            out[(r["probe_id"], r["role"])] = float(r["L_full"])
    return out


def lg(q: float) -> float:
    q = min(max(q, 1e-9), 1 - 1e-9)
    return math.log(q / (1 - q))


def summ(v) -> dict:
    v = np.asarray(v, float)
    n = len(v)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return {"mean": float(v.mean()), "lo95": float(v.mean() - h), "hi95": float(v.mean() + h), "n": n,
            "per_seed": [round(float(x), 4) for x in v]}


def wm(v, w, m):
    return float((v[m] * w[m]).sum() / w[m].sum())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    mt = manifest(a.root / "MANIFEST_TLD_2026-12-15_1459.sha256")
    mb = manifest(a.root / "MANIFEST_B2_2026-12-13_2105.sha256")
    pb = (a.root / "B2/probes/probes.jsonl").read_bytes()
    assert hashlib.sha256(pb).hexdigest().startswith("39bb76e7faa06422"), "B2 probe file hash"
    probes = [p for p in map(json.loads, pb.decode().splitlines()) if not p["determined"]]
    pred = json.load(open(a.pred))
    alpha = pred["alpha_B2mix"]
    res = {"label": "post hoc, descriptive; TLD's frozen reading is unchanged", "n_files_verified": 0, "sets": {}}
    # per world: observed per-probe excess e[arm, seed] on every set
    E, H, IDS = {}, {}, {}
    for gen in GENS:
        z = {}
        for arm in ARMS:
            for s in SEEDS:
                rel = f"runs/OLMo-2-0425-1B/{gen}/{arm}/seed{s}/scores_final.jsonl"
                base, man = (a.root / "TLD", mt) if arm == "M10" else (a.root / "B2", mb)
                z[arm, s] = load(base / rel, man[rel])
                res["n_files_verified"] += 1
        for nm, key in SETS.items():
            pr = [p for p in probes if p["gen"] == gen and p["set"] == key]
            IDS[nm, gen] = [p["probe_id"] for p in pr]
            H[nm, gen] = np.array([p["hist_len"] for p in pr])
            dint = np.array([lg(p["cues"]["aligned"]["ref"]["int"]) - lg(p["cues"]["other"]["ref"]["int"]) for p in pr])
            for arm in ARMS:
                for s in SEEDS:
                    E[nm, gen, arm, s] = np.array([z[arm, s][(i, "aligned")] - z[arm, s][(i, "other")]
                                                   for i in IDS[nm, gen]]) - dint
    # B2-mix: union of onpol_P and onpol_S, weights alpha/200 and (1 - alpha)/200 (section 1)
    W = {}
    for nm in SETS:
        for gen in GENS:
            W[nm, gen] = np.ones(len(H[nm, gen]))
    for gen in GENS:
        H["B2_mix", gen] = np.concatenate([H["B2_onpol_P", gen], H["B2_onpol_S", gen]])
        W["B2_mix", gen] = np.concatenate([np.full(len(H["B2_onpol_P", gen]), alpha[gen] / 200.0),
                                           np.full(len(H["B2_onpol_S", gen]), (1 - alpha[gen]) / 200.0)])
        for arm in ARMS:
            for s in SEEDS:
                E["B2_mix", gen, arm, s] = np.concatenate([E["B2_onpol_P", gen, arm, s], E["B2_onpol_S", gen, arm, s]])
    for nm in list(SETS) + ["B2_mix"]:
        out = {"n_uncertain": {g: int(len(H[nm, g])) for g in GENS}}
        for st in ("overall", "len1to5"):
            per_seed, per_world, num_nats, den_nats = [], {g: [] for g in GENS}, [], []
            ros = {}
            for s in SEEDS:
                rw, nn, dd = [], [], []
                for g in GENS:
                    m = np.ones(len(H[nm, g]), bool) if st == "overall" else H[nm, g] > 0
                    w = W[nm, g]
                    num = wm(E[nm, g, "M10", s], w, m) - wm(E[nm, g, "S", s], w, m)
                    den = wm(E[nm, g, "P", s], w, m) - wm(E[nm, g, "S", s], w, m)
                    rw.append(num / den); per_world[g].append(num / den); nn.append(num); dd.append(den)
                per_seed.append(float(np.mean(rw))); num_nats.append(nn); den_nats.append(dd)
            num_nats, den_nats = np.array(num_nats), np.array(den_nats)
            ex = pred["sets"][nm]["R_pooled"]
            out[st] = {"observed_R": summ(per_seed),
                       "observed_R_per_world": {g: summ(per_world[g]) for g in GENS},
                       "ratio_of_seed_means_per_world": {g: float(num_nats[:, k].mean() / den_nats[:, k].mean())
                                                         for k, g in enumerate(GENS)},
                       "observed_num_nats_per_world": {g: summ(num_nats[:, k]) for k, g in enumerate(GENS)},
                       "observed_den_nats_per_world": {g: summ(den_nats[:, k]) for k, g in enumerate(GENS)},
                       "exact_denominator_nats_per_world": {g: pred["sets"][nm]["denominator_nats"][g]["TLD"][st] for g in GENS},
                       "exact_R_episode_source_posterior": ex["ep10"][st], "exact_R_step": ex["step10"][st],
                       "exact_R_episode_per_world": {g: pred["sets"][nm]["R"][g]["ep10"][st] for g in GENS},
                       "exact_R_step_per_world": {g: pred["sets"][nm]["R"][g]["step10"][st] for g in GENS}}
            o = out[st]["observed_R"]
            for k, v in (("episode", ex["ep10"][st]), ("step", ex["step10"][st])):
                out[st][f"{k}_inside_95"] = bool(o["lo95"] <= v <= o["hi95"])
                out[st][f"{k}_minus_observed"] = float(v - o["mean"])
        res["sets"][nm] = out
    a.out.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main()
    print("files verified", r["n_files_verified"])
    for nm, s in r["sets"].items():
        for st in ("overall", "len1to5"):
            c = s[st]; o = c["observed_R"]
            print(f"{nm:12s} {st:8s} n={s['n_uncertain']} obs R {o['mean']:.3f} [{o['lo95']:.3f},{o['hi95']:.3f}] "
                  f"per world " + " ".join(f"{g} {c['observed_R_per_world'][g]['mean']:.3f}" for g in GENS) +
                  f" | exact episode {c['exact_R_episode_source_posterior']:.3f} step {c['exact_R_step']:.3f}"
                  f" | obs den " + " ".join(f"{g} {c['observed_den_nats_per_world'][g]['mean']:.2f}" for g in GENS) +
                  " exact den " + " ".join(f"{g} {c['exact_denominator_nats_per_world'][g]:.2f}" for g in GENS))
