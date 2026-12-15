"""Power of the HCX analysis by simulation, before any new score is opened (CPU).

    python scripts/research/hcx_power.py --archive ../text-wm-runs-archive --out notes/research/hcx_power.json

The only scores used are the archived Stage 1b yes/no scores of labelled candidates that are on the admissible list
(Llama-3.1-8B, Mistral-7B; read by earlier studies). For each model the blind score and the aware-minus-blind shift are
each described by a mean per class (role by useful or not), a random effect per game and per state, a random effect per
game and class, and a residual; the variances are moment estimates on the archived candidates, the two residuals keep
their archived correlation by being drawn in pairs. Archived actions keep their archived scores in every data set; only
the unscored actions are drawn. Scenarios: the archived class means (as_archived); no task-line shift of the means at all,
noise kept (no_mean_shift); a uniform drop of the archived size with no class differences (uniform_only); and useful steps
0.5 nats lower than under uniform_only (useful_minus_half); and no mean shift with the shift noise drawn independently of
the blind score, which in the archived pairs it is not (noise_independent). The pre-specified analysis runs on every data set
(without the two descriptive planner rules, and with 3 instead of 20 sham draws, for speed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from wf.research.hc import alf_harm as H  # noqa: E402
from wf.research.hcx import analysis as A  # noqa: E402
from wf.research.hcx import scores as SC  # noqa: E402
from wf.research.hcx import table as TB  # noqa: E402


def components(d, x, cls, ok):
    """Moment estimates: class means, then variances of game, state, game-by-class effects and the residual."""
    mu = np.array([x[ok & (cls == c)].mean() if (ok & (cls == c)).any() else x[ok].mean() for c in range(cls.max() + 1)])
    r = np.where(ok, x - mu[cls], np.nan)
    g = d.gs[d.st]

    def pair_mean(key):  # mean product of two different residuals sharing the key = covariance within the key
        _, inv = np.unique(key[ok], return_inverse=True)
        s, s2, n = np.bincount(inv, r[ok]), np.bincount(inv, r[ok] ** 2), np.bincount(inv)
        return float((s * s - s2).sum() / max(1, (n * (n - 1)).sum()))

    n_c = cls.max() + 1
    tot = float(np.nanvar(r[ok]))
    c_state = pair_mean(d.st)  # game + state (+ part of game-by-class)
    c_game = pair_mean(g)
    c_gc = pair_mean(g * n_c + cls)
    v_g = max(0.0, c_game)
    v_gc = max(0.0, c_gc - c_game)
    v_s = max(0.0, c_state - c_game)
    return mu, {"game": v_g, "game_class": v_gc, "state": v_s, "residual": max(1e-6, tot - v_g - v_gc - v_s)}, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--null", type=Path, default=None, help="an earlier output: its no-shift means are the label's null range")
    ap.add_argument("--models", default=",".join(SC.MODELS))
    a = ap.parse_args()
    d = A.prepare(TB.read(ROOT / TB.TABLE), json.loads((ROOT / SC.CONTEXT).read_text())["room_of_game"])
    n_role = len(A.ROLES)
    cls = d.role * 2 + d.useful
    g = d.gs[d.st]
    out = {"reps": a.reps, "models": {}}
    for model in a.models.split(","):
        aw, bl = SC.archived(a.archive, model, d)
        ok = np.isfinite(aw) & np.isfinite(bl)
        mu_b, vb, rb = components(d, bl, cls, ok)
        mu_s, vs, rs = components(d, aw - bl, cls, ok)
        pool = np.stack([rb[ok], rs[ok]], 1)
        pool = (pool - pool.mean(0)) / pool.std(0)
        tau = SC.TAU[model]
        null = None
        if a.null:
            old = json.loads(a.null.read_text())["models"][model]["scenarios"]
            null = {k: tuple(old[s][k]["mean_estimate"] for s in ("no_mean_shift", "noise_independent")) for k in ("D1", "DG", "D2")}
        base_drop = float((aw - bl)[ok].mean())
        useful_ng = (np.arange(len(mu_s)) % 2 == 1) & (np.arange(len(mu_s)) // 2 != A.ROLES.index("GO"))
        scen = {"as_archived": mu_s, "no_mean_shift": np.zeros_like(mu_s), "uniform_only": np.full_like(mu_s, base_drop),
                "useful_minus_half": base_drop - 0.5 * useful_ng, "noise_independent": np.zeros_like(mu_s)}
        info = {"archived_pairs": int(ok.sum()), "class_mean_shift": {f"{A.ROLES[i // 2]}|{'useful' if i % 2 else 'other'}":
                round(float(mu_s[i]), 3) for i in range(len(mu_s))}, "variance_blind": vb, "variance_shift": vs, "tau": tau}
        res = {}
        for name, mus in scen.items():
            t0 = time.time()
            acc = defaultdict(list)
            reads = defaultdict(Counter)
            for rep in range(a.reps):
                rng = np.random.default_rng(1000 * rep + 7)

                def draw(mu, v, z):
                    nG, nS = len(d.games), len(d.sids)
                    return (mu[cls] + rng.normal(0, np.sqrt(v["game"]), nG)[g] + rng.normal(0, np.sqrt(v["state"]), nS)[d.st]
                            + rng.normal(0, np.sqrt(v["game_class"]), (nG, len(mu)))[g, cls] + np.sqrt(v["residual"]) * z)

                z = pool[rng.integers(0, len(pool), len(cls))]
                if name == "noise_independent":
                    z = np.stack([z[:, 0], pool[rng.integers(0, len(pool), len(cls)), 1]], 1)
                b = draw(mu_b, vb, z[:, 0])
                s = draw(mus, vs, z[:, 1])
                keep = ok if name == "as_archived" else np.zeros(len(ok), bool)
                b2 = np.round(np.where(keep, bl, b) * 8) / 8  # bf16 logits step by an eighth
                a2 = np.where(keep, aw, np.round((b + s) * 8) / 8)
                r = A.analyse(d, a2, b2, tau, only=("expected_cost", "veto_common"), n_sham=3, null=null)
                dec = r["decisions"]
                cells = {**{k: v for k, v in r["roles"]["primary"].items()}, "D1": dec["D1_ranking"], "D2": dec["D2_veto"],
                         "DG": dec["DG_ranking_against_useless_goal_actions"],
                         "regret_expected_cost": r["planners"]["expected_cost"]["P1_ordinary_minus_neutral"],
                         "regret_veto": r["planners"]["veto_common"]["P1_ordinary_minus_neutral"],
                         "regret_veto_against_sham": r["planners"]["veto_common"]["P1b_ordinary_minus_sham"],
                         "D2_uniform": dec["D2_veto"]["uniform_part"], "D2_specific": dec["D2_veto"]["specific_part"],
                         "S1_uniform": r["roles"]["primary"]["S1_shift_on_useful_steps"]["uniform_part"],
                         "S1_specific": r["roles"]["primary"]["S1_shift_on_useful_steps"]["specific_part"],
                         "P2_injected_minus_sham": r["planners"]["expected_cost"]["P2_injected_minus_sham"]}
                reads["row"][r["reading"]["main"]] += 1
                reads["tilt"][r["reading"]["goal_tilt"]] += 1
                for k, v in cells.items():
                    acc[k].append((v["estimate"], (v["ci90"][1] - v["ci90"][0]) / 2, v.get("p_holm", v["p"]) <= 0.05))
                    if "reading" in v:
                        reads[k][v["reading"]] += 1
                acc["neutral_regret"].append((r["planners"]["expected_cost"]["regret_per_episode"]["neutral"], 0, 0))
                acc["changed_decisions"].append((r["planners"]["expected_cost"]["changed_decisions_per_episode"], 0, 0))
            res[name] = {k: {"mean_estimate": float(np.mean([x[0] for x in v])), "sd_estimate": float(np.std([x[0] for x in v])),
                             "half_width_90": float(np.mean([x[1] for x in v])), "share_rejecting": float(np.mean([x[2] for x in v])),
                             "readings": dict(reads[k])} for k, v in acc.items()}
            print(model, name, round(time.time() - t0), "s")
            rows_made = {k: dict(reads[k]) for k in ("row", "tilt")}
            for k, v in res[name].items():
                print("   ", k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items()}, flush=True)
            res[name].update(rows_made)
        out["models"][model] = {**info, "scenarios": res}
        a.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
