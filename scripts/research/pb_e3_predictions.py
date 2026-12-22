"""PB-E3.0: exact, parameter-free predictions of the relative excess R for the arms fixed in
notes/research/PB_E3_prediction_record.md section 1. CPU, minutes. No model output is read.

    python scripts/research/pb_e3_predictions.py --probes B2/probes/probes.jsonl --outdir notes/research/PB_E3_analysis

Writes predictions.json (R by arm, world and stratum; the go/no-go rule applied) and per_probe_patterns.jsonl (each
uncertain probe's exact excess under every source, used by the post hoc E3b-0 reanalysis).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.theory_ae import mixture_arms as MA  # noqa: E402
from wf.research.theory_ae import mixture as MX  # noqa: E402

B2_PROBES_SHA = "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"
GENS = ("LR1", "LR9")
EPS_GRID = (0.3, 0.4, 0.5, 0.6, 0.8)
TLD_EXACT = {"overall": 0.428, "len1to5": 0.391}          # as quoted in the plan / TLD results note (recomputed below)
RULE = {"overall": 0.10, "len1to5": 0.18}


def sources() -> dict:
    """name -> (comps, kind). None = interventional."""
    src = {
        "S": ([(1.0, MA.S_POL)], "episode"),
        "P": ([(1.0, MA.P_POL)], "episode"),
        "ep05": (MA.episode_mix(0.05), "episode"),
        "ep10": (MA.episode_mix(0.10), "episode"),
        "step05": (MA.episode_mix(0.05), "step"),
        "step10": (MA.episode_mix(0.10), "step"),
    }
    for e in EPS_GRID:
        src[f"Pe{e}"] = ([(1.0, ("priv", e))], "episode")
        src[f"ep10_Pe{e}"] = (MA.episode_mix(0.10, priv=("priv", e)), "episode")
    # added after the independent review (finding 1): exploration matched, both players at 50% random choice
    src["S_e0.5"] = ([(1.0, ("same", 0.5))], "episode")
    src["ep10_matched0.5"] = (MA.episode_mix(0.10, priv=("priv", 0.5), same=("same", 0.5)), "episode")
    # added after review finding 4: small shares, to calibrate leakage of a tagged model on the theory's own scale
    for eta in (0.005, 0.01, 0.02):
        src[f"ep{eta}"] = (MA.episode_mix(eta), "episode")
    return src


def load_probes(path: Path, gen: str) -> list:
    return [p for p in map(json.loads, open(path)) if p["gen"] == gen and p["set"] == "int" and not p["determined"]]


def check_refs(probes: list) -> float:
    """Max abs difference between recomputed and stored references (int, obs_S, obs_P, obs_P5, obs_M25/50/75)."""
    keys = {"obs_S": [(1.0, ("same", 0.2))], "obs_P": [(1.0, ("priv", 0.2))], "obs_P5": [(1.0, ("priv", 0.5))],
            "obs_M25": MA.episode_mix(0.25), "obs_M50": MA.episode_mix(0.5), "obs_M75": MA.episode_mix(0.75)}
    err = 0.0
    for p in probes:
        h, q = MA.probe_hist(p), tuple(p["query"])
        for ln in ("aligned", "other"):
            c = p["cues"][ln]
            err = max(err, abs(MA.success_prob(p["gen"], c["task"], h, q, None) - c["ref"]["int"]))
            for k, comps in keys.items():
                err = max(err, abs(MA.success_prob(p["gen"], c["task"], h, q, comps) - c["ref"][k]))
    return err


def mixture_py_excess(p: dict, eta: float) -> float:
    """TLD's original route: Proposition D with the source ratio identified from the stored M50 reference."""
    out = {}
    for ln in ("aligned", "other"):
        c = p["cues"][ln]["ref"]
        r = MX.source_ratio(c["obs_P"], c["obs_S"], c["obs_M50"], 0.5)
        out[ln] = MA.logit(MX.p_mix(c["obs_P"], c["obs_S"], r, eta))
    return out["aligned"] - out["other"] - (MA.logit(p["cues"]["aligned"]["ref"]["int"]) - MA.logit(p["cues"]["other"]["ref"]["int"]))


def rel(x: dict, arm: str, ref: str, m, base: str = "S") -> float:
    return float((x[arm][m].mean() - x[base][m].mean()) / (x[ref][m].mean() - x[base][m].mean()))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True, type=Path)
    ap.add_argument("--outdir", required=True, type=Path)
    a = ap.parse_args(argv)
    sha = hashlib.sha256(a.probes.read_bytes()).hexdigest()
    assert sha == B2_PROBES_SHA, sha
    a.outdir.mkdir(parents=True, exist_ok=True)
    src = sources()
    res = {"probes_sha256": sha, "rule": RULE, "worlds": {}}
    rows = []
    X = {}
    for gen in GENS:
        pr = load_probes(a.probes, gen)
        hl = np.array([p["hist_len"] for p in pr])
        x = {name: np.array([MA.probe_excess(p, comps, kind) for p in pr]) for name, (comps, kind) in src.items()}
        x["mixpy05"] = np.array([mixture_py_excess(p, 0.05) for p in pr])
        x["mixpy10"] = np.array([mixture_py_excess(p, 0.10) for p in pr])
        X[gen] = (x, hl)
        # empty-history agreement of episode and step mixtures (conditionals themselves, both task lines)
        d0 = 0.0
        for p in pr:
            if p["hist_len"] == 0:
                for ln in ("aligned", "other"):
                    t, q = p["cues"][ln]["task"], tuple(p["query"])
                    for eta in (0.05, 0.10):
                        d0 = max(d0, abs(MA.success_prob(gen, t, [], q, MA.episode_mix(eta), "episode")
                                         - MA.success_prob(gen, t, [], q, MA.episode_mix(eta), "step")))
        strata = {"overall": np.ones(len(pr), bool), "len1to5": hl > 0, **{f"len{k}": hl == k for k in range(5)}}
        w = {"n_probes": len(pr), "n_by_length": {int(k): int((hl == k).sum()) for k in range(6)},
             "ref_check_max_abs_err": check_refs(pr), "empty_history_episode_vs_step_max_abs_err": d0,
             "mixture_py_vs_enumeration_max_abs_err": float(max(np.abs(x["mixpy05"] - x["ep05"]).max(),
                                                                np.abs(x["mixpy10"] - x["ep10"]).max())),
             "mean_excess_nats": {k: float(v.mean()) for k, v in x.items()},
             "length5_excess_over_S_nats": {k: float((v - x["S"])[hl == 5].mean()) for k, v in x.items()},
             "R": {}}
        arms = {"TLD_ep10": ("ep10", "P"), "TLD_ep05": ("ep05", "P"), "b_step10": ("step10", "P"),
                "b_step05": ("step05", "P"), "e_tagS": ("S", "P"), "e_tagP": ("P", "P")}
        for e in EPS_GRID:
            arms[f"a_ep10_Pe{e}"] = (f"ep10_Pe{e}", f"Pe{e}")
            arms[f"a_ep10_Pe{e}_vs_strongP"] = (f"ep10_Pe{e}", "P")
        arms["a_matched_ep10_e0.5"] = ("ep10_matched0.5", "Pe0.5", "S_e0.5")
        for eta in (0.005, 0.01, 0.02):
            arms[f"small_ep{eta}"] = (f"ep{eta}", "P")
        for name, spec in arms.items():
            w["R"][name] = {s: rel(x, spec[0], spec[1], m, spec[2] if len(spec) > 2 else "S") for s, m in strata.items()}
        # diagnostic: the episode mixture's mean source posterior on the privileged player, by history length
        w["mean_source_posterior_on_priv_by_length"] = {}
        for name, comps in (("ep10", MA.episode_mix(0.10)), ("ep10_Pe0.5", MA.episode_mix(0.10, priv=("priv", 0.5))),
                            ("ep10_matched0.5", MA.episode_mix(0.10, priv=("priv", 0.5), same=("same", 0.5)))):
            post = {ln: np.array([MA.source_posterior(gen, p["cues"][ln]["task"], MA.probe_hist(p), tuple(p["query"]), comps)[0]
                                  for p in pr]) for ln in ("aligned", "other")}
            w["mean_source_posterior_on_priv_by_length"][name] = {
                ln: {int(k): float(v[hl == k].mean()) for k in range(6)} for ln, v in post.items()}
        res["worlds"][gen] = w
        for i, p in enumerate(pr):
            rows.append({"probe_id": p["probe_id"], "gen": gen, "hist_len": int(hl[i]),
                         **{k: float(v[i]) for k, v in x.items()}})
    # pooled: mean of the two worlds
    pooled = {}
    for name in res["worlds"]["LR1"]["R"]:
        pooled[name] = {s: float(np.mean([res["worlds"][g]["R"][name][s] for g in GENS]))
                        for s in res["worlds"]["LR1"]["R"][name]}
    res["R_pooled"] = pooled
    ref = pooled["TLD_ep10"]
    res["TLD_ep10_recomputed"] = {s: ref[s] for s in ("overall", "len1to5")}
    gate = {}
    for name in ("a_ep10_Pe0.5", "b_step10", "e_tagS", "e_tagP"):
        d = {s: pooled[name][s] - ref[s] for s in ("overall", "len1to5")}
        gate[name] = {"R": {s: pooled[name][s] for s in ("overall", "len1to5")}, "diff_from_TLD10": d,
                      "passes_overall": abs(d["overall"]) >= RULE["overall"],
                      "passes_len1to5": abs(d["len1to5"]) >= RULE["len1to5"]}
        gate[name]["goes_to_design"] = gate[name]["passes_overall"] or gate[name]["passes_len1to5"]
    res["go_no_go"] = gate
    (a.outdir / "predictions.json").write_text(json.dumps(res, indent=1))
    with open(a.outdir / "per_probe_patterns.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return res


if __name__ == "__main__":
    o = main()
    print(json.dumps({"checks": {g: {k: o["worlds"][g][k] for k in ("ref_check_max_abs_err",
                                                                  "empty_history_episode_vs_step_max_abs_err",
                                                                  "mixture_py_vs_enumeration_max_abs_err")} for g in GENS},
                      "TLD": o["TLD_ep10_recomputed"], "ep05": o["R_pooled"]["TLD_ep05"]["overall"],
                      "go_no_go": o["go_no_go"]}, indent=1))
