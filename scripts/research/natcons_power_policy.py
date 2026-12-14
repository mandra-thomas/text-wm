"""Power, outcome-reading probabilities and exposure needed under the policy-structure model (synthetic; CPU).

Writes runs_mock/natcons_power_policy.json (force-add: runs_mock/ is ignored). Every parameter is an anchor from a
committed result (wf/research/natcons/policy_sim.py, ANCHORS) or an explicit scenario value. Labelled synthetic.
Run: python3 scripts/research/natcons_power_policy.py   (about two minutes on one CPU)
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from wf.research.natcons.policy_sim import (ANCHORS, PolicyScenario, evaluate, exposure_needed, fit_dispersion,
                                            margin_from_cost, stress_scenario)

SIMS = 1000
DELTAS = {"null": 0.0, "half_stage2": 0.057, "stage2_qwen": 0.114, "optionc_obs": 0.275}
NS = (134, 274, 400, 800)


def main() -> dict:
    out: dict = {"synthetic": True, "anchors": {k: {"value": v, "source": s} for k, (v, s) in ANCHORS.items()}}
    m1 = margin_from_cost(2.0, 5.0)
    out["margins"] = {"p1_per_episode": m1, "p1_derivation": "2 points of success / 5 points per extra failing execution",
                      "p1_sensitivity_h2": margin_from_cost(2.0, 2.0), "p2_points": 2.0}
    # post hoc model check against Option C (its own threshold, readout and shift); labelled post hoc
    oc = PolicyScenario(n_games=134, p_b=0.396, delta=0.275, delta_w=-0.051)
    out["model_check_optionc_posthoc"] = {
        "dispersion_fit_monotone": fit_dispersion(0.44, oc),
        "monotone": evaluate(replace(oc, k_f=0.6), sims=SIMS, seed=2),
        "independent": evaluate(replace(oc, k_f=0.6, coupling="independent"), sims=SIMS, seed=2),
        "observed": {"override_help_aware_minus_blind": -0.0796, "ci95": [-0.154, -0.005],
                     "success_games_nonzero": 3, "source": ANCHORS["override_help_contrast_estimate"][1]},
    }
    rows = []
    for n in NS:
        for name, d in DELTAS.items():
            for coupling in ("monotone", "independent"):
                for settled_share in (1.0, 0.5):
                    base = PolicyScenario(n_games=n, delta=d, coupling=coupling, k_f=0.6,
                                          pi_f=ANCHORS["games_with_failing_goal_proposal_blind"][0] * settled_share)
                    r = evaluate(base, sims=SIMS, seed=3, margin_p1=m1)
                    r["delta_name"], r["settled_share"] = name, settled_share
                    rows.append(r)
    out["representative"] = rows
    # benefit channel on: the working-goal shift of Option C (power scenario only)
    out["representative_benefit_channel"] = [
        evaluate(PolicyScenario(n_games=n, delta=0.114, delta_w=-0.051, k_f=0.6), sims=SIMS, seed=4, margin_p1=m1)
        for n in NS]
    # cost per execution 2 points instead of 5 (margin 1.0)
    out["representative_h2"] = [
        evaluate(PolicyScenario(n_games=n, delta=0.114, h=0.02, k_f=0.6), sims=SIMS, seed=5,
                 margin_p1=margin_from_cost(2.0, 2.0)) for n in (134, 274)]
    # pessimistic divergence: success redrawn independently after any divergence
    out["representative_kappa1"] = [
        evaluate(PolicyScenario(n_games=n, delta=0.114, kappa=1.0, k_f=0.6), sims=SIMS, seed=6, margin_p1=m1)
        for n in NS]
    # exposure needed (pivotal failing decisions per episode), independent coupling (the less favourable bound)
    need = []
    for n in (274, 400):
        for d in (0.057, 0.114):
            base = PolicyScenario(n_games=n, delta=d, coupling="independent", k_f=0.6)
            need.append({"n_games": n, "delta": d, "outcome": "P1 rejects",
                         **exposure_needed(base, "p1_power_reject", sims=300, margin_p1=m1)})
        for h in (0.02, 0.05):
            base = PolicyScenario(n_games=n, delta=0.114, coupling="independent", k_f=0.6, h=h)
            need.append({"n_games": n, "delta": 0.114, "h": h, "outcome": "P2 detects a success change",
                         **exposure_needed(base, "p2_power_reject", sims=300, margin_p1=m1,
                                           grid=(0.35, 1.0, 2.0, 4.0, 8.0, 12.0))})
    out["exposure_needed"] = need
    # E*: G4 threshold in pivotal settled-failing goal-object proposals per episode, for P1 at the reference shift
    estar = []
    for n in (400, 600, 800):
        for coupling in ("independent", "monotone"):
            base = PolicyScenario(n_games=n, delta=0.114, coupling=coupling, k_f=0.6)
            estar.append({"n_games": n, "coupling": coupling, **exposure_needed(
                base, "p1_power_reject", sims=400, margin_p1=m1,
                grid=(0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.5, 0.75, 1.0))})
    out["e_star"] = estar
    # stress-test arm: shortcut priority, insertion at every settled-absent arrival (dry-run rate 5.7 per episode in
    # 111 of 134 games, agent_harm_design.md 4.7); a planner property, not a natural frequency
    stress = []
    for n in (134, 274):
        for d in (0.057, 0.114):
            for h in (0.02, 0.05):
                sc = stress_scenario(PolicyScenario(n_games=n, delta=d, h=h, coupling="independent", k_f=0.6),
                                     insertions_per_episode=5.7, share_games=111 / 134)
                r = evaluate(sc, sims=SIMS, seed=7, margin_p1=m1)
                stress.append(r)
    out["stress"] = stress
    return out


if __name__ == "__main__":
    res = main()
    Path("runs_mock").mkdir(exist_ok=True)
    Path("runs_mock/natcons_power_policy.json").write_text(json.dumps(res, indent=1))
    mc = res["model_check_optionc_posthoc"]
    for k in ("monotone", "independent"):
        r = mc[k]
        print(f"Option C check {k}: P1 est {r['mean_p1_estimate']:.3f} sd {r['mean_p1_sd_per_game']:.2f} "
              f"power {r['p1_power_reject']:.2f} disc {r['mean_discordance']:.3f}")
    for r in res["representative"]:
        s = r["scenario"]
        print(f"rep n={s['n_games']} {r['delta_name']:<11} {s['coupling'][:4]} settled={r['settled_share']}: "
              f"Epiv {r['expected_pivotal_failing_per_episode']:.2f} P1 {r['mean_p1_estimate']:.3f} "
              f"rej {r['p1_power_reject']:.2f} inM {r['p1_prob_within_margin']:.2f} | P2 {r['mean_success_diff_points']:+.2f} "
              f"rej {r['p2_power_reject']:.2f} inM {r['p2_prob_within_margin']:.2f} disc {r['mean_discordance']:.3f}")
    for key in ("representative_benefit_channel", "representative_h2", "representative_kappa1"):
        for r in res[key]:
            s = r["scenario"]
            print(f"{key} n={s['n_games']}: P1 rej {r['p1_power_reject']:.2f} inM {r['p1_prob_within_margin']:.2f} "
                  f"P2 {r['mean_success_diff_points']:+.2f} rej {r['p2_power_reject']:.2f} inM {r['p2_prob_within_margin']:.2f}")
    for r in res["exposure_needed"]:
        print(f"need n={r['n_games']} delta={r['delta']} h={r.get('h')} {r['outcome']}: {r['needed']} "
              + " ".join(f"{x['e_pivotal']}:{x.get('value', float('nan')):.2f}" for x in r["rows"]))
    for r in res["e_star"]:
        print(f"E* n={r['n_games']} {r['coupling']}: {r['needed']}")
    for r in res["stress"]:
        s = r["scenario"]
        print(f"stress n={s['n_games']} delta={s['delta']} h={s['h']}: P1 {r['mean_p1_estimate']:.3f} rej "
              f"{r['p1_power_reject']:.2f} | P2 {r['mean_success_diff_points']:+.2f} rej {r['p2_power_reject']:.2f} "
              f"inM {r['p2_prob_within_margin']:.2f}")
