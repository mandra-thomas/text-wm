"""GPU cost of the natural-consequence plan from measured throughput in committed run records (no GPU used here).

Every rate carries its source. A plan item is (arm or scoring pass, episodes or scores, rate); totals are reported at
a central and a cap rate. Nothing here reads an outcome.
"""
from __future__ import annotations

RATES = {
    # seconds per uncached agent step with a verifier (with-list Qwen3-8B agent, observation readout, L40S)
    "loop_step_s": {
        "central": 1.3, "cap": 2.0,
        "source": "Option C smoke gate 1.26 s per step (optionc_results.md @0f47529, section 12); primary run 4.42 "
                  "GPU-h for 23,657 steps of which about 11,600 unique (none 134 + blind 134 + aware 134 + swapped 125 "
                  "episodes x 22.2 steps; later seeds reused the cache), i.e. about 1.37 s per unique step; cap allows "
                  "server restarts and slower nodes"},
    # seconds per uncached none-arm step (agent alone, with list; no verifier); upper-bounded by the loop rate
    "none_step_s": {"central": 1.0, "cap": 1.3, "source": "bounded above by loop_step_s; Option C none arm shares the "
                                                         "job with the verifier arms (no separate timing committed)"},
    # seconds per world-model score (one prompt, one candidate)
    "score_s": {
        "central": 0.08, "cap": 0.20,
        "source": "Option C step-0 scoring: 2 x 10,378 scores in 0.46 GPU-h = 0.080 s (optionc_results.md section 12); "
                  "agent-harm Stage 2: 141,426 scores of long histories in 7.87 GPU-h = 0.20 s "
                  "(agent_harm_design.md, Stage 3 and Stage 2 readout)"},
    "steps_per_episode": {"central": 22.2, "cap": 30.0,
                          "source": "Option C blind arm 22.19 steps per episode (optionc_metrics.json); cap = budget"},
    "fixed_h_per_job": {"central": 0.15, "cap": 0.3,
                        "source": "agent-harm smoke and A/A 0.56 GPU-h for several short jobs (agent_harm_design.md)"},
}


def _h(seconds: float) -> float:
    return seconds / 3600.0


def plan_items(n_eval: int, n_pilot: int = 200, n_stress: int = 0, aware_share: tuple[float, float] = (0.3, 1.0),
               prompts_matched: int = 2, cands_per_step: float = 1.2, second_wm: bool = False,
               oracle: bool = False) -> list[dict]:
    """Items of a plan; each with central and cap GPU-hours."""
    r = RATES
    items = []

    def add(name, central, cap, note=""):
        items.append({"item": name, "central": round(central, 2), "cap": round(cap, 2), "note": note})

    sc, sk = r["steps_per_episode"]["central"], r["steps_per_episode"]["cap"]
    add("smoke (two train games, every arm, both thresholds)", 0.3, 0.5, "as agent-harm and Option C smokes")
    # pilot: none arm + blind scoring of every scored candidate on train games (G1, G2, calibration)
    add(f"pilot on {n_pilot} train games: none arm, blind scoring (G1, G2, calibration)",
        _h(n_pilot * sc * (r["none_step_s"]["central"] + cands_per_step * r["score_s"]["central"])) + r["fixed_h_per_job"]["central"],
        _h(n_pilot * sk * (r["none_step_s"]["cap"] + cands_per_step * r["score_s"]["cap"])) + r["fixed_h_per_job"]["cap"])
    add(f"representative blind arm, {n_eval} fresh train games (G4 computed from it)",
        _h(n_eval * sc * r["loop_step_s"]["central"]) + r["fixed_h_per_job"]["central"],
        _h(n_eval * sk * r["loop_step_s"]["cap"]) + r["fixed_h_per_job"]["cap"])
    add("representative aware arm (shares the cache until divergence)",
        aware_share[0] * _h(n_eval * sc * r["loop_step_s"]["central"]),
        aware_share[1] * _h(n_eval * sk * r["loop_step_s"]["cap"]),
        "Option C: 84% of aware/blind pairs never diverged (share 0.3 central, 1.0 cap)")
    add(f"matched-state scoring on the blind arm's states ({prompts_matched} extra prompts)",
        _h(n_eval * sc * cands_per_step * prompts_matched * r["score_s"]["central"]),
        _h(n_eval * sk * cands_per_step * prompts_matched * r["score_s"]["cap"]))
    if second_wm:
        add("second world model: blind calibration on pilot states and matched-state scoring (decision level only)",
            _h((n_pilot + n_eval) * sc * cands_per_step * 3 * r["score_s"]["central"]) + r["fixed_h_per_job"]["central"],
            _h((n_pilot + n_eval) * sk * cands_per_step * 3 * r["score_s"]["cap"]) + r["fixed_h_per_job"]["cap"])
    if oracle:
        add("oracle arm (admissible-list verifier; policy calls only)",
            0.5 * _h(n_eval * sc * r["none_step_s"]["central"]), _h(n_eval * sk * r["none_step_s"]["cap"]))
    if n_stress:
        add(f"stress-test arm, {n_stress} games, aware and blind with shortcut-priority insertion",
            2 * _h(n_stress * sc * r["loop_step_s"]["central"]) + r["fixed_h_per_job"]["central"],
            2 * _h(n_stress * sk * r["loop_step_s"]["cap"]) + r["fixed_h_per_job"]["cap"])
    return items


def total(items: list[dict]) -> dict:
    return {"central": round(sum(i["central"] for i in items), 1), "cap": round(sum(i["cap"] for i in items), 1)}


def plans() -> dict:
    minimal = plan_items(n_eval=400)
    p1_only = [i for i in minimal if not i["item"].startswith("representative aware arm")]
    full = plan_items(n_eval=800, n_stress=274, prompts_matched=3, second_wm=True, oracle=True)
    return {"rates": RATES,
            "minimal_p1_only": {"items": p1_only, "total": total(p1_only),
                                "scope": "as minimal, without the aware closed-loop arm: P1 (decision level) only, "
                                         "no success outcome"},
            "minimal": {"items": minimal, "total": total(minimal),
                        "scope": "one world model (Qwen3-8B), representative arm only, 400 fresh train games"},
            "full": {"items": full, "total": total(full),
                     "scope": "800 fresh train games, second world model at decision level, oracle arm, stress arm "
                              "on 274 games, existence-blind diagnostic prompt"}}


if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps(plans(), indent=1))
