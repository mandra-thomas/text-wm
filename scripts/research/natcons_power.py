"""Power and exposure-needed tables for the natural-consequence design (synthetic; CPU; a few minutes).

Writes runs_mock/natcons_power.json. Parameters are taken from committed results (see wf/research/natcons/simulate.py).
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from wf.research.natcons.simulate import Scenario, exposure_needed, power


def main(sims: int = 200) -> dict:
    out = {"synthetic": True, "power": [], "exposure_needed": []}
    base = Scenario()
    for n in (134, 274):
        for delta in (0.114, 0.015):  # Qwen3-8B and Gemma-2-9B acceptance shifts (PC-58)
            for h in (0.0, 0.02, 0.05):
                for coupling in ("monotone", "independent"):  # favourable and unfavourable bounds (review finding 5)
                    out["power"].append(
                        power(replace(base, n_games=n, delta=delta, h=h, coupling=coupling), sims=sims))
    for n in (134, 274):
        for h in (0.02, 0.05, 0.10):
            out["exposure_needed"].append(
                {"n_games": n, "h": h, **exposure_needed(replace(base, n_games=n, h=h), outcome="success", sims=sims)})
    return out


if __name__ == "__main__":
    res = main()
    Path("runs_mock").mkdir(exist_ok=True)
    Path("runs_mock/natcons_power.json").write_text(json.dumps(res, indent=1))
    for r in res["power"]:
        s = r["scenario"]
        print(f"n={s['n_games']} delta={s['delta']} h={s['h']} {s['coupling']}: decision power {r['power_decision_level']:.2f} "
              f"(est {r['mean_est_decision_level']:.3f}), success power {r['power_success_harm']:.2f} "
              f"(diff {r['mean_est_success_diff']:+.4f}, discordance {r['mean_discordance']:.3f})")
    for r in res["exposure_needed"]:
        print(f"n={r['n_games']} h={r['h']}: exposure needed for 80% success power: {r['needed']} "
              + " ".join(f"{x['exposure_per_episode']}:{x['power']:.2f}" for x in r["rows"]))
