"""Reproducible CPU-only planted checks. Cannot create native score files."""
from __future__ import annotations
import argparse
from fractions import Fraction
import math
from pathlib import Path
import numpy as np

from . import design, metrics as m
from .release import publish


def logit(s):
    p = min(.999, max(.001, float(Fraction(s))))
    return math.log(p/(1-p))


def synthetic(split):
    return [{**{k: v for k, v in row.items() if k != "messages"},
             "score": {"L_raw": logit(row["yes_target"]), "mass": .9}}
            for group in design.partition(split, "primary") for row in group]


def checks(draws=m.DRAWS):
    design.verify_frozen()
    cal, prac = map(synthetic, design.SPLITS)
    fits = m.calibrate(cal)
    result = m.practice(prac, fits)
    if not fits["pass"] or not result["pass"]:
        raise ValueError("oracle prediction failed")
    planted = {"oracle": m.TARGET, "blind": m.BASE, "constant": np.full(8, .4),
               "cue_only": np.array([.72, .08, .72, .08, .08, .72, .72, .08])}
    diagnostics = {name: m.decision(np.tile(row, (48, 1))) for name, row in planted.items()}
    if ([diagnostics[k]["share"] for k in ("oracle", "blind", "constant")] != [1., 0., .5]
            or any(diagnostics["constant"][k]["pass"] for k in ("even_use", "combining"))
            or diagnostics["cue_only"]["combining"]["pass"]):
        raise ValueError("planted test failure")
    return {"synthetic": True, "oracle": design.oracle(), "decision": diagnostics,
            "planted_calibration": fits, "planted_practice": result,
            "planted_bootstrap": m.bootstrap(cal, prac, draws)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    result = checks()
    d = result["planted_practice"]["O"]["decision"]
    b = result["planted_bootstrap"]
    publish(args.root, {"metrics.json": result}, f"""# Synthetic checks only

No model responses enter these checks. Rational enumeration and the closed form agree on all 4,848 prompts. The exact success predictor recovers all reference regret. A cue-blind predictor recovers none. Predicting 0.40 in every cell reaches exactly one half, yet fails both cue-use and combining checks. Reading cue reliability without conditioning on the prior also fails combining.

For a separate test, use the exact Yes probability clipped to the interval from 0.001 to 0.999, converted to log odds, and assign answer mass 0.9. Fit both polarities on stated probabilities, then apply the fitted maps to independent practice items. The planted outcome passes with share {d['share']:.8f}. The small deviation from perfect recovery reflects finite log odds and ridge calibration. All item surfaces carry identical synthetic predictions, so the bootstrap serves only as a code check. It returned {b['valid']} valid draws out of {b['draws']}.

These data do not measure Gemma or establish feasibility of a later experiment.
""")


if __name__ == "__main__":
    main()
