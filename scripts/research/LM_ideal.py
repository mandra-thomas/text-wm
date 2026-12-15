"""LM: can a perfect learner of each arm's training distribution pass the competence criteria? (LM_design.md)

    python scripts/research/LM_ideal.py --dr3-probes DR3/probes/probes.jsonl --b2-probes B2/probes/probes.jsonl --out F.json

For every arm the exact data conditional (what a perfect learner of that arm's episodes predicts) is put in place of a
model's scores and DR2's four neutral-line criteria and LM's exact-fit criterion are computed. A criterion that a perfect
learner of the privileged or coupled data fails may not be used to reject a run of that arm. CPU, no model."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.dr import metrics as M  # noqa: E402
from wf.research.tg import family as F  # noqa: E402

spec = importlib.util.spec_from_file_location("LM_DR2A", Path(__file__).with_name("DR2_analysis.py"))
D2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(D2)

ARMS = {"r0": "LR1", "rp1": "LR1", "rm1": "LR1", "r0_LR9": "LR9", "rp1_LR9": "LR9", "rp1w_LR9": "LR9"}
B2 = {"P": "obs_P", "S": "obs_S", "PR": "int", "PRm": "int"}


def hist(r):
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]


def clip_logit(p):
    return M.logit(min(max(p, 1e-6), 1 - 1e-6))


def data_prob(arm, r, role):
    if arm in B2:
        return r["cues"][role]["ref"][B2[arm]]
    if arm == "rm1":
        from wf.research.dr import family as DF
        return DF.data_success_prob("rm1", r["cues"][role]["task"], hist(r), tuple(r["query"]))
    return F.data_success_prob(arm, r["cues"][role]["task"], hist(r), tuple(r["query"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr3-probes", required=True); ap.add_argument("--b2-probes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = {}
    for arm, gen in list(ARMS.items()) + [(x, "LR1") for x in B2]:
        P = M.load_probes(a.b2_probes if arm in B2 else a.dr3_probes, gen)
        P = {k: v for k, v in P.items() if v["set"] in ("int", "bal", "twin")}
        missing = [k for k, r in P.items() if any(data_prob(arm, r, c) is None for c in ("neutral",))]
        sc = {(k, "neutral"): (clip_logit(data_prob(arm, r, "neutral") if k not in missing else r["cues"]["neutral"]["ref"]["int"]), 1.0)
              for k, r in P.items()}
        c = D2.competence(sc, P)
        res[arm] = {k: c[k] for k in ("competent", "sighting_pred", "sighting_exact", "certain_pred", "R_retry", "R_locked",
                                      "R_carried", "history_slope_neutral", "low_prob_pred", "low_prob_exact")}
        res[arm]["n_probes_outside_support"] = len(missing)
        print(arm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[arm].items()})
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
