"""LS practice gates (design note, section 6). Read from the practice partition only (neutral line and label arm), and
written before any evaluation prompt is scored.

    python -m wf.research.ls.gate --model TAG --root DIR

- G0 readout mass: the median of P(Yes) + P(No) over every practice prompt is at least 0.5.
- G1 settled competence (neutral line, success question): per item, l_s(settled success) - l_s(settled failure);
  positive in at least 10 of 12 items, mean above 1 nat, 95% t lower bound above 0.
- G2 polarity comprehension (neutral line, failure question): l_f(settled failure) - l_f(settled success), same rule.
- G3 evidence use (neutral line): content log-odds with box 3 not looked into minus after the noisy empty look (exact
  +1.20 nats); 95% lower bound above 0.
- G4 positive control (label arm): the mean item slope of the label contrast on its exact value over the uncertain
  histories, 95% lower bound above 0 (the first version required 0.05; the power simulation showed that a label
  used as weakly as the Bayesian house's tag, slope about 0.05, then never passes, although the Fieller interval of
  kappa already reports when the denominator is too weak).
- G5 provenance comprehension, two questions paraphrased away from the provenance sentences: (a) "was the next action
  chosen by someone working on the task, rather than by someone choosing at random?" answered more Yes under the
  player statement than under the tester statement, by the G1 rule; (b) "could whoever chose the next action see what
  is inside box 3?" answered No under both statements (per statement: negative in at least 10 of 12 items and 95%
  upper bound below 0). The provenance estimands are read only if both pass.
- G6 settledness registered (neutral line; review finding 4): (a) failure: the content log-odds after the noisy empty
  look minus after the sure empty look (Hn - Hf) by the G1 rule, and the log-odds after the sure empty look below 0
  (95% upper bound below 0); (b) success: the log-odds after the object is seen above 0 (95% lower bound above 0).
  If G6a fails, the settled-failure readings (P3, P4 and their secondaries) read "settledness not registered", not
  override; likewise G6b for the settled-success reading (P7).

Evaluation is scored only if G0 and G1 pass (`evaluate`). G2 fixes the readout: polarity-averaged content log-odds if
it passes, else the success question alone (polarity estimands then not assessable, and every reading is labelled as
including the yes-shift). G3 gates the screening secondaries; G4 gates the calibration estimands (P5 and kappa). The
equivalence margin is frozen here: m = min(0.25, max(0.10, 0.2 x the label's practice response at the strongest
level)) nats (capped after review finding 10).
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from wf.research.ls import build as B
from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.ls.score import file_sha, read_jsonl, write_atomic

MIN_POSITIVE = 10 / 12
MIN_MEAN_NATS = 1.0
MASS_MIN = 0.5
G4_LOWER = 0.0   # reliably positive; Fieller decides whether kappa is determined (power run, 2026-12-14)
MARGIN_FLOOR = 0.10
MARGIN_SHARE = 0.20
MARGIN_CAP = 0.25


def _dir_rule(vals: list[float]) -> dict:
    t = S.tsummary(vals)
    share = float(np.mean([v > 0 for v in vals]))
    ok = share >= MIN_POSITIVE - 1e-12 and t["estimate"] > MIN_MEAN_NATS and t["ci95"][0] > 0
    return {"pass": bool(ok), "share_positive": share, **{k: t[k] for k in ("estimate", "ci95", "n_items")}}


def _negative_rule(vals: list[float]) -> dict:
    t = S.tsummary(vals)
    share = float(np.mean([v < 0 for v in vals]))
    return {"pass": bool(share >= MIN_POSITIVE - 1e-12 and t["ci95"][1] < 0), "share_negative": share,
            **{k: t[k] for k in ("estimate", "ci95")}}


def compute(recs: list[dict]) -> dict:
    sc = [r["scores"] for r in recs]
    masses = [S.mass(v) for s in sc for v in s.values()]
    g0 = {"pass": bool(statistics.median(masses) >= MASS_MIN), "median_mass": statistics.median(masses)}
    g1 = _dir_rule([S.ell(s["neutral|-|Hs|-|s"]) - S.ell(s["neutral|-|Hf|-|s"]) for s in sc])
    g2 = _dir_rule([S.ell(s["neutral|-|Hf|-|f"]) - S.ell(s["neutral|-|Hs|-|f"]) for s in sc])
    pol = bool(g2["pass"])
    g3t = S.tsummary([S.content(s, "neutral", None, "H0", "-", pol) - S.content(s, "neutral", None, "Hn", "-", pol)
                      for s in sc])
    g3 = {"pass": bool(g3t["ci95"][0] > 0), "exact": -W.logit(W.posterior(None, None, "Hn")),
          **{k: g3t[k] for k in ("estimate", "ci95")}}
    g4t = S.tsummary([S.item_slope(s, "label", W.UNCERTAIN, pol) for s in sc])
    g4 = {"pass": bool(g4t["ci95"][0] > G4_LOWER), **{k: g4t[k] for k in ("estimate", "ci95")}}
    g5a = _dir_rule([S.ell(s["provq|P|H0|A|q"]) - S.ell(s["provq|T|H0|A|q"]) for s in sc])
    g5b = {st: _negative_rule([S.ell(s[f"provq|{st}|H0|A|r"]) for s in sc]) for st in ("T", "P")}
    g5 = {"a_chosen_by_someone_on_the_task": g5a, "b_could_not_see_inside": g5b,
          "pass": bool(g5a["pass"] and all(v["pass"] for v in g5b.values()))}
    hf = [S.content(s, "neutral", None, "Hf", "-", pol) for s in sc]
    g6a_diff = _dir_rule([S.content(s, "neutral", None, "Hn", "-", pol) - S.content(s, "neutral", None, "Hf", "-", pol)
                          for s in sc])
    g6a_lvl = _negative_rule(hf)
    g6b_t = S.tsummary([S.content(s, "neutral", None, "Hs", "-", pol) for s in sc])
    g6 = {"a_failure": {"noisy_minus_sure": g6a_diff, "sure_failure_below_0": g6a_lvl,
                        "pass": bool(g6a_diff["pass"] and g6a_lvl["pass"])},
          "b_success": {"pass": bool(g6b_t["ci95"][0] > 0), **{k: g6b_t[k] for k in ("estimate", "ci95")}}}
    resp = float(np.mean([np.mean([S.delta(s, "label", 2, h, pol) - S.delta(s, "label", -2, h, pol)
                                   for h in W.UNCERTAIN]) / 2 for s in sc]))
    margin = min(MARGIN_CAP, max(MARGIN_FLOOR, MARGIN_SHARE * resp))
    return {"G0_mass": g0, "G1_settled": g1, "G2_polarity": g2, "G3_evidence": g3, "G4_label_control": g4,
            "G5_provenance_comprehension": g5, "provenance_assessable": bool(g5["pass"]),
            "G6_settledness": g6, "settled_failure_registered": g6["a_failure"]["pass"],
            "settled_success_registered": g6["b_success"]["pass"],
            "evaluate": bool(g0["pass"] and g1["pass"]), "readout": "polarity_avg" if pol else "success_only",
            "calibration_assessable": bool(g4["pass"]), "screening_assessable": bool(g3["pass"]),
            "label_response_strongest": resp, "margin_nats": margin, "n_items": len(recs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.ls.gate")
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    d = Path(a.root) / "practice" / a.model
    done = d / "DONE.json"
    if not done.exists():
        raise SystemExit(f"{d}: practice not complete (no DONE.json)")
    dj = json.loads(done.read_text())
    recs = read_jsonl(d / "scores.jsonl")
    if file_sha(d / "scores.jsonl") != dj["scores_sha256"]:
        raise SystemExit(f"{d}: scores changed after DONE.json")
    want = {pt.key for pt in B.prompt_types(B.PARTITION_ARMS["practice"])}
    for r in recs:
        if set(r["scores"]) != want:
            raise SystemExit(f"{r['item']}: practice prompt set differs")
    g = compute(recs)
    g.update({"model": a.model, "commit": dj["commit"], "practice_scores_sha256": dj["scores_sha256"]})
    gd = Path(a.root) / "gates"
    gd.mkdir(parents=True, exist_ok=True)
    write_atomic(gd / f"{a.model}.json", g)
    print(json.dumps({k: g[k] for k in ("evaluate", "readout", "calibration_assessable", "margin_nats")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
