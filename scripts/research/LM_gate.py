"""LM calibration gate (notes/research/LM_design.md, section 4). Contrast-blind: neutral-line rows of the uncoupled arm
only; any other row stops it.

    python scripts/research/LM_gate.py --root LM/calib --probes DR3/probes/probes_calib.jsonl --model qwen3-8b \
        --ref DR3_CALIB_ROOT --out LM/calib/gate_qwen3-8b.json [--final]

Per run: DR2's four competence criteria, FAM's stability rule, the validation loss, and the fit: the mean Bernoulli KL
divergence of the neutral-line prediction from the exact conditional (for the uncoupled arm the data conditional and the
interventional one are the same), on unsettled probes and on settled failures. A rate passes if every calibration seed is
competent and stable. Choice: the passing rate with the lowest mean unsettled KL; a lower rate within 10% of it is
preferred. The chosen rate's KL is compared with the 1.7B runs' of DR3's calibration (same seeds' episodes, same probes):
'matched' if it is at most 1.5 times theirs (flag only; the decisive check uses every main uncoupled run, design section 6).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.dr import metrics as M  # noqa: E402
from wf.research.fam import stability as STAB  # noqa: E402

_s = importlib.util.spec_from_file_location("LM_DR2A", Path(__file__).with_name("DR2_analysis.py"))
D2 = importlib.util.module_from_spec(_s); _s.loader.exec_module(D2)

EPS = 1e-6
TIE = 1.10
MATCH = 1.50


def kl(p, q):
    p, q = min(max(p, EPS), 1 - EPS), min(max(q, EPS), 1 - EPS)
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def neutral_rows(path: Path) -> dict:
    for line in open(path):
        if line.strip() and json.loads(line)["role"] != "neutral":
            raise SystemExit(f"{path} holds a non-neutral row: calibration must be contrast-blind")
    return M.read_scores(path)


def fit(sc: dict, probes: dict) -> dict:
    U = M.unsettled_int(probes)
    prs = M.pairs_by_type(probes)
    F = [s for t in M.ZERO_TYPES for s, _ in prs[t]]
    f = lambda ids: float(np.mean([kl(M.int_ref(probes[p], "neutral"), M.sigmoid(sc[(p, "neutral")][0])) for p in ids]))  # noqa: E731
    return {"kl_unsettled": f(U), "kl_settled_fail": f(F), "kl_certain": f([s for s, _ in prs["certain"]])}


def run_row(d: Path, probes: dict) -> dict | None:
    if not (d / "DONE").exists():
        return None
    for g in d.glob("scores_ckpt*.jsonl"):
        neutral_rows(g)
    sc = neutral_rows(d / "scores_final.jsonl")
    c = D2.competence(sc, probes)
    st = STAB.of_run(d)
    r = {k: c[k] for k in ("competent", "sighting_pred", "certain_pred", "R_retry", "R_locked", "R_carried",
                           "history_slope_neutral", "median_mass", "low_prob_pred")}
    r.update(fit(sc, probes), stable=st["stable"], val_loss=st["val_loss"])
    return r


def choose(rows: dict, seeds: list) -> dict:
    """rows: lr -> {seed: row or None}."""
    tab = {}
    for lr, by in rows.items():
        got = [by.get(s) for s in seeds]
        tab[lr] = {"complete": all(g is not None for g in got),
                   "pass": all(g is not None and g["competent"] and g["stable"] for g in got),
                   "kl": float(np.mean([g["kl_unsettled"] for g in got if g])) if any(got) else None}
    ok = {lr: t["kl"] for lr, t in tab.items() if t["pass"]}
    if not ok:
        return {"table": tab, "lr": None}
    best = min(ok.values())
    return {"table": tab, "lr": min((lr for lr, k in ok.items() if k <= TIE * best), key=float)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--probes", required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--rates", nargs="+", required=True); ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    P = M.load_probes(a.probes, "LR1")
    rows = {lr: {s: run_row(Path(a.root) / "runs" / a.model / f"lr{lr}" / f"seed{s}", P) for s in a.seeds} for lr in a.rates}
    res = choose(rows, a.seeds)
    incomplete = [lr for lr, t in res["table"].items() if not t["complete"]]
    res.update(model=a.model, rows=rows, incomplete=incomplete, final=a.final)
    ref = {s: run_row(Path(a.ref) / f"seed{s}", P) for s in a.seeds}
    res["reference_1.7B"] = ref
    if incomplete and not a.final:
        res["verdict"] = "incomplete"; code = 2
    elif res["lr"] is None:
        res["verdict"] = "fail"; code = 1
    else:
        k17 = float(np.mean([r["kl_unsettled"] for r in ref.values()]))
        res["kl_ratio_to_1.7B"] = res["table"][res["lr"]]["kl"] / k17
        res["fit_matched"] = res["kl_ratio_to_1.7B"] <= MATCH
        res["verdict"] = "pass"; code = 0
    Path(a.out).write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps({k: res[k] for k in ("model", "verdict", "lr", "table") } | {"kl_ratio": res.get("kl_ratio_to_1.7B")}, indent=1))
    return code


if __name__ == "__main__":
    sys.exit(main())
