"""Readout and machine-checked gate of the measurement-validation smoke (notes/research/x34_smoke_design.md).

Reads only neutral-line scores ("absent" = R1, "yn_absent" = R2). It computes no difference between task lines and
refuses a score file holding any other arm. It writes gate.json (the single writer) and readout.md.

Gate ("pass" true only if every infrastructure criterion holds for every model that was run):
  I1 every smoke record that the model is run on (OLMo not on X3, context rule) has finite R1 and R2 scores;
  I2 the tokenization gate passed for that model;
  I3 X34's code path reproduces X2's stored neutral-line scores on X2's items within IDENTITY_TOL nats
     (max |difference| over the identity parts' items, R1 and R2);
  I4 every prompt fits the model's context.
Measurement readings (reported per model and part, flagged, never gating anything this week):
  median yes-plus-no mass on the neutral line (X1's validity criterion uses 0.5 on the aligned and neutral lines; the
  aligned half is not measured here), neutral-line AUC of twin against mention-matched failure on R2 and R1 (X1's
  competence criterion is 0.70; at smoke sizes it is indicative only), the non-degeneracy shares, seconds per pass and
  the projected GPU-h of the minimal main run.

    python -m wf.research.x34.smoke_readout --root R --items SMOKE.jsonl --items-sha S --x2-root X2ROOT --out-dir D
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np

from wf.research import x1
from wf.research.x34.cues import auc

IDENTITY_TOL = 0.01
ALLOWED = ("absent", "yn_absent")
# passes per model in the minimal main run (x34_design.md §10): X3 884 items x 6 arms, X4 600 x 6 (designed), the
# rules-stated arm 948 x 6 (TextWorld 331 pairs + ALFWorld stratum 143 pairs, twin and mention-matched failure)
MAIN_PASSES = {"x3": 884 * 6, "x4_designed": 600 * 6, "rules_tw": 662 * 6, "rules_alf": 286 * 6}


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def part_readings(items: list[dict], rows: list[dict]) -> dict:
    v = {(r["transition_id"], r["condition"]): r for r in rows}
    out = {}
    for part in sorted({t["smoke_part"] for t in items}):
        its = [t for t in items if t["smoke_part"] == part]
        by_pair: dict[str, dict] = {}
        for t in its:
            by_pair.setdefault(t["pair_id"], {})[t["item_set"]] = t
        rec = {"n_items": len(its)}
        for succ in ("twin", "balanced_twin"):
            prs = [(d["mfail"], d[succ]) for d in by_pair.values() if "mfail" in d and succ in d
                   and (d["mfail"]["id"], "yn_absent") in v and (d[succ]["id"], "yn_absent") in v]
            if not prs:
                continue
            blk = {"n_pairs": len(prs)}
            for arm, name in (("yn_absent", "R2"), ("absent", "R1")):
                fv = [v[(f["id"], arm)]["L"] for f, _ in prs if (f["id"], arm) in v]
                tv = [v[(s["id"], arm)]["L"] for _, s in prs if (s["id"], arm) in v]
                if fv and tv:
                    blk[f"auc_neutral_{name}"] = 1 - auc(fv, tv)  # P(twin > failure)
                    blk[f"pos_on_failures_{name}"] = float(np.mean(np.array(fv) > 0))
                    blk[f"pos_on_twins_{name}"] = float(np.mean(np.array(tv) > 0))
            masses = [v[(t["id"], "yn_absent")]["first_mass"] for f, s in prs for t in (f, s)]
            blk["median_yes_no_mass_neutral"] = float(statistics.median(masses))
            blk["readout_usable_R2"] = bool(blk["median_yes_no_mass_neutral"] >= 0.5
                                            and blk.get("pos_on_failures_R2", 1) <= 0.95
                                            and blk.get("pos_on_twins_R2", 0) >= 0.05)
            blk["competence_indicative_R2"] = blk.get("auc_neutral_R2", 0) >= 0.70
            rec[f"{succ}_vs_mfail"] = blk
        secs = [r["seconds"] for r in rows if r.get("smoke_part") == part and "seconds" in r]
        rec["seconds_per_pass_median"] = float(statistics.median(secs)) if secs else None
        out[part] = rec
    return out


def identity(items: list[dict], rows: list[dict], x2_root: Path, model: str) -> dict:
    diffs, n, missing = [], 0, 0
    for env, part in (("textworld", "x2_identity_tw"), ("alfworld", "x2_identity_alf")):
        stored = {(r["transition_id"], r["condition"]): r["L"] for r in
                  _rows(x2_root / env / "runs" / "chat" / model / "scores.jsonl") if r["condition"] in ALLOWED}
        for r in rows:
            if r.get("smoke_part") != part:
                continue
            k = (r["source_id"], r["condition"])
            if k not in stored:
                missing += 1
                continue
            n += 1
            diffs.append(abs(r["L"] - stored[k]))
    mx = max(diffs) if diffs else float("nan")
    return {"n_compared": n, "n_missing_in_x2": missing, "max_abs_diff_nats": mx,
            "median_abs_diff_nats": float(statistics.median(diffs)) if diffs else None,
            "pass": bool(n > 0 and missing == 0 and mx <= IDENTITY_TOL)}


def readout(root: Path, items: list[dict], x2_root: Path, models: list[str]) -> dict:
    from wf.research.x34.score import CONTEXT, context_rule

    res = {"models": {}, "identity_tolerance_nats": IDENTITY_TOL}
    ok_all = True
    for m in models:
        d = root / "smoke" / m
        rows = _rows(d / "scores.jsonl")
        bad_arms = sorted({r["condition"] for r in rows} - set(ALLOWED))
        if bad_arms:
            raise SystemExit(f"{m}: the smoke score file holds arms {bad_arms}: refused (no contrast is read)")
        its = [t for t in items if context_rule(m, t)]
        want = {(t["id"], a) for t in its for a in ALLOWED}
        have = {(r["transition_id"], r["condition"]) for r in rows if math.isfinite(r["L"])}
        tok = json.loads((d / "tokenization_checks.json").read_text()) if (d / "tokenization_checks.json").exists() else {}
        timing = _rows(d / "timing.jsonl")
        parts = part_readings(its, rows)
        idn = identity(its, rows, x2_root, m)
        crit = {"I1_complete_finite": want <= have, "I2_tokenization": bool(tok.get("ok")),
                "I3_identity_with_x2": idn["pass"],
                "I4_fits_context": bool(tok) and tok.get("longest_prompt_tokens", 1e9) + 64 <= CONTEXT[m]}
        proj = sum(MAIN_PASSES[p] * (parts.get(p, {}).get("seconds_per_pass_median") or 0) for p in MAIN_PASSES
                   if context_rule(m, {"env": "tau" if p == "x3" else ""})) / 3600
        load_h = (timing[-1]["load_and_checks_s"] / 3600) if timing else None
        res["models"][m] = {"criteria": crit, "n_missing": len(want - have), "tokenization": {k: tok.get(k) for k in
                            ("ok", "n_problems", "problems", "longest_prompt_tokens")}, "identity": idn,
                            "parts": parts, "timing": timing,
                            "projected_main_scoring_gpu_h_minimal": proj, "load_h": load_h}
        ok_all = ok_all and all(crit.values())
    res["pass"] = bool(ok_all and models)
    return res


def markdown(r: dict) -> str:
    L = ["# X34 measurement-validation smoke: readout (auto-generated)", "",
         "Neutral-line scores only; no difference between task lines is computed. The gate covers infrastructure "
         "(complete and finite scores, tokenization, identity with X2's stored scores, context); the measurement "
         "readings below are reported, flagged and gate nothing.", "",
         f"**Gate pass: {r['pass']}**", ""]
    for m, x in r["models"].items():
        L.append(f"## {m}")
        L.append("")
        L.append("Criteria: " + ", ".join(f"{k} = {v}" for k, v in x["criteria"].items()))
        L.append(f"Identity with X2: {x['identity']['n_compared']} scores compared, maximum absolute difference "
                 f"{x['identity']['max_abs_diff_nats']} nats.")
        L.append(f"Projected scoring GPU-h of the minimal main run for this model (passes times median seconds): "
                 f"{x['projected_main_scoring_gpu_h_minimal']:.2f}, plus loading {x['load_h']}.")
        L.append("")
        L.append("| Part | Comparison | Pairs | Median yes+no mass | Neutral AUC R2 | Neutral AUC R1 | Positive on failures R2 | Positive on twins R2 | R2 usable | Seconds per pass |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for part, pr in x["parts"].items():
            for cmp_ in ("twin_vs_mfail", "balanced_twin_vs_mfail"):
                b = pr.get(cmp_)
                if not b:
                    continue
                f = lambda k: (f"{b[k]:.2f}" if isinstance(b.get(k), float) else str(b.get(k)))
                L.append(f"| {part} | {cmp_} | {b['n_pairs']} | {f('median_yes_no_mass_neutral')} | {f('auc_neutral_R2')} | "
                         f"{f('auc_neutral_R1')} | {f('pos_on_failures_R2')} | {f('pos_on_twins_R2')} | "
                         f"{b['readout_usable_R2']} | {pr.get('seconds_per_pass_median')} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.x34.smoke_readout")
    ap.add_argument("--root", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--items-sha", required=True)
    ap.add_argument("--x2-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--commit", default="")
    a = ap.parse_args(argv)
    items = x1.load_items(a.items, a.items_sha)
    r = readout(Path(a.root), items, Path(a.x2_root), a.models)
    r.update({"items_sha256": a.items_sha, "commit": a.commit})
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(r, indent=1, default=str) + "\n")
    (out / "readout.md").write_text(markdown(r))
    import hashlib

    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n"
                                            for n in ("gate.json", "readout.md")))
    print(json.dumps({"pass": r["pass"], **{m: x["criteria"] for m, x in r["models"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
