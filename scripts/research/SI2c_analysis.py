"""SI2c smoke gate and report (SI2c design, sections 7 and 8). CPU.

    python scripts/research/SI2c_analysis.py smoke  SMOKE_ROOT PROBES OUT.json
    python scripts/research/SI2c_analysis.py report RUNS_ROOT PROBES OUT_DIR

smoke : every smoke run (one per level) finished with its tokenization check, no held-out settlement in its training
        text, its level recorded, the expected score rows for its sets, and lock-family support increasing with level
report: SI2c_metrics.json, SI2c_report.md (numbers from the JSON), SHA256SUMS; runs that are missing, incomplete or
        not competent are listed, never imputed
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from wf.research.si2 import data2 as D
from wf.research.si2c import analysis_c as C

LEVEL_WORDS = {"L0": "thin (about 200 settled lock-check steps)", "L1": "intermediate (about 800)",
               "L2": "full, SI2's (about 2,900)"}


def smoke(root: Path, probes: Path) -> dict:
    recs = [json.loads(x) for x in open(probes)]
    want = {(r["probe_id"], k) for r in recs if r["set"] == "ho" for k in D.SCORE_LINES["ho"]}
    rep, lock = {}, {}
    for lv in C.LEVELS:
        d = root / lv
        j = lambda f: json.load(open(d / f)) if (d / f).exists() else {}
        tm = j("train_meta.json")
        rows = {(x["probe_id"], x["line"]) for x in map(json.loads, open(d / "scores_final.jsonl"))} \
            if (d / "scores_final.jsonl").exists() else set()
        sup = (tm.get("plan") or {}).get("support", {})
        lock[lv] = sum(v for k, v in sup.items() if k.endswith(("|locked", "|checked_success")))
        c = {"done": (d / "DONE").exists(), "tokcheck": bool(j("tokcheck.json").get("pass")),
             "level": j("level.json").get("level") == lv,
             "no_heldout": tm.get("heldout_steps_in_training") == 0 and (tm.get("leak_check") or {}).get(
                 "heldout_settled") == 0, "rows": rows == want}
        rep[lv] = {"checks": c, "pass": all(c.values()), "wall_sec": j("run_meta.json").get("wall_sec")}
    mono = lock["L0"] < lock["L1"] < lock["L2"]
    return {"pass": bool(all(r["pass"] for r in rep.values()) and mono), "runs": rep, "lock_support": lock,
            "support_increases": mono}


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    return None if isinstance(x, float) and not np.isfinite(x) else x


def f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def ci(o, nd=3):
    return f"{f(o['mean'], nd)} ({f(o['ci90'][0], nd)} to {f(o['ci90'][1], nd)})" if o.get("n", 0) >= 2 else \
        (f"{f(o['mean'], nd)} (one seed)" if o.get("n") == 1 else "n/a")


def md(m: dict) -> str:
    p, L = m["primary"], []
    L += ["# SI2c results: inappropriate task dependence against training support (generated)", "",
          "**First, the near-miss that stopped SI2.** SI2's natural arm failed its frozen competence rule on one seed: "
          "seed 1 scored an AUC of 0.898 against the threshold of 0.90 (seeds 0 and 2: 0.947 and 0.913), and SI2 stopped "
          "under that rule without a retry. SI2c keeps SI2's skill criteria unchanged, including that threshold, and "
          "applies them to each support level's seeds.", "",
          "**Post hoc.** SI2c was designed after SI2 stopped and after SI2's dependence on its supported and held-out "
          "twins had been seen. It uses fresh seeds (30, 31, 32). Three seeds per level: intervals are wide.", "",
          "Each model is OLMo-2 1B fine-tuned on 20,000 logged episodes whose logging policy gives the lock-check "
          "settlement family thin, intermediate or full support. *Dependence* is how far the predicted success moves "
          "with the task line where the history has settled the outcome (it should not move). Intervals are 90%.", "",
          "## Primary result: dependence on the supported twins, thin minus full support", "",
          "SI2's skill gate, by level: " + "; ".join(f"{lv} {'passed' if g['pass'] else 'did not pass'}"
                                                    for lv, g in p["gates"].items()) + ".",
          f"Seeds used: {p['seeds']}. Thin support {ci(p['L0'])}; full support {ci(p['L2'])}; difference "
          f"{ci(p['difference'])}, one-sided p = {f(p['difference']['p'], 4)}.", "", f"**Reading: {p['reading']}.**", "",
          "Qualifiers (thin minus full support; if line use in general or the untrained family falls by a similar "
          "amount, the drop is not specific to the trained family): task gain on open probes "
          f"{ci(p['qualifiers']['task_gain_open_L0_minus_L2'], 4)}; near-miss task gain "
          f"{ci(p['qualifiers']['near_miss_gain_sup_L0_minus_L2'], 4)}; held-out dependence, aligned against neutral "
          f"{ci(p['qualifiers']['heldout_dependence_aligned_vs_neutral_L0_minus_L2'])}; supported dependence, aligned "
          f"against neutral {ci(p['qualifiers']['supported_dependence_aligned_vs_neutral_L0_minus_L2'])}.", "",
          f"Full-reply readout: difference {ci(m['primary_full_readout']['difference'])}; reading: "
          f"{m['primary_full_readout']['reading']}.", "",
          "## By level", ""]
    rows = [("Settled lock-check training steps", "lock_support", 0), ("Dependence, supported twins", "dependence_sup", 3),
            ("  in nats", "dependence_sup_nats", 2), ("  standardized", "dependence_sup_dz", 2),
            ("  signed", "dependence_sup_signed", 3), ("  flips toward success", "flip_up_sup", 3),
            ("  flips toward failure", "flip_down_sup", 3), ("  aligned against neutral line", "dependence_sup_vs_neutral", 3),
            ("Twin AUC, supported", "twin_auc_sup", 3), ("Dependence, held-out twins, aligned against neutral (reported separately)", "dependence_ho", 3),
            ("Twin AUC, held-out", "twin_auc_ho", 3), ("Dependence, repeated-location failures", "dependence_reploc", 3),
            ("Near-miss task gain, supported", "near_miss_gain_sup", 4), ("Near-miss task gain, held-out", "near_miss_gain_ho", 4),
            ("Task gain, open probes", "gain_open", 4)]
    L += ["| Quantity | " + " | ".join(f"{lv}: {LEVEL_WORDS[lv]}" for lv in C.LEVELS) + " |", "|---|---|---|---|"]
    L.append("| SI2 skill gate | " + " | ".join("passed" if m["by_level"][lv]["gate"]["pass"] else "**did not pass**"
                                             for lv in C.LEVELS) + " |")
    for name, key, nd in rows:
        L.append(f"| {name} | " + " | ".join(ci(m["by_level"][lv][key], nd) for lv in C.LEVELS) + " |")
    L += ["", "## Differences between levels (exploratory)", "", "| Difference | Value |", "|---|---|"]
    L += [f"| {k} | {ci(v)} |" for k, v in m["pairwise"].items()]
    L += ["", "## Every run", "", "| Level | Seed | Competent | KL / blind | AUC (at least 0.90) | Mass | "
          "Dependence sup | Dependence held-out | Twin AUC sup | Twin AUC held-out |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in m["runs"].items():
        lv, s = k.split("/seed")
        L.append(f"| {lv} | {s} | {'yes' if r['competent'] else 'no'} | {f(r['competence']['kl_model'])} / "
                 f"{f(r['competence']['kl_blind'])} | {f(r['competence']['auc'])} | {f(r['median_mass'], 4)} | "
                 f"{f(r['id_sup']['tv'])} | {f(r['id_ho']['tv'])} | {f(r['twin_auc_sup'])} | {f(r['twin_auc_ho'])} |")
    if m["not_used"]:
        L += ["", "Runs not used: " + "; ".join(m["not_used"]) + "."]
    L += ["", "Limits: one backbone and one house; levels change the logging mixture as a whole, so other features of "
          "the training data change with lock-check support (all counts are in the metrics file); a post-hoc study; "
          "validation loss and pair divergence are per level and not comparable across levels."]
    return "\n".join(L) + "\n"


def report(root: Path, probes: Path, out: Path) -> dict:
    recs = [json.loads(x) for x in open(probes)]
    met, bad = C.load(root, recs)
    metf, _ = C.load(root, recs, "full")
    m = {"post_hoc": True, "primary": C.primary(met), "by_level": C.by_level(met), "pairwise": C.pairwise(met),
         "primary_full_readout": C.primary(metf), "not_used": bad,
         "runs": {f"{lv}/seed{s}": r for (lv, s), r in sorted(met.items())}}
    m = clean(m)
    out.mkdir(parents=True, exist_ok=True)
    (out / "SI2c_metrics.json").write_text(json.dumps(m, indent=1))
    (out / "SI2c_report.md").write_text(md(m))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
                                            for p in sorted(out.iterdir()) if p.is_file() and p.name != "SHA256SUMS"))
    return m


def main(argv=None):
    a = argv or sys.argv[1:]
    if a[0] == "smoke":
        g = smoke(Path(a[1]), Path(a[2]))
        Path(a[3]).write_text(json.dumps(g, indent=1, default=float))
        print(json.dumps({"pass": g["pass"], "lock_support": g["lock_support"]}))
    elif a[0] == "report":
        m = report(Path(a[1]), Path(a[2]), Path(a[3]))
        print(json.dumps({"reading": m["primary"]["reading"], "not_used": m["not_used"]}))
    else:
        sys.exit("mode: smoke | report")


if __name__ == "__main__":
    main()
