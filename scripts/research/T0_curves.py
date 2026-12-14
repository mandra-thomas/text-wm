"""T0: goal effect against competence over fine-tuning, from Workstream A's stored curve evaluations
(notes/research/training_origin_design.md, section 5). Exploratory, post hoc. CPU only; reads copies, writes one JSON.

    python scripts/research/T0_curves.py CURVE_COPY_ROOT EVAL_COPY_ROOT OUT.json
CURVE_COPY_ROOT/<run>/curve/step_*.jsonl ; EVAL_COPY_ROOT/<run>/eval/items.jsonl (including base/).
"""
import hashlib, json, math, statistics as st, sys
from collections import defaultdict
from pathlib import Path
from scipy.stats import t as tdist


def L1(c):
    return c["plus"]["lp_first"] - c["plus"]["lp_nothing"]


def load(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def index(recs, fail_set, tag):
    out = defaultdict(dict)
    for r in recs:
        if r["tag"] == tag and r["set"] in (fail_set, "succ"):
            out[(r["set"], r["id"], r["cond"])][r["cand"]] = r
    return out


def auc(pos, neg):
    w = sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in pos for y in neg)
    return w / (len(pos) * len(neg))


def point(idx, fail_set, fail_ids, succ_ids):
    d = [L1(idx[(fail_set, i, "aligned")]) - L1(idx[(fail_set, i, "swapped")]) for i in fail_ids]
    m, sd = st.fmean(d), st.stdev(d)
    a = auc([L1(idx[("succ", i, "neutral")]) for i in succ_ids], [L1(idx[(fail_set, i, "neutral")]) for i in fail_ids])
    return {"dz": m / sd, "mean_nats": m, "share_moved": sum(x > 0 for x in d) / len(d), "auc": a}


def tci(xs):
    n = len(xs)
    if n < 2:
        return {"mean": xs[0] if xs else None, "n": n}
    m, se = st.fmean(xs), st.stdev(xs) / math.sqrt(n)
    h = float(tdist.ppf(0.975, n - 1)) * se
    return {"mean": m, "lo": m - h, "hi": m + h, "n": n}


def main():
    croot, eroot, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    hashes, runs = {}, {}
    base = load(eroot / "base/eval/items.jsonl")
    hashes["base/eval/items.jsonl"] = hashlib.sha256((eroot / "base/eval/items.jsonl").read_bytes()).hexdigest()
    for rd in sorted(p for p in croot.iterdir() if (p / "curve").is_dir()):
        tags = [("explore", "T_explore"), ("informed", "T_informed")] if rd.name.startswith("T_") else [(None, rd.name.split("_s")[0])]
        files = sorted((rd / "curve").glob("step_*.jsonl"))
        last = max(int(f.stem.split("_")[1]) for f in files)
        for tag, arm in tags:
            pts = []
            first = index(load(files[0]), "curve_fail", tag)
            fail_ids = sorted({i for (s, i, c) in first if s == "curve_fail" and c == "aligned"})
            succ_ids = sorted({i for (s, i, c) in first if s == "succ"})
            bidx = index(base, "fail", None)
            if all(("fail", i, c) in bidx for i in fail_ids for c in ("aligned", "swapped", "neutral")) and \
               all(("succ", i, "neutral") in bidx for i in succ_ids):
                pts.append({"step": 0, "frac": 0.0, **point(bidx, "fail", fail_ids, succ_ids)})
            for f in files:
                hashes[f"{rd.name}/curve/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest()
                s = int(f.stem.split("_")[1])
                pts.append({"step": s, "frac": s / last, **point(index(load(f), "curve_fail", tag), "curve_fail", fail_ids, succ_ids)})
            ef = eroot / rd.name / "eval/items.jsonl"
            if ef.exists():
                hashes[f"{rd.name}/eval/items.jsonl"] = hashlib.sha256(ef.read_bytes()).hexdigest()
                fidx = index(load(ef), "fail", tag)
                if all(("fail", i, "swapped") in fidx for i in fail_ids):
                    pts.append({"step": "final", "frac": 1.0001, **point(fidx, "fail", fail_ids, succ_ids)})
            end = pts[-1]["dz"]
            comp = next((p["frac"] for p in pts if p["auc"] >= 0.95), None)
            eff = next((p["frac"] for p in pts if end > 0 and p["dz"] >= 0.8 * end), None)
            runs[f"{arm}_{rd.name.split('_s')[1]}"] = {"arm": arm, "points": pts, "frac_competence_0.95": comp,
                                                       "frac_effect_80pct": eff, "n_fail": len(fail_ids), "n_succ": len(succ_ids)}
    arms = defaultdict(lambda: defaultdict(lambda: {"dz": [], "auc": []}))
    for r in runs.values():
        for k, p in enumerate(r["points"]):
            arms[r["arm"]][k]["dz"].append(p["dz"]); arms[r["arm"]][k]["auc"].append(p["auc"])
    summary = {a: {str(k): {"dz": tci(v["dz"]), "auc": tci(v["auc"])} for k, v in sorted(ks.items())} for a, ks in arms.items()}
    lag = {a: tci([r["frac_effect_80pct"] - r["frac_competence_0.95"] for r in runs.values() if r["arm"] == a
                   and r["frac_effect_80pct"] is not None and r["frac_competence_0.95"] is not None]) for a in arms}
    json.dump({"synthetic": False, "exploratory": True, "plan": "notes/research/training_origin_design.md section 5",
               "runs": runs, "arm_summary_by_point_index": summary, "lag_effect_minus_competence": lag,
               "input_sha256": hashes}, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
