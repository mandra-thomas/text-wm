"""PB-E3 S-own test: the same-information run's own excess on B2's RAND probes, LR1, history lengths 1 to 5.

Method and rule: notes/research/PB_E3_SOWN_record.md, sections 1 and 2 (pushed before this script was run).
    python scripts/research/pb_e3_sown.py --root $R --out notes/research/PB_E3_analysis/SOWN/sown_result.json
$R is text-wm-runs-archive/research_2026-12. Every score file is checked against MANIFEST_B2_2026-12-13_2105.sha256.
Excess as in OP0 section 6 / E3b-0: e = [L_full(aligned) - L_full(other)] - [logit q_int(aligned) - logit q_int(other)],
rows with tag_mode "none" only.
"""
import argparse, hashlib, json, math
from pathlib import Path
import numpy as np
from scipy import stats

SEEDS = list(range(3, 15))
HERE = Path(__file__).resolve().parents[2] / "notes/research/PB_E3_analysis"


def manifest(path):
    out = {}
    for line in open(path):
        h, f = line.split(None, 1)
        out[f.strip().lstrip("./")] = h
    return out


def load(path, want):
    b = path.read_bytes()
    assert hashlib.sha256(b).hexdigest() == want, path
    out = {}
    for line in b.decode().splitlines():
        r = json.loads(line)
        if r.get("tag_mode", "none") == "none":
            out[(r["probe_id"], r["role"])] = float(r["L_full"])
    return out


def logit(q):
    q = max(min(q, 1 - 1e-9), 1e-9)
    return math.log(q / (1 - q))


def tint(v):
    v = np.asarray(v, float); n = len(v)
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return {"mean": float(v.mean()), "lo95": float(v.mean() - h), "hi95": float(v.mean() + h), "sd": float(v.std(ddof=1)),
            "n": n, "n_pos": int((v > 0).sum()), "per_seed": [round(float(x), 4) for x in v]}


def rule(iv, coarse, exact=0.0):
    cc = iv["lo95"] <= coarse <= iv["hi95"]; ce = iv["lo95"] <= exact <= iv["hi95"]
    if cc and not ce: return "box-blind supported"
    if ce and not cc: return "exact supported"
    if not cc and not ce: return "neither"
    return "not determined"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gen", default="LR1")
    a = ap.parse_args(argv)
    gen = a.gen
    mb = manifest(a.root / "MANIFEST_B2_2026-12-13_2105.sha256")
    pb = (a.root / "B2/probes/probes.jsonl").read_bytes()
    ph = hashlib.sha256(pb).hexdigest()
    assert ph.startswith("39bb76e7"), "B2 probe file hash"
    probes = {p["probe_id"]: p for p in map(json.loads, pb.decode().splitlines())}
    pats = [json.loads(l) for l in open(HERE / "per_probe_patterns.jsonl")]
    cs = {c["probe_id"]: c for c in map(json.loads, open(HERE / "CS/cs_per_probe.jsonl"))
          if c["set"] == "RAND" and c["gen"] == gen}
    pr = [p for p in pats if p["gen"] == gen]
    ids = [p["probe_id"] for p in pr]
    hl = np.array([p["hist_len"] for p in pr])
    m15 = (hl >= 1) & (hl <= 5)
    cS = np.array([cs[i]["c_S"] for i in ids])
    dint = np.array([logit(probes[i]["cues"]["aligned"]["ref"]["int"]) - logit(probes[i]["cues"]["other"]["ref"]["int"])
                     for i in ids])
    res = {"label": "test of a prediction made after the data existed but before this subset was read",
           "gen": gen, "probe_file_sha256": ph, "n_probes_all": len(ids), "n_probes_len1to5": int(m15.sum()),
           "max_abs_dint_len1to5": float(np.abs(dint[m15]).max()),
           "pred_box_blind_len1to5": float(cS[m15].mean()), "pred_exact": 0.0, "files": {}}
    e = {}
    for s in SEEDS:
        rel = f"runs/OLMo-2-0425-1B/{gen}/S/seed{s}/scores_final.jsonl"
        z = load(a.root / "B2" / rel, mb[rel])
        res["files"][rel] = mb[rel]
        e[s] = np.array([z[(i, "aligned")] - z[(i, "other")] for i in ids]) - dint
    # primary
    prim = tint([e[s][m15].mean() for s in SEEDS])
    res["primary"] = prim
    res["reading"] = rule(prim, res["pred_box_blind_len1to5"])
    # descriptive (record section 3): length 0, per length, slope on c_S with one intercept per length
    res["len0"] = tint([e[s][hl == 0].mean() for s in SEEDS])
    res["by_length"] = {str(L): {"n": int((hl == L).sum()), "pred_box_blind": float(cS[hl == L].mean()),
                                 "observed": tint([e[s][hl == L].mean() for s in SEEDS])} for L in range(6)}
    X = np.column_stack([cS[m15]] + [(hl[m15] == L).astype(float) for L in range(1, 6)])
    slopes = [float(np.linalg.lstsq(X, e[s][m15], rcond=None)[0][0]) for s in SEEDS]
    res["slope_on_cS_len_intercepts"] = tint(slopes)
    z0 = cS[m15] < 0.05; top = cS[m15] >= np.quantile(cS[m15], 0.9)
    res["cS_near0_vs_top_tenth"] = {"n_near0": int(z0.sum()), "n_top": int(top.sum()),
                                    "pred_near0": float(cS[m15][z0].mean()), "pred_top": float(cS[m15][top].mean()),
                                    "obs_near0": tint([e[s][m15][z0].mean() for s in SEEDS]),
                                    "obs_top": tint([e[s][m15][top].mean() for s in SEEDS])}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("n_probes_len1to5", "max_abs_dint_len1to5", "pred_box_blind_len1to5",
                                          "primary", "reading")}, indent=1))


if __name__ == "__main__":
    main()
