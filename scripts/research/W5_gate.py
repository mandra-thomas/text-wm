"""W5 smoke gate (design section 7.3). Machine-checked; writes gate.json with "pass" and every measured criterion.

    python scripts/research/W5_gate.py --smoke SMOKE_DIR --w5-probes W5_PROBES.jsonl --expected-sha EXPECTED.json \
        --adapter-root B_RUNS --sha-manifest MANIFEST --runlist RESCORE_RUNLIST --out GATE.json

Criteria (all must hold):
  1. the W5 probe file's SHA-256 equals the frozen value;
  2. every adapter in the rescoring run list is present and matches the archive manifest's SHA-256;
  3. the two smoke rescorings (B's S and P, seed 0) reproduce B's stored scores on the check probes (median absolute
     difference <= 0.02 nats, 95th percentile <= 0.10) and wrote complete W5 score rows with median two-candidate
     mass >= 0.90 and no token straddling the prefix boundary;
  4. the smoke training run (S5, 500 trajectories, 1 epoch) finished, wrote complete W5 score rows, had no supervised
     token straddling a span boundary, and its data came from the same-information policy at exploration 0.5 only.
"""
import argparse, hashlib, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from wf.research.w5.checks import read_sha_manifest  # noqa: E402


def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []


def gate(a) -> dict:
    res = {"criteria": {}}
    exp = json.load(open(a.expected_sha))["sha256"]
    got = fsha(a.w5_probes)
    res["criteria"]["probe_sha"] = {"expected": exp, "got": got, "pass": got == exp}
    shas = read_sha_manifest(a.sha_manifest)
    missing, bad, n = [], [], 0
    for line in open(a.runlist):
        if not line.strip() or line.startswith("#"):
            continue
        arm, seed = line.split()[:2]
        rel = f"runs/OLMo-2-0425-1B/LR9/{arm}/seed{seed}/adapter_final/adapter_model.safetensors"
        p = Path(a.adapter_root) / "OLMo-2-0425-1B" / "LR9" / arm / f"seed{seed}" / "adapter_final" / "adapter_model.safetensors"
        n += 1
        if not p.exists():
            missing.append(rel)
        elif fsha(p) != shas.get(rel):
            bad.append(rel)
    res["criteria"]["adapters"] = {"n": n, "missing": missing, "sha_mismatch": bad, "pass": n > 0 and not missing and not bad}
    sm = Path(a.smoke)
    resc = {}
    for arm in ("S", "P"):
        d = sm / "rescore" / arm / "seed0"
        chk = json.load(open(d / "check.json")) if (d / "check.json").exists() else {}
        r = rows(d / "scores_w5.jsonl")
        mass = statistics.median([x["mass_full"] for x in r]) if r else None
        ok = bool(chk.get("pass") and len(r) == 3 * a.n_smoke and mass is not None and mass >= 0.90
                  and not any(x["straddle"] for x in r) and (d / "DONE").exists())
        resc[arm] = {"check": chk, "rows": len(r), "median_mass": mass, "pass": ok}
    res["criteria"]["rescore_smoke"] = {**resc, "pass": all(v["pass"] for v in resc.values())}
    d = sm / "train" / "S5" / "seed0"
    tm = json.load(open(d / "train_meta.json")) if (d / "train_meta.json").exists() else {}
    r = rows(d / "scores_w5.jsonl")
    ok = bool((d / "DONE").exists() and len(r) == 3 * a.n_smoke and tm.get("straddle_tokens") == 0
              and not any(x["straddle"] for x in r) and list(tm.get("policy_counts", {})) == ["same:0.5"])
    res["criteria"]["train_smoke"] = {"rows": len(r), "straddle_tokens": tm.get("straddle_tokens"),
                                      "policy_counts": tm.get("policy_counts"), "pass": ok}
    res["pass"] = all(c["pass"] for c in res["criteria"].values())
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ("--smoke", "--w5-probes", "--expected-sha", "--adapter-root", "--sha-manifest", "--runlist", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--n-smoke", type=int, default=30)
    a = ap.parse_args()
    res = gate(a)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
