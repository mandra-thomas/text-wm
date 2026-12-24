"""Generate prospective manifests and reproducible synthetic checks without reading model scores."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit

from . import analysis as a
from .score import sha, write
from .stimuli import CODES, MODEL, NOTES, ROLES, SPLITS, canonical, families, manifest, prompts, require

HISTORICAL = "88b24f6629da7cfc63c2bfac786b2a45601e7859"


def overlap():
    def source(filename):
        return subprocess.check_output(["git", "show", HISTORICAL+":wf/research/csa/"+filename], text=True)
    exclude = set(source("gen.py").split('_EXCL = set("""')[1].split('""".split())')[0].split())
    used = [n for n in source("objects.txt").split() if n.isalpha() and n not in exclude][:320]
    old = [sorted(x) for x in zip(used[::2], used[1::2])]
    require(len(old) == 160 and canonical(old) ==
            "ba3cc989fff16a061c5ad35ff8dbf8ff02df7482ce9ec11bc4cd3ec9f4686b82", "historical reference drift")
    new = [sorted((f["target"], f["alternative"])) for split in SPLITS for f in families(split)]
    require(not any(p in old for p in new), "historical pair overlap")
    return {"commit": HISTORICAL, "source_pair_sha256": canonical(old), "n_prior_pairs": len(old),
            "n_new_pairs": len(new), "unordered_overlap": 0}


def plant(stage, reverse=False):
    n = SPLITS[stage][1]
    grid = np.broadcast_to(a.reference(), (n, 2, 5, 3, 3, 16)).copy()
    if reverse:
        grid[:, 0, 0, :, 0] += 6
    st = np.broadcast_to(np.array([5., -5.])[None, None, :, None], (n, 2, 2, 2))
    dt = np.broadcast_to(np.array([5., -5.])[None, :, None], (n, 2, 2))
    x = np.column_stack([z.reshape(n,-1) for z in [grid, st, dt]])
    data = {"L": x, "p_success": expit(x), "greedy": np.ones_like(x, dtype=bool), "mass": np.full_like(x,.97)}
    return {mode: {k: v[:n if mode=="primary" else 2].copy() for k,v in data.items()} for mode in a.PASSES}


def check_variants(f):
    rows = list(prompts(f))
    cells = {tuple(r["cell"]): r for r in rows}
    for r in rows[:1440]:
        c = r["cell"].copy()
        if c[1] == "notice":
            continue
        c[1] = "notice"
        mate = cells[tuple(c)]
        left, right = [v["messages"][1]["content"].splitlines() for v in (r, mate)]
        changed = [i for i,(x,y) in enumerate(zip(left,right,strict=True)) if x != y]
        require(changed == [4+f["slot"]] and r["oracle"] == mate["oracle"], "role changed beyond label")
    return len(rows)


def generate(folder):
    folder.mkdir(exist_ok=True,parents=True)
    examples = []
    all_f = []
    for split in SPLITS:
        fs = families(split)
        all_f.extend(fs)
        m = manifest(split)
        write(folder/f"{split}.json", m)
        for f in fs:
            check_variants(f)
        require(Counter(f["slot"] for f in fs) == {0: len(fs)//2, 1: len(fs)//2}, "slot imbalance")
        if split == "dev":
            require(Counter(f["control"] for f in fs) == {k: 4 for k in range(8)}, "control imbalance")
        else:
            for f in fs:
                rows = list(prompts(f))
                examples.extend(rows[i] for i in [32, 720+32, 32+8+4+2+1, 720+32+8+4+2+1,
                                                   48+32, 96+32, 1440, 1442, 1448, 1450])
    require(len(set(f["id"] for f in all_f)) == 34, "world overlap")
    (folder/"examples.json").write_text(json.dumps(examples,indent=2,ensure_ascii=False)+"\n")
    result = {"synthetic": True, "historical_overlap": overlap(), "unique_worlds": len(all_f),
              "validated_prompts": len(all_f)*1452, "matched_role_pairs": len(all_f)*720,
              "development_control_prefixes": 32*12, "examples": len(examples)}
    for label in ("oracle", "reversal", "low_mass", "numerical_drift"):
        data = plant("dev", label == "reversal")
        if label == "low_mass":
            for d in data.values():
                d["mass"][:] = .1
        if label == "numerical_drift":
            data["precision"]["L"][0,0] += .21
            data["precision"]["p_success"] = expit(data["precision"]["L"])
        out = a.assess(data, "dev")
        result[label] = {k:out[k] for k in ["pass","checks","dissociation_screen","descriptive_direction"]}
        result[label]["examples"] = {k:out["curves"][k] for k in
                  (r+"/target-alternative/r1/withheld" for r in (*ROLES,"objective-notice"))}
        require(out["pass"] == (label in ("oracle", "reversal")), "planted admission mismatch")
        require((out["dissociation_screen"] == "direction_pattern_across_carriers_and_orders") ==
                (label == "reversal"), "planted role interpretation mismatch")
    plant_out = folder/"planted"
    write(plant_out/"metrics.json", result)
    (plant_out/"report.md").write_text(
        "# Synthetic instrument validation\n\n"
        "The exact-reference and programmed objective-reversal panels pass the controls. Only the "
        "programmed reversal meets the direction pattern. Low code mass and a planted precision discrepancy "
        "each block admission. These are software checks. No model outcomes were used.\n")
    (plant_out/"SHA256SUMS").write_text("".join(f"{sha(plant_out/f)}  {f}\n" for f in ("metrics.json","report.md")))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    generate(p.parse_args().out)
