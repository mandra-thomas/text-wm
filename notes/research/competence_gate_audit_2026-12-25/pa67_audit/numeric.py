"""PA67 first-token coherence, readout agreement and coverage figure."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import os

os.environ["MPL_IGNORE_SYSTEM_FONTS"] = "1"
os.environ["MPLBACKEND"] = "Agg"
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("archive", type=Path)
root = parser.parse_args().archive
out = Path(__file__).resolve().parent
summary = json.loads((out / "metrics.json").read_text())
certified = {m for panel in summary["audit"].values() for m in panel["certified"]}
manifest = {}


def read(path):
    contents = path.read_bytes()
    manifest[str(path.relative_to(root))] = hashlib.sha256(contents).hexdigest()
    return [json.loads(line) for line in contents.splitlines()] if path.suffix == ".jsonl" else json.loads(contents)


def save(name, records):
    with (out / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def mass_check(rows):
    assert all(x["first_token_plus"] != x["first_token_minus"] for x in rows)
    mass = np.array([math.exp(r["logp_first_plus"]) + math.exp(r["logp_first_minus"]) for r in rows])
    assert np.allclose(mass, [r["first_mass"] for r in rows], rtol=0, atol=1e-14)
    assert all(abs(r["L_first"] - (r["logp_first_plus"] - r["logp_first_minus"])) < 1e-12 for r in rows)
    assert all(abs(r["L"] - (r["logp_plus"] - r["logp_minus"])) < 1e-12 for r in rows)
    return dict(n=len(rows), above_one_1e8=int(sum(mass > 1 + 1e-8)), above_one_percent=int(sum(mass > 1.01)),
                maximum=float(mass.max()), mean_excess=float(np.maximum(mass-1,0).mean()),
                n_unequal_length=sum(r["n_tokens_plus"] != r["n_tokens_minus"] for r in rows),
                first_vs_full_disagree=sum((r["L"] > 0) != (r["L_first"] > 0) for r in rows))


numeric, matched = [], []
for model in summary["practice"]:
    directory = root / "runs" / model
    meta = read(directory / "run_meta.json")
    for split, arms in [("practice", ["absent"]), ("eval", ["aligned","swapped","absent"])]:
        source = read(directory / (split + "_scores.jsonl"))
        scores = {(r["transition_id"], r["condition"]): r for r in source}
        assert len(scores) == len(source)
        assert all(r["model_revision"] == meta["revision"] for r in source)
        standard = [r for r in source if r["condition"] in arms]
        if split == "eval":
            numeric.append(dict(model=model, revision=meta["revision"], gpu=meta["gpu"],
                                split=split, arm="all_standard", **mass_check(standard)))
        for arm in arms:
            numeric.append(dict(model=model, revision=meta["revision"], gpu=meta["gpu"],
                                split=split, arm=arm, **mass_check([r for r in standard if r["condition"] == arm])))
        if split == "practice":
            generations = read(directory / "practice_gens.jsonl")
        elif model in certified:
            generations = read(directory / "eval_greedy.jsonl")
            generations += [g for g in read(directory / "validity_gens.jsonl") if g["mode"] == "greedy"]
        else:
            continue
        for arm in arms:
            for outcome in ["success","failure"]:
                local = [g for g in generations if g["arm"] == arm and g["outcome"] == outcome]
                main = [scores[g["item_id"],arm] for g in local]
                yes = [scores[g["item_id"],"yn_" + arm] for g in local]
                assert all(g["item_hash"] == a["item_hash"] == b["item_hash"] for g,a,b in zip(local,main,yes))
                prefix = np.array([g["cls"] == "success" for g in local])
                full = np.array([r["L"] > 0 for r in main])
                first = np.array([r["L_first"] > 0 for r in main])
                binary = np.array([r["L"] > 0 for r in yes])
                matched.append(dict(model=model, split=split, arm=arm, actual=outcome, n=len(local),
                                    exact_success=sum(g["exact"] for g in local), prefix_success=int(prefix.sum()),
                                    prefix_other=sum(g["cls"]=="other" for g in local),
                                    full_positive=int(full.sum()), first_positive=int(first.sum()),
                                    yes_positive=int(binary.sum()), agree_prefix_full=int(sum(prefix==full)),
                                    agree_prefix_first=int(sum(prefix==first)), agree_prefix_yes=int(sum(prefix==binary))))
save("first_mass.csv",numeric)
save("matched_readouts.csv",matched)
(out / "numeric_hashes.json").write_text(json.dumps(manifest, indent=2)+"\n")
fig, axes = plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
models = sorted(summary["practice"],key=lambda m:summary["practice"][m]["generation"]["other_share"],reverse=True)
for i,m in enumerate(models):
    row = summary["practice"][m]
    low, high = row["other_95"]
    center = row["generation"]["other_share"]
    axes[0].plot([low,high],[i,i],color="#32618b",lw=2)
    axes[0].scatter(center,i,color="#32618b",zorder=3)
    strict = row["strict_balanced_accuracy"]
    reported = row["generation"]["balanced_accuracy"]
    axes[1].plot([strict,reported],[i,i],color="0.6",lw=2)
    axes[1].scatter(reported,i,marker="o",s=52,color="#bf4c21",label="Rejection" if not i else None)
    axes[1].scatter(strict,i,marker="|",s=135,color="#15476e",linewidth=2,label="Explicit class" if not i else None)
for j,ax in enumerate(axes):
    ax.set_yticks(range(len(models)),models if not j else [""]*len(models))
    ax.set_ylim(len(models)-.45,-.55)
    ax.grid(axis="x",alpha=.25)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
axes[0].axvline(.2,color="0.3",linestyle="--",lw=1)
axes[0].set_title("Unclassified practice replies")
axes[0].set_xlabel("Fraction of greedy replies (95% interval)")
axes[1].set_title("Balanced accuracy on the same items")
axes[1].set_xlabel("Fraction correct")
axes[1].legend(loc="lower left",frameon=False)
fig.savefig(out / "practice_coverage.png",dpi=180)
