"""CLI for the frozen MIT archival audit. See ../plans/MIT_PLAN.md for interpretation."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import platform
import tempfile

import matplotlib
import numpy as np
import scipy

from mit_analysis import analyze
from mit_inputs import (HERE, MANIFEST_HASH, PLAN_HASH, SELECTED_HASH, SOURCE, METHODS,
                        admit, decode, digest, require)
from mit_stats import FAMILY, BANDS


def native(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


def encode(x):
    return (json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
                       default=native) + "\n").encode()


def identity():
    return dict(plan=PLAN_HASH, source=SOURCE, manifest=MANIFEST_HASH, selection=SELECTED_HASH,
                code={f.name: digest(f.read_bytes()) for f in sorted(HERE.glob("mit_*.py"))},
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              scipy=scipy.__version__, matplotlib=matplotlib.__version__))


def save(path, data):
    """Publish a complete file once. An interrupted rerun may only reuse byte-identical output."""
    if path.exists():
        require(path.read_bytes() == data, f"refusing changed output {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def checkpoint(path, fingerprint, c, run):
    if not path.exists():
        result = run()
        data = encode(dict(fingerprint=fingerprint, result=result, checksum=digest(encode(result))))
        save(path, gzip.compress(data, compresslevel=6, mtime=0))
        return result
    saved = decode(gzip.decompress(path.read_bytes()))
    result = saved["result"]
    require(saved["fingerprint"] == fingerprint and saved["checksum"] == digest(encode(result)) and
            all(result[k] == c[k] for k in ("model", "platform")), "checkpoint mismatch")
    return result


def family_check(slots):
    identities = {(x["platform"], x["model"], x["method"], x["group"], x["measure"]) for x in slots}
    counts = Counter((x["platform"], x["measure"]) for x in slots)
    require(len(identities) == len(slots) == FAMILY and counts ==
            {("ls", "x"): 60, ("ls", "y"): 60, ("ls", "u"): 27,
             ("sb", "x"): 38, ("sb", "u"): 19}, "fixed family")
    require(all(r["method"] not in ("ordinary", "removal") for r in slots), "control in interval family")


def plot(result):
    """A separate plot per run. Units of responsiveness differ between platforms."""
    from io import BytesIO
    from matplotlib.figure import Figure

    p = result["platform"]
    slots = result["intervals"]
    names = dict(fact="Facts", oracle_state="Supplied state", own_state="Generated state",
                 relevance_note="Relevance instruction", relevance_reasoning="Generated reasoning")
    categories = dict(U="Open, uninformative", F="Settled failure", S="Settled success")
    if p == "sb":
        categories = dict(F="Failure", S="Success")
    keys = [(m, g) for m in names for g in categories
            if any(s["method"] == m and s["group"] == g for s in slots)]
    methods = list(dict.fromkeys(m for m, _ in keys))
    h = 4.7 + .39*len(keys)
    fig = Figure(figsize=(11.5, h), dpi=125)
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.295, right=.97, wspace=.64, top=1-1.4/h, bottom=1.25/h)
    fig.suptitle(f"{result['model']}   /   {'House' if p == 'ls' else 'TextWorld'}   /   {slots[0]['n']} units",
                 y=1-.18/h, fontsize=15)
    margin = next(s["margin"] for s in slots if s["measure"] == "x")
    left.axvspan(-margin, margin, color="#e9eef2")
    for ax in (left, right):
        ax.axvline(0, color="#56616a", lw=1)
        ax.grid(axis="x", color="#e7e9eb", lw=.6)
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, labelsize=9)
    for s in slots:
        retention = s["measure"] == "u"
        x, primary = s["point"], s["bands"]["primary"]
        if retention:
            ax, y, color = right, methods.index(s["method"]), "#67458c"
        else:
            y = keys.index((s["method"], s["group"]))
            if p == "ls":
                y += -.13 if s["measure"] == "x" else .13
            ax, color = left, "#116b80" if s["measure"] == "x" else "#ac4929"
        if primary["low"] is not None:
            ax.hlines(y, primary["low"], primary["high"], color=color, lw=1.3)
        ax.plot(x, y, "o" if primary["low"] is not None else "x", color=color, ms=4.5)
    left.set_yticks(range(len(keys)), [names[m]+" · "+categories[g] for m, g in keys])
    right.set_yticks(range(len(methods)), [names[m] for m in methods])
    left.set_ylim(len(keys)-.45, -.55)
    right.set_ylim(len(methods)-.45, -.55)
    left.set_title("Change in absolute task movement", fontsize=11)
    right.set_title("Response above 90% of ordinary", fontsize=11)
    left.set_xlabel("Treated minus ordinary (nats)")
    right.set_xlabel("Open slope difference" if p == "ls" else "Discrimination difference (nats)")
    legend = ("Blue shows magnitude after form averaging. Orange shows mean form magnitude." if p == "ls" else
              "Blue shows outcome magnitude. Discrimination includes the full evidence package.")
    fig.text(.04, .80/h, legend+" Shading marks the exploratory margin.", fontsize=9)
    fig.text(.04, .55/h, "Whiskers show nominal primary bands across 204 slots. A cross marks unavailable uncertainty. "
             "Sensitivity checks appear in intervals.jsonl.", fontsize=9)
    desc = ("Ordinary response undetected. Retention is uninformative." if
            not result["methods"][0]["ordinary_detected"] else "Positive response differences alone cannot establish selective correction.")
    fig.text(.04, .29/h, desc+" Only eligible comparisons are shown.", fontsize=9)
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    return buf.getvalue()


GUIDE = """# Absolute task movement in the MIT archive

Each intervention uses ordinary conditioning from the same run as its reference. All rows use the same matched items or worlds within that run. Changes are treated minus ordinary. The two task sides A and B refer to the queried and other object, respectively. In TextWorld these are aligned and swapped. Neutral is ordinary neutral only. House deletion retains the reliability instruction and neutral omits it.

The 204 slots in `intervals.jsonl` give exact archive means and nominal Bonferroni uncertainty diagnostics. The primary bands use a Gaussian critical value with a paired block-bootstrap standard error. The house resamples four contiguous items with circular wraparound, TextWorld whole worlds. The additional Student, longer block and template checks are sensitivity analyses. Small samples and shared templates limit extrapolation. The bands establish neither simultaneous coverage nor equivalence. A missing band cannot pass the screen. Leave-out ranges use the six disjoint four-item blocks or each world for 24-unit samples. Starting margins are absolute raw scores, with zero separated and each upper boundary included. The 0.01, 0.10 and 0.25 nat bands measure threshold proximity. They provide no measurement-error bound.

The house movement statistics x and y take the magnitude after and before averaging success-oriented forms, respectively. TextWorld has one form. U denotes open histories with uninformative cues, F failure and S success. Facts in the house have only the two informative settled levels in movement comparisons. Deletion is mechanical and descriptive. Gated groups have no new comparisons. In each interval row u measures the treated response above 90 percent of ordinary, using the house open slope or TextWorld evidence discrimination. Positive values do not independently demonstrate retention. Consult historical labels and detection in `methods.jsonl`. Every shortlist is exploratory. Adverse diagnostics make an otherwise robust shortlist ambiguous. Neither privileged facts nor supplied states establish unaided use of evidence. Generated state text can be wrong.

The model files are gzip-compressed JSON. Inside `result`, the cell rows store raw log odds in unit_order. A missing side marks a single shared score. Neutral has no house rule. The success question is s, failure question f, and TextWorld outcome question O. Oriented failure answers reverse the raw score. Accuracy uses Yes only above zero, including the new exploratory TextWorld convention. The frozen registration rule is unchanged. The diagnostic tables report counts and unconditional rates for matched transitions. Numeric null marks an unavailable value. Form-specific score errors, squared discrepancies of the success-form Yes share and the bounded movement diagnostic have distinct interpretations. The Yes share is an elicited answer statistic without a validated environmental probability interpretation.

The cancellation quantities R, M, I, J and S follow the definitions in the frozen plan. Within-item plus across-item and within-cell plus across-cell are alternative partitions of the same remainder. Unqualified failure outcomes appear only in original reproduction checks and gate records. Exact noisy updates and task-side references subtract the warranted finite shift, including zero for settled nuisance movement. TextWorld comparison includes unequal evidence recency. No intervention-specific neutral control or downstream decisions are available.

## Model-by-model exploratory screens

"""


def run(root, output, verify_only):
    require(not output.resolve().is_relative_to(root.resolve()), "output inside archive")
    ident = identity()
    fingerprint = digest(encode(ident))
    manifest, runs = admit(root)  # global barrier: no new contrasts until all reproductions succeed
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        require((output/"identity.json").is_file(), "nonempty output without identity")
    save(output/"identity.json", encode(ident))
    save(output/"inputs.json", encode(manifest))
    if verify_only:
        return
    intervals, methods, units, audit = [], [], [], GUIDE
    outputs = ["identity.json", "inputs.json"]
    for c in manifest["enrollment"]:
        if not c["n"]:
            for method in METHODS[1:]:
                methods.append(dict(model=c["model"], platform=c["platform"], n=0, method=method,
                                    gates=c["gates"], blocked=c["blocked"], neutral_preservation=None,
                                    downstream_utility=None))
            audit += f"- {c['model']} on TextWorld was not assessable because the practice gate failed.\n"
    for c, raw, items in runs:
        stem = f"{c['platform']}_{c['model']}"
        filename = f"{stem}.json.gz"
        result = checkpoint(output/filename, fingerprint, c, lambda: analyze(c, raw, items))
        intervals.extend(result["intervals"])
        methods.extend(result["methods"])
        units.extend(dict(platform=c["platform"], model=c["model"], **r) for r in result["units"])
        save(output/f"{stem}.png", plot(result))
        outputs.extend([filename, f"{stem}.png"])
        audit += f"\n### {c['model']} on {'the house' if c['platform']=='ls' else 'TextWorld'}\n\n"
        for m in result["methods"]:
            text = m.get("blocked") or m["archive_shortlist"]
            if "screen" in m:
                text += ". Retention " + m["screen"]["retention"]
                if m["screen"]["possible_broad_suppression"]:
                    text += ". Possible broad suppression"
            audit += f"- {m['method']} — {text}.\n"
    family_check(intervals)
    require(len(methods) == 84 and identity() == ident, "enrollment or code changed during analysis")
    for name, rows in (("intervals", intervals), ("methods", methods), ("units", units)):
        save(output/f"{name}.jsonl", b"".join(encode(row) for row in rows))
        outputs.append(f"{name}.jsonl")
    save(output/"README.md", audit.encode())
    outputs.append("README.md")
    sums = "".join(f"{digest((output/name).read_bytes())}  {name}\n" for name in sorted(outputs))
    save(output/"SHA256SUMS", sums.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true", help="stop after admission and original reproduction")
    args = parser.parse_args()
    run(args.archive_root, args.output, args.verify_only)

