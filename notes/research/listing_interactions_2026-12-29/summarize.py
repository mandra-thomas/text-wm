"""Run after analysis.py. Summarize matched numerical paths and paired listing contrasts."""

import collections
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

root = Path("tables")


def read(name):
    with (root / (name + ".csv")).open() as f:
        yield from csv.DictReader(f)


def write(name, rows):
    with (root / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def group(data, fields):
    out = collections.defaultdict(list)
    for r in data:
        out[tuple(r[f] for f in fields)].append(r)
    for k, v in out.items():
        yield dict(zip(fields, k)), v


def sign(x):
    return "tie" if float(x) == 0 else "+" if float(x) > 0 else "-"


def compare(key, t):
    v = dict(
        **key,
        n=len(t),
        sign_changes=sum(int(r["changed_sign"]) for r in t),
        ties_before=sum(int(r["first_tie"]) for r in t),
        ties_after=sum(int(r["second_tie"]) for r in t),
        abs_mean=mean(float(r["absolute"]) for r in t),
        abs_max=max(float(r["absolute"]) for r in t),
        exceeds_or_meets_margin=sum(
            float(r["absolute"]) >= float(r["margin"]) for r in t
        ),
    )
    v["transitions"] = json.dumps(
        dict(
            sorted(
                collections.Counter(
                    sign(r["first"]) + " to " + sign(r["second"]) for r in t
                ).items()
            )
        )
    )
    full = [r for r in t if r["before"]]
    if full:
        pairs = [r for r in full if r["side"] == "0"]
        v.update(
            pairs=len(pairs),
            pattern_changes=sum(r["before"] != r["after"] for r in pairs),
            switch_changes=sum(
                (r["before"] == "directed") != (r["after"] == "directed") for r in pairs
            ),
        )
        for name in ["before", "after"]:
            v["directed_" + name] = sum(r[name] == "directed" for r in pairs)
        for label in ["agree", "conflict"]:
            z = [
                r
                for r in full
                if ((r["side"] == "0") == (r["rule"] == "F")) == (label == "agree")
            ]
            v[label + "_n"] = len(z)
            for col in ["first", "second"]:
                v[label + "_" + col] = sum(
                    float(r[col]) * (1 if r["rule"] == "F" else -1) > 0 for r in z
                )
    return v


def main():
    t = [r for r in read("numeric") if r["rule"] != "N"]
    base = "model study precision comparison entry order".split()
    detail = []
    summaries = []
    for key, rows in group(t, base):
        v = compare(key, rows)
        items = []
        for item, a in group(rows, ["house", "side"]):
            f, r = sorted(a, key=lambda z: z["rule"])
            assert f["rule"] == "F" and r["rule"] == "R"
            u = dict(**key, **item)
            for col in ["first", "second"]:
                x, y = float(f[col]), float(r[col])
                u["M_" + col] = (x + y) / 2
                u["O_" + col] = (x - y) / 2
                u["margin_" + col] = min(x, -y)
            for k in ("M", "O", "margin"):
                u["delta_" + k] = u[k + "_second"] - u[k + "_first"]
            if f["delta_B"] and item["side"] == "0":
                df, dr = float(f["delta_B"]), float(r["delta_B"])
                u.update(delta_B_M=(df + dr) / 2, delta_B_O=(df - dr) / 2)
            items.append(u)
        for k in ("delta_M", "delta_O", "delta_B_M", "delta_B_O", "delta_margin"):
            a = [r[k] for r in items if k in r]
            if a:
                v[k] = mean(a)
                v["max_abs_" + k] = max(map(abs, a))
        detail.extend(items)
        summaries.append(v)
    write("precision_items", detail)
    write("precision_summary", summaries)
    joint = []
    for key, r in group(
        (r for r in t if r["comparison"].startswith("bf16_to_fp32_")),
        ["model", "comparison"],
    ):
        for label, items in [
            ("single", [x for x in r if "mean" not in (x["entry"], x["order"])]),
            ("pooled", [x for x in r if x["entry"] == x["order"] == "mean"]),
        ]:
            joint.append(compare(dict(**key, presentation=label), items))
    write("precision_overall", joint)
    headline = []
    ix = {
        (r["model"], r["study"], r["entry"], r["arm"], r["order"]): r
        for r in read("rankings")
    }
    for p in read("performance"):
        if p["study"] not in (
            "original",
            "revised",
            "requests96",
            "glossary_exact",
        ) or p["entry"] not in ("as_shown", "A", "B", "entry_mean", "four"):
            continue
        q = {k: p[k] for k in ["model", "study", "entry", "arm", "scenarios"]}
        for order in ["A", "B", "AA", "AB", "BA", "BB"]:
            k = tuple(q.values())[:4] + (order,)
            if k in ix:
                q[order] = ix[k]["both"]
        q.update(
            {
                k: p[k]
                for k in [
                    "random_correct",
                    "random_total",
                    "ensemble",
                    "all_individual",
                    "rescued_only",
                    "lost_despite_some",
                    "opposing",
                    "mean_cancel",
                ]
            }
        )
        headline.append(q)
    write("headline", headline)
    paired = []
    for key, r in group(
        read("overlap"), ["model", "study", "entry", "arm", "precision"]
    ):
        for label, cols in [
            (
                "uniform",
                ["A_win", "B_win"]
                if key["entry"] != "four"
                else ["AA_win", "AB_win", "BA_win", "BB_win"],
            ),
            ("ensemble", ["ensemble"]),
        ]:
            rows = [x for x in r if x["metric"] in cols]
            assert len(rows) == len(cols)
            paired.append(
                dict(
                    **key,
                    presentation=label,
                    **{
                        k: sum(int(x[k]) for x in rows)
                        for k in ["both", "gains", "losses", "neither"]
                    },
                )
            )
    write("paired", paired)
    vals = list(read("estimates"))
    checks = []
    raw = json.load(gzip.open("checks.json.gz"))
    for model in ["gemma", "qwen"]:
        for kind in ["map", "law"]:
            for arm in [
                "aligned",
                "swapped",
                "both",
                "bare",
                "irrelevant",
                "arbitrary",
                "mentions",
            ]:
                a = [
                    (round(y, 6) - round(n, 6)) * (1 if gold else -1)
                    for m, g, t, *_, gold, y, n in raw
                    if m == model
                    and t == kind
                    and (g == arm or (arm == "both" and g in ("aligned", "swapped")))
                ]
                if a:
                    checks.append(
                        dict(
                            model=model,
                            probe=kind,
                            arm=arm,
                            n=len(a),
                            correct=sum(x > 0 for x in a),
                            ties=sum(x == 0 for x in a),
                        )
                    )
    write("checks", checks)
    metrics = dict(
        checks=checks,
        headline=headline,
        paired=paired,
        precision=joint,
        recognition=list(read("recognition")),
        switches=[r for r in read("switches") if r["rule"] == "pooled_rules"],
        contrasts=[
            r
            for r in vals
            if r["arm"] == "coefficients"
            or "_minus_" in r["study"]
            or (
                r["arm"].endswith("_minus_bare")
                and r["metric"] in ("cancellation", "O", "random", "ensemble", "margin")
            )
        ],
    )
    Path("metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")


def compress_large():
    for name in [
        "coefficients",
        "estimates",
        "items",
        "numeric",
        "omissions",
        "precision_items",
        "switch_items",
    ]:
        path = root / (name + ".csv")
        path.with_suffix(".csv.gz").write_bytes(
            gzip.compress(path.read_bytes(), mtime=0)
        )


if __name__ == "__main__":
    main()
    compress_large()
