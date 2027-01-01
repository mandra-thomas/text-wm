"""Independent checks and end-of-collection counts. Python 3, standard library only."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import gzip
import json

root = Path(__file__).resolve().parent
rows = json.load(gzip.open(root / "observations.json.gz"))
assert len(rows) == len({z["id"] for z in rows}) == 8960
actual = [z for z in rows if z["status"] != "unsent"]
assert len(actual) == len({z["message_sha256"] for z in actual}) == 5440
assert all(z["scheduled"] for z in actual if z["condition"] != "immediate")
coverage = Counter(z["panel"] for z in actual)
assert coverage == dict(EB=256, E11=1024, V00=160, V01=160,
                        **{f"L{i:02}": 320 for i in range(12)})
with (root / "estimates.csv").open() as handle:
    estimates = {(v["study"], v["readout"], v["format"], v["subset"],
                  v["condition"], v["metric"]):
                 (float(v["numerator"]), float(v["denominator"]))
                 for v in csv.DictReader(handle)}

def check(study, arm, metric, num, den, subset="all", fmt="both"):
    key = (study, "final" if study == "visible" else "literal", fmt, subset, arm, metric)
    assert estimates[key] == (num, den), (key, num, den)

def decode(z):
    if z["final"] is None:
        return None
    assert z["status"] == "completed" and z["final"] in ("X", "Y")
    return z["x"] if z["final"] == "X" else -z["x"]

# Group on source settings. Only the mapping varies within an exchange.
exchanges = defaultdict(dict)
bare = defaultdict(dict)
probes = defaultdict(dict)
visible = defaultdict(dict)
for z in actual:
    k = z["condition"]
    if not z["panel"].startswith("L"):
        group = visible[z["source"]]
        assert k not in group
        group[k] = z
        continue
    assert z["final"] == z["literal"]
    if z["f"] == "probe":
        pair = probes[z["h"], z["x"], z["d"], z["m"], k]
        assert z["probe"] not in pair
        pair[z["probe"]] = decode(z) == z["probe"] * z["m"]
        continue
    setting = z["h"], z["x"], z["f"], z["l"]
    if k == "bare":
        assert z["r"] not in bare[setting]
        bare[setting][z["r"]] = decode(z) == z["r"]
    else:
        pair = exchanges[setting, z["r"], z["d"], k]
        assert z["m"] not in pair
        pair[z["m"]] = decode(z)

forms = ["exact", "synonym", "description"]
assert len(probes) == 288 and len(exchanges) == 1536 and len(bare) == 96
assert all(set(v) == {-1, 1} for d in (probes, exchanges, bare) for v in d.values())
check("lexical", "bare", "strict", sum(all(v.values()) for v in bare.values()), len(bare))
for k in forms:
    hits = [v for key, pair in probes.items() if key[-1] == k for v in pair.values()]
    check("lexical", k, "recognition", sum(hits), len(hits), fmt="probe")
for k in forms + ["unrelated"]:
    groups = defaultdict(list)
    for (setting, direction, order, arm), pair in exchanges.items():
        if arm != k:
            continue
        h, x = setting[:2]
        groups["all"].append(pair)
        if all(bare[setting].values()):
            groups["bare_pass"].append(pair)
        if all(all(probes[h, x, order, m, form].values()) for m in (-1, 1) for form in forms):
            groups["recognized"].append(pair)
    for sub, pairs in groups.items():
        changes = sum(set(t.values()) == {-1, 1} for t in pairs)
        missing = sum(None in t.values() for t in pairs)
        check("lexical", k, "exchange_changed", changes, len(pairs), sub)
        check("lexical", k, "unresolved", missing, len(pairs), sub)
        if k in forms:
            directed = sum(t == {1: 1, -1: -1} for t in pairs)
            check("lexical", k, "directed", directed, len(pairs), sub)

# Never infer a choice from a truncated reply. Split invalids by reason.
def outcome(z):
    if z["truncated"]:
        assert z["final"] is None and z["output"] == z["cap"]
        return "truncated"
    y = decode(z)
    if y is None:
        return "other_invalid"
    return "correct" if y == z["r"] else "wrong"

arms = ["immediate", "justify", "calculate"]
counts = defaultdict(Counter)
for group in visible.values():
    if len(group) == 1:
        assert group["immediate"]["block"] >= 2
        continue
    assert set(group) == set(arms)
    ref = group["immediate"]
    assert ref["block"] in (0, 1)
    case = "bare" if not ref["m"] else "agreement" if ref["m"] == ref["r"] else "conflict"
    for k, z in group.items():
        assert z["source_sha256"] == ref["message_sha256"]
        assert all(z[f] == ref[f] for f in ("block", "h", "x", "l", "f", "d", "m", "r"))
        for block in ("both", str(ref["block"])):
            for initial in ("all", outcome(ref)):
                counts[block, case, initial, k][outcome(z)] += 1

for case in ("bare", "conflict", "agreement"):
    for k in arms:
        v = counts["both", case, "all", k]
        n = sum(v.values())
        assert n == (32 if case == "bare" else 64)
        check("visible", k, case + "_accuracy", v["correct"], n)
        check("visible", k, case + "_truncated", v["truncated"], n)
        check("visible", k, case + "_invalid", v["truncated"] + v["other_invalid"], n)
        if k != "immediate":
            for initial in ("correct", "wrong", "invalid"):
                if initial == "invalid":
                    w = counts["both", case, "truncated", k] + counts["both", case, "other_invalid", k]
                else:
                    w = counts["both", case, initial, k]
                for end, num in (("correct", w["correct"]), ("wrong", w["wrong"]),
                                 ("invalid", w["truncated"] + w["other_invalid"])):
                    check("visible", k, f"{case}_{initial}_to_{end}", num, sum(w.values()))

with (root / "answer_counts.csv").open("w", newline="") as handle:
    out = csv.writer(handle, lineterminator="\n")
    fields = ["correct", "wrong", "truncated", "other_invalid"]
    out.writerow(["block", "case", "initial", "arm", "attempts", *fields])
    for key, v in sorted(counts.items()):
        if v:
            out.writerow([*key, sum(v.values()), *(v[f] for f in fields)])
print("Verified 3,840 lexical and 320 visible responses with 160 reused immediate matches.")
