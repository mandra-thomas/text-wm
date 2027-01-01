"""Rebuild the full comparison from the three public releases. Requires NumPy."""
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
base = root.parent / "open_31"
second = root.parent / "overnight_01"
sys.path.insert(0, str(base))
import estimate


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay():
    with (base / "models.csv").open() as f:
        models = {x["folder"]: x for x in csv.DictReader(f)}
    seen = set()
    summary = []
    for m in ("ol", "ms", "ex", "gl", "ne"):
        dest = root / m
        cert = json.loads((dest / "receipt.json").read_text())
        assert cert["model"] == m and cert["rows"] == 2048
        for k in ("checkpoint", "revision"):
            assert cert[k] == models[m][k]
        assert cert["greedy"] and cert["token_cap"] == 128 and cert["precision"] == "bf16"
        for k in ("observations", "bindings"):
            assert sha(dest / (k + ".json.gz")) == cert[k]
        extra = load(dest / "observations.json.gz")
        bindings = load(dest / "bindings.json.gz")
        assert Counter(v["p"] for v in extra) == {"q0h1": 1024, "q1h0": 1024}
        assert len(bindings) == len(extra)
        for row in extra:
            assert bindings[row["id"]][1] == row["token"]
        rows = load(base / m / "observations.json.gz")
        if m in ("gl", "ne"):
            rows += load(second / m / "observations.json.gz")
        rows += extra
        panels = ["q0h0", "q0h1", "q1h0", "q1h1"]
        assert Counter(x["p"] for x in rows) == dict(q0b=256, q1b=256, **dict.fromkeys(panels, 1024))
        for v in rows:
            key = (m, v["token"])
            assert key not in seen
            seen.add(key)
            assert (v["kind"] == "literal") == (v["y"] in (-1, 1))
            assert v["mass"] is None or 0 <= v["mass"] <= 1.00001
        stats = estimate.analyze(rows, {})
        estimate.export(stats, dest)
        for p in panels:
            for fmt in ("both", "table", "tickets"):
                group = [v for v in rows if v["p"] == p and fmt in ("both", v["f"])]
                assert len(group) == (1024 if fmt == "both" else 512)
                answers = {(v["h"], v["f"], v["x"], v["l"], v["r"], v["d"], v["m"]): v["y"] for v in group}
                assert len(answers) == len(group)
                pairs = [(y, answers[h, f, x, l, r, d, -r], r)
                         for (h, f, x, l, r, d, target), y in answers.items() if target == r]
                assert 2 * len(pairs) == len(group)
                a = sum(y == r for y, z, r in pairs)
                c = sum(z == r for y, z, r in pairs)
                switched = sum(y == r and z == -r for y, z, r in pairs)
                valid = sum(y is not None and z is not None for y, z, r in pairs)
                for metric, value in [("agreement", a), ("conflict", c), ("penalty", a-c),
                                      ("both_resolved", valid), ("follows_exchange", switched)]:
                    assert tuple(stats[fmt, "all", p, metric].sum(axis=0)) == (value, len(pairs))
                summary.append([models[m]["checkpoint"], fmt, "original" if p[1] == "0" else "explicit",
                                "pickup" if p[-1] == "0" else "neutral", len(pairs), a, c,
                                valid, switched, sum(v["y"] is None for v in group)])
    assert len(seen) == 23040
    with (root / "choices.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("checkpoint format question heading exchanges agreement_correct conflict_correct complete_pairs directed_switches invalid_answers".split())
        w.writerows(summary)
    print("Verified 10,240 new and 12,800 reused choices for five checkpoints.")


if __name__ == "__main__":
    replay()
