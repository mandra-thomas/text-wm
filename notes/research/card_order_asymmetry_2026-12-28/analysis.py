"""Retrospective CPU check of the published card results.

Without arguments verify the public means, intervals and count arithmetic.
With the acquisition directory as an argument, also reconstruct the private
paired counts and emit only aggregate results on stdout. Requires NumPy.
"""
import hashlib
import json
from math import isclose
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent / "dictionary_wording_matched_readouts_2026-12-28"


def public(tag):
    folder = RELEASE / (tag + "_cross")
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        h, name = line.split(None, 1)
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == h
    return json.loads((folder / "metrics.json").read_bytes())


def reconstruct(base, tag, published):
    import numpy as np
    sys.path.insert(0, str(base / "analysis"))
    import analyze
    run = base / "retrieved" / ("cross-" + tag)
    rows, scores = analyze.read_results(tag, run, analyze.load(run / "DONE.json")["job"])
    paired = analyze.load(base / "snapshot/paired.json")
    check = analyze.compare(tag, rows, scores, paired)
    assert json.loads(json.dumps(check)) == published
    index, raw = analyze.panel_data(tag, rows, scores, paired)
    assert sorted(index.flatten().tolist()) == list(range(32))
    out = {}
    for wording in ("original", "revised"):
        stats = out[wording] = {}
        avg = []
        for arm in ("without", "with"):
            name = wording + "_" + arm
            x = raw[name]
            assert x.shape == (32, 2, 3)
            # Twice the paired gap in micro-nats. Keep exact sign and zero.
            a = x[:, :, 0] + x[:, :, 2] - 2*x[:, :, 1]
            first, second = a.T
            counts = {i+j: int(((np.sign(first)==u) & (np.sign(second)==v)).sum())
                      for u, i in enumerate("-0+", -1) for v, j in enumerate("-0+", -1)}
            means = [first.mean()/2e6, second.mean()/2e6, (first+second).mean()/4e6]
            stats[arm] = {"signs_first_second": counts, "mean_asymmetry": means}
            avg.append(x.sum(axis=1))
        f, n, r = (avg[1] - avg[0]).T
        change = f + r - 2*n
        stats["change"] = {
            "larger_asymmetry": int((change > 0).sum()),
            "positive_block_means": int((change[index].sum(axis=1) > 0).sum()),
            "larger_favorable_shift": int((f > n).sum()),
            "smaller_signed_reverse_shift": int((r > n).sum()),
            "both_shift_changes": int(((f > n) & (r > n)).sum()),
            "mean_asymmetry": float(change.mean()/4e6),
            "interval": published["effects"]["dictionary_"+wording]["average"]["asymmetry"]["block_interval"],
        }
    return out


def verify(data, published):
    for wording in ("original", "revised"):
        w = data[wording]
        for arm in ("without", "with"):
            signs = w[arm]["signs_first_second"]
            assert sorted(signs) == sorted(i+j for i in "-0+" for j in "-0+")
            assert all(type(x) is int and x >= 0 for x in signs.values()) and sum(signs.values()) == 32
            means = w[arm]["mean_asymmetry"]
            assert isclose((means[0]+means[1])/2, means[2], abs_tol=1e-10)
            for order, value in zip(("first", "second", "average"), means, strict=True):
                cell = published["cells"][wording+"_"+arm][order]
                computed = cell["favorable_gap"]["mean"] + cell["reversed_gap"]["mean"] - 2*cell["random_gap"]["mean"]
                assert isclose(computed, value, abs_tol=1e-10)
        change = w["change"]
        effect = published["effects"]["dictionary_"+wording]["average"]["asymmetry"]
        assert isclose(change["mean_asymmetry"], effect["mean"], abs_tol=1e-10)
        assert change["interval"] == effect["block_interval"]
        assert isclose(w["with"]["mean_asymmetry"][2]-w["without"]["mean_asymmetry"][2],
                       change["mean_asymmetry"], abs_tol=1e-10)
        a, b = change["larger_favorable_shift"], change["smaller_signed_reverse_shift"]
        assert max(0, a+b-32) <= change["both_shift_changes"] <= min(a,b)
        assert change["both_shift_changes"] <= change["larger_asymmetry"] <= 32
        assert 0 <= change["positive_block_means"] <= 8


if __name__ == "__main__":
    if not __debug__ or len(sys.argv)>2:
        sys.exit("Run python analysis.py [acquisition_directory] with assertions enabled")
    result = {}
    for tag in ("gemma", "qwen"):
        published = public(tag)
        if len(sys.argv)==2:
            result[tag] = reconstruct(Path(sys.argv[1]).resolve(), tag, published)
        else:
            result[tag] = json.loads((HERE/"metrics.json").read_bytes())[tag]
        verify(result[tag], published)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
