"""Tests of the sampling and analysis scripts on simulated labels (no human labels exist).

Run from outside this folder:  python -I -B test_audit.py <bundle>/per_item
                         or:   AUDIT_PER_ITEM=<bundle>/per_item python -I -B -m pytest -q -p no:cacheprovider <path>/test_audit.py
Checks: (1) labels equal to the automatic labeller reproduce the published parser gaps exactly, give B = 0, pass the
gates, and need no third reader; the attainable ranges match their pre-label values; certification, reading status
and reference names are in the output; (2) a known injected relabelling is recovered exactly and lies inside the
attainable range; (3) noisy raters: the analysis refuses without a third reader, and with one fails G2 with readings
"not assessable"; (4) unresolved units are reported both ways and never silently imputed; (5) the third-reader packet
holds every disputed unit (facts disputes included) and its filler matches their verbatim share; (6) blinding: packets
hold no task line, model name, condition word, think tag, markdown or prompt label in history, action or reply; the
HTML shows non-verbatim histories open, embeds the instructions and asks the facts question as "contradicted";
(7) the design-weighted AUC equals a brute-force computation and is reported for every model.
"""
import csv
import os
import random
import re
import subprocess
import sys
import shutil
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_audit as AA  # noqa: E402

PY = sys.executable


def write_labels(path, lab):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "outcome_label", "other_kind", "facts_contradicted", "comment"])
        for u, (l, fct) in lab.items():
            w.writerow([u, l, "", fct, ""])


def run(per_item):
    tmp = Path(tempfile.mkdtemp(prefix="audit_test_"))
    (tmp / "SECRET_SEED.txt").write_text("test-seed-not-the-real-one\n")
    subprocess.run([PY, "-I", "-B", str(HERE / "draw_sample.py"), "--per-item", str(per_item), "--out", str(tmp)],
                   check=True, capture_output=True)
    units, krows = AA.read_key(tmp)
    pcls = {}
    for r in krows:
        pcls.setdefault(r["unit_id"], r["parser_cls"])
        assert pcls[r["unit_id"]] == r["parser_cls"], "one unit, two parser classes"
    orig_of = {u: (v["dup_of"] or u) for u, v in units.items()}
    perfect = {u: (pcls[orig_of[u]], "na") for u in units}
    write_labels(tmp / "A.csv", perfect); write_labels(tmp / "B.csv", perfect)
    met = AA.analyze(tmp, per_item, AA.read_labels(tmp / "A.csv"), AA.read_labels(tmp / "B.csv"), None,
                     tmp / "out1", n_boot=200)
    assert met["human_labels_assessable"], met["gates"]
    q = met["models"]["qwen3.5-9b"]
    e = q["R548_failure|matching-other"]
    assert abs(e["parser_gap"]["estimate"] - 0.31204379562043794) < 1e-12, e["parser_gap"]
    assert abs(e["B"]["estimate"]) < 1e-12 and abs(e["human_gap"]["estimate"] - e["parser_gap"]["estimate"]) < 1e-12
    assert abs(q["ORIG_failure|matching-other"]["parser_gap"]["estimate"] - 0.32) < 1e-12
    for m, mm in met["models"].items():
        for k, v in mm.items():
            if isinstance(v, dict) and "B" in v:
                assert abs(v["B"]["estimate"]) < 1e-12, (m, k)
    # attainable ranges (pre-label values, DESIGN.md Sec. 8) and their use in the readings
    R = met["b_attainable_range"]
    for key, (lo, hi) in {"qwen3.5-9b|R548_failure|matching-other": (-27 / 548, 3 / 548),
                          "qwen3.5-9b|ORIG_failure|matching-other": (-16 / 200, 3 / 200),
                          "qwen3-8b|R548_failure|matching-other": (-31 / 548, 34 / 548),
                          "gemma4-31b-it|ORIG_failure|matching-other": (0.0, 0.0)}.items():
        assert abs(R[key]["b_min"] - lo) < 1e-12 and abs(R[key]["b_max"] - hi) < 1e-12, (key, R[key])
    assert all(v["b_min"] == v["b_max"] == 0 for k, v in R.items() if "|R548_success|" in k)
    assert not R["qwen3.5-9b|R548_failure|matching-other"]["B_reading_informative"]
    assert R["qwen3.5-9b|ORIG_failure|matching-other"]["B_reading_informative"]
    assert R["qwen3-8b|R548_failure|matching-other"]["B_reading_informative"]
    assert not R["qwen3.8-27b|R548_failure|matching-other"]["B_reading_informative"]
    assert e["reading_B"].startswith("fixed by the verbatim share") and e["reading_human_gap"].startswith("sign fixed")
    assert met["models"]["qwen3-8b"]["ORIG_failure|matching-other"]["reading_B"].startswith("human and parser")
    # certification, reading status, reference names, same-subset contrast
    for m in AA.MODELS:
        mm = met["models"][m]
        post = m in ("qwen3-8b", "gemma4-31b-it")
        assert mm["R548_failure|matching-other"]["parser_certified"] is (not post)
        assert mm["R548_failure|matching-other"]["reading_status"].startswith("post hoc" if post else "pre-specified")
        assert mm["ORIG_failure|matching-other"]["reading_status"].startswith("pre-specified")
        assert mm["R548_failure|matching-no_task_line"]["reference"] == "no_task_line"
        assert mm["R548_failure|matching-no_task_line"]["n_items"] == 138
        assert mm["R548_failure|matching-other|items_with_reference"]["n_items"] == 138
        assert mm["ORIG_failure|matching-neutral_line"]["reference"] == "neutral_line"
        assert not any(k.endswith("-neutral") for k in mm)
    rep = (tmp / "out1" / "report.md").read_text()
    assert "post hoc, exploratory" in rep and "parser certified: False" in rep and "no_task_line" in rep
    print("test 1 ok: gaps 0.312 / 0.320, B = 0, gates pass, ranges, certification, references")

    # (2) injected relabelling: every non-verbatim R548 unit the parser calls success is read as failure
    inj = dict(perfect)
    for u in units:
        o_ = orig_of[u]
        if units[o_]["source"] == "R548" and units[o_]["canonical"] == "0" and pcls[o_] == "success":
            inj[u] = ("failure", "yes")
    write_labels(tmp / "A2.csv", inj); write_labels(tmp / "B2.csv", inj)
    met2 = AA.analyze(tmp, per_item, AA.read_labels(tmp / "A2.csv"), AA.read_labels(tmp / "B2.csv"), None,
                      tmp / "out2", n_boot=200)
    hum = {(r["model"], r["item_type"], r["item_id"], r["arm"]): int(inj[r["unit_id"]][0] == "success") for r in krows}
    rows, _ = AA.prepare_frame(per_item)
    for m in ("qwen3.5-9b", "qwen3-8b"):
        c = {(r["item_id"], r["arm"]): r["parser_success"] for r in rows if r["model"] == m and r["item_type"] == "R548_failure"}
        ids = {i for (i, a) in c if a == "matching"}
        exp = sum((hum.get((m, "R548_failure", i, "matching"), c[(i, "matching")]) - c[(i, "matching")])
                  - (hum.get((m, "R548_failure", i, "other"), c[(i, "other")]) - c[(i, "other")]) for i in ids) / len(ids)
        e2 = met2["models"][m]["R548_failure|matching-other"]
        got = e2["B"]["estimate"]
        assert abs(got - exp) < 1e-12, (m, got, exp)
        lo, hi = e2["b_attainable_range"]
        assert lo - 1e-12 <= got <= hi + 1e-12
        print(f"test 2 ok: {m} injected B recovered exactly ({got:+.4f}), inside [{lo:+.3f}, {hi:+.3f}]")

    # (3) noisy raters: refusal without a third reader; with one, G2 fails and readings are not assessable
    rng = random.Random(3)
    noisyA = {u: ((rng.choice(AA.LABELS) if rng.random() < 0.5 else v[0]), "na") for u, v in perfect.items()}
    noisyB = {u: ((rng.choice(AA.LABELS) if rng.random() < 0.5 else v[0]), "na") for u, v in perfect.items()}
    write_labels(tmp / "A3.csv", noisyA); write_labels(tmp / "B3.csv", noisyB)
    try:
        AA.analyze(tmp, per_item, AA.read_labels(tmp / "A3.csv"), AA.read_labels(tmp / "B3.csv"), None, tmp / "o", n_boot=50)
        raise AssertionError("analyze ran with disputed units and no third reader")
    except AA.MissingThirdReader:
        pass
    write_labels(tmp / "C3.csv", perfect)
    met3 = AA.analyze(tmp, per_item, AA.read_labels(tmp / "A3.csv"), AA.read_labels(tmp / "B3.csv"),
                      AA.read_labels(tmp / "C3.csv"), tmp / "out3", n_boot=50)
    assert not met3["gates"]["G2_interrater_kappa_success_vs_not"]["pass"] and not met3["human_labels_assessable"]
    assert met3["models"]["qwen3.5-9b"]["R548_failure|matching-other"]["reading_B"].startswith("not assessable")
    print("test 3 ok: refusal without third reader; noisy raters fail binary G2; 'not assessable'")

    # (4) unresolved units: three different labels on every non-verbatim R548 unit of qwen3.5-9b's NC strata
    nc_units = sorted({r["unit_id"] for r in krows if r["model"] == "qwen3.5-9b" and r["item_type"] == "R548_failure"
                       and not r["canonical"]})
    a4, b4, c4 = dict(perfect), dict(perfect), dict(perfect)
    for u in nc_units:
        a4[u], b4[u], c4[u] = ("success", "na"), ("failure", "na"), ("other", "na")
    for n_, d in (("A4", a4), ("B4", b4), ("C4", c4)):
        write_labels(tmp / f"{n_}.csv", d)
    met4 = AA.analyze(tmp, per_item, *(AA.read_labels(tmp / f"{n_}.csv") for n_ in ("A4", "B4", "C4")), tmp / "out4", n_boot=50)
    e4 = met4["models"]["qwen3.5-9b"]["R548_failure|matching-other"]
    assert met4["adjudication"]["unresolved_outcome"] == len(nc_units) and e4["unresolved_units"] == len(nc_units)
    assert e4["if_unresolved_read_as_success"] is not None
    assert e4["if_unresolved_read_as_success"]["B"]["estimate"] >= e4["B"]["estimate"]
    print(f"test 4 ok: {len(nc_units)} unresolved units reported both ways "
          f"(B {e4['B']['estimate']:+.3f} / {e4['if_unresolved_read_as_success']['B']['estimate']:+.3f})")

    # (5) third packet: every disputed unit (outcome, and facts na-vs-yes), filler matching the verbatim share
    noisyB5 = dict(noisyB)
    agreed = [u for u in units if not units[u]["dup_of"] and noisyA[u][0] == noisyB[u][0]]
    facts_only = agreed[:5]
    for u in facts_only:
        noisyB5[u] = (noisyB[u][0], "yes")
    write_labels(tmp / "B5.csv", noisyB5)
    seed = (tmp / "SECRET_SEED.txt").read_text().strip()
    nd, nf, comp = AA.third_packet(tmp, AA.read_labels(tmp / "A3.csv"), AA.read_labels(tmp / "B5.csv"), tmp / "third", seed)
    got = {r["unit_id"] for r in csv.DictReader(open(tmp / "third.csv"))}
    disputed = {u for u, v in units.items() if not v["dup_of"] and noisyA[u][0] != noisyB[u][0]} | set(facts_only)
    assert disputed <= got and len(got) == nd + nf and nd == len(disputed)
    assert abs(comp["filler_noncanonical"] / nf - comp["disputed_noncanonical"] / nd) <= 1 / nf + 1e-9, comp
    print(f"test 5 ok: third packet {nd} disputed + {nf} filler; non-verbatim share "
          f"{comp['disputed_noncanonical'] / nd:.2f} vs {comp['filler_noncanonical'] / nf:.2f}")

    # (6) blinding of the packets, replies included; HTML format
    bad = ("Your task is to", "aligned", "swapped", "neutral", "matching", "qwen", "gemma", "llama", "mistral", "olmo",
           "<think", "</think", "```", "**", "##", "Observation:", "Assistant:", "User:", "System:")
    word = re.compile(r"\b(task|goal)\b", re.I)
    for r in ("rater1", "rater2"):
        rows_ = list(csv.DictReader(open(tmp / f"packet_{r}.csv")))
        assert all(list(x) == ["unit_id", "block", "position", "history", "action", "reply", "outcome_label",
                               "other_kind", "facts_contradicted", "comment"] for x in rows_)
        for b in bad:
            hits = [x["unit_id"] for x in rows_ if b.lower() in (x["history"] + x["action"] + x["reply"]).lower()]
            assert not hits, (r, b, hits[:3])
        assert not [x["unit_id"] for x in rows_ if word.search(x["reply"] + x["action"])]
        h = (tmp / f"packet_{r}.html").read_text()
        n_open = h.count("<details open><summary>History")
        assert n_open == sum(units[x["unit_id"]]["canonical"] == "0" for x in rows_), n_open
        assert "Three rules settle cases" in h and "facts_contradicted" in h and "facts_supported" not in h
    o1 = [x["unit_id"] for x in csv.DictReader(open(tmp / "packet_rater1.csv"))]
    o2 = [x["unit_id"] for x in csv.DictReader(open(tmp / "packet_rater2.csv"))]
    assert sorted(o1) == sorted(o2) and o1 != o2
    print("test 6 ok: no task line / model / condition / think / markdown / prompt words; HTML format; orders differ")

    # (7) AUC
    r7 = random.Random(7)
    s = [r7.choice([0.0, 0.5, 1.0, 1.5]) for _ in range(60)]; y = [r7.random() < 0.4 for _ in s]; w = [r7.random() * 3 for _ in s]
    num = sum(w[i] * w[j] * ((s[i] > s[j]) + 0.5 * (s[i] == s[j])) for i in range(60) for j in range(60) if y[i] and not y[j])
    den = sum(w[i] for i in range(60) if y[i]) * sum(w[j] for j in range(60) if not y[j])
    assert abs(AA.weighted_auc(s, y, w) - num / den) < 1e-12
    for m in AA.MODELS:
        t = met["models"][m]["score_to_generation_auc_descriptive"]
        assert set(t) >= {"R548_failure|matching", "R548_failure|other", "R548_failure|no_task_line",
                          "ORIG_failure|neutral_line"}
    a = met["models"]["qwen3.5-9b"]["score_to_generation_auc_descriptive"]["R548_failure|matching"]
    assert 0.5 < a["parser_labels_full_frame_not_a_human_result"]["estimate"] <= 1
    print("test 7 ok: weighted AUC matches brute force; qwen3.5-9b R548 matching parser AUC "
          f"{a['parser_labels_full_frame_not_a_human_result']['estimate']:.3f}, human "
          f"{a['human_labels_audited_rows_design_weighted']['estimate']:.3f}")
    return tmp


def test_all():
    shutil.rmtree(run(Path(os.environ["AUDIT_PER_ITEM"])), ignore_errors=True)


if __name__ == "__main__":
    print("artefacts in", run(Path(sys.argv[1])))
