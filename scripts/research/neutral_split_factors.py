"""Factor comparisons of the neutral split (plan sections 9 and 11): pairs of cells that differ in one thing, whether the nats label moves
between the group in which the aligned line raises and the group in which the swapped line lowers, and a cross-check against the
independently written split in paperA_neutral_split.json. CPU only; reads metrics.json, writes factors.json.

    python scripts/research/neutral_split_factors.py --dir notes/research/neutral_split_analysis
"""
import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

UP, DOWN = {"both above", "aligned raises"}, {"swapped lowers", "both below"}
group = lambda lab: "up" if lab in UP else "down" if lab in DOWN else "mixed" if lab == "both sides" else "other"
ORD = {"up": 1, "mixed": 0, "down": -1}
COMPETENT_OUT = {"qwen3-0.6b", "qwen3-1.7b", "llama3.2-1b", "qwen3.5-9b-plain"}  # the last is a format of a model already counted


def level_cells(C):
    """The cells of the level table: chat format, main and item-type cells, gate not failed, repeated score sets and incompetent models left out."""
    skip = {"qwen3-0.6b", "qwen3-1.7b", "llama3.2-1b"}
    return [c for c in C if c["format"] == "chat" and c["role"] in ("main", "item type") and c["study"] != "X2N" and c["gate"] != "fail" and not (c["study"] == "Size series" and (c["model"] in skip or c["model"] == "qwen3-8b")) and c["subset"] not in ("step 0", "later steps")]


def brief(c):
    b = lambda x: [x["est"], *x["ci95"]]
    return {"label": c["nats"]["label"], "group": group(c["nats"]["label"]), "aligned_part": b(c["nats"]["aligned_part"]), "swapped_part": b(c["nats"]["swapped_part"]), "midpoint_minus_neutral": b(c["nats"]["midpoint_minus_neutral"]),
            "prob_label": c["prob"]["label"], "prob": [c["prob"]["aligned_part"]["est"], c["prob"]["swapped_part"]["est"]], "neutral_nats": c["mean_nats"]["neutral"], "neutral_prob": c["mean_prob"]["neutral"], "n": c["n_items"], "gate": c["gate"],
            "saturated_share": c["saturated_share"]}


def pairs(cells, name, vary, a, b, where):
    """Cells equal in everything except `vary` (a dict of the fields allowed to differ, with the two values)."""
    keys = ("env", "study", "model", "format", "readout", "outcome", "subset", "neutral_line")
    idx = {}
    for c in cells:
        if where(c) and c["role"] != "polarity" or (where(c) and name == "question polarity"):
            idx[tuple(c[k] for k in keys if k not in vary) + (tuple(c[k] for k in vary),)] = c
    out = []
    for k, c in idx.items():
        if k[-1] == a and (k[:-1] + (b,)) in idx:
            d = idx[k[:-1] + (b,)]
            x, y = brief(c), brief(d)
            out.append({"held_fixed": dict(zip([q for q in keys if q not in vary], k[:-1])), "first": {"value": list(a), **x}, "second": {"value": list(b), **y},
                        "switch": {x["group"], y["group"]} == {"up", "down"}, "moved": x["group"] != y["group"], "toward_down": ORD.get(y["group"], 0) < ORD.get(x["group"], 0) and "other" not in (x["group"], y["group"]),
                        "toward_up": ORD.get(y["group"], 0) > ORD.get(x["group"], 0) and "other" not in (x["group"], y["group"]),
                        "swapped_part_intervals_disjoint": x["swapped_part"][1] > y["swapped_part"][2] or y["swapped_part"][1] > x["swapped_part"][2], "a_gate_failed": "fail" in (x["gate"], y["gate"]), "exact_label_changed": x["label"] != y["label"]})
    return {"comparison": name, "first": list(a), "second": list(b), "n_pairs": len(out), "n_switch": sum(p["switch"] for p in out), "n_group_changed": sum(p["moved"] for p in out), "n_toward_down": sum(p["toward_down"] for p in out), "n_toward_up": sum(p["toward_up"] for p in out),
            "n_swapped_part_intervals_disjoint": sum(p["swapped_part_intervals_disjoint"] for p in out), "n_with_a_failed_gate": sum(p["a_gate_failed"] for p in out), "n_exact_label_changed": sum(p["exact_label_changed"] for p in out),
            "group_moves": dict(Counter(f"{p['first']['group']} -> {p['second']['group']}" for p in out)), "pairs": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    d = Path(ap.parse_args().dir)
    M = json.loads((d / "metrics.json").read_text())
    C = M["cells"]
    S = lambda *names: (lambda c: c["study"] in names)
    two, yn, first = "two-candidate", "yes/no", "first token of the reply"
    main_ = lambda f: (lambda c: f(c) and c["role"] in ("main", "item type", "format", "re-measurement"))
    F = []
    for nm, st in (("ALFWorld, RQ2 items", ("Size series", "Families", "RQ2 items")), ("ALFWorld and TextWorld, X1 and X2", ("X1", "X2")), ("TextWorld, F2", ("F2",)), ("TextCraft", ("TextCraft round 1", "TextCraft round 2", "TextCraft round 3"))):
        F.append({"scope": nm, **pairs(C, "readout", ("readout",), (two,), (yn,), lambda c, st=st: main_(S(*st))(c) and c["subset"] not in ("step 0", "later steps"))})
    F.append({"scope": "tau-bench", **pairs(C, "readout", ("readout",), (first,), (yn,), main_(S("tau-bench", "tau-bench families")))})
    F.append({"scope": "X2, same models, readouts and neutral words", **pairs(C, "platform", ("env",), ("TextWorld",), ("ALFWorld",), lambda c: c["study"] == "X2" and c["format"] == "chat" and c["role"] in ("main", "item type"))})
    for st in ("E (two-question chain)", "Post-training pilot"):
        for m in ("qwen3-8b", "llama3.1-8b"):
            F.append({"scope": f"{st}, {m}" + (" (template reference: no think block in either)" if m[0] == "l" else ""), **pairs(C, "chat template (with empty think block for Qwen3) against plain text", ("format", "think_block"), ("chat", "yes" if m[0] == "q" else "n/a"), ("plain", "no" if m[0] == "q" else "n/a"),
                                                                                         lambda c, st=st, m=m: c["study"] == st and c["model"] == m)})
    F.append({"scope": "Step-0 rescoring, qwen3-8b", **pairs(C, "empty think block, same chat template", ("format", "think_block"), ("chat", "yes"), ("chat, block removed", "no"), S("Step-0 rescoring"))})
    F.append({"scope": "Step-0 rescoring, qwen3-8b", **pairs(C, "neutral wording", ("neutral_line",), ("explore the room",), ("no task line",), S("Step-0 rescoring"))})
    for b in ("no task line", "no task line, examples' lines removed too"):
        F.append({"scope": "Stage 1a candidates", **pairs(C, "neutral wording", ("neutral_line",), ("explore the room",), (b,), S("Stage 1a candidates"))})
    F.append({"scope": "X1 and X2 (added after results were seen)", **pairs(C, "item type", ("subset", "role"), ("original failures", "item type"), ("matched pairs", "main"), lambda c: c["study"] in ("X1", "X2") and c["format"] == "chat" and c["outcome"] == "failure")})
    F.append({"scope": "X1 and X2, matched pairs", **pairs(C, "outcome", ("outcome",), ("failure",), ("success",), lambda c: c["study"] in ("X1", "X2") and c["format"] == "chat" and c["subset"] == "matched pairs")})
    F.append({"scope": "F2", **pairs(C, "outcome", ("outcome",), ("failure",), ("success",), S("F2"))})
    F.append({"scope": "PA-SB", **pairs(C, "outcome", ("outcome",), ("failure",), ("success",), S("PA-SB"))})
    F.append({"scope": "tau-bench", **pairs(C, "outcome", ("outcome",), ("failure",), ("success",), S("tau-bench", "tau-bench families"))})
    F.append({"scope": "LS", **pairs(C, "question polarity", ("readout", "role"), ("yes/no, both polarities", "main"), ("yes/no", "polarity"), S("LS"))})
    F.append({"scope": "E", **pairs(C, "question polarity", ("readout", "role"), ("yes/no", "format"), ("yes/no, both polarities", "polarity"), S("E (two-question chain)"))})
    sat = []
    for c in C:
        if c["role"] in ("main", "item type", "format") and "midrange" in c and c["saturated_share"] > 0:
            sat.append({k: c[k] for k in ("env", "study", "model", "format", "readout", "outcome", "subset")} | {"saturated_share": c["saturated_share"], "all": c["nats"]["label"], "mid": c["midrange"]["nats"]["label"], "n_mid": c["midrange"]["n_items"],
                        "switch": {group(c["nats"]["label"]), group(c["midrange"]["nats"]["label"])} == {"up", "down"}})
    # counts on the RQ2 items, competent models only
    rq = [c for c in C if c["study"] in ("Size series", "Families", "RQ2 items") and c["subset"] == "all" and c["outcome"] == "failure" and c["model"] not in COMPETENT_OUT and not (c["study"] == "Size series" and c["model"] == "qwen3-8b")]
    cnt = {rd: {"n_models": len(x := [c for c in rq if c["readout"] == rd]), "aligned_part_above_0": sum(c["nats"]["aligned_part"]["ci95"][0] > 0 for c in x), "swapped_part_above_0": sum(c["nats"]["swapped_part"]["ci95"][0] > 0 for c in x),
                "swapped_part_below_0": sum(c["nats"]["swapped_part"]["ci95"][1] < 0 for c in x), "neutral_nearer_swapped": sum(c["nats"]["midpoint_minus_neutral"]["ci95"][0] > 0 for c in x), "labels": dict(Counter(c["nats"]["label"] for c in x)),
                "models": sorted(c["model"] for c in x)} for rd in (two, yn)}
    # cross-check with the independently written split
    ref = json.loads(subprocess.run(["git", "show", "origin/research/paperA-evidence-matrix:notes/research/paperA_neutral_split.json"], capture_output=True, text=True, check=True).stdout)
    chk = []
    get = lambda **k: [c for c in C if all(c[a] == b for a, b in k.items())]
    for m in ref["LS"]:
        for key, oc, sub in (("announced_random_open", "open", "announced random"), ("failure_settled", "failure", "mean of five levels"), ("success_settled", "success", "mean of five levels")):
            chk.append((f"LS {m} {key}", ref["LS"][m][key]["nats"], get(study="LS", model=m, outcome=oc, subset=sub, readout="yes/no, both polarities")))
    for e, env, st in (("X1", "ALFWorld", "X1"), ("X2_textworld", "TextWorld", "X2")):
        for m in ref[e]:
            for g, oc, sub in (("mfail", "failure", "matched pairs"), ("twin", "success", "matched pairs"), ("failure", "failure", "original failures")):
                chk.append((f"{e} {m} {g}", ref[e][m][g]["nats"], get(study=st, env=env, model=m, outcome=oc, subset=sub, readout="yes/no", format="chat")))
    cross = [{"cell": n, "reference": [r["matching_minus_neutral"]["est"], r["other_minus_neutral"]["est"]], "here": [c[0]["nats"][p]["est"] for p in ("aligned_part", "swapped_part")] if c else None,
              "agree": bool(c) and all(abs(a - b) < .005 for a, b in zip([r["matching_minus_neutral"]["est"], r["other_minus_neutral"]["est"]], [c[0]["nats"][p]["est"] for p in ("aligned_part", "swapped_part")]))} for n, r, c in chk]
    hm = M["history_mention"]
    rd = {f"{p}|{a}": dict(Counter(r["parts"][p]["reading"] for r in hm if r["action"] == a and r["gate"] != "fail" and r["model"] not in COMPETENT_OUT and not (r["study"] == "Size series" and r["model"] == "qwen3-8b"))) for p in ("swapped_part", "aligned_part") for a in ("take", "put")}
    # level (plan section 13): composition and counts of the cells behind the level table, and thirds by the other readout
    sign = lambda q: "above" if q["ci95"][0] > 0 else "below" if q["ci95"][1] < 0 else "unclear"
    lev = {}
    L = [c for c in level_cells(C) if c["env"] == "ALFWorld"]
    for nm, sel in (("all", lambda c: True), ("two-candidate", lambda c: c["readout"] == two), ("yes/no", lambda c: c["readout"] == yn), ("without RQ2's determined successes", lambda c: not (c["study"] == "RQ2 items" and c["outcome"] == "success"))):
        for b, hi in (("below 0.5", False), ("0.5 and above", True)):
            x = [c for c in L if sel(c) and (c["mean_prob"]["neutral"] >= .5) == hi]
            lev[f"{nm} | {b}"] = {"n": len(x), "nats": dict(Counter(sign(c["nats"]["swapped_part"]) for c in x)), "prob": dict(Counter(sign(c["prob"]["swapped_part"]) for c in x)), "models": sorted({c["model"] for c in x}),
                                 "composition": dict(Counter(f"{c['study']}, {c['subset']}, {c['outcome']}" for c in x))}
    thirds = {}
    for t in ("neutral score on the other readout: lowest third", "middle third", "highest third"):
        x = [c for c in C if c["role"] == "strata" and c["subset"] == t and c["study"] in ("RQ2 items", "Size series", "Families") and c["model"] not in COMPETENT_OUT and not (c["study"] == "Size series" and c["model"] == "qwen3-8b")]
        thirds[t] = {"n": len(x), **dict(Counter(sign(c["nats"]["swapped_part"]) for c in x))}
    xr = {}
    for x in M["cross_reference"]:
        for how in ("measured_against_the_other", "measured_against_the_same"):
            for sc in ("nats", "prob"):
                xr.setdefault(f"{x['level']} | {x['population']} | sorted on {x['sorted_on']} | {how} | {sc}", Counter())[sign(x[how][sc]["swapped_part"])] += 1
    rep = json.loads((d / "reproduction.json").read_text())["checks"]
    cover = {"checks": len(rep), "checks_that_use_a_neutral_or_no_task_prompt": sum("neutral" in r_["study"] or "blind" in r_["study"] or "arm mean yn_absent" in r_["study"] for r_ in rep), "cells_by_basis": dict(Counter(c["reproduced_via"] for c in C)), "n_cells": len(C)}
    (d / "factors.json").write_text(json.dumps({"factors": F, "saturation": sat, "rq2_items_competent_models": cnt, "history_mention_counts": rd, "level": lev, "rq2_thirds_by_other_readout": thirds, "cross_reference_counts": {k: dict(v) for k, v in xr.items()}, "reproduction_coverage": cover, "cross_check": cross}, indent=0) + "\n")
    for f in F:
        print(f"{f['comparison']:30.30s} | {f['scope'][:50]:50s} | {f['first']} vs {f['second']} | pairs {f['n_pairs']}, up/down switch {f['n_switch']}, group changed {f['n_group_changed']} | {f['group_moves']}")
    for f in F:
        print("   ", f["comparison"][:22], "|", f["scope"][:30], "| down", f["n_toward_down"], "up", f["n_toward_up"], "disjoint", f["n_swapped_part_intervals_disjoint"], "gate failed", f["n_with_a_failed_gate"], "exact label", f["n_exact_label_changed"], "of", f["n_pairs"])
    print(json.dumps(lev, indent=0)); print(thirds); [print(k, dict(v)) for k, v in sorted(xr.items())]; print(cover)
    print("saturation: cells", len(sat), "switch in mid-range", sum(s["switch"] for s in sat)); [print("   ", s) for s in sat if s["switch"]]
    print(json.dumps(cnt, indent=0)[:1500]); print(rd); print("cross-check", sum(c["agree"] for c in cross), "of", len(cross)); print([c for c in cross if not c["agree"]])


if __name__ == "__main__":
    main()
