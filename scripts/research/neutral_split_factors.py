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
COMPETENT_OUT = {"qwen3-0.6b", "qwen3-1.7b", "llama3.2-1b", "qwen3.5-9b-plain"}  # the last is a format of a model already counted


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
                        "switch": {x["group"], y["group"]} == {"up", "down"}, "moved": x["group"] != y["group"]})
    return {"comparison": name, "first": list(a), "second": list(b), "n_pairs": len(out), "n_switch": sum(p["switch"] for p in out), "n_group_changed": sum(p["moved"] for p in out),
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
    (d / "factors.json").write_text(json.dumps({"factors": F, "saturation": sat, "rq2_items_competent_models": cnt, "history_mention_counts": rd, "cross_check": cross}, indent=0) + "\n")
    for f in F:
        print(f"{f['comparison']:30.30s} | {f['scope'][:50]:50s} | {f['first']} vs {f['second']} | pairs {f['n_pairs']}, up/down switch {f['n_switch']}, group changed {f['n_group_changed']} | {f['group_moves']}")
    print("saturation: cells", len(sat), "switch in mid-range", sum(s["switch"] for s in sat)); [print("   ", s) for s in sat if s["switch"]]
    print(json.dumps(cnt, indent=0)[:1500]); print(rd); print("cross-check", sum(c["agree"] for c in cross), "of", len(cross)); print([c for c in cross if not c["agree"]])


if __name__ == "__main__":
    main()
