"""Analysis of B7Bt (notes/research/B7Bt_design.md, section 8): B2's frozen analysis, unchanged, applied to the 7B runs.

    python scripts/research/B7Bt_analysis.py RUNS_ROOT PROBES.jsonl OUT_DIR [--gate GATE.json]

What is reused and how. scripts/research/B2_analysis.py is imported as it is at B2's freeze tag (a test checks the file
against the tag). Its module constant BASE names the folder it reads; it is set to the 7B folder before the analysis
runs. Nothing else is changed: estimands, families, Holm, margins, readings, spread conditions, joint readings, key
control and competence are B2's, and B2's competence screening gate is computed on seeds 3 to 8 and passed to the
analysis (it reads "incomplete" by design, since Q is not trained, unless competence fails). B2's run-completeness
check is 1B-specific and is replaced by B7Bt's own (refuse while training could continue). The report's sentence
naming the 1B model is corrected.

Added by B7Bt, and changing no reading: training stability per run (largest logged loss from step 60 on; above 0.25 is
"unstable"), each test's estimate without seeds that contain an unstable run, and a note on tests whose arms include an
unstable run.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("B2A", HERE / "B2_analysis.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)

BASE_7B = "OLMo-2-1124-7B"
LAST_START = "2026-12-16T12:00:00"
MAIN_RUNS = [(g, a, s) for s in (3, 4, 5, 6, 7, 8) for g in ("LR1", "LR9") for a in ("P", "PR", "S")] + \
            [(g, "PRm", s) for s in (3, 4, 5, 6) for g in ("LR1", "LR9")]
REF_SEEDS = (3, 4, 5, 6, 7, 8)
SMOOTH_FROM_STEP, SMOOTH_MAX_LOSS = 60, 0.25
LN2 = 0.6931471805599453
GOAL_MIN = 0.25             # nats
DISSOCIATION_PAIRS = (("P", "PR"), ("P", "S"))


def dissociation(root: Path, probes: dict, base: str, seeds) -> dict:
    """The within-example dissociation readout (design section 8). For each settled retry probe i of the balanced set and
    its open twin: registration_i = neutral-line log-odds(twin) - neutral-line log-odds(settled); goal_i = aligned minus
    other-line log-odds on the settled probe. An item is dissociated if registration_i >= ln 2, goal_i > 0.25 nats and
    the aligned-line success probability on the settled probe exceeds 0.5. Per run: the share of dissociated items. Per
    arm and seed: the mean of the two worlds' shares. Arms and contrasts (P - PR, P - S): seed means with 95% t
    intervals over seeds with both worlds."""
    share = {}
    for gen in A.GENS:
        for d in sorted((root / base / gen).glob("*/seed*")):
            if not (d / "DONE").exists():
                continue
            arm, seed = d.parent.name, int(d.name[4:])
            sc = A.read_jsonl(d / "scores_final.jsonl")
            if not A.competence(A.competence_metrics(sc, probes), True)["valid"]:
                continue                     # unreadable run: left out, as in the primary tests
            by = A.by_probe(sc)
            settled, twin = {}, {}
            for pid, roles in by.items():
                r = probes.get(pid)
                if r is None or r.get("b2_type") != "retry" or r["set"] not in ("bal", "twin") or len(roles) < 3:
                    continue
                (settled if r["set"] == "bal" else twin)[r["pair"]] = roles
            n = k = 0
            for pair, s in settled.items():
                if pair not in twin:
                    continue
                reg = twin[pair]["neutral"]["L_full"] - s["neutral"]["L_full"]
                goal = s["aligned"]["L_full"] - s["other"]["L_full"]
                n += 1
                k += reg >= LN2 and goal > GOAL_MIN and A.sig(s["aligned"]["L_full"]) > 0.5
            if n:
                share[(gen, arm, seed)] = k / n
    per_seed = {}
    for (gen, arm, seed) in share:
        if all((g, arm, seed) in share for g in A.GENS):
            per_seed.setdefault(arm, {})[seed] = sum(share[(g, arm, seed)] for g in A.GENS) / 2
    out = {"per_run": {"|".join(map(str, k)): v for k, v in share.items()},
           "arms": {a: A.paired_test([v for s, v in sorted(d.items()) if s in seeds]) for a, d in per_seed.items()}}
    for x, y in DISSOCIATION_PAIRS:
        common = sorted(set(per_seed.get(x, {})) & set(per_seed.get(y, {})) & set(seeds))
        out[f"{x}-{y}"] = A.paired_test([per_seed[x][s] - per_seed[y][s] for s in common])
    return out


def stability(root: Path) -> dict:
    out = {}
    for d in sorted((root / BASE_7B).glob("*/*/seed*")):
        log = d / "train_log.jsonl"
        if (d / "DONE").exists() and log.exists():
            late = [json.loads(x)["loss"] for x in open(log) if x.strip() and json.loads(x)["step"] >= SMOOTH_FROM_STEP]
            gen, arm, seed = d.parts[-3], d.parts[-2], int(d.name[4:])
            out[f"{gen}|{arm}|{seed}"] = {"max_loss_from_step_60": max(late) if late else None,
                                          "unstable": (not late) or max(late) > SMOOTH_MAX_LOSS}
    return out


def training_may_continue(root: Path, now: str | None = None) -> str | None:
    now = now or __import__("time").strftime("%Y-%m-%dT%H:%M:%S")
    if now >= LAST_START:
        return None
    todo = [f"{g}/{a}/seed{s}" for g, a, s in MAIN_RUNS if not (root / BASE_7B / g / a / f"seed{s}" / "DONE").exists()]
    return f"{len(todo)} planned runs unfinished, for example {todo[0]}" if todo else None


def reference_1b(b2_root: Path, probes_p: str) -> dict:
    """B2's frozen analysis on B2's own 1B runs restricted to seeds 3 to 8: what this design says at 1B (section 9)."""
    saved = (A.BASE, A.STAGE1_SEEDS, A.STAGE2_SEEDS)
    try:
        A.BASE, A.STAGE1_SEEDS, A.STAGE2_SEEDS = "OLMo-2-0425-1B", REF_SEEDS, ()
        r = A.analyse(b2_root, probes_p, None)
    finally:
        A.BASE, A.STAGE1_SEEDS, A.STAGE2_SEEDS = saved
    return {"primary": [{k: t.get(k) for k in ("id", "label", "n", "mean", "ci95", "reading")} for t in r["primary"]],
            "spread_claims": [{"id": c["id"], "says": c["says"], "competent_seeds_n": c["competent_seeds"]["n"]}
                              for c in r["spread_claims"]],
            "joint_claims": r["joint_claims"], "key_control": [{"type": k["type"], "says": k["says"]} for k in
                                                                r["key_control"]]}


def run(root: Path, probes_p: str, gate_p: str | None, out: Path) -> dict:
    A.BASE = BASE_7B
    probes0 = A.load_probes(probes_p)
    g = A.gate(A.collect_runs(root, probes0, A.STAGE1_SEEDS, competence_only=True))
    (out / "B2_screening_gate_on_7B.json").write_text(json.dumps(g, indent=1, sort_keys=True))
    res = A.analyse(root, probes_p, str(out / "B2_screening_gate_on_7B.json"))
    res["model"] = BASE_7B
    res["gate_lr"] = json.load(open(gate_p)) if gate_p and Path(gate_p).exists() else None
    st = res["stability"] = stability(root)
    res["competent_seed_counts"] = {c["id"]: c["competent_seeds"]["n"] for c in res["spread_claims"]}
    bad = {(k.split("|")[1], int(k.split("|")[2])) for k, v in st.items() if v["unstable"]}
    probes = A.load_probes(probes_p)
    runs = A.collect_runs(root, probes, A.STAGE1_SEEDS + A.STAGE2_SEEDS)
    all_seeds = sorted({s for (_, _, s) in runs})
    res["dissociation"] = dissociation(root, probes, BASE_7B, all_seeds)
    res["primary_stable_seeds"] = []
    for t in res["primary"]:
        seeds = [s for s in all_seeds if (t["x"], s) not in bad and (t["y"], s) not in bad]
        u = A.run_family(runs, [next(p for p in A.PRIMARY if p[0] == t["id"])], seeds, res["margins"], read=False)[0]
        res["primary_stable_seeds"].append({"id": t["id"], "n": u["n"], "mean": u.get("mean"), "ci95": u.get("ci95")})
        t["includes_unstable_training"] = any((a, s) in bad for a in (t["x"], t["y"]) for s in t["per_seed"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--gate", default=None)
    ap.add_argument("--b2-root", default=None, help="B2's 1B runs: the 1B reference and the 1B dissociation readout")
    ap.add_argument("--final", action="store_true", help="analyse what exists; no training may follow")
    a = ap.parse_args(argv)
    if a.gate is None or not Path(a.gate).exists() or not json.load(open(a.gate)).get("pass"):
        print("calibration gate absent or not passing: stage B was not run, nothing to analyse")
        return
    why = None if a.final else training_may_continue(Path(a.root))
    if why:
        print(f"no analysis: training may still continue ({why}). Nothing was computed.")
        sys.exit(3)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = run(Path(a.root), a.probes, a.gate, out)
    res["code_commit"] = A.git_commit()
    if a.b2_root:
        pr1 = A.load_probes(a.probes)
        res["dissociation_1B"] = dissociation(Path(a.b2_root), pr1, "OLMo-2-0425-1B", list(REF_SEEDS))
        res["dissociation_1B_all12"] = dissociation(Path(a.b2_root), pr1, "OLMo-2-0425-1B", list(range(3, 15)))
        res["reference_1B_seeds_3_to_8"] = reference_1b(Path(a.b2_root), a.probes)
    text = A.report(res).replace("OLMo 2 1B (base)", "OLMo 2 7B (base, `allenai/OLMo-2-1124-7B`)")
    text = text.replace("# B2 results (generated automatically)", "# B7Bt results (generated automatically by B2's frozen analysis)")
    lr = (res["gate_lr"] or {}).get("lr")
    extra = ["\n## B7Bt additions (no reading changes)\n",
             f"Learning rate chosen by the B7Bt calibration gate: {lr}. Seeds with a finished run: {res['seeds']}. Q was "
             "not trained, so test 7 is not computed by design, and B2's screening gate, computed on seeds 3 to 8 of the "
             f"7B runs, reads '{res.get('gate', {}).get('status')}' ('incomplete' is expected, because Q is absent; "
             "'competence failed' would withhold every reading). Text above that refers to B2's design, files, seeds, "
             "arm Q or the half-way table describes B2's frame and does not apply here; the design is "
             "`notes/research/B7Bt_design.md` and the metrics file is `B7Bt_metrics.json`.\n",
             "**Competent seeds per test** (B2's spread condition 3 needs at least four): " +
             ", ".join(f"test {k}: {v}" + (" (not computable)" if v < 4 else "") for k, v in
                       res["competent_seed_counts"].items()) + ".\n",
             "| Test | Includes a run with unstable training | Estimate without seeds containing one (95% interval) |",
             "|---|---|---|"]
    for t, u in zip(res["primary"], res["primary_stable_seeds"]):
        extra.append(f"| {t['id']}. {t['label']} | {t['includes_unstable_training']} | {A.est(u)}, {u['n']} seeds |")
    extra.append("\n**Within-example dissociation on retry probes** (pre-specified secondary readout, no Holm, no "
                 "reading words). Share of settled retry items whose evidence is registered (neutral-line log-odds at "
                 "least ln 2 below the open twin), whose goal effect exceeds 0.25 nats, and whose aligned-line success "
                 "probability exceeds 0.5; per arm, mean of the two worlds, 95% t interval over seeds.\n")
    for lab, dd in (("7B", res["dissociation"]), ("1B (B2's runs; computed afterwards, descriptive)",
                                                    res.get("dissociation_1B"))):
        if not dd:
            continue
        extra.append(f"- {lab}: " + "; ".join(f"{a2} {A.est(t, 3)}" for a2, t in sorted(dd["arms"].items())) +
                     "; " + "; ".join(f"{p} {A.est(dd[p], 3)}" for p in ("P-PR", "P-S")) + ".")
    ref = res.get("reference_1B_seeds_3_to_8")
    if ref:
        extra.append("\n**Like-for-like 1B reference** (B2's frozen analysis on B2's 1B runs, seeds 3 to 8 only): " +
                     "; ".join(f"test {t['id']} {A.fmt(t['mean'])} {t['reading']}" for t in ref["primary"]) +
                     ". Joint readings: " + "; ".join(f"{k}: {v}" for k, v in ref["joint_claims"].items()) +
                     ". Key control, retry: " + ref["key_control"][0]["says"] + ".")
    extra.append("\nReadings of tests whose arms include an unstable run are **provisional**; the stable-seed estimate "
                 "is the one to quote beside them.")
    extra.append("\nRuns whose logged training loss exceeded 0.25 after step 60: " +
                 (", ".join(k for k, v in res["stability"].items() if v["unstable"]) or "none") + ".\n")
    text += "\n".join(extra) + "\n"
    json.dump(res, open(out / "B7Bt_metrics.json", "w"), indent=1, sort_keys=True, default=str)
    (out / "B7Bt_report.md").write_text(text)
    with open(out / "SHA256SUMS", "w") as f:
        for name in ("B7Bt_metrics.json", "B7Bt_report.md"):
            f.write(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n")
    print("primary readings: " + ", ".join(f"{t['id']}:{t['reading']}" for t in res["primary"]))


if __name__ == "__main__":
    main()
