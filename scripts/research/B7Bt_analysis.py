"""Analysis of B7Bt (notes/research/B7Bt_design.md, section 7): B2's frozen analysis, unchanged, applied to the 7B runs.

    python scripts/research/B7Bt_analysis.py RUNS_ROOT PROBES.jsonl OUT_DIR [--gate GATE.json]

What is reused and how. scripts/research/B2_analysis.py is imported as it is at B2's freeze tag (a test checks the file
against the tag). Its module constant BASE names the folder it reads; it is set to the 7B folder before the analysis
runs. Nothing else is changed: estimands, families, Holm, margins, readings, spread conditions, joint readings, key
control and competence are B2's. Its own run-completeness check is not used, because B7Bt has its own plan (the
analysis job starts only when the training job has ended). The report's one sentence naming the 1B model is corrected.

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
SMOOTH_FROM_STEP, SMOOTH_MAX_LOSS = 60, 0.25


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


def run(root: Path, probes_p: str, gate_p: str | None) -> dict:
    A.BASE = BASE_7B
    res = A.analyse(root, probes_p, None)
    res["model"] = BASE_7B
    res["gate_lr"] = json.load(open(gate_p)) if gate_p and Path(gate_p).exists() else None
    st = res["stability"] = stability(root)
    bad = {(k.split("|")[1], int(k.split("|")[2])) for k, v in st.items() if v["unstable"]}
    probes = A.load_probes(probes_p)
    runs = A.collect_runs(root, probes, A.STAGE1_SEEDS + A.STAGE2_SEEDS)
    stable_seeds = sorted({s for (_, _, s) in runs})
    res["primary_stable_seeds"] = []
    for t in res["primary"]:
        seeds = [s for s in stable_seeds if (t["x"], s) not in bad and (t["y"], s) not in bad]
        u = A.run_family(runs, [next(p for p in A.PRIMARY if p[0] == t["id"])], seeds, res["margins"], read=False)[0]
        res["primary_stable_seeds"].append({"id": t["id"], "n": u["n"], "mean": u.get("mean"), "ci95": u.get("ci95")})
        t["includes_unstable_training"] = any((a, s) in bad for a in (t["x"], t["y"]) for s in t["per_seed"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("probes"); ap.add_argument("out")
    ap.add_argument("--gate", default=None)
    a = ap.parse_args(argv)
    res = run(Path(a.root), a.probes, a.gate)
    res["code_commit"] = A.git_commit()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    text = A.report(res).replace("OLMo 2 1B (base)", "OLMo 2 7B (base, `allenai/OLMo-2-1124-7B`)")
    text = text.replace("# B2 results (generated automatically)", "# B7Bt results (generated automatically by B2's frozen analysis)")
    lr = (res["gate_lr"] or {}).get("lr")
    extra = ["\n## B7Bt additions (no reading changes)\n",
             f"Learning rate chosen by the B7Bt gate: {lr}. Seeds with a finished run: {res['seeds']}. Q was not trained, so "
             "test 7 is not computed by design.\n",
             "| Test | Includes a run with unstable training | Estimate without seeds containing one (95% interval) |",
             "|---|---|---|"]
    for t, u in zip(res["primary"], res["primary_stable_seeds"]):
        extra.append(f"| {t['id']}. {t['label']} | {t['includes_unstable_training']} | {A.est(u)}, {u['n']} seeds |")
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
