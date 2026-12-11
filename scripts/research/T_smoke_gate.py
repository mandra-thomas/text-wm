"""Study T smoke gate (design section 9): an engineering gate, machine-checked, written as gates/smoke_gate.json.

Pass requires, for every unit and format the main jobs will score, in every item set of that format:
  - a smoke score file whose run record names the freeze tag's commit, the pinned revision and the items' SHA-256s;
  - exactly the expected smoke items (the first `limit` pairs, every item of each pair), each with all three task
    lines (chat: all six arms) and finite values;
  - weight provenance: shard SHA-256s for every checkpoint (shared or downloaded), the adapter's SHA-256 for A2 runs;
  - and the projected wall time of every main job (from the smoke's measured seconds per item, load and download
    times) at most PROJECTION_HEADROOM of its wall-time limit, with the sum of all wall times within the cap.
It reads no goal contrast. It reports, descriptively, the smoke pairs' neutral-line AUC and decision mass.

    python scripts/research/T_smoke_gate.py --root T_ROOT --x2-root X2_ROOT --commit SHA --out gates/smoke_gate.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

OVERHEAD_S = 120.0

from wf.research import x1
from wf.research.T import analysis as A
from wf.research.T import config as K
from wf.research.T.score import format_items, limit_items, load_env_items, unit_name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=K.ROOT); ap.add_argument("--x2-root", default=K.X2_ROOT)
    ap.add_argument("--commit", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.root)
    full, smoke = {}, {}
    for env in K.ENVS:
        it, sh = load_env_items(env, a.x2_root)
        full[env], smoke[env] = (it, sh), limit_items(it, K.SMOKE["limit_pairs"])
    problems, per, timing = [], {}, {}
    for u in K.expand(K.ALL_UNITS):
        ck_part, fmt = u.split("/")
        ck, adapter = (ck_part.split("@") + [None])[:2]
        unit = unit_name(ck, adapter, fmt)
        for env in K.FORMAT_ENVS[fmt]:
            want = format_items(smoke[env], fmt)
            n_full = len(format_items(full[env][0], fmt))
            d = root / "smoke" / fmt / unit / env
            tag = f"{fmt}|{unit}|{env}"
            if not (d / "scores.jsonl").exists() or not (d / "run_meta.json").exists():
                problems.append(f"{tag}: no smoke scores"); continue
            meta = json.loads((d / "run_meta.json").read_text())
            if meta.get("tag_commit") != a.commit:
                problems.append(f"{tag}: scored at tag commit {meta.get('tag_commit')}, not {a.commit}")
            if meta.get("revision") != K.CKPTS[ck]["revision"]:
                problems.append(f"{tag}: revision {meta.get('revision')} is not the pin")
            if meta.get("items_sha256") != full[env][1]:
                problems.append(f"{tag}: items SHA-256 differ")
            w = (meta.get("provenance") or {}).get("weights") or {}
            if w.get("revision") != K.CKPTS[ck]["revision"] or not w.get("shards"):
                problems.append(f"{tag}: weight provenance missing or not at the pin")
            if adapter and not meta.get("adapter_sha256"):
                problems.append(f"{tag}: adapter SHA-256 missing")
            rows = x1._read_jsonl(d / "scores.jsonl")
            comp = A.complete(rows, want, fmt)
            extra = {r.get("id", r.get("transition_id")) for r in rows} - {t["id"] for t in want}
            if not comp["complete"] or extra:
                problems.append(f"{tag}: incomplete or extra items ({comp}, {len(extra)} extra)")
            tm = x1._read_jsonl(d / "timing.jsonl")
            # seconds per ITEM (chat rows are item x arm; items_scored counts items)
            n = sum(r.get("items_scored", 0) for r in tm)
            s_item = sum(r["score_s"] for r in tm) / n if n else float("nan")
            timing[tag] = {"s_per_item": s_item, "load_s": max([r.get("load_s", 0) for r in tm] or [0]),
                           "download_s": w.get("download_s", 0.0), "n_full": n_full}
            vals = A.tx_values(rows) if fmt != "chat" else A.chat_values(rows)
            prs = A.pairs_by_pop(smoke[env], env)[K.GATE_POP[env]]
            g = A.gate(fmt, "decision" if fmt != "chat" else "yn", vals, comp, prs)
            per[tag] = {"auc_neutral_smoke_pairs": g["auc_neutral_gate_pop"],
                        "decision_mass": g.get("median_decision_mass"),
                        "yes_no_mass": g.get("median_yes_no_mass"), "n_rows": len(rows)}
    # projection per main job: every unit loads (and, if local, downloads) once per unit
    proj = {}
    for job, spec in K.MAIN_JOBS.items():
        tot = 0.0
        for u in spec["units"]:
            ck_part, fms = u.split("/")
            ck, adapter = (ck_part.split("@") + [None])[:2]
            # every main-job unit is its own process: it downloads (if local) and loads the weights itself; the
            # longest load and download seen for that checkpoint in the smoke, plus OVERHEAD_S for building and
            # checking sequences, tokenization checks and process start
            ck_t = [v for k2, v in timing.items() if k2.split("|")[1] in
                    {unit_name(ck, adapter, f) for f in ("tx", "chat", "aformat")}]
            tot += max([t["load_s"] for t in ck_t] or [0]) + max([t["download_s"] for t in ck_t] or [0]) + OVERHEAD_S
            for fmt in fms.split("+"):
                unit = unit_name(ck, adapter, fmt)
                for env in K.FORMAT_ENVS[fmt]:
                    t = timing.get(f"{fmt}|{unit}|{env}")
                    if t is None or not math.isfinite(t["s_per_item"]):
                        tot = float("nan"); continue
                    tot += t["s_per_item"] * t["n_full"]
        proj[job] = {"projected_h": tot / 3600, "wall_h": spec["time_h"],
                     "ok": math.isfinite(tot) and tot / 3600 <= K.PROJECTION_HEADROOM * spec["time_h"]}
    walls = sum(j["time_h"] for j in K.MAIN_JOBS.values()) + K.SMOKE["time_h"]
    stop = [f"{j}: projected {p['projected_h']:.2f} h > {K.PROJECTION_HEADROOM} x {p['wall_h']} h"
            for j, p in proj.items() if not p["ok"]]
    if walls > K.CAP_GPU_H:
        stop.append(f"wall times sum to {walls} h > cap {K.CAP_GPU_H}")
    g = {"pass": not problems and not stop, "commit": a.commit, "problems": problems[:100],
         "n_problems": len(problems), "stop_rule": stop, "projection": proj, "wall_times_total_h": walls,
         "units": K.expand(K.ALL_UNITS), "items_sha256": {e: full[e][1] for e in K.ENVS},
         "descriptive_smoke_readout": per, "timing": timing,
         "note": "engineering gate; no goal contrast is read"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(g, indent=1, default=float) + "\n")
    print(json.dumps({k: g[k] for k in ("pass", "n_problems", "stop_rule", "projection")}, indent=1, default=float))
    print("\n".join(problems[:20]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
