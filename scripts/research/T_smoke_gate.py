"""Study T smoke gate (design section 9): an engineering gate, machine-checked, written as gates/smoke_gate.json.

Pass requires, for every unit and format the main jobs will score, in every item set of that format:
  - a smoke score file whose run record names the freeze tag's commit, the pinned revision and the items' SHA-256s;
  - exactly the expected smoke items (the first `limit` pairs, every item of each pair), each with all three task
    lines (chat: all six arms) and finite values;
  - weight provenance: shard SHA-256s for every checkpoint (shared or downloaded), the adapter's SHA-256 for A2 runs;
The gate is per unit: a unit with a problem is refused and reported, and the others run. A main job whose PRIMARY part
(transcript and A format), projected from the smoke's measured seconds per item, load and download times, exceeds
PROJECTION_HEADROOM of its wall time is refused whole. "pass" means at least one unit may run and the wall times sum to
at most the cap.
It reads no goal contrast. It reports, descriptively, the smoke pairs' neutral-line AUC and decision mass.

    python scripts/research/T_smoke_gate.py --root T_ROOT --x2-root X2_ROOT --commit SHA --out gates/smoke_gate.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

OVERHEAD_S = {"chat": 120.0, "tx": 45.0, "aformat": 45.0}  # start-up, checks and tokenization gates per unit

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
            T = f"{u}\t{env}"  # problem prefix: the unit
            if not (d / "scores.jsonl").exists() or not (d / "run_meta.json").exists():
                problems.append(f"{T}: no smoke scores"); continue
            meta = json.loads((d / "run_meta.json").read_text())
            if meta.get("tag_commit") != a.commit:
                problems.append(f"{T}: scored at tag commit {meta.get('tag_commit')}, not {a.commit}")
            if meta.get("revision") != K.CKPTS[ck]["revision"]:
                problems.append(f"{T}: revision {meta.get('revision')} is not the pin")
            if meta.get("items_sha256") != full[env][1]:
                problems.append(f"{T}: items SHA-256 differ")
            w = (meta.get("provenance") or {}).get("weights") or {}
            if w.get("revision") != K.CKPTS[ck]["revision"] or not w.get("shards"):
                problems.append(f"{T}: weight provenance missing or not at the pin")
            if adapter and not meta.get("adapter_sha256"):
                problems.append(f"{T}: adapter SHA-256 missing")
            rows = x1._read_jsonl(d / "scores.jsonl")
            comp = A.complete(rows, want, fmt)
            extra = {r.get("id", r.get("transition_id")) for r in rows} - {t["id"] for t in want}
            if not comp["complete"] or extra:
                problems.append(f"{T}: incomplete or extra items ({comp}, {len(extra)} extra)")
            tm = x1._read_jsonl(d / "timing.jsonl")
            # seconds per ITEM (chat rows are item x arm; items_scored counts items)
            n = sum(r.get("items_scored", 0) for r in tm)
            s_item = sum(r["score_s"] for r in tm) / n if n else float("nan")
            timing[tag] = {"s_per_item": s_item, "load_s": max([r.get("load_s", 0) for r in tm] or [0]),
                           "download_s": w.get("download_s", 0.0), "n_full": n_full}
            if not math.isfinite(s_item):
                problems.append(f"{T}: no timing")
            vals = A.tx_values(rows) if fmt != "chat" else A.chat_values(rows)
            pops = A.pairs_by_pop(smoke[env], env)
            g = A.gate(fmt, "decision" if fmt != "chat" else "yn", vals, comp, pops[K.GATE_POP[env]],
                       pops.get(K.GATE_POP2.get(env)))
            per[tag] = {"auc_neutral_smoke_pairs": g["auc_neutral_gate_pop"],
                        "decision_mass": g.get("median_decision_mass"),
                        "yes_no_mass": g.get("median_yes_no_mass"), "n_rows": len(rows)}
    # The gate is per unit: a unit with any problem is not scored (it is listed and reported as not scored); the other
    # units run. A problem of one checkpoint (say, a download) does not stop the others.
    bad_units = {p.split("\t")[0] for p in problems}
    ok_units = [u for u in K.expand(K.ALL_UNITS) if u not in bad_units]
    # projection per main job: every main-job unit is its own process, so it downloads (if local) and loads the weights
    # itself: the longest load and download seen for that checkpoint, plus OVERHEAD_S for checks and process start
    proj, dropped = {}, []
    for job, spec in K.MAIN_JOBS.items():
        hours = {"primary": 0.0, "secondary": 0.0}
        for u in spec["units"]:
            if u not in ok_units:
                continue
            ck_part, fmt = u.split("/")
            ck, adapter = (ck_part.split("@") + [None])[:2]
            # A2's base in the A format shares the OLMo-2-7B base's weights, so the two units share load times; no
            # other checkpoint inherits them
            seen = {unit_name(ck, adapter, fmt)} | ({ck, "a2-base"} if ck == K.A2_BACKBONE else {ck})
            ck_t = [v for k2, v in timing.items()
                    if k2.split("|")[1] in seen]
            tot = max([t["load_s"] for t in ck_t] or [0]) + max([t["download_s"] for t in ck_t] or [0]) + OVERHEAD_S[fmt]
            for env in K.FORMAT_ENVS[fmt]:
                t = timing[f"{fmt}|{unit_name(ck, adapter, fmt)}|{env}"]
                tot += t["s_per_item"] * t["n_full"]
            hours["secondary" if fmt == "chat" else "primary"] += tot / 3600
        # the stop rule is on the primary part (transcript, A format), which runs first; a job that would overrun only
        # in its secondary chat units still runs, and loses those units at its wall time
        fits = hours["primary"] <= K.PROJECTION_HEADROOM * spec["time_h"]
        proj[job] = {"projected_primary_h": hours["primary"], "projected_secondary_h": hours["secondary"],
                     "wall_h": spec["time_h"], "ok": bool(fits), "secondary_may_be_cut": bool(
                         hours["primary"] + hours["secondary"] > K.PROJECTION_HEADROOM * spec["time_h"])}
        if not fits:
            dropped += spec["units"]
    ok_units = [u for u in ok_units if u not in dropped]
    walls = sum(j["time_h"] for j in K.MAIN_JOBS.values()) + K.SMOKE["time_h"]
    stop = [f"{j}: projected primary part {p['projected_primary_h']:.2f} h > {K.PROJECTION_HEADROOM} x {p['wall_h']} h"
            for j, p in proj.items() if not p["ok"]]
    over_cap = walls > K.CAP_GPU_H
    if over_cap:
        stop.append(f"wall times sum to {walls} h > cap {K.CAP_GPU_H}")
    g = {"pass": bool(ok_units) and not over_cap, "commit": a.commit, "problems": problems[:100],
         "n_problems": len(problems), "stop_rule": stop, "projection": proj, "wall_times_total_h": walls,
         "units": ok_units, "units_refused": [u for u in K.expand(K.ALL_UNITS) if u not in ok_units],
         "items_sha256": {e: full[e][1] for e in K.ENVS}, "descriptive_smoke_readout": per, "timing": timing,
         "limit": A.LIMIT,
         "note": "engineering gate per unit; no goal contrast is read"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(g, indent=1, default=float) + "\n")
    print(json.dumps({k: g[k] for k in ("pass", "n_problems", "stop_rule", "projection", "units_refused")}, indent=1, default=float))
    print("\n".join(problems[:20]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
