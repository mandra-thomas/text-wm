"""Natural ALFWorld bridge: rebuild items and scoring records from data/ and rerun the frozen analysis's own
functions (wf.bridge_analysis on main; wf/bridge.py and wf/bridge_analysis.py are identical to the analysis commit
298f282, tag bridge-design-frozen-2026-11-25). The driver below repeats run_bridge_analysis's computing steps
without its run-folder, git and provenance checks; every estimand comes from the module's functions."""
from __future__ import annotations

import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from _compare import Comparer

DATA = Path(__file__).resolve().parent / "data"


def load():
    with gzip.open(DATA / "bridge_items.csv.gz", "rt") as fh:
        rows = list(csv.DictReader(fh))
    items = [{"id": r["id"], "game_id": r["game_id"], "history_len": int(r["history_len"]),
              "determination_reason": r["determination_reason"],
              "_names_object": r["history_names_object"] == "1"} for r in rows]
    pos = {r["id"]: int(r["subset_position"]) for r in rows}
    by = {t["id"]: t for t in items}
    sub = [by[i] for i in sorted((i for i in pos if pos[i] >= 0), key=pos.get)]
    recs: dict = defaultdict(list)
    with gzip.open(DATA / "bridge_scores.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            x = {"job": [r["task"], r["arm"], r["readout"]], "transition_id": r["id"], "format": r["format"],
                 "L": float(r["L"])}
            if r["readout"] == "cand":
                x["L_first"], x["first_mass"] = float(r["L_first"]), float(r["first_mass"])
            elif r["readout"] == "yn":
                x["mass"] = float(r["mass"])
            recs[(r["model"], r["run"])].append(x)
    cfg = json.loads((DATA / "bridge_config.json").read_text())
    return items, sub, recs, cfg


def analyse(BA, items, sub, recs, cfg, a1) -> dict:
    from wf.bridge import GATED, stratum
    READOUTS = BA.READOUTS

    ids, sub_ids = [t["id"] for t in items], [t["id"] for t in sub]
    report = {"items": {"n_sample": len(items), "n_subset": len(sub), "n_games": len({t["game_id"] for t in items}),
                        "strata": {"|".join(k): v for k, v in sorted(Counter(stratum(t) for t in items).items())}},
              "a1prime_index_loaded": a1 is not None}
    boot = BA.Boot([t["game_id"] for t in items])
    tests: dict = {}
    blocks, comps, raw = {}, {}, {}
    for model in cfg["score_runs"]:
        byfmt = defaultdict(list)
        for x in recs[(model, "score")]:
            byfmt[x["format"]].append(x)
        raw[model] = {f: BA.load_values(r) for f, r in byfmt.items()}
        prim = BA.PRIMARY_FORMAT[model]
        comps[model] = BA.comprehension(BA.Values(raw[model][prim], sub_ids))
        blocks[model] = BA.model_block(model, BA.Values(raw[model][prim], ids), boot, comps[model], items, tests, a1)
    if len(tests) != 18:
        raise SystemExit(f"the primary family has {len(tests)} tests, not 18")
    report["holm_adjusted_p"] = BA.apply_holm(blocks, tests)
    report["comprehension"] = comps
    report["models"] = blocks
    report["reading"] = BA.reading(blocks)
    if "block" in raw.get("qwen3-8b", {}):
        sboot = BA.Boot([t["game_id"] for t in sub])
        link = {}
        for fmt in ("plain", "block"):
            t_: dict = {}
            vfmt = BA.Values(raw["qwen3-8b"][fmt], sub_ids)
            cfmt = BA.comprehension(vfmt)
            blk = BA.model_block("qwen3-8b", vfmt, sboot, cfmt, sub, t_)
            BA.apply_holm({"qwen3-8b": blk}, t_)
            link[fmt] = {"comprehension_gate": {w: cfmt[w]["gate_pass"] for w in GATED},
                         **{ro: {"no_statement": blk[ro]["arms"]["none"]["effect"],
                                 "dz_no_statement": blk[ro]["arms"]["none"]["dz"],
                                 "positive_control": blk[ro]["positive_control"],
                                 **{s: {"share_removed": blk[ro][s]["share_removed"], "removal": blk[ro][s]["removal"],
                                        "category_on_subset": blk[ro][s]["category"]}
                                    for s in ("tester", "agent", "existence")}} for ro in READOUTS}}
        report["format_link_qwen_subset"] = link
    report["cross_gpu"] = {}
    for model in cfg["rescore_runs"]:
        rv = BA.load_values([x for x in recs[(model, "rescore")] if x["format"] == BA.PRIMARY_FORMAT[model]])
        report["cross_gpu"][model] = BA.rescore_comparison(model, raw[model][BA.PRIMARY_FORMAT[model]], rv, sub)
    return report


def run(root: Path, cmp: Comparer) -> None:
    from wf import bridge_analysis as BA

    # the history-names-object flag was derived from the history text by BA.names_object in extract.py
    BA.names_object = lambda t: t["_names_object"]
    items, sub, recs, cfg = load()
    a1 = BA.load_a1prime({"a1prime_items": "notes/a1prime_items.jsonl"})
    if a1 is None:
        raise SystemExit("notes/a1prime_items.jsonl not found")
    res = json.loads(json.dumps(analyse(BA, items, sub, recs, cfg, a1), default=float))
    ref = json.loads((root / "notes/bridge_metrics.json").read_text())
    ref.pop("provenance", None)
    cmp.tree("bridge_metrics", ref, res)
    cmp.note("bridge_metrics: 'provenance' (commits and input hashes) is a run record, not compared")
