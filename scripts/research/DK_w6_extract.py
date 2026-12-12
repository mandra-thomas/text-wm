"""DK (plan section 4.5 and 5): re-score W6's saved models on CPU and extract W6's stored step curves. No training.

Run with W6's code on the path, as exported at 73a6288 (W6's post hoc commit), NOT with DK's checkout:

    PYTHONPATH=$W6SRC python DK_w6_extract.py --w6src $W6SRC --runs W6/out/runs --probes B/probes/probes.jsonl --out DIR

items   W6's post hoc twins (W6_posthoc.twin_items: retry and locked int probes of exact probability 0, each with a
        same-length twin whose settling event is moved to another box), scored under all three task lines (aligned,
        other, neutral) on the final models of the start (goal-free stage 1), P and PR (sym, ref, 20,000 episodes),
        60 seeds, both generators. One gzipped JSON line per (model, item): raw log-odds only.
start   the start models scored on both generators' int probes (W6 stored them on LR1 only), so that step 0 exists for
        both generators; written as W6-format score files.
curves  W6_posthoc.reading (W6's own per-file summary: settled AUC, settled and open success by task line, excess,
        settled shift) on every stored step file of P and PR (sym, ref, n20000) and on the start files.

Per-unit resume: each model's item rows and each start file are written once and skipped when present.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SEEDS = range(60)
GENS = ("LR1", "LR9")
W6_COMMIT = "73a6288"                       # W6's post hoc commit; EXPORT_COMMIT must hold its full hash
W6_PROBES_SHA = "b8f77caca5898b9a073e47949fd9cac9bd0fc80cfe149b0118908e132209ea1d"   # W6 run configs' probes_sha


def key_of(r: dict, t: dict, gen: str) -> str:
    """The same item key as wf.research.dk.metrics.item_key (tested)."""
    return json.dumps([gen, r["hist"], t["hist"], r["query"],
                       [r["cues"][c]["task"] for c in ("aligned", "other", "neutral")]], sort_keys=True)


def load_posthoc(w6src: Path):
    spec = importlib.util.spec_from_file_location("W6_posthoc", w6src / "scripts/research/W6_posthoc.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_PH = _ITEMS = None


def _init(w6src, probes):
    global _PH, _ITEMS
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, str(w6src))
    _PH = load_posthoc(Path(w6src))
    _ITEMS = {g: _PH.twin_items(_PH.R.load_probes(probes, g, ("int",))) for g in GENS}


def load_model(path):
    import torch
    from wf.research.w6.model import TinyGPT
    n_layer, d, h = _PH.R.CONFIGS["ref"]
    m = TinyGPT(_PH.D.VOCAB["sym"], n_layer, d, h, _PH.R.MAX_LEN["sym"])
    m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
    return m


def score_items(job):
    path, label, gen, seed, outp = job
    outp = Path(outp)
    if outp.exists():
        return str(outp), "skip"
    m = load_model(path)
    items = _ITEMS[gen]
    L = {(r["probe_id"], r["role"]): r["L_full"] for r in _PH.R.score(m, [x for it in items for x in it[:2]], "sym")}
    rows = []
    for r, t, _ref in items:
        key = key_of(r, t, gen)
        rows.append({"label": label, "gen": gen, "seed": seed, "probe_id": r["probe_id"], "type": r["settle_type"],
                     "hist_len": r["hist_len"], "key": key,
                     "L_settled": {c: L[(r["probe_id"], c)] for c in ("aligned", "other", "neutral")},
                     "L_twin": {c: L[(t["probe_id"], c)] for c in ("aligned", "other", "neutral")}})
    tmp = outp.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    tmp.replace(outp)
    return str(outp), len(rows)


def _reading_init(w6src, probes):
    """Curve-stage workers need only W6_posthoc and its probe table, not the twin items (confirming review m12)."""
    global _PH
    sys.path.insert(0, str(w6src))
    _PH = load_posthoc(Path(w6src))
    _PH._read_init(probes)


def _reading(job):
    """W6_posthoc.reading, called through this module so that workers need not pickle a spec-loaded function."""
    return _PH.reading(job)


def score_start(job):
    path, gen, outp, probes = job
    outp = Path(outp)
    if outp.exists():
        return str(outp), "skip"
    m = load_model(path)
    rows = _PH.R.score(m, _PH.R.load_probes(probes, gen, ("int",)), "sym")
    tmp = outp.with_suffix(".tmp.gz")
    _PH.R.write_gz(tmp, rows)
    tmp.replace(outp)
    return str(outp), len(rows)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--w6src", required=True); ap.add_argument("--runs", required=True)
    ap.add_argument("--probes", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=60)
    a = ap.parse_args(argv)
    w6src, runs, out = Path(a.w6src), Path(a.runs), Path(a.out)
    exp = (w6src / "EXPORT_COMMIT").read_text().strip() if (w6src / "EXPORT_COMMIT").exists() else ""
    if not exp.startswith(W6_COMMIT) or len(exp) != 40:
        raise SystemExit(f"W6 export commit {exp!r} is not the full hash of {W6_COMMIT}; refusing")
    psha = sha(a.probes)
    if psha != W6_PROBES_SHA:
        raise SystemExit(f"W6 probe file hash {psha} differs from W6's {W6_PROBES_SHA}; refusing")
    cfg = json.load(open(runs / "ft/sym/ref/n20000/LR1/P/seed0/config.json"))
    total = int(cfg["steps"])
    if cfg.get("probes_sha") != psha:
        raise SystemExit(f"W6 run configuration's probes_sha {cfg.get('probes_sha')} differs from {psha}; refusing")
    (out / "items").mkdir(parents=True, exist_ok=True); (out / "start").mkdir(parents=True, exist_ok=True)
    seeds = range(a.seeds)
    print("args", vars(a), "export", exp, "total_steps", total, flush=True)

    jobs, sj = [], []
    for s in seeds:
        pre = runs / f"pre/sym/ref/n80000/LR1/hist/seed{s}/model_final.pt"
        for g in GENS:
            jobs.append((str(pre), "start", g, s, str(out / "items" / f"start_{g}_seed{s}.jsonl.gz")))
            sj.append((str(pre), g, str(out / "start" / f"{g}_seed{s}.jsonl.gz"), a.probes))
            for arm in ("P", "PR"):
                jobs.append((str(runs / f"ft/sym/ref/n20000/{g}/{arm}/seed{s}/model_final.pt"), arm, g, s,
                             str(out / "items" / f"{arm}_{g}_seed{s}.jsonl.gz")))
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(w6src), a.probes)) as ex:
        n = sum(1 for _ in ex.map(score_items, jobs, chunksize=2))
        print("items done", n, flush=True)
        for _ in ex.map(score_start, sj, chunksize=2):
            pass
        print("start scores done", flush=True)

    # consistency: the re-scored LR1 start against W6's stored LR1 start scores (review minor 11)
    import gzip as _gz
    diffs = []
    for s in seeds:
        mine = {(r["probe_id"], r["role"]): r["L_full"] for r in map(json.loads, _gz.open(out / "start" / f"LR1_seed{s}.jsonl.gz", "rt"))}
        st = runs / f"pre/sym/ref/n80000/LR1/hist/seed{s}/scores_final.jsonl.gz"
        for r in map(json.loads, _gz.open(st, "rt")):
            k = (r["probe_id"], r["role"])
            if k in mine:
                diffs.append(abs(mine[k] - r["L_full"]))
    start_diff = max(diffs) if diffs else None
    print("start LR1 re-score max abs diff", start_diff, "over", len(diffs), "rows", flush=True)

    cj = []
    for g in GENS:
        for s in seeds:
            cj.append((str(out / "start" / f"{g}_seed{s}.jsonl.gz"), "start", g, s, 0))
            for arm in ("P", "PR"):
                d = runs / f"ft/sym/ref/n20000/{g}/{arm}/seed{s}"
                for f in sorted(d.glob("scores_*.jsonl.gz")):
                    stp = f.name.split(".")[0].replace("scores_", "")
                    cj.append((str(f), arm, g, s, total if stp == "final" else int(stp.replace("step", ""))))
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_reading_init, initargs=(str(w6src), a.probes)) as ex:
        for label, gen, seed, step, v in ex.map(_reading, cj, chunksize=8):
            rows.append({"arm": label, "gen": gen, "seed": seed, "step": step, **v})
    tmp = out / "w6_curves.json.tmp"
    json.dump({"note": "DK: W6_posthoc.reading per file; step 0 = the start model (seed-specific)", "rows": rows,
               "w6src_commit": exp, "probes_sha": psha, "probes_sha_matches_W6": psha == W6_PROBES_SHA,
               "config_probes_sha_matches": cfg.get("probes_sha") == psha,
               "total_steps": total, "start_LR1_max_abs_diff": start_diff, "start_LR1_rows_compared": len(diffs)},
              open(tmp, "w"))
    tmp.replace(out / "w6_curves.json")
    tmp = out / "w6_items.jsonl.gz.tmp"
    with gzip.open(tmp, "wt") as f:
        for p in sorted((out / "items").glob("*.jsonl.gz")):
            with gzip.open(p, "rt") as g:
                f.write(g.read())
    tmp.replace(out / "w6_items.jsonl.gz")
    open(out / "DONE", "w").write("ok\n")
    print("curves", len(rows), "done", flush=True)


if __name__ == "__main__":
    main()
