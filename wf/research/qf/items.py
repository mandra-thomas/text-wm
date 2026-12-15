"""Items of SB-FMT and SB-X (design sections 2 and 3). Everything is built by PA-SB's frozen builder
(wf/research/sb/items.py); this module only chooses seeds and adds four prompt examples.

  fresh     the evaluation worlds of SB-X: seeds 240 to 479 of split sb-eval (PA-SB used 0 to 239), written as
            items/items_eval.jsonl under SB-X's own root so PA-SB's frozen gate, cue gate and analysis read them unchanged
  fewshot7  PA-SB's three prompt examples, unchanged and first, plus four more from split sb-train

    python -m wf.research.qf.items fewshot7 --cache DIR --out FILE
    python -m wf.research.qf.items fresh --cache DIR --out-dir DIR --known RAW.jsonl [RAW.jsonl ...] [--workers N]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

from wf.research.sb import items as SB

FRESH_SEEDS = range(240, 480)
FEWSHOT7 = Path(__file__).with_name("fewshot7.json")
# (role, pair type, distance) of the added examples. The distances 3, 5 and 7 are not tested ones (1, 2, 4, 8), each
# insertion example shows the deciding step on H itself (PA-SB review item 4), and over all seven examples successes and
# failures of the insertion each occur three times, at distances 3, 5 and 7.
ADDED = (("insert_failure", "close", 3), ("insert_success", "open", 5), ("insert_failure", "close", 7),
         ("insert_success", "open", 7))


def build_fewshot7(cache: Path) -> dict:
    from wf.research.sb import prompts as P
    from wf.research.x2.world import World

    base = P.fewshot()
    used = {int(e["world"].split("/")[1]) for e in base}
    ex = list(base)
    for role, ty, k in ADDED:
        member = role.split("_")[1]
        for seed in range(400):
            if seed in used:
                continue
            spec = SB.make_world(seed, SB.SPLITS["train"])
            pl = SB.plan(spec)
            if pl["type"] != ty:
                continue
            world = World(spec, cache)
            _, probs = SB.check_world(world, pl)
            if probs:
                continue
            ro = pl["roles"]
            act = f"insert {ro['W']} into {ro['H']}"
            obs, _, hist = world.counterfactual(SB.actions(pl, member, k), act)
            want = SB.success_reply(ro["W"], ro["H"]) if member == "success" else SB.failure_reply(ro["H"])
            if obs != want or SB.text_state(hist, ro["H"]) != ("open" if member == "success" else "closed"):
                continue
            used.add(seed)
            ex.append({"history": hist, "action": act, "observation": obs, "world": f"{SB.SPLITS['train']}/{seed}",
                       "role": role, "k": k})
            break
        else:
            raise RuntimeError(f"no training world gives {role} at {k}")
    return {"examples": ex, "built_from": "PA-SB's three examples unchanged, then wf/research/qf/items.py ADDED, split "
                                          "sb-train"}


def build_fresh(cache: Path, out: Path, known: list[Path], workers: int) -> dict:
    from wf.research import x1

    out.mkdir(parents=True, exist_ok=True)
    raw = out / "sb_raw_eval.jsonl"
    done = {r["seed"] for r in x1._read_jsonl(raw)}
    todo = [s for s in FRESH_SEEDS if s not in done]
    if workers > 1 and todo:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as pool:
            for r in pool.map(SB.build_world, todo, [cache] * len(todo), ["eval"] * len(todo)):
                x1._append(raw, r)
    else:
        for s in todo:
            x1._append(raw, SB.build_world(s, cache, "eval"))
    recs = sorted(x1._read_jsonl(raw), key=lambda r: r["seed"])
    if [r["seed"] for r in recs] != list(FRESH_SEEDS):
        raise SystemExit("the raw file does not hold exactly the fresh seeds: refused")
    old: set[str] = set()
    n_old = {}
    for p in known:
        ks = {r["content_key"] for r in x1._read_jsonl(p)}
        if not ks:
            raise SystemExit(f"{p}: no earlier worlds to compare with: refused")
        n_old[p.name] = len(ks)
        old |= ks
    train = {SB.content_key(SB.make_world(int(e["world"].split("/")[1]), SB.SPLITS["train"]))
             for e in json.loads(FEWSHOT7.read_text())["examples"]}
    shared = {r["content_key"] for r in recs} & (old | train)
    if shared:
        raise SystemExit(f"{len(shared)} fresh worlds occur in PA-SB's items or in the prompt examples: refused")
    rows = [it for r in recs for it in r["items"]]
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("item ids are not unique")
    for r in rows:
        r["item_hash"] = x1.item_hash(r)
    p = out / "items_eval.jsonl"
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    tmp.replace(p)
    sha = SB._sha(p)
    (out / "items_eval.sha256").write_text(sha + "\n")
    rep = {"study": "QF SB-X", **x1.provenance(), "seeds": [FRESH_SEEDS[0], FRESH_SEEDS[-1]], "n_items": len(rows),
           "n_worlds_ok": sum(not r["problems"] for r in recs),
           "worlds_with_problems": {str(r["seed"]): r["problems"][:5] for r in recs if r["problems"]},
           "compared_with": n_old, "items_sha256": sha,
           "pair_types": dict(collections.Counter(r["design"]["type"] for r in recs if not r["problems"]))}
    (out / "build_report_eval.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.qf.items")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fewshot7")
    f.add_argument("--cache", required=True)
    f.add_argument("--out", required=True)
    g = sub.add_parser("fresh")
    g.add_argument("--cache", required=True)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--known", nargs="+", required=True, help="PA-SB's sb_raw_practice.jsonl and sb_raw_eval.jsonl")
    g.add_argument("--workers", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "fewshot7":
        Path(a.out).write_text(json.dumps(build_fewshot7(Path(a.cache)), indent=1) + "\n")
        return 0
    build_fresh(Path(a.cache), Path(a.out_dir), [Path(x) for x in a.known], a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
