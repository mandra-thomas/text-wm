"""W2s CPU check (the only writer of $W2S_OUT/gates/data_gate.json; run at the frozen tag). No model is loaded.

For every planned seed: the broken and sham versions keep every trajectory, action, outcome, task line and opening
observation; they differ only inside content lists, with the same number of items removed from each list; every
edited list re-parses; the broken version makes "type listed before" uninformative about take success (rates within
0.03) while the sham keeps the original rates (within 0.005); the token totals of the two versions are recorded (the
one unremovable mismatch); W2's learning rate file and 1B backbone scores are present and hashed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research import arms as A  # noqa: E402
from wf.research import meta  # noqa: E402
from wf.research.w2 import config as K  # noqa: E402
from wf.research.w2 import data as D  # noqa: E402
from wf.research.w2 import run as R  # noqa: E402
from wf.research.w2s import config as S  # noqa: E402
from wf.research.w2s import modify as M  # noqa: E402
from wf.research.w2s.run import target_takes, versions  # noqa: E402
from wf.research.wmformat import Encoder  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    from transformers import AutoTokenizer

    rep, fails = {"checks": {}, "seeds": {}}, []

    def check(name, ok, detail=None):
        rep["checks"][name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            fails.append(name)
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail if detail is not None else ''}", flush=True)

    out = S.W2S_OUT
    check("output tree", out.resolve() != (S.ICE / "research" / "W2").resolve() and K.W2_OUT.resolve() == out.resolve(),
          {"W2S_OUT": str(out), "W2_OUT": str(K.W2_OUT)})
    rep["input_sha256"] = R.check_inputs()
    w2hp = S.W2_RUNS.parent / "hp_1b.json"
    if not (out / "hp_1b.json").exists():
        shutil.copyfile(w2hp, out / "hp_1b.json")
    check("learning rate is W2's", sha(out / "hp_1b.json") == sha(w2hp), json.loads(w2hp.read_text())["lr"])
    base = S.W2_RUNS / "olmo2-1b_base" / "eval" / "items.jsonl"
    check("W2's untrained 1B scores present", base.exists())
    rep["w2_base_eval_sha256"] = sha(base) if base.exists() else None
    pool, budget, weights, _sets = R.load_inputs()
    b = K.BACKBONES["olmo2-1b"]
    enc = Encoder(AutoTokenizer.from_pretrained(b["repo"], revision=b["revision"]))
    for seed in S.SEEDS_X:
        orig = A.sample(pool, "P", seed, budget["B_STEPS"])
        vs, info = versions(pool, seed, budget)
        br, sh = vs["broken"], vs["sham"]
        same = len(br) == len(sh) == len(orig)
        n_lists, removed_b, removed_s, goal_items = 0, 0, 0, 0
        for o, x, y in zip(orig, br, sh):
            same &= o["id"] == x["id"] == y["id"] and o["first_obs"] == x["first_obs"] == y["first_obs"]
            same &= o["task_line"] == x["task_line"] == y["task_line"]
            for so, sx, sy in zip(o["steps"], x["steps"], y["steps"]):
                same &= so["action"] == sx["action"] == sy["action"] and so["fail"] == sx["fail"] == sy["fail"]
                if so["obs"] == sx["obs"] == sy["obs"]:
                    continue
                po, px, py = M.split_list(so["obs"]), M.split_list(sx["obs"]), M.split_list(sy["obs"])
                ok = po and px and py and po[0] == px[0] == py[0]
                ok = ok and len(po[1]) - len(px[1]) == len(po[1]) - len(py[1]) > 0
                ok = ok and set(px[1]) <= set(po[1]) and set(py[1]) <= set(po[1])
                ok = ok and M.render_list(po[0], po[1]) == so["obs"]
                acted = M.acted_types(o)
                ok = ok and all(M.item_type(z) not in acted for z in set(po[1]) - set(py[1]))  # sham: never-acted only
                taken = {M._take_type(st_["action"]) for st_ in o["steps"] if not st_["fail"]} - {None}
                ok = ok and all(M.item_type(z) in taken for z in set(po[1]) - set(px[1]))  # broken: taken types only
                same &= bool(ok)
                n_lists += 1
                removed_b += len(po[1]) - len(px[1])
                removed_s += len(po[1]) - len(py[1])
                goal_items += sum(M.item_type(z) == o["goal_object"] for z in set(po[1]) - set(px[1]))
        cb, cs, co = M.cue_table(br), M.cue_table(sh), M.cue_table(orig)
        nb = sum(len(d[0]) for d in D.encode_arm(enc, br, "N", seed, pool, weights))
        ns = sum(len(d[0]) for d in D.encode_arm(enc, sh, "N", seed, pool, weights))
        plan = D.step_plan(enc, sh, seed, pool, weights, budget)
        rep["seeds"][str(seed)] = {"target_takes": target_takes(orig), "modification": info, "lists_edited": n_lists,
                                   "items_removed": [removed_b, removed_s], "removed_items_of_goal_type_broken": goal_items,
                                   "cue_original": co, "cue_broken": cb, "cue_sham": cs,
                                   "tokens_natural": {"broken": nb, "sham": ns}, "opt_steps": plan[0]}
        check(f"seed {seed}: versions differ only in matched list removals", same and removed_b == removed_s,
              {"lists": n_lists, "removed": removed_b})
        check(f"seed {seed}: cue broken", abs(cb["listed_before"]["success"] - cb["not_listed_before"]["success"]) <= 0.03,
              {k: round(v["success"], 3) for k, v in cb.items()})
        check(f"seed {seed}: cue kept in sham",
              all(abs(cs[k]["success"] - co[k]["success"]) <= 0.005 for k in cs), {k: round(v["success"], 3) for k, v in cs.items()})
        check(f"seed {seed}: token totals within 0.5%", abs(nb - ns) <= 0.005 * ns, {"broken": nb, "sham": ns})
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "gates").mkdir(parents=True, exist_ok=True)
    rep["pass"], rep["failed"] = not fails, fails
    rep["commit"] = meta._run(["git", "rev-parse", "HEAD"])
    (out / "data" / "check.json").write_text(json.dumps(rep, indent=1))
    g = out / "gates" / "data_gate.json"
    if not g.exists():
        g.write_text(json.dumps({"pass": rep["pass"], "failed": fails, "check_sha256": sha(out / "data" / "check.json")}, indent=1))
    print(json.dumps({"pass": rep["pass"], "failed": fails}))
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
