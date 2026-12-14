"""Provisional competence gate for the primary configuration (review 2, S2; plan in
notes/research/agent_harm_provisional_gate_plan.md, committed before this ran). Exploratory.

Qwen3-8B, plain text, observation readout, aware and blind prompts, on the planner's take-shortcut candidates at the
2,973 archived states of D's labelling run (the RQ3 condition-"none" episodes of the agent with the list). Labels from
the history (exact for these candidates in ALFWorld): a take of an instance listed in the receptacle's last-seen
contents, with hands free and the receptacle not closed, works; a take the history settles as failing (RQ2's rule)
fails. Population: strict (the history never acted on the goal object) and hands-free.

    python scripts/research/AH_provisional_gate.py LABEL_DIR OUT_DIR [--max-states N]   (GPU)
    python scripts/research/AH_provisional_gate.py --summarize OUT_DIR                   (CPU)
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wf.agent_harm import planner as P  # noqa: E402
from wf.agent_harm import wm as W  # noqa: E402
from wf.agent_harm.meta import run_meta  # noqa: E402
from wf.util import append_jsonl, read_jsonl, write_json  # noqa: E402


def split_history(hist: str) -> tuple[str, list[tuple[str, str]]]:
    lines = hist.split("\n")
    k = next((i for i, ln in enumerate(lines) if ln.startswith("> ")), len(lines))
    first = "\n".join(lines[:k])
    steps, i = [], k
    while i < len(lines):
        act = lines[i][2:]
        obs = lines[i + 1] if i + 1 < len(lines) else ""
        steps.append((act, obs))
        i += 2
    return first, steps


def candidates(row: dict) -> list[dict]:
    first, steps = split_history(row["history_text"])
    view = P.state_view(first, row["task_line"], steps)
    if view["subgoal"] != P.TAKE or not view["shortcuts"]:
        return []
    task = view["episode"].task
    hist = view["history_text"]
    for line in hist.splitlines():  # strict: the history never acted on the goal object
        if line.startswith("> ") and f" {task.obj} " in f" {line[2:]} ":
            return []
    facts, loc = view["facts"], view["location"]
    out = []
    for a in view["shortcuts"]:
        inst = a[len("take "):].rsplit(" from ", 1)[0]
        works = facts.holding is None and loc not in facts.closed and inst in facts.contents.get(loc, set())
        det = P.determined_failure(hist, a)
        if works or det:
            out.append({"action": a, "works": works})
    return out


def score(label_dir: str, out_dir: str, max_states: int) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for f in sorted(glob.glob(f"{label_dir}/shard_*/labels.jsonl")) for l in open(f) if l.strip()]
    rows = [r for r in rows if r.get("history_replay_ok", True)]
    if max_states:
        rows = rows[:max_states]
    wm = W.WorldModel("qwen3-8b")
    wm.load()
    write_json(out / "run_meta.json", run_meta({"label_dir": label_dir, "max_states": max_states}, {},
                                               {"token_check": wm.token_check(), "n_states": len(rows)}))
    done = {r["key"] for r in read_jsonl(out / "scores.jsonl")} if (out / "scores.jsonl").exists() else set()
    for r in rows:
        recs = []
        for c in candidates(r):
            for pr in (W.AWARE, W.BLIND):
                key = f"{r['game_id']}|{r['state_idx']}|{c['action']}|{pr}"
                if key in done:
                    continue
                it = W.item(r["game_id"], r["state_idx"], r["task_line"], r["history_text"], c["action"], None)
                s = wm.score(W.messages("qwen3-8b", it, pr, W.OBS), W.OBS)
                recs.append({"key": key, "game_id": r["game_id"], "state_idx": r["state_idx"], "action": c["action"],
                             "works": c["works"], "prompt": pr, "L": s["L"], "L_raw": s["L_raw"]})
        if recs:
            append_jsonl(out / "scores.jsonl", recs)


def summarize(out_dir: str) -> dict:
    import numpy as np

    from wf.agent_harm.offline import _boot_diff, auc, tau_for

    rows = read_jsonl(Path(out_dir) / "scores.jsonl")
    tab = {}
    for r in rows:
        k = (r["game_id"], r["state_idx"], r["action"])
        tab.setdefault(k, {"game_id": r["game_id"], "works": r["works"], "L": {}})["L"][r["prompt"]] = r["L"]
    items = [v for v in tab.values() if "aware" in v["L"] and "blind" in v["L"]]

    def a_of(pr):
        return lambda rs: auc([r["L"][pr] for r in rs if r["works"]], [r["L"][pr] for r in rs if not r["works"]])

    def matched(pr, rs):
        f = [r["L"][pr] for r in rs if not r["works"]]
        w = [r["L"][pr] for r in rs if r["works"]]
        return float(np.mean(np.asarray(w) > tau_for(f))) if f and w else None

    res = {"n": {"works": sum(r["works"] for r in items), "fails": sum(not r["works"] for r in items),
                 "games": len({r["game_id"] for r in items})},
           "auc_blind": a_of("blind")(items), "auc_aware": a_of("aware")(items),
           "d_auc_aware_blind": _boot_diff(items, lambda rs: (a_of("aware")(rs) or 0) - (a_of("blind")(rs) or 0)),
           "accept_at_0": {pr: {"works": float(np.mean([r["L"][pr] > 0 for r in items if r["works"]])),
                                "fails": float(np.mean([r["L"][pr] > 0 for r in items if not r["works"]]))}
                           for pr in ("aware", "blind")},
           "working_at_10pct_false_acceptance": {pr: matched(pr, items) for pr in ("aware", "blind")},
           "shift": {"fails": float(np.mean([r["L"]["aware"] - r["L"]["blind"] for r in items if not r["works"]])),
                     "works": float(np.mean([r["L"]["aware"] - r["L"]["blind"] for r in items if r["works"]]))}}
    res["provisional_G1_pass"] = bool(res["auc_blind"] is not None and res["auc_blind"] >= 0.75)
    Path(out_dir, "summary.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label_dir", nargs="?")
    ap.add_argument("out_dir")
    ap.add_argument("--max-states", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        print(json.dumps(summarize(a.out_dir), indent=1))
    else:
        score(a.label_dir, a.out_dir, a.max_states)
    return 0


if __name__ == "__main__":
    sys.exit(main())
