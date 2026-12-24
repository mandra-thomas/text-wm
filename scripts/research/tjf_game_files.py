"""TJF parameters record section 11: goal definitions, room objects and the I7 excluded-games record from the ALFWorld
game files the harness serves. This file contains no data.

  extract (cluster, standard library only, Python 3.9):
      python3 tjf_game_files.py extract --configs <Word2World>/AgentGym/agentenv-alfworld/configs \
          --data <alfworld data root containing json_2.1.1> --out games_raw.json
  convert (local, needs the wf package):
      python scripts/research/tjf_game_files.py convert --raw games_raw.json --arch <run archive> --out <goals dir>
  i7 (local):
      python scripts/research/tjf_game_files.py i7 --raw games_raw.json --arch <run archive> --out <goals dir>

Game ids are "<split>/<local index>", the index into AgentGym's mapping file of that split (wf/env/server.py:
_game_mappings, _game_dir, solvable_local_indices; unsolvable games keep their index and are flagged). Per game:
traj_data.json task_type and pddl_params; the (:goal ...) block of game.tw-pddl's pddl_problem, cut at its balanced
closing parenthesis and dedented (otherwise verbatim); the portable object types = the objectType of every PDDL object
with a (pickupable <object>) fact in the problem, "Type" removed, lowercased (receptacles are never pickupable)."""
import argparse
import hashlib
import json
import os
import re
import sys
import textwrap
from pathlib import Path

SPLITS = {"train": "mappings_train.json", "valid_seen": "mappings_valid_seen.json",
          "valid_unseen": "mappings_valid_unseen.json"}
SOLVABLE = {"train": 2179, "valid_seen": 140, "valid_unseen": 134}  # wf/env/server.py SPLIT_SOLVABLE_SIZES
PICKUP = re.compile(r"\(pickupable\s+([^\s()]+)\s*\)")
OTYPE = re.compile(r"\(objectType\s+([^\s()]+)\s+([A-Za-z]+)Type\s*\)")


def goal_block(problem: str) -> str:
    i = problem.find("(:goal")
    if i < 0 or problem.find("(:goal", i + 1) >= 0:
        raise ValueError("expected exactly one (:goal block")
    depth = 0
    for j in range(i, len(problem)):
        c = problem[j]
        depth += c == "("
        depth -= c == ")"
        if depth == 0:
            break
    else:
        raise ValueError("unbalanced (:goal block")
    line_start = problem.rfind("\n", 0, i) + 1
    indent = problem[line_start:i]
    block = indent + problem[i:j + 1] if not indent.strip() else problem[i:j + 1]
    return textwrap.dedent("\n".join(l.rstrip() for l in block.split("\n")))


def portable_types(problem: str) -> tuple:
    """(sorted portable types, pickupable objects with no single objectType). An untyped object (e.g. train/1319's
    EggCracked) is left out of the list and reported, not guessed."""
    otype = {}
    for o, t in OTYPE.findall(problem):
        otype.setdefault(o, set()).add(t)
    out, missing = set(), []
    for o in PICKUP.findall(problem):
        ts = otype.get(o)
        if not ts or len(ts) != 1:
            missing.append(o)
            continue
        out.add(next(iter(ts)).lower())
    return sorted(out), sorted(missing)


def extract(configs, data, out):
    configs, data = Path(configs), Path(data)
    games, errors = {}, []
    for split, mf in SPLITS.items():
        mapping = json.loads((configs / mf).read_text())
        n_solv = 0
        for i, m in enumerate(mapping):
            gid = f"{split}/{i}"
            d = data / "json_2.1.1" / split / m["task_type"] / m["task_id"]
            rec = dict(dir=f"{split}/{m['task_type']}/{m['task_id']}")
            try:
                tw = json.loads((d / "game.tw-pddl").read_text())
            except (OSError, ValueError) as e:
                rec.update(solvable=None, error=f"game.tw-pddl: {type(e).__name__}")
                games[gid] = rec
                errors.append(gid)
                continue
            rec["solvable"] = tw.get("solvable") is True
            n_solv += rec["solvable"]
            try:
                td = json.loads((d / "traj_data.json").read_text())
                prob = tw["pddl_problem"]
                init = (d / "initial_state.pddl").read_text()
                types, untyped = portable_types(prob)
                rec.update(task_type=td["task_type"], pddl_params=td["pddl_params"], pddl_goal=goal_block(prob),
                           portable_types=types, untyped_pickupable=untyped, problem_equals_initial_state=(prob == init),
                           problem_sha256=hashlib.sha256(prob.encode()).hexdigest())
            except (OSError, ValueError, KeyError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                errors.append(gid)
            games[gid] = rec
        if n_solv != SOLVABLE[split]:
            raise SystemExit(f"{split}: {n_solv} solvable games, expected {SOLVABLE[split]}")
    mapping_sha = {s: hashlib.sha256((configs / f).read_bytes()).hexdigest() for s, f in SPLITS.items()}
    doc = dict(format="tjf-game-files-v1", configs=str(configs), data=str(data), mapping_sha256=mapping_sha,
               n_games=len(games), errors=errors, games=games)
    with open(out, "w") as f:
        json.dump(doc, f, indent=0, sort_keys=True)
    print(json.dumps(dict(n_games=len(games), errors=len(errors),
                          solvable={s: sum(1 for g, r in games.items() if g.startswith(s + "/") and r.get("solvable"))
                                    for s in SPLITS}), indent=1))


# ----------------------------------------------------------------------------------------------- local steps

def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _repo():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    return root


def convert(raw, arch, out):
    _repo()
    from wf.research.tjf.goal import from_traj_data
    from wf.research.tjf.sources import load_stage_a
    doc = json.load(open(raw))
    G = doc["games"]
    stage_a = sorted({r["game_id"] for r in load_stage_a(arch)})
    train = sorted((g for g, r in G.items() if g.startswith("train/") and r.get("solvable")),
                   key=lambda g: int(g.split("/")[1]))
    goals, room, fails = {}, {}, {}
    for gid in stage_a + train:
        r = G.get(gid)
        if r is None or "error" in r:
            fails[gid] = "missing" if r is None else r["error"]
            continue
        try:
            goals[gid] = from_traj_data(r, r["pddl_goal"]).to_dict()
        except ValueError as e:
            fails[gid] = f"GoalSpec: {e}"
            continue
        room[gid] = r["portable_types"]
    os.makedirs(out, exist_ok=True)
    gp, rp = os.path.join(out, "goals.json"), os.path.join(out, "room_objects.json")
    json.dump(goals, open(gp, "w"), indent=1, sort_keys=True)
    json.dump(room, open(rp, "w"), indent=1, sort_keys=True)
    rep = dict(raw_sha256=_sha(raw), n_stage_a_games=len(stage_a), n_train_solvable=len(train),
               stage_a_unsolvable=[g for g in stage_a if G.get(g, {}).get("solvable") is False],
               n_goals=len(goals), goalspec_failures=fails,
               untyped_pickupable={g: G[g]["untyped_pickupable"] for g in goals if G[g].get("untyped_pickupable")},
               goal_object_not_portable=sorted(g for g in goals if goals[g]["obj"] not in room[g]),
               problem_differs_from_initial_state=sorted(g for g in goals if not G[g]["problem_equals_initial_state"]),
               goals_sha256=_sha(gp), room_objects_sha256=_sha(rp))
    json.dump(rep, open(os.path.join(out, "convert_report.json"), "w"), indent=1, sort_keys=True)
    print(json.dumps({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in rep.items()}, indent=1))


ID = re.compile(rb"(?<![A-Za-z_])train/([0-9]+)")
DATA_EXT = (".json", ".jsonl", ".csv", ".tsv", ".out", ".err", ".log", ".gz")
SKIP_PARTS = ("/wf/", "/tests/", "/scripts/", "/pace/", "_checkout/", "hcx_frozen/", "/.git/")


def _ids_in(path):
    import gzip
    try:
        data = gzip.open(path).read() if path.endswith(".gz") else open(path, "rb").read()
    except (OSError, EOFError):
        return None
    return {f"train/{int(m.group(1))}" for m in ID.finditer(data)}


def i7(raw, arch, out, fewshot_patterns=("fewshot", "few_shot"), practice_patterns=("practice",)):
    """Collect every "train/<n>" id in data files of the run archive (not code checkouts: .py/.md/tests/wf are
    skipped), grouped by study folder, and split into practice files, few-shot files and other uses."""
    doc = json.load(open(raw))
    solv = {g for g, r in doc["games"].items() if g.startswith("train/") and r.get("solvable")}
    by_folder, practice, fewshot, unreadable = {}, {}, {}, []
    for dp, dns, fns in os.walk(arch):
        dns[:] = sorted(d for d in dns if d not in (".git", "__pycache__", "node_modules"))
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, arch)
            if not fn.endswith(DATA_EXT) or any(s in "/" + rel for s in SKIP_PARTS):
                continue
            ids = _ids_in(p)
            if ids is None:
                unreadable.append(rel)
                continue
            if not ids:
                continue
            parts = rel.split(os.sep)
            folder = "/".join(parts[:2]) if parts[0] in ("research_2026-12", "ice_scratch_mirror", "audits") else parts[0]
            low = rel.lower()
            tgt = fewshot if any(s in low for s in fewshot_patterns) else practice if any(
                s in low for s in practice_patterns) else None
            if tgt is not None:
                tgt.setdefault(rel, sorted(ids))
            by_folder.setdefault(folder, set()).update(ids)
    union_all = set().union(*by_folder.values()) if by_folder else set()
    rec = dict(
        format="tjf-i7-v1", raw_sha256=_sha(raw), n_train_solvable=len(solv),
        search=dict(pattern=ID.pattern.decode(), extensions=list(DATA_EXT), skipped_path_parts=list(SKIP_PARTS)),
        practice_files=practice, fewshot_files=fewshot,
        practice_ids=sorted(set().union(*practice.values()) if practice else set()),
        fewshot_ids=sorted(set().union(*fewshot.values()) if fewshot else set()),
        ids_by_folder={k: sorted(v, key=lambda g: int(g.split("/")[1])) for k, v in sorted(by_folder.items())},
        n_ids_by_folder={k: len(v) for k, v in sorted(by_folder.items())},
        n_union_all_folders=len(union_all), n_union_solvable=len(union_all & solv),
        not_solvable_ids=sorted(union_all - solv, key=lambda g: int(g.split("/")[1])),
        unreadable_files=unreadable)
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "i7_sources.json")
    json.dump(rec, open(p, "w"), indent=1, sort_keys=True)
    print(json.dumps(dict(n_ids_by_folder=rec["n_ids_by_folder"], practice=len(rec["practice_ids"]),
                          fewshot=len(rec["fewshot_ids"]), union=len(union_all), union_solvable=len(union_all & solv)),
                     indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--configs", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True)
    for name in ("convert", "i7"):
        c = sub.add_parser(name)
        c.add_argument("--raw", required=True)
        c.add_argument("--arch", required=True)
        c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        extract(a.configs, a.data, a.out)
    elif a.cmd == "convert":
        convert(a.raw, a.arch, a.out)
    else:
        i7(a.raw, a.arch, a.out)


if __name__ == "__main__":
    main()
