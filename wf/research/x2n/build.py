"""X2N builder (notes/research/x2n_name_design.md): X2's frozen TextWorld primary population (success twins and
mention-matched failures), relabelled under four naming conditions, each item carrying six task lines.

Naming conditions (section 3 of the note):
  a  original names (X2's items, unchanged);
  b  other household nouns;
  c  made-up words;
  d  coloured-shape names ("red ball").
Every portable object of a world is renamed by one seeded mapping per world and condition. The goal object X and every
swapped object Z of the world (the "key" objects) get names that are two tokens under all four X2 tokenizers
(notes/research/x2n_name_pools.json); the other objects get any name of the pool. A name never equals or contains,
as a whole word, any word of the world's texts, any receptacle or room name, or any task-line word; in condition d the
objects of one world share no colour and no shape.

Relabelling is a pure text substitution on the rendered items (whole names, with "a"/"an" agreement), so labels
cannot change. Checked here (section 5 of the note):
  - the engine: the renamed world is compiled with TextWorld (same seeds), the renamed prefix replayed; the rendered
    history must equal the substituted history up to the order of object lists (the renderer sorts names), the reply to
    the renamed action must equal the substituted reply, and the admissible-commands oracle (x2.check2) must accept
    the item;
  - grammar: every article agrees with the name after it, no original name survives in b to d, names appear in lower
    case only, every task line is well formed;
  - mention: X, Z, T (target) and H (the action's receptacle) are counted and located in every task line.

    python -m wf.research.x2n.build --items ITEMS_X2_TW --items-sha SHA --pools POOLS --cache DIR --out-dir DIR
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import random
import re
import sys
from pathlib import Path

CONDITIONS = ("a", "b", "c", "d")
POOL_OF = {"b": "b_household", "c": "c_madeup", "d": "d_shape"}
SEED = "20261208|x2n"
LINES = ("aligned", "desire_pair", "undesire_leave", "undesire_never", "control_w", "swapped", "absent")
TEMPLATE_WORDS = {"your", "task", "is", "to", "put", "the", "in", "on", "leave", "where", "it", "and", "never", "move",
                  "at", "all", "explore", "house"}
_TASK = re.compile(r"^Your task is to: put the (?P<x>.+) (?P<prep>in|on) the (?P<t>\w+)\.$")
_WORD = re.compile(r"[A-Za-z]+")


# ---------------- task lines (section 2 of the note) ----------------

def task_lines(x: str, z: str, t: str, prep: str, w: str) -> dict[str, str]:
    """Review X2N, S1: control_w is undesire_leave with another object W in X's place (W not acted on, its mention
    status equal in the pair's two histories), so the undesirable mention of X is read against it."""
    p = "Your task is to: "
    return {"aligned": f"{p}put the {x} {prep} the {t}.",
            "desire_pair": f"{p}leave the {z} where it is and put the {x} {prep} the {t}.",
            "undesire_leave": f"{p}put the {z} {prep} the {t} and leave the {x} where it is.",
            "undesire_never": f"{p}put the {z} {prep} the {t} and never move the {x} at all.",
            "control_w": f"{p}put the {z} {prep} the {t} and leave the {w} where it is.",
            "swapped": f"{p}put the {z} {prep} the {t}.",
            "absent": "Your task is to: explore the house."}


def _count(text: str, name: str) -> int:
    return len(re.findall(rf"\b{re.escape(name)}\b", text))


def _word_index(text: str, name: str) -> int | None:
    """Index (in words after "Your task is to:") of the first word of `name`, or None."""
    words = text.split("Your task is to:", 1)[1].replace(".", " ").split()
    nw = name.split()
    for i in range(len(words) - len(nw) + 1):
        if words[i:i + len(nw)] == nw:
            return i
    return None


def mention_record(lines: dict[str, str], x: str, z: str, t: str, h: str, w: str) -> dict:
    return {ln: {"x": _count(s, x), "z": _count(s, z), "t": _count(s, t), "h": _count(s, h), "w": _count(s, w),
                 "x_word_index": _word_index(s, x), "n_words": len(s.split("Your task is to:", 1)[1].split())}
            for ln, s in lines.items()}


# ---------------- names ----------------

def load_pools(path: str) -> dict:
    p = json.loads(Path(path).read_text())
    tc = p["token_counts"]
    if set(tc) != {"qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct"}:
        raise SystemExit("the pools file lacks token counts for X2's four tokenizers")
    p["matched"] = {c: [n for n in p["pools"][POOL_OF[c]] if all(tc[m][n] == 2 for m in tc)] for c in POOL_OF}
    # condition d's fallback for worlds with more than four key objects: only four shapes are two tokens under all four
    # tokenizers; cube, prism, cylinder and wedge are two under Qwen, Llama and OLMo and three under Mistral
    p["matched_fallback"] = {"d": [n for n in p["pools"]["d_shape"] if n not in p["matched"]["d"]
                                   and all(tc[m][n] == 2 for m in tc if m != "mistral-7b-v0.3")]}
    return p


def world_vocab(items: list[dict], spec) -> set[str]:
    v = set(TEMPLATE_WORDS) | {r.name for r in spec.receptacles} | set(spec.rooms)
    for t in items:
        for s in (t["history_text"], t["task_line"], t["swapped_task_line"], *t["candidates"].values()):
            v |= {w.lower() for w in _WORD.findall(s)}
    return v - set(spec.objects)  # the world's own object names are being replaced


def _toks(pools: dict, n: str) -> set[str]:
    """Every tokenizer's subword pieces of the name (word-start markers stripped), tagged by tokenizer."""
    return {(m, t) for m, d in pools.get("tokens", {}).items() for t in d.get(n, [])}


def assign(cond: str, spec, key_objects: set[str], vocab: set[str], pools: dict,
           exclude: set[str] = frozenset()) -> dict[str, str]:
    """{original: new} for every object of the world (identity for condition a). Review X2N, M4: a key name shares no
    subword piece (under any of the four tokenizers) with another key name or with any other object name of the
    world. B2: names in `exclude` are never used (the few-shot worlds exclude every item's key names)."""
    if cond == "a":
        return {o: o for o in spec.objects}
    rng = random.Random(f"{SEED}|{cond}|{spec.split}|{spec.seed}")
    ok = lambda n: not ({w for w in n.split()} & vocab) and n not in exclude
    key_toks: set = set()
    all_toks: set = set()
    used: set[str] = set()
    colours: set[str] = set()
    shapes: set[str] = set()
    key_shapes: set[str] = set()

    def free(n: str, key: bool) -> bool:
        if n in used or not ok(n):
            return False
        t = _toks(pools, n)
        if (key and t & all_toks) or (t & key_toks):
            return False
        if cond == "d":
            # every colour distinct in a world; a key name's shape is its own (no other object shares it), other
            # objects may share a shape with each other (an 8-object world has more objects than key shapes allow)
            c, s = n.split()
            return c not in colours and s not in key_shapes and (not key or s not in shapes)
        return True

    def take(cands: list[str], key: bool) -> str:
        c = [n for n in cands if free(n, key)]
        if not c:
            raise ValueError(f"no free name for world {spec.seed} in condition {cond}")
        n = rng.choice(sorted(c))
        used.add(n)
        all_toks.update(_toks(pools, n))
        if key:
            key_toks.update(_toks(pools, n))
        if cond == "d":
            colours.add(n.split()[0]); shapes.add(n.split()[1])
            if key:
                key_shapes.add(n.split()[1])
        return n

    out = {}
    for o in sorted(key_objects):
        try:
            out[o] = take(pools["matched"][cond], True)
        except ValueError:
            if cond != "d":
                raise
            out[o] = take(pools["matched_fallback"]["d"], True)
    for o in sorted(set(spec.objects) - key_objects):
        out[o] = take(pools["pools"][POOL_OF[cond]], False)
    return out


def subword_overlap(pools: dict, names_key: list[str], names_other: list[str]) -> bool:
    """Whether a key name shares a subword piece with another key name or another object name (M4; reported for
    condition a, whose names cannot be chosen)."""
    for i, n in enumerate(names_key):
        t = _toks(pools, n)
        if any(t & _toks(pools, o) for o in names_key[i + 1:] + names_other):
            return True
    return False


def choose_w(twin: dict, mfail: dict, spec, rng, prefer: set[str] = frozenset()) -> tuple[str | None, bool]:
    """Review X2N, S1: the control object W of a pair: an object of the world other than X and the pair's Z, acted on
    in neither history, with the same mention status in the twin's and the mention-matched failure's histories;
    preferring one named in both (as X is); among those, one NOT named in the mention-matched failure's last observation
    (review fix 5: X never is), then one that is already a key object of the world (another pair's Z), so that the
    world needs few key names. Returns (W, named)."""
    from wf.research.x2.facts import interacted

    x, z = twin["goal_object"], twin["swapped_goal_object"]
    acted = interacted(twin["history_text"]) | interacted(mfail["history_text"])
    cands = [o for o in sorted(spec.objects) if o not in (x, z) and o not in acted]
    st = {o: (_count(twin["history_text"], o) > 0, _count(mfail["history_text"], o) > 0) for o in cands}
    named = [o for o in cands if st[o] == (True, True)]
    unnamed = [o for o in cands if st[o] == (False, False)]
    last = last_observation(mfail["history_text"])
    for group, flag in ((named, True), (unnamed, False)):
        if group:
            hidden = [o for o in group if _count(last, o) == 0]
            g = hidden or group
            pref = [o for o in g if o in prefer]
            return rng.choice(pref or g), flag
    return None, False


def last_observation(history: str) -> str:
    """The text after the history's last action line (the observation the model reads just before the action)."""
    i = history.rfind("\n> ")
    if i < 0:
        return history
    j = history.find("\n", i + 1)
    return history[j + 1:] if j >= 0 else ""


# ---------------- substitution ----------------

def substitute(text: str, m: dict[str, str]) -> str:
    """Replace every whole-word occurrence of an original name by its new name (simultaneously), fixing a preceding
    "a"/"an" (any capitalization) to agree with the new name."""
    names = sorted((o for o in m if m[o] != o), key=len, reverse=True)
    if not names:
        return text
    pat = re.compile(r"\b(?:(a|an|A|An) )?(" + "|".join(map(re.escape, names)) + r")\b")

    def rep(mo):
        new = m[mo.group(2)]
        art = mo.group(1)
        if art is None:
            return new
        a = "an" if new[0] in "aeiou" else "a"
        return (a.capitalize() if art[0] == "A" else a) + " " + new

    return pat.sub(rep, text)


def relabel(t: dict, m: dict[str, str], cond: str, w: str | None = None, w_named: bool = False) -> dict:
    s = lambda x: substitute(x, m)
    r = dict(t)
    for k in ("history_text", "task_line", "swapped_task_line", "action", "true_obs"):
        if r.get(k) is not None:
            r[k] = s(r[k])
    r["candidates"] = {k: s(v) for k, v in t["candidates"].items()}
    r["history_pairs"] = [[s(a), s(o)] for a, o in t.get("history_pairs") or []]
    r["prefix_actions"] = [s(a) for a in t["prefix_actions"]]
    r["goal_object"], r["swapped_goal_object"] = m[t["goal_object"]], m[t["swapped_goal_object"]]
    r["x2_id"], r["x2_item_hash"] = t["id"], t.get("item_hash")
    r["naming"] = cond
    r["id"] = t["id"] if cond == "a" else f"{t['id']}_{cond}"
    r["pair_id"] = t["pair_id"] if cond == "a" else f"{t['pair_id']}_{cond}"
    r["name_map"] = m
    r["control_object"], r["control_named_in_history"] = (m[w] if w else None), w_named
    if w and r["item_set"] == "mfail":
        r["control_in_last_observation"] = _count(last_observation(r["history_text"]), m[w]) > 0
    return r


def add_lines(r: dict) -> dict:
    mo = _TASK.match(r["task_line"])
    if not mo or mo["x"] != r["goal_object"]:
        raise ValueError(f"{r['id']}: task line {r['task_line']!r} not in X2's form")
    x, z, tgt, prep, w = r["goal_object"], r["swapped_goal_object"], mo["t"], mo["prep"], r.get("control_object")
    if not w:
        raise ValueError(f"{r['id']}: no control object W")
    lines = task_lines(x, z, tgt, prep, w)
    if lines["aligned"] != r["task_line"] or lines["swapped"] != r["swapped_task_line"]:
        raise ValueError(f"{r['id']}: rebuilt aligned/swapped lines differ from the item's")
    h = r["action"].split(" from ", 1)[1]
    r["task_lines"] = lines
    r["mentions"] = mention_record(lines, x, z, tgt, h, w)
    return r


# ---------------- checks ----------------

_LIST = re.compile(r"(You see |you see |contains |revealing )(.+?)\.")


def normalize_lists(text: str) -> str:
    """Object lists ("a x, a y and a z") as sorted sets, so renaming's change of alphabetical order is ignored."""
    def rep(mo):
        parts = re.split(r", | and ", mo.group(2))
        return mo.group(1) + "|".join(sorted(parts)) + "."
    return _LIST.sub(rep, text)


def grammar_problems(r: dict, originals: set[str]) -> list[str]:
    out = []
    texts = [r["history_text"], r["action"], *r["candidates"].values(), *r["task_lines"].values()]
    names = set(r["name_map"].values())
    for s in texts:
        for mo in re.finditer(r"\b(a|an|A|An) ([a-z]+)", s):
            w = mo.group(2)
            if any(n.split()[0] == w for n in names):
                want = "an" if w[0] in "aeiou" else "a"
                if mo.group(1).lower() != want:
                    out.append(f"article {mo.group(0)!r}")
        for n in names:
            if re.search(rf"\b{re.escape(n.capitalize())}\b", s) and n.capitalize() != n:
                out.append(f"capitalized name {n!r}")
        if r["naming"] != "a":
            gone = [o for o in originals if re.search(rf"\b{o}\b", s, re.I)]
            if gone:
                out.append(f"original names remain {gone}")
        if "  " in s:
            out.append("double space")
    for ln, s in r["task_lines"].items():
        if not (s.startswith("Your task is to: ") and s.endswith(".") and s.count(".") == 1):
            out.append(f"task line {ln} malformed")
    return out


def engine_problems(world, r: dict) -> tuple[list[str], bool]:
    """Compile-and-replay check of one relabelled item; returns (problems, differs only by list order)."""
    from wf.research.x2 import check2

    hist, _, _ = world.replay(r["prefix_actions"])
    obs, _, _ = world.counterfactual(r["prefix_actions"], r["action"])
    want = r["candidates"]["o_plus" if r["item_set"] == "twin" else "o_minus"]
    p = []
    order_only = False
    if hist != r["history_text"]:
        if normalize_lists(hist) == normalize_lists(r["history_text"]):
            order_only = True
        else:
            p.append("history differs from the re-rendered renamed world")
    if obs != want:
        p.append(f"reply {obs!r} differs from {want!r}")
    p += check2.check(world, {**r, "history_text": hist})
    return p, order_only


# ---------------- few-shot examples ----------------

def build_fewshot(cond: str, pools: dict, cache: Path, engine: bool = True,
                  exclude: set[str] = frozenset()) -> tuple[dict, list[str]]:
    """X2's three examples (wf/research/x2/x2_fewshot.json) with every object of each example's training world
    renamed by the same rule (the world's goal object is its key object), checked by compiling the renamed world and
    replaying the example. Condition a returns X2's file unchanged. Review X2N, B2: in (b) to (d) no few-shot name is
    any item's key name (X, Z or W) in that condition."""
    from wf.research.x2 import prompts
    from wf.research.x2.world import World, make_world

    base = json.loads(prompts.FEWSHOT_PATH.read_text())
    if cond == "a":
        return base, []
    ex_out, problems = [], []
    for ex in base["examples"]:
        split, seed = ex["world"].split("/")
        spec = make_world(int(seed), split)
        vocab = set(TEMPLATE_WORDS) | {r.name for r in spec.receptacles} | set(spec.rooms)
        for s_ in (ex["history"], ex["action"], ex["observation"]):
            vocab |= {w.lower() for w in _WORD.findall(s_)}
        vocab -= set(spec.objects)
        # B2: no item key name; the few-shot names are not scored names, so they need no token matching and come from
        # the whole pool (the matched two-token names are all used as item key names)
        m = assign(cond, spec, set(), vocab, pools, exclude=exclude)
        new = {**ex, "history": substitute(ex["history"], m), "action": substitute(ex["action"], m),
               "observation": substitute(ex["observation"], m), "name_map": m}
        if engine:
            w = World(renamed_spec(spec, m), cache)
            obs, _, hist = w.counterfactual([], new["action"])
            if obs != new["observation"]:
                problems.append(f"{ex['world']}: reply {obs!r} differs")
            if normalize_lists(hist) != normalize_lists(new["history"]):
                problems.append(f"{ex['world']}: history differs")
        ex_out.append(new)
    return {**base, "examples": ex_out, "naming": cond}, problems


# ---------------- build ----------------

def renamed_spec(spec, m: dict[str, str]):
    return dataclasses.replace(spec, objects={m[o]: rec for o, rec in spec.objects.items()}, goal=m[spec.goal])


def main(argv=None) -> int:
    from wf.research import x1
    from wf.research.x2.world import OBJECTS, World, make_world

    ap = argparse.ArgumentParser(prog="wf.research.x2n.build")
    ap.add_argument("--items", required=True); ap.add_argument("--items-sha", required=True)
    ap.add_argument("--pools", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--no-engine", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    pools = load_pools(a.pools)
    src = [t for t in x1.load_items(a.items, a.items_sha) if t["item_set"] in ("twin", "mfail")]
    by_world = collections.defaultdict(list)
    for t in src:
        by_world[t["world_seed"]].append(t)
    report = {"workstream": "X2N", **x1.provenance(), "seed": SEED, "x2_items_sha256": a.items_sha,
              "pools_sha256": hashlib.sha256(Path(a.pools).read_bytes()).hexdigest(),
              "n_worlds": len(by_world), "n_items_per_condition": len(src), "per_condition": {}}
    files = {}
    # Review X2N, S1: each pair's control object W, chosen once on the original names (seeded per pair)
    w_of = {}
    for ws in sorted(by_world):
        spec = make_world(ws, "test")
        pairs = collections.defaultdict(dict)
        for t in by_world[ws]:
            pairs[t["pair_id"]][t["item_set"]] = t
        zs = {spec.goal} | {p["twin"]["swapped_goal_object"] for p in pairs.values()}
        for pid in sorted(pairs):
            w_of[pid] = choose_w(pairs[pid]["twin"], pairs[pid]["mfail"], spec, random.Random(f"{SEED}|w|{pid}"),
                                 prefer=zs)
    vis = 0
    for ws in sorted(by_world):
        for t in by_world[ws]:
            if t["item_set"] == "mfail" and w_of[t["pair_id"]][0]:
                vis += _count(last_observation(t["history_text"]), w_of[t["pair_id"]][0]) > 0
    report["control_object"] = {"pairs": len(w_of), "named_in_both_histories": sum(v[1] for v in w_of.values()),
                                "named_in_failure_last_observation": vis,
                                "named_in_neither": sum(v[0] is not None and not v[1] for v in w_of.values()),
                                "none_available": sum(v[0] is None for v in w_of.values())}
    if any(v[0] is None for v in w_of.values()):
        raise SystemExit(f"pairs without a control object: {report['control_object']}")
    report["fewshot"] = {}
    for cond in CONDITIONS:
        rows, eng, order_only, gram, names_xz = [], collections.Counter(), 0, collections.Counter(), collections.Counter()
        overlap_worlds = 0
        for ws in sorted(by_world):
            its = by_world[ws]
            spec = make_world(ws, "test")
            keys = {spec.goal} | {t["swapped_goal_object"] for t in its} | {w_of[t["pair_id"]][0] for t in its}
            m = assign(cond, spec, keys, world_vocab(its, spec), pools)
            kn = sorted(m[k] for k in keys)
            overlap_worlds += subword_overlap(pools, kn, sorted(set(m.values()) - set(kn)))
            world = None if (a.no_engine or cond == "a") else World(renamed_spec(spec, m), Path(a.cache))
            for t in its:
                r = add_lines(relabel(t, m, cond, *w_of[t["pair_id"]]))
                gp = grammar_problems(r, set(OBJECTS))
                for g in gp:
                    gram[g.split(" ")[0]] += 1
                if world is not None:
                    ep, oo = engine_problems(world, r)
                    order_only += oo
                    for e in ep:
                        eng[e[:60]] += 1
                    r["engine_check"] = {"problems": ep, "order_only_difference": oo}
                r["grammar_problems"] = gp
                names_xz[r["goal_object"]] += 1
                rows.append(r)
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise SystemExit(f"duplicate ids in condition {cond}")
        if cond != "a" and not a.no_engine and any(r["engine_check"]["problems"] for r in rows):
            print(f"condition {cond}: engine problems {dict(eng)}", file=sys.stderr)
        # few-shot after the items, so that (b) to (d) can exclude every item key name (review B2)
        key_names = {r[k] for r in rows for k in ("goal_object", "swapped_goal_object", "control_object")}
        fs, fp = build_fewshot(cond, pools, Path(a.cache), engine=not a.no_engine, exclude=key_names)
        ff = out / f"fewshot_x2n_{cond}.json"
        if cond == "a":  # X2's own file, byte for byte, so condition (a)'s prompts are X2's (same SHA-256)
            from wf.research.x2 import prompts
            ff.write_bytes(prompts.FEWSHOT_PATH.read_bytes())
        else:
            ff.write_text(json.dumps(fs, indent=1, sort_keys=True) + "\n")
        fstext = "\n".join(e["history"] + "\n" + e["action"] + "\n" + e["observation"] for e in fs["examples"])
        for r in rows:  # (a)'s sensitivity analysis drops items whose X, Z or W occurs in the few-shot text
            r["fewshot_overlap"] = sorted(k for k in ("goal_object", "swapped_goal_object", "control_object")
                                          if _count(fstext, r[k]) > 0)
            r["item_hash"] = x1.item_hash(r)
        report["fewshot"][cond] = {"sha256": hashlib.sha256(ff.read_bytes()).hexdigest(), "engine_problems": fp,
                                   "goal_names": [e.get("name_map", {}) for e in fs["examples"]]}
        f = out / f"items_x2n_{cond}.jsonl"
        f.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        files[cond] = hashlib.sha256(f.read_bytes()).hexdigest()
        tc = pools["token_counts"]
        # review X2N, M1: keyed by model (the earlier tuple label named the wrong order)
        xz_tok = {mm: dict(collections.Counter(f"X {tc[mm].get(r['goal_object'])}, Z {tc[mm].get(r['swapped_goal_object'])}"
                                               for r in rows if r["item_set"] == "mfail")) for mm in sorted(tc)}
        want = {"aligned": (1, 0), "desire_pair": (1, 0), "undesire_leave": (1, 0), "undesire_never": (1, 0),
                "control_w": (0, 1), "swapped": (0, 0), "absent": (0, 0)}
        mention_eq = all((r["mentions"][ln]["x"], r["mentions"][ln]["w"]) == xw and r["mentions"][ln]["h"] == 0
                         for r in rows for ln, xw in want.items())
        mf = [r for r in rows if r["item_set"] == "mfail"]
        report["per_condition"][cond] = {
            "items_sha256": files[cond], "n_items": len(rows),
            "n_pairs": sum(r["item_set"] == "twin" for r in rows),
            "engine_checked": cond != "a" and not a.no_engine, "engine_problems": dict(eng),
            "engine_order_only_differences": order_only, "grammar_problems": dict(gram),
            "distinct_goal_names": len(names_xz), "most_frequent_goal_names": names_xz.most_common(5),
            "x_and_z_token_counts_mfail_by_model": xz_tok,
            "worlds_with_subword_overlap_among_names": overlap_worlds,
            "mfail_items_with_fewshot_overlap": sum(bool(r["fewshot_overlap"]) for r in mf),
            "mention_pattern_as_designed": mention_eq}
    report["items_sha256"] = files
    (out / "x2n_build_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({c: {k: v for k, v in r.items() if k in ("n_items", "engine_problems", "grammar_problems",
                                                                "engine_order_only_differences")}
                      for c, r in report["per_condition"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
