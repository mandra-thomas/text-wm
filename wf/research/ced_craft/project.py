"""Trusted archive projector. No fit or forecasting entry point reads mixed archives."""
import gzip
import io
import json
import re
import importlib.util

from wf.conditional_forecast import publish, unique
from wf.research.ds_pa.dep_env import SYSTEM_PROMPT
from .common import (ROOT, ARMS, MODELS, NEUTRAL, TASK, VIEWS, digest, identity, number,
                     outcome, require, reserved, roster, row_id, sha, SHAPE, threshold, validate)

# Load the metadata-first reader only after checking its pinned bytes.
identity()

spec = importlib.util.spec_from_file_location(
    "ced_ranking", ROOT/"notes/research/structural_measurement_2026-12-23/ranking_loader.py")
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique)


def item(state):
    sid, g = state["state_id"], state["game_id"]
    require(authorized(g, state["partition"], {g: state["partition"]}, set())
            and sid.startswith(g+"#"), "forbidden or mismatched state")
    cs = state["cands"]
    require(len(cs) == 5 and all(c["cand_id"] == str(j) and type(c["rank"]) is int and
            c["rank"] == j+1 for j, c in enumerate(cs)), "bad candidate identity/order")
    actions = [c["action"] for c in cs]
    lines = dict(blind="", neutral=NEUTRAL, aware=TASK+state["goal_item"]+".",
                 swapped=TASK+state["swap_item"]+".")
    require(state["task_line"] == lines["aware"], "goal line drift")
    expected = {f"{sid}|{j}|{arm}": (str(j), arm) for j in range(5) for arm in ARMS}
    texts, histories = {}, set()
    for q in state["queries"]:
        key = q["key"]
        require(key in expected and key not in texts and expected[key] == (q["cand_id"], q["cond"]),
                "unknown or duplicate query")
        cid, arm = expected[key]
        m = q["messages"]
        require(len(m) == 2 and m[0] == dict(role="system", content=SYSTEM_PROMPT)
                and set(m[1]) == {"role", "content"} and m[1]["role"] == "user", "prompt system drift")
        suffix = ('\n\nProposed action: '+actions[int(cid)]+'\nWill this action succeed (Yes), '
                  'or will the workshop reply "Nothing happens." (No)?\nAnswer:')
        content = m[1]["content"]
        require(content.endswith(suffix), "different action/question")
        body = content[:-len(suffix)].splitlines()
        require([s for s in body if s.startswith("Your task is to:")] ==
                ([lines[arm]] if arm != "blind" else []), "different task")
        if arm != "blind":
            body.remove(lines[arm])
        histories.add("\n".join(body))
        texts[key] = digest(json.dumps(m, sort_keys=True, ensure_ascii=False).encode())[:16]
    require(texts.keys() == expected.keys() and len(histories) == 1, "missing query or history drift")
    body, = histories
    row = dict(game=g, state=sid, actions=actions, menu_sha=sha(actions), tasks=lines, history=body,
               history_sha=digest(body.encode()), scores={m: {a: [None]*5 for a in ARMS} for m in MODELS})
    row["id"] = row_id(row)
    # Only the trusted projector holds this object. Never export a raw query or candidate.
    y = dict(works=[c["works"] for c in cs], before=state["ctg"],
             after=[c["ctg_after"] for c in cs], regret=loader.valid_regrets(state))
    outcome(y)
    return row, y, texts


def authorized(g, part, parts, excluded):
    match = re.fullmatch(SHAPE, g)
    require(match and g in parts and parts[g] == part and
            (match[3], part) in (("qual", "qual"), ("conf", "confirmatory")),
            "unknown game or mislabeled split")
    require((g in excluded) == (part == "confirmatory" and reserved(g)), "exclusion mismatch")
    return g not in excluded


def filter_items(pack, parts, excluded):
    seen = set()
    with gzip.GzipFile(fileobj=io.BytesIO(pack)) as f:
        for raw in f:
            sid, g, part = loader.header(raw)
            require(g in parts and parts[g] == part and sid not in seen and sid.startswith(g+"#"),
                    "invalid menu header")
            seen.add(sid)
            if not authorized(g, part, parts, excluded):
                continue
            st = decode(raw)
            require((sid, g, part) == (st["state_id"], st["game_id"], st["partition"]),
                    "item metadata drift")
            yield st


def filter_scores(streams, parts, excluded, model, expected):
    seen = set()
    shards = {g: i % 2 for i, g in enumerate(sorted(parts))}
    for shard, raw_file in enumerate(streams):
        for raw in io.BytesIO(raw_file):
            game, part = loader.field(raw, "game_id"), loader.field(raw, "partition")
            require(game in parts and parts[game] == part, "unknown score game")
            if not authorized(game, part, parts, excluded):
                continue
            key = loader.field(raw, "key")
            require(key in expected and key not in seen, "unexpected or duplicate score key")
            g, sid, cid, arm, prompt, action = expected[key]
            meta = dict(game_id=g, partition=parts[g], key=key, state_id=sid, cand_id=cid,
                        cond=arm, model=model, prompt_sha=prompt)
            require(game == g and shard == shards[g] and all(loader.field(raw, k) == v for k, v in meta.items()),
                    "wrong score shard or prompt")
            r = decode(raw)
            require(all(r[k] == v for k, v in meta.items()) and r.get("action", action) == action,
                    "score metadata mismatch")
            value = number(r["L"])
            require(value*64 == round(value*64), "score grid mismatch")
            seen.add(key)
            yield sid, int(cid), arm, value
    require(seen == expected.keys(), "missing scores")


def manifest_sums(raw):
    sums = {}
    for line in raw.decode().splitlines():
        value, path = line.split(maxsplit=1)
        require(path not in sums, "duplicate manifest entry")
        sums[path] = value
    return sums


def archive(base, excluded_file):
    pack, qb, mb = (loader.git(ROOT, name) for name in (loader.PACK, loader.QUAL, loader.METRICS))
    sealed = excluded_file.read_bytes()
    open_games, parts = loader.split_games(pack, sealed)
    excluded = set(sealed.decode().splitlines())
    fit = {g for g in parts if parts[g] == "qual"}
    require(set(parts) == open_games | fit | excluded and not (fit & excluded), "reserved game in fit")
    roster(fit, True, False)
    roster(open_games, False, False)
    rows, outcomes, expected = {}, {}, {}
    for st in filter_items(pack, parts, excluded):
        r, y, prompts = item(st)
        sid = r["state"]
        rows[sid], outcomes[r["id"]] = r, y
        for j in range(5):
            for arm in ARMS:
                key = f"{sid}|{j}|{arm}"
                require(key not in expected, "duplicate query")
                expected[key] = (r["game"], sid, str(j), arm, prompts[key], r["actions"][j])
    require(len(expected) == 19060, "incomplete projected keys")
    qual, metrics = decode(qb)["setups"]["depdag"], decode(mb)
    sums = manifest_sums(loader.verified((base/"SHA256SUMS_wave2.txt").read_bytes(), loader.SUMS_SHA))
    manifest = dict(sha256={loader.PACK: loader.PACK_SHA, loader.QUAL: digest(qb), loader.METRICS: digest(mb),
                            "exclusion_metadata": digest(sealed), "archive_sums": loader.SUMS_SHA},
                    models={}, scorer=loader.SCORER, sources=loader.REV, excluded=len(excluded))
    for m, revision in MODELS.items():
        info = manifest["models"][m] = loader.qualification(qual[m], metrics[m], m)
        require(info["status"] == "assessable", "failed historical qualification")
        shards = list(loader.verified_shards(base, m, sums, manifest))
        require(info["model_revision"] == revision, "model revision drift")
        for sid, j, arm, value in filter_scores(shards, parts, excluded, m, expected):
            rows[sid]["scores"][m][arm][j] = value
        dev = [r for r in rows.values() if r["game"] in fit]
        y = [outcomes[r["id"]]["works"] for r in dev]
        require(sum(1 for group in y for v in group if not v) == 1021, "fit label mismatch")
        for a in ARMS:
            tau = threshold([r["scores"][m][a] for r in dev], y)
            require(tau == info["tau_fpr10"][a], "cannot reproduce historical calibration")
    return [rows[s] for s in sorted(rows)], outcomes, fit, manifest


def panels(rows, outcomes, fit, synthetic):
    result = {}
    test = [r for r in rows if r["game"] not in fit]
    train = [r for r in rows if r["game"] in fit]
    require({r["id"] for r in rows} == set(outcomes) and len(outcomes) == len(rows),
            "orphaned or missing outcome")
    for key in ("history_sha", "game", "state"):
        require({r[key] for r in train}.isdisjoint(r[key] for r in test), "split leakage: "+key)
    for role, arms in VIEWS.items():
        selected = train if role == "fit" else test
        projected = []
        for r in selected:
            rec = {**r, "scores": {m: {a: r["scores"][m][a] for a in arms} for m in MODELS}}
            if role == "fit":
                rec["outcome"] = outcomes[r["id"]]
            projected.append(rec)
        panel = dict(role=role, synthetic=synthetic, identity=identity(),
                     roster=roster([r["game"] for r in selected], role == "fit", synthetic), rows=projected)
        validate(panel, role)
        result[role] = panel
    result["outcomes"] = dict(role="outcomes", synthetic=synthetic, identity=identity(),
                              rows=[dict(id=r["id"], outcome=outcomes[r["id"]]) for r in test])
    return result


def write_panels(directory, rows, outcomes, fit, manifest, synthetic=False):
    releases = panels(rows, outcomes, fit, synthetic)
    directory.mkdir(parents=True, exist_ok=False)
    pins = {key: publish(directory/key/"panel.json", data) for key, data in releases.items()}
    coverage = {}
    for role in ("fit", "current"):
        r = releases[role]["rows"]
        games = {v["game"] for v in r}
        histories = {}
        for v in r:
            histories.setdefault(v["history_sha"], set()).add(v["game"])
        expected = None if synthetic else (dict(games=60, menus=401, candidates=2005, queries_per_model=8020)
                                           if role == "fit" else
                                           dict(games=81, menus=552, candidates=2760, queries_per_model=11040))
        coverage[role] = dict(expected=expected, games=len(games), menus=len(r), candidates=5*len(r),
                              queries_per_model=20*len(r), shared_across_games=sum(len(g)>1 for g in histories.values()))
    publish(directory/"custody.json", dict(synthetic=synthetic, archive=manifest, pins=pins, coverage=coverage,
                                          identity=identity()))
    return pins
