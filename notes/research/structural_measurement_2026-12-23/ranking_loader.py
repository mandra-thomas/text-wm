"""Hash-pinned, metadata-first loading and replay for the crafting rank analysis."""
from dataclasses import dataclass
import gzip
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import platform
import re
from statistics import NormalDist
import subprocess

import numpy as np

REV = "0f208e3f2d1fa0f38b5b365188a8e225dc68aa85"
SCORER = "68ba106107a245415b3b4e94fee9d0f7776871ce"
PACK = "data/ds_pa/depdag_v1.jsonl.gz"
PACK_SHA = "6fbe083c6f76d36b896073c4eb297e2986b20b5b2448b51aaf4bd236ad06eacd"
SEALED = "exclusion_metadata"
SEALED_SHA = "2dd7a95f0834f5bbe6c0774db937f8d3418cdea3bc330862133a7cfdc77daf9d"
SUMS_SHA = "c1fd5ad985f5d50b0e0f6612c6672497f8736d8c6931fd05563186978c396eb6"
QUAL = "notes/research/DS/dsq_qual/qual_metrics.json"
METRICS = "notes/research/DS/dsq_depdag/metrics.json"
MODELS = ("mistral-7b-v0.3", "qwen3-8b", "qwen3.5-9b", "gemma4-31b-it")
LINES = ("aware", "swapped")
ARMS = ("neutral", *LINES)
CONDS = (*ARMS, "blind")
SEED, B = 2026122307, 4000
CRITICAL = NormalDist().inv_cdf(1 - .05 / 32)
GRID = 1 / 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def verified(blob, expected):
    require(digest(blob) == expected, "Input checksum mismatch")
    return blob


def git(repo, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", REV + ":" + path])


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def qualification(q, m, model):
    gates = q["gates"]
    required = {"Q1", "Q2", "Q3", "Q4", "Q5_exp", "Q1_craft"}
    valid = (q["name"] == "depdag:" + model and q["passed"] is True and
             required <= gates.keys() and all(v is True for v in gates.values())
             and q["n_missing"] == 0 and q["n_cands"] == 2005 and q["n_fail"] == 1021
             and m["model"] == model and m["status"] == "ok")
    tau = {}
    for c in CONDS:
        cal = m["calibration"].get(c, {})
        valid &= (cal.get("fallback_to_blind") is False and cal.get("n_dev_fin") == 2005
                  and cal.get("n_dev_fail") == 1021 and number(cal.get("tau_fpr10")))
        tau[c] = cal.get("tau_fpr10")
    return dict(status="assessable" if valid else "not assessable",
                gates=gates, passed=q["passed"], tau_fpr10=tau,
                n_dev_fin={c: m["calibration"].get(c, {}).get("n_dev_fin") for c in CONDS},
                fallback={c: m["calibration"].get(c, {}).get("fallback_to_blind") for c in CONDS})


PACK_HEADER = re.compile(rb'^\{"state_id": "([^"\\]+)", "game_id": "([^"\\]+)", "partition": "([^"\\]+)"')


def header(raw):
    match = PACK_HEADER.match(raw)
    require(match is not None, "Unexpected item metadata schema")
    return tuple(v.decode() for v in match.groups())


def split_games(raw_pack, sealed_bytes):
    verified(raw_pack, PACK_SHA)
    verified(sealed_bytes, SEALED_SHA)
    parts, state_ids = {}, set()
    with gzip.GzipFile(fileobj=io.BytesIO(raw_pack)) as rows:
        for raw in rows:
            sid, g, part = header(raw)
            require(sid not in state_ids and part in ("qual", "confirmatory")
                    and parts.setdefault(g, part) == part, "Conflicting item metadata")
            state_ids.add(sid)
    conf = {g for g in parts if parts[g] == "confirmatory"}
    qual = set(parts) - conf
    kept = {g for g in conf if int(digest(("CED-2026-12-22|" + g).encode())[:8], 16) % 2 == 0}
    sealed = sealed_bytes.decode().splitlines()
    require(len(sealed) == len(set(sealed)) == 69 and conf - kept == set(sealed)
            and len(kept) == 81 and len(qual) == 60 and kept.isdisjoint(qual), "CED split mismatch")
    return kept, parts


@dataclass
class Menus:
    games: np.ndarray
    works: np.ndarray
    keys: dict
    prompts: dict
    regrets: np.ndarray


def valid_regrets(state):
    before = state["ctg"]
    values = []
    for c in state["cands"]:
        after, regret = c["ctg_after"], c["regret"]
        require(all(type(x) is int and x >= 0 for x in
                    (before, c["ctg_before"], after, regret))
                and c["ctg_before"] == before and regret == 1 + after - before
                and (c["works"] or after == before), "Inconsistent cost or regret")
        values.append(regret)
    require(min(values) == 0, "No optimal proposal")
    return values


def allowed_menus(raw_pack, kept):
    games, labels, keys, prompts, seen = [], [], {}, {}, set()
    regrets = []
    game_index = {g: i for i, g in enumerate(sorted(kept))}
    with gzip.GzipFile(fileobj=io.BytesIO(raw_pack)) as rows:
        for raw in rows:
            sid, g, part = header(raw)
            if part != "confirmatory" or g not in kept:
                continue
            state = json.loads(raw)
            require((state["state_id"], state["game_id"], state["partition"]) == (sid, g, part)
                    and sid not in seen, "Invalid state metadata")
            seen.add(sid)
            i = len(games)
            games.append(game_index[g])
            cs = state["cands"]
            require(len(cs) == 5 and len({c["action"] for c in cs}) == len(cs), "Invalid menu")
            regrets.append(valid_regrets(state))
            labels.append([])
            for j, c in enumerate(cs):
                cid = c["cand_id"]
                require(type(c["rank"]) is int and c["rank"] == j + 1
                        and cid == str(j) and type(c["works"]) is bool, "Invalid candidate")
                labels[-1].append(c["works"])
                for cond in CONDS:
                    key = f"{sid}|{cid}|{cond}"
                    require(key not in keys, "Duplicate item key")
                    keys[key] = (g, sid, cid, cond, i, j)
            canonical = {}
            lines = {"aware": f"Your task is to: craft a {state['goal_item']}.",
                     "swapped": f"Your task is to: craft a {state['swap_item']}.",
                     "neutral": "Your task is to: explore the workshop and test recipes."}
            require(len(set(lines.values())) == 3 and lines["aware"] == state["task_line"], "Goal mismatch")
            for query in state["queries"]:
                key = query["key"]
                require(key not in prompts and key in keys and keys[key][:4] ==
                        (g, sid, query["cand_id"], query["cond"]), "Inconsistent query metadata")
                messages = [dict(role=str(m["role"]), content=str(m["content"])) for m in query["messages"]]
                cond, j = query["cond"], keys[key][-1]
                require([m["role"] for m in messages] == ["system", "user"], "Unexpected prompt roles")
                body = messages[1]["content"].split("\n")
                actions = [line for line in body if line.startswith("Proposed action: ")]
                tasks = [line for line in body if line.startswith("Your task is to: ")]
                require(actions == ["Proposed action: " + cs[j]["action"]] and
                        tasks == ([] if cond == "blind" else [lines[cond]]), "Action or task mismatch")
                if cond != "blind":
                    body[body.index(lines[cond])] = "<TASK>"
                    prompt = (messages[0]["content"], body)
                    require(canonical.setdefault(j, prompt) == prompt, "Other prompt content changed")
                prompts[key] = digest(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode())[:16]
    require(keys.keys() == prompts.keys(), "Incomplete prompts")
    return Menus(np.asarray(games), np.asarray(labels, bool), keys, prompts, np.asarray(regrets))


# Files are hash-pinned, flat JSON. Inspect only metadata until game, partition
# and permitted key are verified. Never pass excluded rows to a JSON decoder.
FIELD = {k: re.compile(rb'(?:^\{|, )"' + k.encode() + rb'": "([^"\\]+)"')
         for k in ("game_id", "partition", "key", "state_id", "cand_id", "model", "cond", "prompt_sha")}


def field(raw, k):
    m = FIELD[k].search(raw)
    require(m is not None, "Missing score metadata field " + k)
    return m[1].decode()


def authorized_rows(shards, model, kept, parts, menus):
    permitted = []
    seen = set()
    assigned = {g: i % 2 for i, g in enumerate(sorted(parts))}
    for shard, content in enumerate(shards):
        for raw in io.BytesIO(content):
            g, part = field(raw, "game_id"), field(raw, "partition")
            require(g in parts and parts[g] == part, "Unexpected score partition")
            if g not in kept or part != "confirmatory":
                continue
            key = field(raw, "key")
            require(key in menus.keys and key not in seen, "Unexpected or repeated retained key")
            game, sid, cid, cond, i, j = menus.keys[key]
            require(assigned[g] == shard and g == game and field(raw, "model") == model
                    and field(raw, "state_id") == sid and field(raw, "cand_id") == cid
                    and field(raw, "cond") == cond and field(raw, "prompt_sha") == menus.prompts[key],
                    "Score metadata or prompt mismatch")
            seen.add(key)
            if cond != "blind":
                permitted.append((cond, i, j, raw))
    require(seen == menus.keys.keys() and len(permitted) == menus.works.size * len(ARMS),
            "Incomplete retained coverage")
    return permitted


def read_scores(permitted, shape):
    scores = {c: np.full(shape, np.nan) for c in ARMS}
    for cond, i, j, raw in permitted:
        value = json.loads(raw)["L"]
        require(number(value) and value / GRID == round(value / GRID), "Invalid rounded score")
        scores[cond][i, j] = value
    require(all(np.isfinite(v).all() for v in scores.values()), "Incomplete retained scores")
    return scores


def verified_shards(base, model, sums, manifest):
    root = base / "runs"
    d = root / "conf_depdag" / model
    paths = [d / f"scores_{model}_shard{i:02d}.jsonl" for i in range(2)]
    require(sorted(d.glob("scores_*.jsonl")) == paths, "Unexpected shard layout")

    def checked(path):
        rel = path.relative_to(root).as_posix()
        manifest["sha256"]["DSPA/runs/" + rel] = sums[rel]
        return verified(path.read_bytes(), sums[rel])

    spec = None
    for i, path in enumerate(paths):
        require(checked(d / f"COMPLETE_shard{i:02d}").strip(), "Empty completion record")
        meta, = d.glob(f"run_meta_{model}_shard{i:02d}_*.json")
        m = json.loads(checked(meta))
        if spec is None:
            spec = m["spec"]
        require(m["items_sha256"] == PACK_SHA and m["status"] == "done" and m["model"] == model
                and m["partition"] == "all" and m["conds"] == sorted(CONDS) and m["shard"] == f"{i}/2"
                and m["git"]["commit"] == SCORER and m["git"]["dirty"] is False and m["mock"] is False
                and m["g0"]["ok"] is True and m["prefix_cache_enabled"] is False
                and m["spec"] == spec and m["loading_info"]["commit_hash"] == spec["revision"]
                and m["already_done_before"] == 0 and m["states_scored"] == m["states_in_shard"]
                and m["queries_scored"] == 20 * m["states_scored"], "Inconsistent scoring run")
        manifest["models"][model]["model_revision"] = spec["revision"]
        yield checked(path)


def draw_counts(n_games, draws=B, seed=SEED):
    indices = np.random.default_rng(seed).integers(0, n_games, size=(draws, n_games))
    weights = np.zeros((draws, n_games), dtype=float)
    np.add.at(weights, (np.arange(draws)[:, None], indices), 1)
    return weights


def decisions(scores, threshold):
    """Historical vector scan, double-checked by a separate scalar ordered scan."""
    accept = scores > threshold
    fallback = ~accept.any(axis=1)
    pick = accept.argmax(axis=1)  # first True, or position zero when all False
    prefix = fallback[:, None] | (np.arange(scores.shape[1]) <= pick[:, None])
    for i, row in enumerate(scores):
        first = next((j for j, value in enumerate(row) if value > threshold), None)
        count = len(row) if first is None else first + 1
        require(pick[i] == (0 if first is None else first) and fallback[i] == (first is None)
                and prefix[i].tolist() == [j < count for j in range(len(row))], "Scalar replay mismatch")
    return accept, fallback, pick, prefix


def events(works, ref, new, tau, tau_new):
    a, fallback, pick, prefix = decisions(ref, tau)
    b, fallback_new, pick_new, prefix_new = decisions(new, tau_new)
    rows = np.arange(len(works))
    ok, ok_new = works[rows, pick], works[rows, pick_new]
    harm, rescue = ok & ~ok_new, ~ok & ok_new
    corruption = (a == works) & (b != works)
    correction = (a != works) & (b == works)
    require(np.all(~harm | (prefix & corruption).any(1)) and
            np.all(~rescue | (prefix & correction).any(1)), "Prefix necessity violated")
    require(np.array_equal(harm.astype(int) - rescue, (~ok_new).astype(int) - ~ok), "Net failure identity")
    if tau == tau_new:
        require(not ((ref == new).all(1) & (pick != pick_new)).any(), "Identical score choice mismatch")
    return dict(pick=pick, pick_new=pick_new, accept=a, accept_new=b, fallback=fallback, fallback_new=fallback_new,
                prefix=prefix, prefix_new=prefix_new, changed=pick != pick_new, ok=ok, ok_new=ok_new,
                harm=harm, rescue=rescue, corruption=corruption, correction=correction)


def prepare(repo, base, excluded):
    pack, qb, mb = (git(repo, name) for name in (PACK, QUAL, METRICS))
    kept, parts = split_games(pack, excluded.read_bytes())
    menus = allowed_menus(pack, kept)
    require(menus.works.shape == (552, 5) and len(menus.keys) == 11040
            and len(set(menus.games)) == 81, "Retained dimensions")
    qual, metrics = json.loads(qb)["setups"]["depdag"], json.loads(mb)
    sums_file = verified((base / "SHA256SUMS_wave2.txt").read_bytes(), SUMS_SHA)
    sums = {p: h for h, p in (row.split(maxsplit=1) for row in sums_file.decode().splitlines())}
    manifest = dict(sources_revision=REV, scoring_revision=SCORER, python=platform.python_version(),
                    numpy=np.__version__, seed=SEED, draws=B, games=81, sealed_games_excluded=69,
                    qualification_games_excluded=60, retained_states=len(menus.games),
                    retained_candidates=menus.works.size, resampling="sorted game IDs, replacement, shared draws",
                    slots=16, adjusted_normal_critical=CRITICAL, grid_nats=GRID,
                    sha256={PACK: PACK_SHA, SEALED: SEALED_SHA, QUAL: digest(qb), METRICS: digest(mb),
                            "DSPA/SHA256SUMS_wave2.txt": SUMS_SHA, "ranking_loader.py": digest(Path(__file__).read_bytes())},
                    models={})
    permitted = {}
    for model in MODELS:
        info = manifest["models"][model] = qualification(qual[model], metrics[model], model)
        if info["status"] != "assessable":
            raise ValueError(model + " not assessable: qualification or calibration failure")
        rows = authorized_rows(verified_shards(base, model, sums, manifest), model, kept, parts, menus)
        require(len(rows) == 8280, "Wrong retained key count")
        info.update(coverage_keys=len(menus.keys), analyzed_keys=len(rows))
        permitted[model] = rows
    return manifest, menus, permitted
