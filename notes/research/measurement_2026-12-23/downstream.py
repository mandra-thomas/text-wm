"""Exploratory logged decisions on CED exploration games only. See DOWNSTREAM_PLAN.md."""
import argparse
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
SEALED = "sealed_games_depdag.txt"  # Logical manifest key, independent of the local file path.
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
COMPARISONS = (("absolute", "signed"), ("corruption", "absolute"))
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


def allowed_menus(raw_pack, kept):
    games, labels, keys, prompts, seen = [], [], {}, {}, set()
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
    return Menus(np.asarray(games), np.asarray(labels, bool), keys, prompts)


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


def ratios(num, den):
    return np.divide(num, den, where=den > 0, out=np.full(den.shape, np.nan))


def estimate(point, samples, sparse=False, adjusted=False):
    finite = samples[np.isfinite(samples)]
    result = dict(value=float(point) if np.isfinite(point) else None,
                  valid=len(finite), invalid=len(samples) - len(finite), sparse=bool(sparse),
                  ci95=None, suppressed=[])
    reasons = result["suppressed"]
    if result["value"] is None:
        reasons.append("undefined denominator")
    if sparse:
        reasons.append("fewer than five contributing games")
    if len(finite) < .95 * len(samples):
        reasons.append("fewer than 95 percent valid draws")
    if len(finite) and np.ptp(finite) == 0:
        reasons.append("zero bootstrap spread")
    if not reasons:
        if adjusted:
            se = float(finite.std(ddof=1))
            result.update(bootstrap_se=se, ci95=[float(point - CRITICAL * se), float(point + CRITICAL * se)])
        else:
            result["ci95"] = np.quantile(finite, [.025, .975]).tolist()
    return result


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
    return dict(accept=a, accept_new=b, fallback=fallback, fallback_new=fallback_new,
                prefix=prefix, prefix_new=prefix_new, changed=pick != pick_new, ok=ok, ok_new=ok_new,
                harm=harm, rescue=rescue, corruption=corruption, correction=correction)


def markers(works, ref, new, tau, e):
    mixed = works.any(1) & (~works).any(1)
    # Subtract doubled within-menu wins BEFORE division to preserve exact ties.
    def twice_wins(scores):
        pairs = works[:, :, None] & ~works[:, None, :]
        diff = scores[:, :, None] - scores[:, None, :]
        return (pairs * (2 * (diff > 0) + (diff == 0))).sum((1, 2))

    n_pairs = works.sum(1) * (~works).sum(1)
    delta = new - ref
    return mixed, dict(signed=delta.mean(1), absolute=np.abs(delta).mean(1),
                       neutral_error=(e["accept"] != works).mean(1),
                       proximity=-np.where(e["prefix"], abs(ref - tau), np.inf).min(1),
                       corruption=e["corruption"].mean(1),
                       discrimination_loss=ratios(twice_wins(ref) - twice_wins(new), 2 * n_pairs))


def by_game(games, n, event):
    return np.bincount(games, weights=event.astype(float), minlength=n)


def count(x):
    return int(np.count_nonzero(x))


def rank_draws(x, positive, negative, games, weights):
    """Sum pairwise win credits by game pair. Multiplicities multiply even on the diagonal."""
    n = weights.shape[1]
    p, q = x[positive, None], x[None, negative]
    group = games[positive, None] * n + games[None, negative]
    credit = (p > q) + .5 * (p == q)
    pairs = np.bincount(group.ravel(), weights=credit.ravel(), minlength=n*n).reshape(n, n)
    # Batch bootstrap, original sample, and all leave-one-game-out samples.
    w = np.vstack([np.ones(n), weights, 1 - np.eye(n)])
    num = ((w @ pairs) * w).sum(axis=1)
    den = (w @ by_game(games, n, positive)) * (w @ by_game(games, n, negative))
    auc = ratios(num, den)
    return auc[0], auc[1:1+len(weights)], auc[1+len(weights):]


def rankings(values, mixed, e, games, weights, compare):
    eligible = mixed & e["ok"]
    pos, neg = eligible & e["harm"], eligible & ~e["harm"]
    pg, ng = set(games[pos]), set(games[neg])
    sparse = min(len(pg), len(ng)) < 5
    result = dict(support=dict(positive=count(pos), negative=count(neg), positive_games=len(pg),
                               negative_games=len(ng), games_both=len(pg & ng), sparse=sparse,
                               all_neutral_success=count(e["ok"]), mixed_all_states=count(mixed),
                               unmixed_neutral_success=count(e["ok"] & ~mixed)), auroc={})
    stats = {}
    for name, x in values.items():
        require(np.isfinite(x[eligible]).all(), "Invalid ranking marker")
        point, draws, deleted = stats[name] = rank_draws(x, pos, neg, games, weights)
        result["auroc"][name] = dict(**estimate(point, draws, sparse),
                                     constant=bool(np.ptp(x[eligible]) == 0) if eligible.any() else None)
    if compare:
        result["paired_differences"] = {}
        for a, b in COMPARISONS:
            point, draws, deleted = (u - v for u, v in zip(stats[a], stats[b]))
            diff = estimate(point, draws, sparse, adjusted=True)
            # Keep every planned slot, but withhold the entire unsupported comparison.
            withhold = sparse or "zero bootstrap spread" in diff["suppressed"]
            if withhold:
                diff["value"] = None
            valid = deleted[np.isfinite(deleted)]
            diff["delete_one_game"] = dict(undefined=len(deleted)-len(valid), range=None, sign_reversal=None)
            if not withhold and len(valid):
                diff["delete_one_game"].update(range=[float(valid.min()), float(valid.max())],
                                                sign_reversal=bool(np.any(point * valid < 0)))
            result["paired_differences"][a + "_minus_" + b] = diff
    return result


def rate(num, den):
    return dict(numerator=int(num), denominator=int(den), rate=float(num / den) if den else None,
                undefined=None if den else "zero support")


def stage(num, den, games, weights):
    require(np.all(~num | den), "Non-nested stages")
    n = weights.shape[1]
    x, y = by_game(games, n, num), by_game(games, n, den)
    support = dict(numerator_games=count(x), denominator_games=count(y), complement_games=count(y-x))
    draws = ratios(weights @ x, weights @ y)
    sparse = min(support["numerator_games"], support["complement_games"]) < 5
    est = estimate(x.sum()/y.sum() if y.sum() else np.nan, draws, sparse)
    return dict(numerator=count(num), denominator=count(den), complement=count(den & ~num), **support, **est)


def per_game(event, games, weights):
    n = weights.shape[1]
    x = by_game(games, n, event)
    return dict(total=int(x.sum()), contributing_games=count(x), games=n, states=len(event),
                per_state=float(x.sum()/len(event)),
                per_game=estimate(x.mean(), (weights @ x) / n, count(x) < 5))


def audit_ties(ref, new, tau, tau_new, works, e):
    neutral, target = ref - tau, new - tau_new
    nt, tt = neutral == 0, target == 0
    flip = e["accept"] != e["accept_new"]
    strict = ((neutral > 0) & (target < 0)) | ((neutral < 0) & (target > 0))
    touch = flip & (nt | tt)
    require(np.array_equal(flip, touch | strict), "Threshold crossing identity")
    result = {}
    for name, ties, distance, prefix in (("neutral", nt, neutral, e["prefix"]),
                                          ("intervention", tt, target, e["prefix_new"])):
        result[name] = dict(tie_work=count(ties & works), tie_fail=count(ties & ~works))
        for event in ("harm", "rescue"):
            result[name][event] = dict(total=count(e[event]), tie_any=count(e[event] & ties.any(1)),
                                       tie_examined=count(e[event] & (ties & prefix).any(1)),
                                       within_grid_examined=count(e[event] & ((abs(distance) <= GRID) & prefix).any(1)))
    for event in ("corruption", "correction"):
        result[event] = dict(total=count(e[event]), strict=count(strict & e[event]),
                             tie_transition=count(touch & e[event]),
                             new_acceptance=count(e[event] & e["accept_new"]),
                             lost_acceptance=count(e[event] & e["accept"]))
    for event in ("harm", "rescue"):
        examined_tie = (nt & e["prefix"]) | (tt & e["prefix_new"])
        close = (abs(neutral) <= GRID) & e["prefix"]
        result[event] = dict(total=count(e[event]), tie_either_any=count(e[event] & (nt | tt).any(1)),
                             tie_either_examined=count(e[event] & examined_tie.any(1)),
                             tie_any_or_neutral_prefix_within_grid=count(e[event] & (nt | tt | close).any(1)))
    return result


def analyze_cell(works, ref, new, games, weights, tau, tau_new, compare):
    e = events(works, ref, new, tau, tau_new)
    mixed, values = markers(works, ref, new, tau, e)
    all_states = np.ones(len(works), bool)
    result = dict(neutral_threshold=tau, intervention_threshold=tau_new,
                  states=len(works), games=weights.shape[1], candidates=works.size,
                  sensitivity=rate(count(works & e["accept"]), count(works)),
                  specificity=rate(count(~works & ~e["accept"]), count(~works)),
                  thresholds=audit_ties(ref, new, tau, tau_new, works, e))
    stats = dict(choice_changes=e["changed"], changed_still_work=e["changed"] & e["ok"] & e["ok_new"],
                 changed_still_fail=e["changed"] & ~e["ok"] & ~e["ok_new"],
                 neutral_failure=~e["ok"], intervention_failure=~e["ok_new"],
                 neutral_fallback=e["fallback"], intervention_fallback=e["fallback_new"],
                 unchanged_scores=(ref == new).all(1),
                 both_corruption_and_correction=e["corruption"].any(1) & e["correction"].any(1))
    result["states_by_event"] = {name: rate(count(v), len(v)) for name, v in stats.items()}
    require(count(e["changed"]) == sum(count(v) for v in
            (e["harm"], e["rescue"], stats["changed_still_work"], stats["changed_still_fail"])),
            "Choice decomposition")
    net = e["harm"].astype(int) - e["rescue"]
    result["net_harm"] = per_game(net, games, weights)
    for event, kind in (("harm", "corruption"), ("rescue", "correction")):
        any_change = e[kind].any(1)
        prefix = (e["prefix"] & e[kind]).any(1)
        result[event] = per_game(e[event], games, weights)
        result[event]["fallback_counts"] = dict(neutral=count(e[event] & e["fallback"]),
                                                intervention=count(e[event] & e["fallback_new"]))
        result[event]["stages"] = dict(
            candidate_change=kind, any_given_all=stage(any_change, all_states, games, weights),
            in_neutral_prefix_given_any=stage(prefix, any_change, games, weights),
            selected_given_prefix=stage(e[event], prefix, games, weights),
            inclusion="deterministic: selected event requires corresponding neutral prefix change")
    result["rankings"] = rankings(values, mixed, e, games, weights, compare)
    return result


def prepare(repo, archive, excluded):
    pack, qb, mb = (git(repo, name) for name in (PACK, QUAL, METRICS))
    kept, parts = split_games(pack, excluded.read_bytes())
    menus = allowed_menus(pack, kept)
    require(menus.works.shape == (552, 5) and len(menus.keys) == 11040
            and len(set(menus.games)) == 81, "Retained dimensions")
    qual, metrics = json.loads(qb)["setups"]["depdag"], json.loads(mb)
    base = archive / "research_2026-12/DSPA"
    sums_file = verified((base / "SHA256SUMS_wave2.txt").read_bytes(), SUMS_SHA)
    sums = {p: h for h, p in (row.split(maxsplit=1) for row in sums_file.decode().splitlines())}
    manifest = dict(sources_revision=REV, scoring_revision=SCORER, python=platform.python_version(),
                    numpy=np.__version__, seed=SEED, draws=B, games=81, sealed_games_excluded=69,
                    qualification_games_excluded=60, retained_states=len(menus.games),
                    retained_candidates=menus.works.size, resampling="sorted game IDs, replacement, shared draws",
                    slots=16, adjusted_normal_critical=CRITICAL, grid_nats=GRID,
                    sha256={PACK: PACK_SHA, SEALED: SEALED_SHA, QUAL: digest(qb), METRICS: digest(mb),
                            "DSPA/SHA256SUMS_wave2.txt": SUMS_SHA, "downstream.py": digest(Path(__file__).read_bytes())},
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


def run(manifest, menus, permitted):
    weights = draw_counts(manifest["games"])
    models = {}
    for model in MODELS:
        tau = manifest["models"][model]["tau_fpr10"]
        scores = read_scores(permitted[model], menus.works.shape)
        cells = models[model] = {}
        for common, rule in ((True, "common_neutral"), (False, "per_condition")):
            cells[rule] = {}
            for line in LINES:
                cells[rule][line] = analyze_cell(menus.works, scores["neutral"], scores[line],
                                                 menus.games, weights, tau["neutral"],
                                                 tau["neutral" if common else line], common)
    return models


def formatted(est):
    if est["value"] is None:
        return "undefined" if "undefined denominator" in est["suppressed"] else "withheld"
    text = f'{est["value"]:.3f}'
    if est["ci95"] is None:
        return text + " (interval withheld)"
    lo, hi = est["ci95"]
    return f"{text} [{lo:.3f}, {hi:.3f}]"


def table(models):
    lines = ["# Logged workshop choices", "",
             "Both craft goals are compared separately with neutral exploration. The common rule uses "
             "the neutral development cutoff throughout. The sensitivity rule changes the cutoff with the line. "
             "Counts describe logged states. The trajectories and menus were produced by a different policy. "
             "Intervals use game resampling with thresholds held fixed. See metrics.json for support and suppression reasons.", ""]
    for rule, title in (("common_neutral", "Common neutral cutoff"), ("per_condition", "Condition-specific cutoffs")):
        lines += ["## " + title, "",
                  "| Model | Goal | Changes | Harms | Rescues | Net harms per game | Harm states / other states for ranking |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        rankings_table = ["| Model | Goal | Signed | Absolute | Neutral error | Proximity | Corruption | Discrimination loss |",
                          "|---|---|---:|---:|---:|---:|---:|---:|"]
        diffs = ["| Model | Goal | Absolute minus signed | Corruption minus absolute |","|---|---|---:|---:|"]
        for model in MODELS:
            for line, label in (("aware", "Real"), ("swapped", "Alternative")):
                cell = models[model][rule][line]
                r = cell["rankings"]
                sup = r["support"]
                prefix = f"| {model} | {label} | "
                lines.append(prefix + f'{cell["states_by_event"]["choice_changes"]["numerator"]} | '
                             f'{cell["harm"]["total"]} | {cell["rescue"]["total"]} | '
                             f'{formatted(cell["net_harm"]["per_game"])} | {sup["positive"]} / {sup["negative"]} |')
                rankings_table.append(prefix + " | ".join(formatted(v) for v in r["auroc"].values()) + " |")
                if "paired_differences" in r:
                    diffs.append(prefix + " | ".join(formatted(v) for v in r["paired_differences"].values()) + " |")
        lines += ["", "Ranking AUROCs compare harms with continued success among neutral successes on mixed menus. "
                  "The neutral error and proximity use baseline information. Error also requires simulator labels. "
                  "The other four markers use the new scores. Corruption and discrimination also use labels. "
                  "A prefix corruption is necessary for harm, so this is a partly mechanical association.", "",
                  *rankings_table, ""]
        if len(diffs) > 2:
            lines += ["Paired differences use approximate Bonferroni normal intervals across sixteen comparisons.", "", *diffs, ""]
    lines += ["These exploratory associations do not establish prediction, causal importance, or episode outcomes. "
              "A grid unit measures rounding only. Historical repeated qualification runs under omission disagreed "
              "for Mistral and Qwen3-8B. See AUDIT_HARM_PREDICATES.md. Precision checks from other formats do not bound error here.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--excluded", type=Path, required=True,
                        help="original checksum-pinned list of 69 reserved games")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--metadata-only", action="store_true", help="check authorization, prompts and coverage without decoding scores")
    mode.add_argument("--out", type=Path, help="new output directory for the reviewed exploratory run")
    args = parser.parse_args()
    repo = args.repo.resolve()
    manifest, menus, permitted = prepare(repo, args.archive or repo.parent / "text-wm-runs-archive", args.excluded)
    if args.metadata_only:
        print("Metadata checks passed. All models have the planned permitted-key coverage. No score values decoded.")
        return
    require(not args.out.exists(), "Output directory must be new")
    results = run(manifest, menus, permitted)
    content = {"manifest.json": json.dumps(manifest, allow_nan=False, indent=2) + "\n",
               "metrics.json": json.dumps(results, allow_nan=False, indent=2) + "\n",
               "table.md": table(results)}
    args.out.mkdir(parents=True, exist_ok=False)
    for path, data in content.items():
        (args.out / path).write_text(data, encoding="utf-8")
    (args.out / "SHA256SUMS").write_text("".join(f"{digest(v.encode())}  {k}\n" for k, v in content.items()))


if __name__ == "__main__":
    main()
