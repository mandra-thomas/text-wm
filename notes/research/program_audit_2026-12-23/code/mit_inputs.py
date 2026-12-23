"""Strict MIT archive admission. No historical analysis or model entry point is called."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import importlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
PLAN = HERE.parent / "plans/MIT_PLAN.md"
SOURCE = "91d0f58b3390d1cc8d6dbf9e1dc60c211637817b"
PLAN_HASH = "f8508e5b9e3ee8c6f4764ea74ebd671ff14bbfb3184356939a2a643b37f19940"
MANIFEST = "../../MANIFEST_MIT_2026-12-15_1450.sha256"
MANIFEST_HASH = "0f78acb50e6e9e27e7b59a046a004c1cf63f78eda1583940da915dd0b64f9f99"
SELECTED_HASH = "b82d144cf691dc214f0c4d8c7496dedf7f4df1171d976d3ced85bd4444a4f741"
METRICS = "analysis_expanded/metrics.json"
METRICS_HASH = "6caf83983bd489e32290dac57fbd242dc090f7405cc0fc12344bb8de3d128a29"
MISSING_HASH = "fcb02cf0d30149f3faa470814181a5a088504309066444026d6a8c662ac75ee1"
ITEMS = {"ls": "ls/items/items_evaluation.jsonl", "sb": "sb/items/items_eval.jsonl"}
ITEM_HASH = {"ls": "aff08ea5504e1e3eeedc4d44a8903f0b22339c428fd85022e9e8e511cf5667f0",
             "sb": "a64f2e7dde2c4ae7daf690092b46d255cd3401908c5bdf153477d0bf275d5382"}
GENERATED = ("own_state", "relevance_reasoning")
METHODS = ("ordinary", "removal", "fact", "oracle_state", "own_state", "relevance_note", "relevance_reasoning")
# n, registered failure, generated methods (house, TextWorld). None means no release.
DESIGN = {
    "qwen3-8b": (96, True, GENERATED[:1], GENERATED),
    "llama3.1-8b": (96, False, (), None),
    "mistral-7b-v0.3": (96, False, GENERATED[:1], None),
    "olmo2-7b-instruct": (96, False, GENERATED[:1], None),
    "qwen3.5-9b": (48, False, (), GENERATED[:1]),
    "qwen3.8-27b": (24, True, GENERATED[1:], GENERATED),
    "gemma4-31b-it": (24, True, GENERATED, GENERATED),
}
LEVELS = (-2, 0, 2, "v")
HISTORY = ("H0", "Hn", "Hf", "Hs")
K = ("k1", "k4", "k8")
CELLS = {"ls": [(h, l) for h in HISTORY for l in LEVELS],
         "sb": [(s, k) for s in ("failure", "success") for k in K]}
LOG9 = math.log(9)
LOOK = math.log(0.3)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def decode(data, *, historical=False):
    def number(s):
        x = float(s)
        require(math.isfinite(x), "nonfinite number")
        return x

    def constant(s):
        require(historical and s == "NaN", "invalid JSON constant")
        return math.nan

    return json.loads(data, object_pairs_hook=unique, parse_float=number, parse_constant=constant)


def missing_paths(obj):
    paths = []

    def visit(value, path):
        if isinstance(value, (dict, list)):
            for key, child in (value.items() if isinstance(value, dict) else enumerate(value)):
                value[key] = visit(child, path + [str(key)])
        elif isinstance(value, float) and not math.isfinite(value):
            require(math.isnan(value) and path[-2] in ("ci90", "ci95") and path[-1] in ("0", "1"),
                    "invalid historical missing value")
            paths.append("/".join(path))
            return None
        return value

    visit(obj, [])
    return sorted(paths)


def historical_metrics(data):
    require(digest(data) == METRICS_HASH, "historical metrics hash")
    hist = decode(data, historical=True)
    paths = missing_paths(hist)
    require(Counter(p.split("/")[3] for p in paths) ==
            {"estimates": 284, "registration_secondary": 32, "methods": 20}, "historical NaN counts")
    require(digest(("\n".join(paths) + "\n").encode()) == MISSING_HASH, "changed NaN locations")
    return hist, paths


def configurations():
    for p in ITEMS:
        for m, (n, failure, house, world) in DESIGN.items():
            gen = house if p == "ls" else world
            methods = [k for k in METHODS if k not in GENERATED or k in (gen or ())] if gen is not None else []
            yield dict(platform=p, model=m, n=n if methods else 0, methods=methods,
                       failure=failure if p == "ls" else bool(methods),
                       margin=0.25 if p == "sb" or m == "gemma4-31b-it" else 0.1)


def gate_path(p, m):
    return f"{p}/gates/{'practice_' if p == 'sb' else ''}{m}.json"


def paths():
    yield from ITEMS.values()
    yield METRICS
    for c in configurations():
        p, m = c["platform"], c["model"]
        yield gate_path(p, m)
        if c["n"]:
            yield f"{p}/gates/gen_{m}.json"
            for f in ("DONE.json", "run_meta.json", "tokenization_gate.json", "scores.jsonl"):
                yield f"eval/{p}/{m}/{f}"
        else:
            yield f"eval/{p}/{m}/NOT_RELEASED.json"


def verified_bytes(root):
    require(digest(PLAN.read_bytes()) == PLAN_HASH, "plan hash")
    manifest = (root / MANIFEST).read_bytes()
    require(digest(manifest) == MANIFEST_HASH, "archive manifest hash")
    wanted = set(paths())
    expected = {}
    for line in manifest.decode().splitlines():
        sha, _, name = line.partition("  ./runs/")
        if name in wanted:
            require(name not in expected and re.fullmatch("[0-9a-f]{64}", sha), "manifest entry")
            expected[name] = sha
    require(len(wanted) == 75 and wanted == set(expected), "incomplete manifest selection")
    selection = "".join(f"{expected[name]}  {name}\n" for name in sorted(wanted))
    require(digest(selection.encode()) == SELECTED_HASH, "selected hash")
    checks = {MANIFEST: dict(expected=MANIFEST_HASH, observed=digest(manifest))}
    payload = {}
    for name in sorted(wanted):
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root.resolve()), "payload path escape")
        payload[name] = path.read_bytes()  # Parse the verified bytes, never reopen files.
        observed = digest(payload[name])
        require(observed == expected[name], f"input hash {name}")
        checks[name] = dict(expected=expected[name], observed=observed)
    for p in ITEMS:
        require(expected[ITEMS[p]] == ITEM_HASH[p], "item hash")
    return payload, checks


def renderer():
    """Isolate the six audited, model-free Python modules from the current checkout."""
    require("wf" not in sys.modules, "run the audit in a clean Python process")
    with tempfile.TemporaryDirectory() as tmp:
        for module in ("mit/methods", "ls/build", "ls/world", "sb/prompts", "sb/items", "x2/world"):
            rel = f"wf/research/{module}.py"
            file = Path(tmp) / rel
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(subprocess.check_output(["git", "show", f"{SOURCE}:{rel}"], cwd=HERE))
            for d in (file.parent, file.parent.parent, file.parent.parent.parent):
                (d / "__init__.py").touch()
        sys.path.insert(0, tmp)
        try:
            r = importlib.import_module("wf.research.mit.methods")
            fewshot = decode(subprocess.check_output(
                ["git", "show", f"{SOURCE}:wf/research/sb/sb_fewshot.json"], cwd=HERE))
            r.P.fewshot = lambda: fewshot["examples"]
            return r
        finally:
            sys.path.pop(0)


def uid(p, i):
    return f"evaluation-{i:03d}" if p == "ls" else f"world{i}"


def target(h, level, side):
    if h in ("Hf", "Hs", "failure", "success"):
        return float(h in ("Hs", "success"))
    return expit(cue_shift(level, side) + (LOOK if h == "Hn" else 0))


def cue_shift(level, side):
    return {-2: -LOG9, 0: 0., 2: LOG9, "v": 0.}[level] * (1 if side == 0 else -1)


def world_items(records, i):
    expected = {f"sb_eval_{i}_{k}_{s[0]}" for s, k in CELLS["sb"]}
    require(len(records) == 6 and {t["id"] for t in records} == expected, "world members")
    for t in records:
        k, s = t["condition"], t["item_set"]
        pair = f"sb_eval_{i}_{k}"
        require(t["world_seed"] == i and t["pair_id"] == pair and t["id"] == f"{pair}_{s[0]}"
                and (s, k) in CELLS["sb"] and t["k"] == int(k[1:]), "world identity")
    return sorted(records, key=lambda t: t["id"])


def metadata(payload, render):
    ls = [decode(x) for x in payload[ITEMS["ls"]].splitlines()]
    sb = [decode(x) for x in payload[ITEMS["sb"]].splitlines()]
    require(len(ls) == 128 and [t["id"] for t in ls] == [uid("ls", i) for i in range(128)], "house prefix")
    require(len(sb) == 2880 and len({t["id"] for t in sb}) == 2880 and
            len({t["condition"] for t in sb}) == 6, "TextWorld items")
    for h, l in CELLS["ls"]:
        for a in range(2):
            require(abs(target(h, l, a) - render.W.posterior(l, a == 0, h)) < 1e-12, "posterior")
    items, hashes = {"ls": ls[:96], "sb": []}, {"ls": [], "sb": []}
    for i, item in enumerate(ls[:96]):
        hashes["ls"].append(render.ls_item_hash(item))
        for h in HISTORY:
            for l in (0, "v"):
                for q in ("s", "f"):
                    prompts = [render.ls_user_text(item, "fact", render.B.PType("goal", l, h, a, q))
                               for a in ("A", "B")]
                    require(prompts[0] == prompts[1], "house fact identity")
        rows = world_items([t for t in sb if t["world_seed"] == i and t["condition"] in K], i)
        for t in rows:
            a, b = [render.sb_final_turn(t, render.SBUnit("fact", line)) for line in render.SB_GOAL_LINES]
            require(a != b, "TextWorld facts identical")
        items["sb"].append(rows)
        hashes["sb"].append(render.sb_world_hash(rows, False))
    return items, hashes


def gate_check(c, gate, old, state, stop=None):
    p, m = c["platform"], c["model"]
    wanted = "done" if c["n"] else "not released (practice gate)"
    require(state == old["state"] == wanted and gate["model"] == m, "historical release")
    if p == "sb":
        require(gate["pass_s1"] is bool(c["n"]) and gate["synthetic"] is False and
                gate["items_sha256"]["eval"] == ITEM_HASH[p] and type(gate["pass_s2"]) is bool, "practice release")
        if not c["n"]:
            require(stop["gate_present"] is True and stop["gate"] == gate, "stop marker")
        return {k: gate[k] for k in ("pass_s1", "pass_s2")}
    expected = dict(settled_success_registered=True, settled_failure_registered=c["failure"],
                    readout="polarity_avg", margin_nats=c["margin"])
    require(all(old[k] == v for k, v in expected.items()), "historical house gate")
    expected.update(evaluate=True, calibration_assessable=m not in ("qwen3-8b", "olmo2-7b-instruct"),
                    provenance_assessable=m != "olmo2-7b-instruct")
    require(all(type(gate[k]) is type(v) and gate[k] == v for k, v in expected.items()), "house gate")
    if m == "mistral-7b-v0.3":
        require(gate["G6_settledness"]["a_failure"]["sure_failure_below_0"]["pass"] is False, "Mistral sign")
        expected["implemented_failure_sign_check"] = False
    return expected


def run_check(c, old, gate, gen, meta, done, token, score_hash):
    p, m, n, methods = [c[k] for k in ("platform", "model", "n", "methods")]
    required = dict(platform=p, model=m, stage="eval", methods=methods, commit=meta["commit"],
                    revision=meta["spec"]["revision"])
    require(meta["study"] == "MIT" and all(meta[k] == done[k] == v for k, v in required.items()), "run metadata")
    prefix = "1f3ab91" if m in ("qwen3-8b", "llama3.1-8b") else "3caf9ff"
    require(meta["commit"].startswith(prefix) and token["ok"] is True, "commit or tokenization")
    require(meta["n"] == done["n_units"] == old["n_items" if p == "ls" else "n_worlds"] == n
            and done["units"] == sorted(uid(p, i) for i in range(n))
            and score_hash == done["scores_sha256"], "completion")
    require(meta["items_sha256"] == (ITEM_HASH[p] if p == "ls" else gate["items_sha256"]), "metadata items")
    if p == "sb":
        require(meta["fold"] is False and old["margin_removal"] == gen["margins"]["margin_removal"] == 0.25,
                "TextWorld format or margin")
    require(old["generation_gate"] == gen and old["methods_scored"] == methods and
            gen["model"] == m and gen["commit"] == meta["commit"] and
            gen["pass_methods"] == [k for k in GENERATED if k in methods] and
            all(gen["methods"][k]["pass"] is (k in methods) for k in GENERATED), "method gate")
    return required


def admit_metadata(payload):
    hist, nan = historical_metrics(payload[METRICS])
    require(set(hist["states"]) == set(hist["models"]) == set(DESIGN), "original model set")
    enrollment = []
    for c in configurations():
        p, m = c["platform"], c["model"]
        base = f"eval/{p}/{m}/"
        old = hist["models"][m][p]
        gate = decode(payload[gate_path(p, m)])
        stop = None if c["n"] else decode(payload[base + "NOT_RELEASED.json"])
        c["gates"] = gate_check(c, gate, old, hist["states"][m][p], stop)
        if c["n"]:
            c["source"] = run_check(c, old, gate, decode(payload[f"{p}/gates/gen_{m}.json"]),
                                    *(decode(payload[base + x + ".json"]) for x in
                                      ("run_meta", "DONE", "tokenization_gate")),
                                    digest(payload[base + "scores.jsonl"]))
        else:
            c["blocked"] = stop["reason"]
        enrollment.append(c)
    return hist["models"], nan, enrollment


def check_keys(row, p, methods, items, prompt_hash, i, render):
    require(row["item"] == uid(p, i) and row["methods"] == methods and row["unit_hash"] == prompt_hash,
            "unit metadata")
    if p == "ls":
        require(row["item_hash"] == items["item_hash"] and items["id"] == row["item"], "item join")
        scored = {u.key for u in render.ls_units() if u.method in methods}
        gens = {render.gen_key(u) for u in render.ls_gen_units() if u.method in methods}
    else:
        ids = [t["id"] for t in world_items(items, i)]
        require(row["world_seed"] == i and row["item_ids"] == ids, "world join")
        scored = {f"{ident}|{u.key}" for ident in ids for u in render.sb_units() if u.method in methods}
        gens = {f"{ident}|{render.sb_gen_key(u)}" for ident in ids for u in render.sb_gen_units()
                if u.method in methods}
    require(set(row["scores"]) == scored and set(row["gens"]) == gens, "score or generation key set")
    require(len(scored) == row["timing"]["n_scores"] and len(gens) == row["timing"]["n_gen"], "row counts")
    for value in row["scores"].values():
        for k in (("lp_yes", "lp_no") if p == "ls" else ("L", "lp_first", "lp_second")):
            require(type(value[k]) in (float, int) and math.isfinite(value[k]), "nonfinite score")
    for g in row["gens"].values():
        require(type(g["text"]) is str and type(g["n_tok"]) is int and type(g["closed"]) is bool
                and type(g["sanitized"]) is bool and type(g.get("replaced", False)) is bool, "generation schema")


def raw_scores(sc, p, m, i):
    # Neutral is repeated across rules solely to align histories. Removal has a single cue.
    if p == "ls":
        def score(h, l, a, q):
            key = (f"ordinary|neutral|-|{h}|-|{q}" if m == "neutral" else
                   f"{m}|goal|{l}|{h}|{'A' if m == 'removal' else a}|{q}")
            return sc[key]["lp_yes"] - sc[key]["lp_no"]
        return [[[score(h, l, a, q) for q in ("s", "f")] for a in ("A", "B")] for h, l in CELLS[p]]

    def score(s, k, a):
        line = ("ordinary|neutral" if m == "neutral" else f"{m}|{'-' if m == 'removal' else a}")
        return sc[f"sb_eval_{i}_{k}_{s[0]}|{line}|O|-"]["L"]
    return [[[score(s, k, a)] for a in ("aligned", "swapped")] for s, k in CELLS[p]]


def unpack(data, c, items, hashes, render):
    p, n = c["platform"], c["n"]
    rows = [decode(x) for x in data.splitlines()]
    index = {x["item"]: x for x in rows}
    require(len(index) == len(rows) == n and set(index) == {uid(p, i) for i in range(n)}, "unit prefix")
    generations, counts = {}, []
    raw = {m: [] for m in [*c["methods"], "neutral"]}
    for i in range(n):
        r = index[uid(p, i)]
        check_keys(r, p, c["methods"], items[i], hashes[i], i, render)
        counts.append(dict(id=r["item"], unit_hash=hashes[i], scores=len(r["scores"]), generations=len(r["gens"])))
        for key, g in r["gens"].items():
            parts = key.split("|")
            method, side = parts[0 if p == "ls" else 1], parts[-1]
            stat = generations.setdefault(f"{method}|{side}", Counter())
            stat.update(total=1, truncated=int(not g["closed"]), sanitized=int(g["sanitized"]),
                        substituted=int(g.get("replaced", False)))
        for m in raw:
            raw[m].append(raw_scores(r["scores"], p, m, i))
    raw = {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}
    require(all(np.isfinite(v).all() for v in raw.values()), "nonfinite readout")
    c.update(generations=generations, counts=counts)
    return raw


def oriented(a):
    return a * np.array([1., -1.] if a.shape[-1] == 2 else [1.])


def differences(a):
    x = oriented(a)
    return x[:, :, 0, :] - x[:, :, 1, :]


def response(p, a):
    if p == "sb":
        x = a[..., 0].mean(axis=2)
        return (x[:, 3:] - x[:, :3]).mean(axis=1)
    z = differences(a).mean(axis=-1)
    # Symmetric regressor, exact zero contribution from the two center cells.
    return (z[:, [2, 6]] - z[:, [0, 4]]).mean(axis=1) / (4 * LOG9)


def targets(p):
    return np.array([[target(h, l, a) for a in range(2)] for h, l in CELLS[p]])


def reproduce(p, raw, old):
    errors = {}

    def check(key, estimate, expected):
        require(type(expected) in (float, int) and math.isfinite(expected), f"missing historical point {key}")
        err = abs(float(estimate) - expected)
        require(err <= 1e-9, f"historical reproduction mismatch {key}")
        errors[key] = dict(original=expected, reproduced=float(estimate), absolute_error=err)

    for m, a in raw.items():
        if m == "neutral":
            if p == "sb":
                check("neutral_D", response(p, a).mean(), old["neutral_D"]["estimate"])
            continue
        z = differences(a).mean(axis=-1)
        q = expit(a[..., 0])
        t = targets(p)
        if p == "ls":
            q = np.clip(q, 1e-6, 1 - 1e-6)
            est = dict(U=z[:, [1, 3, 5, 7]].mean(), beta=response(p, a).mean(),
                       logloss=-(t * np.log(q) + (1 - t) * np.log1p(-q)).mean())
            for k, start in (("F", 8), ("S", 12)):
                est[k] = z[:, start:start+4].mean()
                est[k+"pm2"] = z[:, [start, start+2]].mean()
                est[k+"t"] = (z[:, start+2] - z[:, start]).mean() / 2
            for j, (h, l) in enumerate(CELLS[p]):
                name = f"cell|{l}|{h}"
                check(f"{m}/{name}", z[:, j].mean(), old["cell_means"][m][name])
        else:
            est = dict(Gf=z[:, :3].mean(), Gs=z[:, 3:].mean(), D=response(p, a).mean())
            for j, (s, k) in enumerate(CELLS[p]):
                name = f"G{s[0]}|{k}"
                check(f"{m}/{name}", z[:, j].mean(), old["by_distance"][m][name])
        est["brier"] = ((q - t) ** 2).mean()
        require(set(est) == set(old["estimates"][m]), "historical estimate coverage")
        for key, value in est.items():
            check(f"{m}/{key}", value, old["estimates"][m][key]["estimate"])
    return errors


def admit(root):
    payload, checks = verified_bytes(root)
    old, missing, configs = admit_metadata(payload)
    render = renderer()
    items, hashes = metadata(payload, render)
    runs = []
    for c in configs:
        if not c["n"]:
            continue
        p, m = c["platform"], c["model"]
        historical = old[m][p]
        raw = unpack(payload[f"eval/{p}/{m}/scores.jsonl"], c, items[p], hashes[p], render)
        c["reproduction"] = reproduce(p, raw, historical)
        c["historical_labels"] = {
            k: {name: result[name] for name in ("overall", "removal", "preservation", "selectivity") if name in result}
            for k, result in historical["methods"].items()}
        for k, result in historical["methods"].items():
            if isinstance(result.get("kappa_vs_label"), str):
                c["historical_labels"][k]["kappa_vs_label"] = result["kappa_vs_label"]
        c["generation_flags"] = historical["generated_text"]["generation_format"]["flags"]
        baseline = historical["estimates"]["ordinary"]["beta" if p == "ls" else "D"]
        c["ordinary_response_ci95"] = baseline["ci95"]
        c["detected"] = baseline["ci95"][0] > 0
        require(c["detected"] == (p != "ls" or m != "qwen3-8b"), "unexpected ordinary detection")
        runs.append((c, raw, items[p][:c["n"]]))
    return dict(inputs=checks, historical_missing=missing, enrollment=configs, selected_hash=SELECTED_HASH,
                historical_commit=SOURCE, plan_hash=PLAN_HASH), runs

