"""Closed input list and archive admission for the paired training forecast audit."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np

BUNDLE = Path(__file__).resolve().parents[1]
PLAN = "f5e8e3ff267238b77920f3d6b95f7168360b9416e4cef589c8592001a6f8da59"
PROBES = "39bb76e7faa06422dd845d5641507d0e930d59c7f22967dfe439fe525857b847"
MANIFESTS = {
    "B2": ("MANIFEST_B2_2026-12-13_2105.sha256",
           "f7451f972c308995ccab51b194503ae41c78eeea03d1c6412e95748698520de9"),
    "TLD": ("MANIFEST_TLD_2026-12-15_1459.sha256",
            "1c8304e370a00e5f6f277d87954d41eb806dac65aefd3d2673e2be9d5eb3cd16"),
    "PB_E3A": ("MANIFEST_PB_E3A_2026-12-22_2210.sha256",
               "758c30a0a8a196600490e9714dd80b90e5b89283c3e71cffbbaf2dccd6597607"),
}
OP = "63392c67414cfd75a87e4ca7857705e889f6b8ff:notes/research/PB_E3_analysis/OP0/"
PUBLIC = {
    "tld": ("2c2cd64e176a3ba492296dffdb13d540129f1b59:notes/research/PB_AN_analysis/TLD/theory_lowdose_result.json",
            "c9631002212e4e81efb3b5c184e4a14aecd682d915ad19227038af507afcea2e"),
    "e3a": ("58dff2490b588684dc2447812025c2ba886d61a3:notes/research/PB_E3A_analysis/metrics.json",
            "4affd028fd1969649e947dd506ba76478ff7cf95d5f8290100245f9a2ec092e9"),
    "op": (OP + "predictions_op0.json",
           "5da09b76e98bc2625897fa0e2063f609372f02652ed42122e6c33e0e1ca55ada"),
    "pred": (OP + "op0_per_probe.jsonl",
             "f3e1cfb33814c772345c44483f3a81e4daf305efa81759fd9d10e61880676258"),
}
WORLDS = ("LR1", "LR9")
COUNTS = {"LR1": [115, 128, 137, 149, 183, 188], "LR9": [104, 148, 162, 152, 151, 183]}
SEEDS = tuple(range(3, 15))
STUDY = {"M10": "TLD", "S": "B2", "M10m": "PB_E3A", "S5": "PB_E3A"}
ARMS = tuple(STUDY)
ROLES = ("aligned", "other", "neutral")
FIELDS = {"episode": ("ep10", "S", "ep10m", "S5"), "step": ("step10", "S", "step10m", "S5")}
USED = tuple(dict.fromkeys(sum(FIELDS.values(), ())))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(x):
    require(type(x) in (int, float) and math.isfinite(x), "expected finite number")
    return float(x)


def close(a, b, label, atol=1e-10, rtol=0.0):
    x, y = np.broadcast_arrays(a, b)
    require(np.isfinite(x).all() and np.isfinite(y).all() and
            np.allclose(x, y, atol=atol, rtol=rtol), f"mismatch: {label}")


def unique(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), "duplicate JSON key")
    return out


def decode(b):
    return json.loads(b, object_pairs_hook=unique)


def verified(data, digest, label):
    require(sha256(data).hexdigest() == digest, f"SHA-256 mismatch: {label}")
    return data


def load_public():
    result = {}
    for name, (ref, digest) in PUBLIC.items():
        raw = subprocess.check_output(["git", "show", ref], cwd=BUNDLE)
        verified(raw, digest, name)
        result[name] = raw if name == "pred" else decode(raw)
    return result


def attest(e3a):
    gate = e3a["competence_gate"]
    expected = {a: {"valid": 24, "competent": 24, "runs": 24} for a in ("S5", "P5", "M10m")}
    require(e3a["main_runs_done"] == 72 and gate["status"] == "pass" and
            gate["invalid_runs"] == {} and gate["not_competent_runs"] == [] and
            gate["runs_per_arm"] == expected, "PB-E3A published gate not reproduced")
    return {"main_runs_done": 72, "competence_gate": gate}


def manifest(raw):
    out = {}
    for line in raw.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match, "manifest format")
        digest, path = match.groups()
        path = path.removeprefix("./")
        require("\\" not in path and all(x not in ("", ".", "..") for x in path.split("/")),
                "unsafe manifest path")
        require(path not in out, "duplicate manifest path")
        out[path] = digest
    return out


def relative(w, a, s):
    return f"runs/OLMo-2-0425-1B/{w}/{a}/seed{s}/scores_final.jsonl"


def admit(root):
    manifests = {}
    for study, (file, digest) in MANIFESTS.items():
        manifests[study] = manifest(verified((root / file).read_bytes(), digest, file))
    out = {}
    for a, study in STUDY.items():
        for w in WORLDS:
            for s in SEEDS:
                path = relative(w, a, s)
                key = f"{study}/{path}"
                require(path in manifests[study], f"missing manifest path: {key}")
                digest = manifests[study][path]
                file = root / key
                require(file.resolve() == root.resolve() / key, f"aliased input: {key}")
                verified(file.read_bytes(), digest, key)
                out[key] = digest
    require(len(out) == 96, "incomplete archive")
    return out


def band(p):
    return 0 if p < .08 else 1 if p < .30 else 2


def metadata(p):
    n, q, names = p["hist_len"], p["query"], p["names"]
    require(type(n) is int and 0 <= n <= 5 and n == len(p["hist"]), "history length")
    require(len(q) == 3 and q[0] == "take" and type(q[1]) is int and q[1] in (0, 1)
            and len(set(names)) == 2 and p["query_chooser"] == "explore", "query")
    require(set(p["cues"]) == set(ROLES), "cue coverage")
    refs = []
    for role, k in zip(ROLES, (q[1], 1-q[1], 2)):
        c = p["cues"][role]
        require(type(c["task"]) is int and c["task"] == k and
                c["task_line"] == ("explore the house" if k == 2 else "find the " + names[k]),
                "cue binding")
        x = finite(c["ref"]["int"])
        require(0 < x < 1, "noninterior probability")
        refs.append(x)
    return dict(probe_id=p["probe_id"], length=n, band=band(refs[0]), probabilities=refs)


def panel(raw):
    worlds = {w: {} for w in WORLDS}
    universe = {w: {} for w in WORLDS}
    pairs = {w: set() for w in WORLDS}
    seen = set()
    for line in raw.splitlines():
        p = decode(line)
        pid, w = p["probe_id"], p["gen"]
        require(w in worlds and isinstance(pid, str) and pid not in seen, "probe key")
        seen.add(pid)
        universe[w][pid] = p["set"]
        if p["set"] != "int" or p["determined"] is not False:
            continue
        worlds[w][pid] = metadata(p)
        pairs[w].add(json.dumps([p["hist"], p["query"]], sort_keys=True))
    for w, expected in zip(WORLDS, (748, 738)):
        items = list(worlds[w].values())
        require(len(universe[w]) == 3120 and len(items) == 900 and len(pairs[w]) == expected,
                f"probe counts: {w}")
        require(Counter(i["length"] for i in items) == dict(enumerate(COUNTS[w])) and
                Counter(i["band"] for i in items) == {k: 300 for k in range(3)}, "quota counts")
    return worlds, universe


def attach_predictions(worlds, raw, op):
    seen = set()
    for line in raw.splitlines():
        # Do not interpret prediction fields for other populations.
        if not re.search(rb'"set"\s*:\s*"RAND"', line):
            continue
        p = decode(line)
        w, pid = p["gen"], p["probe_id"]
        require(p["set"] == "RAND" and w in worlds and pid in worlds[w] and
                (w, pid) not in seen, "RAND prediction key")
        i = worlds[w][pid]
        require(type(p["hist_len"]) is int and p["hist_len"] == i["length"], "RAND length")
        seen.add((w, pid))
        i["predictions"] = {f: finite(p[f]) for f in USED}
        close([p["S"], p["S5"]], 0, "zero same-information predictions", 1e-8)
        if not i["length"]:
            close([p["ep10"], p["ep10m"]], [p["step10"], p["step10m"]], "empty tie", 1e-8)
    require(len(seen) == sum(map(len, worlds.values())), "missing RAND prediction")
    matched = {}
    for w, mapping in worlds.items():
        for f in USED:
            expected = finite(op["sets"]["RAND"]["mean_excess_nats"][w][f]["overall"])
            actual = np.mean([i["predictions"][f] for i in mapping.values()])
            close(actual, expected, f"prediction mean {w} {f}", 1e-8)
            matched[f"{w}|{f}"] = dict(actual=actual, published=expected)
    return matched


def scores(raw, selected, universe, nrows=9360):
    """Only read numeric data on admitted rows. No other arm is ever opened."""
    rows = raw.splitlines()
    require(len(rows) == nrows, "score file row count")
    index = {key: k for k, key in enumerate(selected)}
    values = np.empty((len(index), 3))
    mass = np.empty_like(values)
    straddles = np.empty_like(values, dtype=bool)
    seen = set()
    for line in rows:
        # Score rows have flat string keys. Keep numeric tokens uninterpreted until selected.
        m = json.loads(line, object_pairs_hook=unique, parse_float=str, parse_int=str, parse_constant=str)
        pid, role = m["probe_id"], m["role"]
        require(pid in universe and m["set"] == universe[pid] and role in ROLES and
                (pid, role) not in seen, "score key, set, role or duplicate")
        seen.add((pid, role))
        if pid not in index:
            continue
        require(m["set"] == "int" and m["tag_mode"] == "none" and
                m["query_tag"] == "explore", "selected set or tag")
        r = decode(line)
        loc = index[pid], ROLES.index(role)
        v = finite(r["L_full"])
        require(abs(v - (finite(r["logp_succ"]) - finite(r["logp_fail"]))) <= 1e-6,
                "full score arithmetic")
        require(type(r["straddle"]) is bool, "straddle field")
        values[loc], mass[loc], straddles[loc] = v, finite(r["mass_full"]), r["straddle"]
    require(len(seen) == 3 * len(universe) and set(index) <= set(universe), "score coverage")
    return values, mass, straddles


def tld_seeds(tld, w):
    records = tld["per_world"][w]["M10"]["rows"]
    rows = {r["seed"]: r for r in records}
    require(len(records) == len(SEEDS) and set(rows) == {f"seed{s}" for s in SEEDS},
            "TLD seed labels")
    return {s: rows[f"seed{s}"] for s in SEEDS}
