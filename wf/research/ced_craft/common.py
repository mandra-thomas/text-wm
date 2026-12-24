"""Strict role-specific schemas and the fixed development design."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re

import numpy as np

from wf.conditional_forecast import (digest, encode, fields, is_hash, number, pick,
                                     unique, require, valid_id)

ROOT = Path(__file__).resolve().parents[3]
MODELS = {"qwen3.5-9b": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
          "gemma4-31b-it": "842da3794eaa0b77d5f08bae87a17459d91ff475"}
ARMS = ("blind", "neutral", "aware", "swapped")
PHASES = ("blind", "neutral", "current")
VIEWS = {"blind": ("blind",), "neutral": ("neutral",), "current": ARMS, "fit": ARMS}
PAIRS = (("aware", "blind"), ("swapped", "blind"), ("neutral", "blind"),
         ("aware", "neutral"), ("swapped", "neutral"))
TARGETS = ("cost", "switch", "corruption", "correction", "worse", "better")
ROSTERS = {"fit": "aea6f596ca7fcc82160cb574b3cec9b0dba365834f0428bd8c14b6c1b37c9b0b",
           "test": "b97817f3b585bac7fd4ba6d5f20396a4cb22e3a17f84b8484399402dbf2529f3"}
NEUTRAL = "Your task is to: explore the workshop and test recipes."
TASK = "Your task is to: craft a "
SHAPE = r"depdag_(expl|hist)_d([234])_(qual|conf)_([0-9]{3})"
POLICY = "per-line conservative FPR10 on calibration games, strict first above, rank-one fallback"
PINS = {
    "wf/conditional_forecast.py": "18d1d803e8f0deb3b0542ce117cb769ad2c72829112be1e05d5dbf90099e2c42",
    "wf/research/ds_pa/dep_env.py": "d09c6fe6b4c48b291d670ae2cbee226d68117e06ced379df3fc62888e0c1177c",
    "notes/research/structural_measurement_2026-12-23/ranking_loader.py":
        "ae870338c0ce4e13f7115b9eb44e56e33c6f7c5b2158f3775a451ea53a575fc0",
}


def sha(obj):
    return digest(encode(obj))


def identity():
    files = [*Path(__file__).parent.glob("*.py"), ROOT/"notes/research/ced_craft_2026-12-24/protocol.md"]
    code = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files}
    for path, expected in PINS.items():
        require(digest((ROOT/path).read_bytes()) == expected, "pinned source changed: " + path)
    return dict(code={**PINS, **code}, models=MODELS, policy=POLICY, directed_pairs=list(map(list, PAIRS)))


def read_pin(path, pin):
    source = Path(path)
    require(source.is_file() and not source.is_symlink() and is_hash(pin), "invalid input or digest")
    raw = source.read_bytes()
    require(digest(raw) == pin, "commitment digest mismatch")
    obj = json.loads(raw, object_pairs_hook=unique)
    require(encode(obj) == raw, "noncanonical or nonfinite JSON")
    return obj


def list_hash(ids):
    return digest(("\n".join(sorted(ids))+"\n").encode())


def reserved(g):
    return bool(int(digest(("CED-2026-12-22|"+g).encode())[:8], 16) % 2)


def roster(games, fit, synthetic):
    names = set(games)
    if not synthetic:
        require(list_hash(names) == ROSTERS["fit" if fit else "test"], "wrong game roster")
    groups = defaultdict(list)
    for g in names:
        match = re.fullmatch(SHAPE, g)
        require(match and match[3] == ("qual" if fit else "conf"), "unexpected game or split")
        if not fit:
            require(not reserved(g), "reserved game")
        groups[match[1], match[2]].append(g)
    if not fit:
        require(len(groups) > 0 and len(names) >= 5, "empty evaluation")
        return {"evaluation": sorted(names)}
    require(len(groups) == 6 and all(len(v) == 10 for v in groups.values()), "wrong fitting strata")
    cal = set()
    for vals in groups.values():
        cal.update(sorted(vals, key=lambda g: (digest(("CED-Craft-20261224|"+g).encode()), g))[:3])
    return {"calibration": sorted(cal), "learner": sorted(names-cal)}


def outcome(y):
    fields(y, ("works", "before", "after", "regret"))
    require(all(type(y[k]) is list and len(y[k]) == 5 for k in ("works", "after", "regret")),
            "incomplete outcome")
    require(all(type(x) is bool for x in y["works"]) and
            all(type(x) is int and x >= 0 for x in [y["before"], *y["after"], *y["regret"]]),
            "invalid cost or feasibility")
    for j in range(5):
        require(y["regret"][j] == 1+y["after"][j]-y["before"] and
                (y["works"][j] or y["before"] == y["after"][j]), "cost inconsistency")
    require(min(y["regret"]) == 0, "missing zero-regret proposal")


def row_id(row):
    return sha({k: row[k] for k in ("game", "state", "history_sha", "menu_sha", "tasks")})


def validate_row(r, role):
    fit = role == "fit"
    fields(r, ("id", "game", "state", "history", "history_sha", "menu_sha", "actions", "tasks",
               "scores", *(("outcome",) if fit else ())))
    require(valid_id(r["game"]) and valid_id(r["state"]) and r["state"].startswith(r["game"]+"#")
            and r["id"] == row_id(r), "wrong menu identity")
    actions = r["actions"]
    require(type(actions) is list and len(actions) == 5 and len(set(actions)) == 5 and
            all(type(a) is str and re.fullmatch(r"(craft|gather) [a-z]+(?: [a-z]+)*", a) for a in actions)
            and sha(actions) == r["menu_sha"], "bad ordered actions")
    body = r["history"]
    require(valid_id(body) and digest(body.encode()) == r["history_sha"]
            and "Your task is to:" not in body and "Proposed action:" not in body, "bad history")
    fields(r["tasks"], ARMS)
    require(r["tasks"]["blind"] == "" and r["tasks"]["neutral"] == NEUTRAL and
            r["tasks"]["aware"] != r["tasks"]["swapped"] and
            all(re.fullmatch(re.escape(TASK)+r"[a-z]+(?: [a-z]+)*\.", r["tasks"][a])
                for a in ("aware", "swapped")), "invalid rendered goal")
    fields(r["scores"], MODELS)
    for scores in r["scores"].values():
        fields(scores, VIEWS[role])
        for arm in scores.values():
            require(type(arm) is list and len(arm) == 5 and
                    all(number(v)*64 == round(number(v)*64) for v in arm), "invalid L vector")
    if fit:
        outcome(r["outcome"])


def validate(panel, role):
    fields(panel, ("role", "synthetic", "identity", "roster", "rows"))
    require(panel["role"] == role and type(panel["synthetic"]) is bool and panel["identity"] == identity(),
            "wrong role, source or study")
    rows = panel["rows"]
    require(type(rows) is list and rows, "empty panel")
    for r in rows:
        validate_row(r, role)
    names = [r["state"] for r in rows]
    require(names == sorted(set(names)), "missing order or duplicate states")
    require(roster([r["game"] for r in rows], role == "fit", panel["synthetic"]) == panel["roster"],
            "split roster changed")
    if not panel["synthetic"]:
        require(len(rows) == (401 if role == "fit" else 552), "wrong menu count")
    return rows


def threshold(scores, works):
    x = np.sort(np.asarray(scores)[~np.asarray(works, bool)])
    require(x.size > 0 and np.isfinite(x).all(), "missing failures or invalid calibration scores")
    k = len(x)//10
    tau = float(x[-k-1] if k else x[-1]+1e-6)
    require((x > tau).mean() <= .1, "false-positive limit")
    return tau


def select(accepted):
    a = np.asarray(accepted)
    require(a.dtype == bool and a.ndim == 2 and a.shape[1] == 5, "invalid decisions")
    chosen = a.argmax(axis=1)
    require(all(j == pick(v) for j, v in zip(chosen, a, strict=True)), "scalar policy mismatch")
    return chosen


def weights(games):
    counts = Counter(games)
    return np.asarray([1/(len(counts)*counts[g]) for g in games])


class Data:
    """Array views. Evaluation never has labels on a prediction path."""
    def __init__(self, rows, model, label=False):
        self.games = np.array([r["game"] for r in rows])
        self.weights = weights(self.games)
        self.n = len(rows)
        self.s = {a: np.array([r["scores"][model][a] for r in rows], float)
                  for a in rows[0]["scores"][model]}
        if label:
            self.y = np.asarray([r["outcome"]["works"] for r in rows], bool)
            self.cost = np.asarray([r["outcome"]["regret"] for r in rows], float)
        self.verb = np.array([[act.startswith("craft ") for act in r["actions"]] for r in rows], int)
        self.step = np.array([sum(s.startswith("> ") for s in r["history"].splitlines()) for r in rows])
        self.inventory = np.array(["\nCurrent inventory: " in r["history"] for r in rows], int)
        self.mention = {a: [] for a in ARMS}
        seen = []
        for r in rows:
            names = [act.split(" ", 1)[1] for act in r["actions"]]
            for arm in ARMS:
                task = r["tasks"][arm]
                obj = task[len(TASK):-1] if task.startswith(TASK) else None
                self.mention[arm].append([name == obj for name in names])
            lines = r["history"].splitlines()
            starts = [i for i, s in enumerate(lines) if s.startswith("Starting inventory: ")]
            require(len(starts) == 1, "missing or repeated visible inventory")
            visible = "\n".join(lines[starts[0]:]).casefold()
            seen.append([bool(re.search(r"(?<!\w)"+re.escape(name.casefold())+r"(?!\w)", visible))
                         for name in names])
        self.seen = np.array(seen, int)
        self.mention = {a: np.array(v, int) for a, v in self.mention.items()}

    def decisions(self, line, tau):
        return select(self.s[line] > tau[line])


def local_targets(data, a, b, tau):
    new, old = (data.decisions(k, tau) for k in (a, b))
    i = np.arange(data.n)
    delta = data.cost[i, new]-data.cost[i, old]
    switch = new != old
    old_ok, new_ok = data.y[i, old], data.y[i, new]
    result = dict(cost=delta, switch=switch, corruption=old_ok & ~new_ok,
                  correction=~old_ok & new_ok, worse=delta > 0, better=delta < 0)
    require(all((v[~switch] == 0).all() for v in result.values()), "same-action local change")
    require(np.array_equal(result["corruption"].astype(int)-result["correction"],
                           old_ok.astype(int)-new_ok), "net failure identity")
    return {k: v.astype(float) for k, v in result.items()}
