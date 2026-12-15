"""Score loading for HCX: the archived Stage 1b yes/no scores and the sealed new scores (CPU).

Thresholds are harm_causal's common thresholds (the archived blind score above which 10% of the settled-failing
goal-object candidates pass), fixed before this study; no new score enters them.
"""
from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import numpy as np

from wf.research.natcons import archive as NA

MODELS = ("llama3.1-8b", "mistral-7b-v0.3")
TAU = {"llama3.1-8b": 2.0, "mistral-7b-v0.3": 5.125}
REPRO_MEDIAN, REPRO_P95, REPRO_MIN = 0.05, 0.5, 500  # item C's gate, unchanged; at least this many pairs per prompt


FILL = "archived without an aware score"  # marks the single-candidate actions scored by the second job
REPRO_MIN_SWAPPED = 200  # fewer archived swapped scores exist
MIN_SWAP_GAMES = 60  # a swapped run stopped early is read on its finished games if there are at least this many
SWAP_STATES = Path("data/hc/admissible_states_swap_v1.jsonl.gz")
CONTEXT = Path("data/hc/hcx_context_v1.json")  # rooms; whether the history shows the swap object


def archived_map(archive: Path, model: str, prompts: tuple = ("aware", "blind")) -> dict[tuple[str, str], dict[str, float]]:
    """(sid, action) -> {aware, blind} raw archived log-odds."""
    tid = {}
    for f in sorted(glob.glob(str(archive / NA.S1B_LABEL / "shard_*/labels.jsonl"))):
        for r in NA.read_jsonl(Path(f)):
            for c in r["candidates"]:
                tid[f"{r['game_id']}#{int(r['state_idx']):02d}#{c['key']}"] = (f"withlist|{r['game_id']}|{int(r['state_idx'])}",
                                                                              c["action"])
    inv = {NA.S1B_PROMPT[p]: p for p in prompts}
    out: dict = {}
    for f in sorted(glob.glob(str(archive / NA.S1B_SCORE.format(model=model) / "shard_*/scoring.jsonl"))):
        for r in NA.read_jsonl(Path(f)):
            if r["condition"] in inv and r["transition_id"] in tid:
                out.setdefault(tid[r["transition_id"]], {})[inv[r["condition"]]] = float(r["L"])
    return out


def to_arrays(m: dict, d) -> tuple[np.ndarray, np.ndarray]:
    f = lambda p: np.array([m.get(k, {}).get(p, np.nan) for k in d.keys], float)
    return f("aware"), f("blind")


def archived(archive: Path, model: str, d) -> tuple[np.ndarray, np.ndarray]:
    return to_arrays(archived_map(archive, model), d)


def load_run(run: Path, model: str, archive: Path, d, states_expected: int = 2973, second_job: Path | None = None) -> dict:
    """New scores joined to the archived ones, with the gates. Nothing contrast-like is computed here and nothing is
    raised: the gates are returned and the caller stops when one failed. ``second_job``: the folder of the swapped-task
    job, which also holds the aware and blind scores of the single-candidate actions the archive scored only blind."""
    arch = archived_map(archive, model)
    done = {json.loads(x)["sid"] for f in glob.glob(str(run / f"done_{model}_*.jsonl")) for x in open(f) if x.strip()}
    rows = {}
    for f in sorted(glob.glob(str(run / f"scores_{model}_*.jsonl"))):
        for x in open(f):
            if x.strip():
                r = json.loads(x)
                if r["sid"] in done:
                    rows[r["key"]] = r
    g0 = [json.loads(Path(f).read_text()).get("pass") for f in glob.glob(str(run / f"g0_{model}_*.json"))]
    new: dict = {}
    diff = {"aware": [], "blind": []}
    missing = 0
    for r in rows.values():
        k = (r["sid"], r["action"])
        if r["L_raw"] is None:
            missing += 1
            continue
        if r["natural"]:
            old = arch.get(k, {}).get(r["prompt"])
            if old is not None and r["prompt"] in diff:
                diff[r["prompt"]].append(abs(old - r["L_raw"]))
            continue
        new.setdefault(k, {})[r["prompt"]] = float(r["L_raw"])
    rep = {p: {"n": len(v), "median": float(np.median(v)) if v else None, "p95": float(np.quantile(v, 0.95)) if v else None}
           for p, v in diff.items()}
    pairs = {k: v for k, v in arch.items() if "aware" in v and "blind" in v}
    fill: dict = {}
    fill_gate = {"status": "no second job: states with a single-candidate action are left out of the decisions"}
    if second_job is not None:
        want = {k for k, old in zip(d.keys, d.arch) if old and k not in pairs}
        done2 = {json.loads(x)["sid"] for f in glob.glob(str(second_job / f"done_{model}_*.jsonl")) for x in open(f) if x.strip()}
        for f in sorted(glob.glob(str(second_job / f"scores_{model}_*.jsonl"))):  # shard 90 is the main run's copy
            for x in open(f):
                r = json.loads(x) if x.strip() else None
                if r and (r["sid"], r["action"]) in want and r["prompt"] in ("aware", "blind") and r["L_raw"] is not None \
                        and r["sid"] in done2:
                    fill.setdefault((r["sid"], r["action"]), {})[r["prompt"]] = float(r["L_raw"])
        fill = {k: v for k, v in fill.items() if len(v) == 2}
        # the fill is used only if that job's own engineering gate passed and its blind scores match the archived ones
        g2 = [json.loads(Path(f).read_text()).get("pass") for f in glob.glob(str(second_job / f"g0_{model}_*.json"))]
        dv = [abs(v["blind"] - arch[k]["blind"]) for k, v in fill.items() if "blind" in arch.get(k, {})]
        fr = {"wanted": len(want), "found": len(fill), "compared": len(dv), "median": float(np.median(dv)) if dv else None,
              "p95": float(np.quantile(dv, 0.95)) if dv else None, "G0_engineering": bool(g2) and all(g2)}
        good = fr["G0_engineering"] and len(dv) == len(fill) > 0 and fr["median"] <= REPRO_MEDIAN and fr["p95"] <= REPRO_P95
        fill_gate = {**fr, "passed": good, "status": "used" if good else
                     "second job failed its check: its aware and blind scores are not used and those states are left out"}
        if not good:
            fill = {}
    joined = {**pairs, **fill, **new}
    aware, blind = to_arrays(joined, d)
    newmask = ~d.arch
    cov = float((np.isfinite(aware) & np.isfinite(blind))[newmask].mean())
    gates = {"G0_engineering": bool(g0) and all(g0), "states_done": len(done), "missing_scores": missing,
             "single_candidate_actions_filled": len(fill), "fill_gate": fill_gate, "G1_complete": len(done) == states_expected and cov >= 0.99, "coverage_new_actions": cov,
             "G2_reproducibility": all(v["n"] >= REPRO_MIN and v["median"] <= REPRO_MEDIAN and v["p95"] <= REPRO_P95
                                       for v in rep.values()), "reproducibility": rep}
    gates["passed"] = gates["G0_engineering"] and gates["G1_complete"] and gates["G2_reproducibility"]
    return {"gates": gates, "aware": aware, "blind": blind}


def load_swapped(run: Path, model: str, archive: Path, d, states: list[dict]) -> dict:
    """Swapped scores of the separate job, with their gates (no contrast is computed). ``states``: the rows of the swap
    states file. Only games whose every swap state is done are used; actions that name the swap object are left out."""
    done = {json.loads(x)["sid"] for f in glob.glob(str(run / f"done_{model}_*.jsonl")) for x in open(f) if x.strip()}
    states = [s for s in states if s["swap"]]  # the file also holds fill-only states without a swap object
    games: dict = {}
    for s in states:
        games.setdefault(s["game_id"], []).append(s["sid"])
    full = {g for g, ss in games.items() if all(x in done for x in ss)}
    swap = {s["sid"]: s["swap"] for s in states if s["game_id"] in full}
    arch = archived_map(archive, model, ("swapped",))
    m, diff, missing = {}, [], 0
    for f in sorted(glob.glob(str(run / f"scores_{model}_*.jsonl"))):
        for x in open(f):
            if not x.strip():
                continue
            r = json.loads(x)
            if r["prompt"] != "swapped" or r["sid"] not in swap:
                continue
            if r["L_raw"] is None:
                missing += 1
            elif r["natural"]:
                old = arch.get((r["sid"], r["action"]), {}).get("swapped")
                if old is not None:
                    diff.append(abs(old - r["L_raw"]))
                else:  # a single-candidate action at a reproducibility state: marked natural, with no archived value
                    m[(r["sid"], r["action"])] = float(r["L_raw"])
            else:
                m[(r["sid"], r["action"])] = float(r["L_raw"])
    x = np.array([m.get(k, arch.get(k, {}).get("swapped", np.nan) if k[0] in swap else np.nan) for k in d.keys], float)
    use = np.array([k[0] in swap and re.search(rf"\b{re.escape(swap[k[0]])}\b", k[1]) is None for k in d.keys])
    want = use & ~d.arch
    g0 = [json.loads(Path(f).read_text()).get("pass") for f in glob.glob(str(run / f"g0_{model}_*.json"))]
    cov = float(np.isfinite(x[want]).mean()) if want.any() else 0.0
    rep = {"n": len(diff), "median": float(np.median(diff)) if diff else None, "p95": float(np.quantile(diff, 0.95)) if diff else None}
    gates = {"G0_engineering": bool(g0) and all(g0), "games_finished": len(full), "games_total": len(games),
             "complete": len(full) == len(games), "missing_scores": missing, "coverage_new_actions": cov,
             "G1_enough": len(full) >= MIN_SWAP_GAMES and cov >= 0.99,
             "G2_reproducibility": bool(rep["n"] >= REPRO_MIN_SWAPPED * len(full) / len(games) and rep["median"] is not None
                                        and rep["median"] <= REPRO_MEDIAN and rep["p95"] <= REPRO_P95), "reproducibility": rep}
    gates["passed"] = gates["G0_engineering"] and gates["G1_enough"] and gates["G2_reproducibility"]
    return {"gates": gates, "swapped": x, "use": use}
