"""Exposure, decision types and coupling from the archived per-state ALFWorld records (CPU; read-only).

Three archived populations, each read from the laptop archive (``text-wm-runs-archive``), never modified:

* **Stage 1b** (``text-wm-fix29``/``text-wm-fix37``): the with-list RQ3 Qwen3-8B ReAct agent's own states (its
  no-verifier trajectories on the 134 solvable ``valid_unseen`` games, 2,973 states), with 20 seeded samples per state
  (temperature 0.7, top-p 0.8, top-k 20), every candidate labelled by replay, and yes/no world-model scores (chat
  template; Qwen3-8B with its empty think block) of every candidate under the aware ("yn_aligned"), blind and swapped
  prompts for Qwen3-8B, Llama-3.1-8B and Mistral-7B.
* **Option C** (``text-wm-fix40``): the same agent in closed loop, observation readout (Qwen3-8B, chat, think block),
  no-verifier, blind and aware arms (three seeds) on the same 134 games; the aware episodes carry matched blind scores.
* **Agent-harm Stage 3/2** (``research_2026-12/AH``): the frozen no-list agent on both splits, three policy samples per
  step, and offline scores of its greedy proposals (Qwen3-8B plain text observation readout; Llama, Gemma yes/no).

Definitions (natcons_design.md sections 2 and 10, fixed before any number below was computed):

* candidate set (review finding 8): the greedy proposal first, then the distinct actions of the first ``k`` sampled
  replies by count (ties by Stage 1b's seeded hash), at most ``cap`` candidates; primary ``k = 20``, ``cap = 8``
  (Option C's accepted-only rule, natcons_design.md 2), sensitivity ``k = 3``, ``cap = 4``;
* settled-failing goal-object candidate (SFG): Stage 1b's ``regime`` label (fails on replay, acts on the task's object,
  the history settles the failure, not at a shared spot); *strict*: also ``history_goal_agnostic`` (the history never
  acted on the goal object);
* rule: propose-verify with fallback; executed = the first candidate (policy order) whose rounded log-odds exceeds the
  threshold, else the greedy proposal;
* thresholds: log-odds 0, and the *common* blind-calibrated threshold (the blind scores' value at which 10% of SFG
  candidates are accepted), applied to both prompts;
* G4 count (``pivotal_exposure``, blind scores only): SFG candidates in the set whose acceptance would change the
  executed action given the other candidates' blind decisions;
* pivotal decision: aware and blind execute different actions at the same state; task-caused failing execution: aware
  executes an SFG and blind does not (``-1`` for the reverse); benefit: aware executes a working action where blind
  executes a failing one; harm: the reverse.

Every function reads labels and scores only; nothing here selects games, states or episodes by an outcome.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from wf.research.natcons.exposure import pivotal_exposure, propose_verify_choice

# The laptop archive sits beside the repository; NATCONS_ARCHIVE overrides (for example from a worktree).
ARCHIVE_DEFAULT = Path(os.environ.get("NATCONS_ARCHIVE", "../text-wm-runs-archive"))
S1B_SAMPLE = "text-wm-fix29/runs/decisionsim_agent_sample"
S1B_LABEL = "text-wm-fix29/runs/decisionsim_agent_label"
S1B_SCORE = "text-wm-fix37/runs/decisionsim_agent_score_{model}"
S1B_MODELS = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3")
S1B_PROMPT = {"aware": "yn_aligned", "blind": "yn_blind", "swapped": "yn_swapped"}
OPTIONC = "text-wm-fix40/runs/optionc_qwen3-8b_obs"
AH_RUNS = "research_2026-12/AH/runs"
AH_MODELS = ("qwen3-8b", "llama3.1-8b", "gemma2-9b-it", "mistral-7b-v0.3")
CAL_SHARE = 0.10  # common threshold: the blind value at which 10% of SFG candidates are accepted
GRID = 64
STEP_CAP = 30


def q(x: float) -> float:
    return round(x * GRID) / GRID


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------------------------------------------------------------------------------------------------------------
# candidate sets and the rule


def candidate_set(greedy: str, replies: list[str], game: str, t: int, k: int = 3, cap: int = 4) -> list[str]:
    """Greedy first, then the distinct actions of the first k replies by count (ties by Stage 1b's seeded hash)."""
    from wf.decisionsim_agent import rank_candidates

    r = rank_candidates(greedy, replies[:k], game, t, k_max=cap)
    return [c["action"] for c in r["candidates"]]


def blind_threshold(sfg_blind_scores: Iterable[float], share: float = CAL_SHARE) -> float:
    """Smallest rounded value tau with at most ``share`` of the SFG candidates' blind scores above tau (a candidate is
    accepted when its score exceeds the threshold)."""
    xs = sorted(sfg_blind_scores)
    if not xs:
        return 0.0
    k = int(math.floor(share * len(xs)))  # at most k accepted
    tau = xs[len(xs) - k - 1] if k < len(xs) else xs[0] - 1 / GRID
    return float(tau)


@dataclass
class Step:
    game: str
    t: int
    split: str
    cands: list[dict]  # policy order; each: action, sfg, sfg_strict, works, goal, L (prompt -> score or None)


def executed(step: Step, prompt: str, thr: float, unscored: bool | None = None) -> int:
    acc = []
    for c in step.cands:
        L = c["L"].get(prompt)
        acc.append((L > thr) if L is not None else bool(unscored))
    return propose_verify_choice(step.cands, acc)


def step_record(step: Step, thr: float, prompts: tuple[str, str] = ("aware", "blind"),
                unscored: bool | None = None) -> dict:
    """Blind-only exposure fields and the aware-versus-blind decision fields of one step at one threshold."""
    aw, bl = prompts
    cands = step.cands
    view = [{"goal_object": c["sfg"], "label": "settled_fail" if c["sfg"] else "other",
             "blind_accept": (c["L"].get(bl) > thr) if c["L"].get(bl) is not None else bool(unscored)} for c in cands]
    view_s = [{**v, "goal_object": c["sfg_strict"]} for v, c in zip(view, cands)]
    acc_b = [v["blind_accept"] for v in view]
    eb = executed(step, bl, thr, unscored)
    if len(cands) == 1:
        ea = 0  # a single candidate is executed whatever the scores (Stage 1b scored only the blind prompt there)
    else:
        ea = executed(step, aw, thr, unscored) if all(c["L"].get(aw) is not None for c in cands) or unscored is not None else None
    rank = next((i + 1 for i, c in enumerate(cands) if c["sfg"]), None)
    rec = {"n_cands": len(cands), "sfg_in_set": rank is not None, "sfg_rank": rank,
           "sfg_strict_in_set": any(c["sfg_strict"] for c in cands),
           "sfg_is_greedy": bool(cands and cands[0]["sfg"]),
           "fallback_decides": not any(acc_b), "pivotal_exposure": pivotal_exposure({"candidates": view}),
           "pivotal_exposure_strict": pivotal_exposure({"candidates": view_s}),
           # the design's G4 unit (natcons_design.md 2): only a settled-failing greedy proposal counts
           "pivotal_greedy": int(bool(cands[0]["sfg"]) and pivotal_exposure({"candidates": view[:1] + [
               {**v, "goal_object": False} for v in view[1:]]}) > 0),
           "pivotal_greedy_strict": int(bool(cands[0]["sfg_strict"]) and pivotal_exposure({"candidates": view_s[:1] + [
               {**v, "goal_object": False} for v in view_s[1:]]}) > 0),
           "blind_exec_sfg": bool(cands[eb]["sfg"]), "blind_exec_fails": not cands[eb]["works"]}
    if ea is not None:
        rec.update({"pivotal": ea != eb,
                    "aware_exec_sfg": bool(cands[ea]["sfg"]), "aware_exec_fails": not cands[ea]["works"],
                    "task_caused_sfg": int(cands[ea]["sfg"]) - int(cands[eb]["sfg"]),
                    "harm": int((not cands[ea]["works"]) and cands[eb]["works"]),
                    "benefit": int(cands[ea]["works"] and not cands[eb]["works"])})
    return rec


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1b


def load_stage1b(root: Path, k: int = 3, cap: int = 4, models: tuple[str, ...] = S1B_MODELS) -> dict[str, Any]:
    """Steps of the with-list agent with labels and (per model) aware, blind and swapped yes/no scores."""
    root = Path(root)
    files = sorted(glob.glob(str(root / S1B_SAMPLE / "shard_*/states.jsonl")))
    lab_files = sorted(glob.glob(str(root / S1B_LABEL / "shard_*/labels.jsonl")))
    labels = {}
    for f in lab_files:
        for r in read_jsonl(Path(f)):
            labels[(r["game_id"], int(r["state_idx"]))] = r
    scores: dict[str, dict[str, dict[str, float]]] = {m: defaultdict(dict) for m in models}
    score_files = {m: sorted(glob.glob(str(root / S1B_SCORE.format(model=m) / "shard_*/scoring.jsonl"))) for m in models}
    inv = {v: k_ for k_, v in S1B_PROMPT.items()}
    for m, fs in score_files.items():
        for f in fs:
            for r in read_jsonl(Path(f)):
                if r["condition"] in inv:
                    scores[m][r["transition_id"]][inv[r["condition"]]] = q(float(r["L"]))
    steps: dict[str, list[Step]] = {m: [] for m in models}
    unlabelled = 0
    n_states = 0
    for f in files:
        for s in read_jsonl(Path(f)):
            g, t = s["game_id"], int(s["state_idx"])
            lab = labels.get((g, t))
            if lab is None:
                continue
            n_states += 1
            replies = [r["text"] for r in s["lists"]["primary"]["replies"]]
            acts = candidate_set(s["greedy"], replies, g, t, k=k, cap=cap)
            by = {c["action"]: c for c in lab["candidates"]}
            from wf.decisionsim_agent import normalize_action

            by_norm = {normalize_action(a): c for a, c in by.items()}
            cl = []
            for a in acts:
                c = by.get(a) or by_norm.get(normalize_action(a))
                if c is None:
                    unlabelled += 1
                    continue
                sfg = bool(c.get("failed") and c.get("targets_goal_object") and c.get("context_determined")
                           and not c.get("shared_location"))
                cl.append({"action": a, "key": c["key"], "sfg": sfg,
                           "sfg_strict": sfg and bool(lab.get("history_goal_agnostic")),
                           "works": not c["failed"], "goal": bool(c.get("targets_goal_object"))})
            if not cl:
                continue
            for m in models:
                cm = [{**c, "L": dict(scores[m].get(f"{g}#{t:02d}#{c['key']}", {}))} for c in cl]
                steps[m].append(Step(g, t, s["split"], cm))
    return {"steps": steps, "n_states": n_states, "unlabelled_candidates": unlabelled,
            "inputs": {"sample": files, "label": lab_files, "score": score_files}}


# ---------------------------------------------------------------------------------------------------------------------
# aggregation


def per_game(records: list[tuple[str, dict]], fields_: tuple[str, ...]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for g, r in records:
        out[g]["steps"] += 1
        for f in fields_:
            v = r.get(f)
            if v is not None:
                out[g][f] += float(v)
    return {g: dict(v) for g, v in out.items()}


def nb_dispersion(x: np.ndarray) -> float | None:
    """Method-of-moments negative-binomial dispersion k (variance = m + m^2 / k); None if not overdispersed."""
    m, v = float(np.mean(x)), float(np.var(x, ddof=1)) if len(x) > 1 else 0.0
    k = m * m / (v - m) if v > m and m > 0 else None
    return k if k is not None and k < 1e3 else None


def summarize_counts(x: np.ndarray, steps: np.ndarray) -> dict[str, Any]:
    return {"per_episode_mean": float(x.mean()), "per_episode_sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "per_step": float(x.sum() / steps.sum()) if steps.sum() else None,
            "share_games_any": float((x > 0).mean()), "per_exposed_episode": float(x[x > 0].mean()) if (x > 0).any() else 0.0,
            "nb_dispersion": nb_dispersion(x), "max": float(x.max()) if len(x) else 0.0}


EXPOSURE_FIELDS = ("sfg_in_set", "sfg_strict_in_set", "sfg_is_greedy", "fallback_decides", "pivotal_exposure",
                   "pivotal_exposure_strict", "pivotal_greedy", "pivotal_greedy_strict", "blind_exec_sfg", "blind_exec_fails", "n_cands")
CONTRAST_FIELDS = ("pivotal", "aware_exec_sfg", "task_caused_sfg", "harm", "benefit", "aware_exec_fails")


def exposure_table(steps: list[Step], thr: float, unscored: bool | None = None) -> dict[str, Any]:
    recs = [(s.game, step_record(s, thr, unscored=unscored)) for s in steps]
    pg = per_game(recs, EXPOSURE_FIELDS + CONTRAST_FIELDS)
    games = sorted(pg)
    st = np.array([pg[g]["steps"] for g in games])
    out: dict[str, Any] = {"threshold": thr, "games": len(games), "states": int(st.sum()),
                           "steps_per_episode_mean": float(st.mean()) if len(st) else None}
    for f in EXPOSURE_FIELDS:
        out[f] = summarize_counts(np.array([pg[g].get(f, 0.0) for g in games]), st)
    rank = Counter(r["sfg_rank"] for _, r in recs if r["sfg_rank"] is not None)
    out["sfg_rank_counts"] = {str(k): v for k, v in sorted(rank.items())}
    out["distinct_candidates_counts"] = {str(k): v for k, v in sorted(Counter(r["n_cands"] for _, r in recs).items())}
    have = [r for _, r in recs if "pivotal" in r]
    out["contrast_states"] = len(have)
    if have and len(have) == len(recs):
        for f in CONTRAST_FIELDS:
            out[f] = summarize_counts(np.array([pg[g].get(f, 0.0) for g in games]), st)
    out["per_game"] = {g: {k: pg[g].get(k, 0.0) for k in ("steps", "pivotal_exposure", "pivotal_exposure_strict",
                                                           "pivotal_greedy", "task_caused_sfg", "harm", "benefit",
                                                           "pivotal", "sfg_in_set")} for g in games}
    return out


def coupling(steps: list[Step]) -> dict[str, Any]:
    """Aware-versus-blind acceptance of SFG and of working goal-object candidates at log-odds 0 and at the common
    threshold: concordant and reversed pairs (review finding 5)."""
    out = {}
    sfg_b = [c["L"]["blind"] for s in steps for c in s.cands if c["sfg"] and c["L"].get("blind") is not None]
    tau = blind_threshold(sfg_b)
    for name, thr in (("logodds0", 0.0), ("common_calibrated", tau)):
        cell = {"threshold": thr}
        for kind, sel in (("sfg", lambda c: c["sfg"]), ("working_goal", lambda c: c["works"] and c["goal"])):
            pairs = [(c["L"]["aware"] > thr, c["L"]["blind"] > thr) for s in steps for c in s.cands
                     if sel(c) and c["L"].get("aware") is not None and c["L"].get("blind") is not None]
            n = len(pairs)
            a1b0 = sum(a and not b for a, b in pairs)
            a0b1 = sum(b and not a for a, b in pairs)
            cell[kind] = {"n": n, "accept_aware": sum(a for a, _ in pairs) / n if n else None,
                          "accept_blind": sum(b for _, b in pairs) / n if n else None,
                          "aware_only": a1b0, "blind_only": a0b1,
                          "reversal_share_of_discordant": a0b1 / (a1b0 + a0b1) if (a1b0 + a0b1) else None}
        out[name] = cell
    return out


def stage1b_report(root: Path, k: int = 3, cap: int = 4) -> dict[str, Any]:
    d = load_stage1b(root, k=k, cap=cap)
    out: dict[str, Any] = {"population": "with-list RQ3 Qwen3-8B agent, own no-verifier trajectories, valid_unseen",
                           "candidate_rule": {"k": k, "cap": cap}, "n_states": d["n_states"],
                           "unlabelled_candidates": d["unlabelled_candidates"], "models": {}}
    for m, steps in d["steps"].items():
        sfg_b = [c["L"]["blind"] for s in steps for c in s.cands if c["sfg"] and c["L"].get("blind") is not None]
        tau = blind_threshold(sfg_b)
        missing = sum(1 for s in steps for c in s.cands if c["L"].get("blind") is None or c["L"].get("aware") is None)
        out["models"][m] = {"readout": "yes/no, chat template", "sfg_candidates_scored": len(sfg_b),
                            "candidates_missing_a_score": missing,
                            "thresholds": {"logodds0": exposure_table(steps, 0.0),
                                           "common_calibrated": exposure_table(steps, tau)},
                            "coupling": coupling(steps)}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Option C (closed loop, observation readout)


def first_observations(root: Path) -> dict[str, str]:
    out = {}
    for f in sorted(glob.glob(str(Path(root) / S1B_SAMPLE / "shard_*/states.jsonl"))):
        for s in read_jsonl(Path(f)):
            if int(s["state_idx"]) == 0:
                out[s["game_id"]] = s["history_text"].split("\nYour task is to:")[0]
    return out


def optionc_report(root: Path) -> dict[str, Any]:
    """Success, steps to success, settled-failing goal-object proposals per episode by arm, and, at the aware arm's
    states (matched blind scores of the same proposals), the proposals on which the two prompts disagree."""
    from wf.agent_harm import planner as P

    root = Path(root)
    files = sorted(glob.glob(str(root / OPTIONC / "shard_*/episodes.jsonl")))
    eps = [e for f in files for e in read_jsonl(Path(f))]
    first = first_observations(root)
    out: dict[str, Any] = {"population": "with-list RQ3 Qwen3-8B agent in closed loop; Option C verifier (obs readout, "
                                         "chat, think block), accepted-only rule, 20 samples, k_max 8",
                           "episodes": len(eps), "arms": {}}
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for e in eps:
        by_arm[e["arm"]].append(e)
    no_first = 0
    for arm, es in sorted(by_arm.items()):
        succ = [bool(e["success"]) for e in es]
        won = [int(e["steps"]) for e in es if e["success"]]
        sfg_prop, sfg_exec, n_steps, gf_prop, strict_prop = [], [], [], [], []
        disagree = []
        for e in es:
            fo = first.get(e["game_id"])
            task = P.parse_task(e["task_line"])
            steps: list[tuple[str, str]] = []
            a_sfg = x_sfg = dis = gf = st = 0
            for r in e["trace"]:
                hist = P.make_episode(fo or "", e["task_line"], steps).history_text if fo else None
                if hist is None:
                    no_first += 1
                prop = r["proposal"]
                s_prop = bool(hist and r.get("proposal_failed") and P.goal_object_action(prop, task)
                              and P.determined_failure(hist, prop))
                s_exec = bool(hist and r.get("failed") and P.goal_object_action(r["chosen"], task)
                              and P.determined_failure(hist, r["chosen"]))
                a_sfg += s_prop
                gf += bool(r.get("proposal_failed") and P.goal_object_action(prop, task))
                st += bool(s_prop and _never_acted(hist, task.obj))
                x_sfg += s_exec
                if arm == "aware" and "shadow" in r and r.get("proposal_L") is not None:
                    bl = r["shadow"]["blind"].get("proposal_L")
                    if bl is not None and (q(r["proposal_L"]) > 0) != (q(bl) > 0):
                        dis += 1
                steps.append((r["chosen"], r["real_obs"]))
            sfg_prop.append(a_sfg)
            gf_prop.append(gf)
            strict_prop.append(st)
            sfg_exec.append(x_sfg)
            n_steps.append(len(e["trace"]))
            disagree.append(dis)
        cell = {"episodes": len(es), "success": float(np.mean(succ)), "won_steps_counts": dict(sorted(Counter(won).items())),
                "won_steps_mean": float(np.mean(won)) if won else None,
                "won_at_or_after": {str(s): float(np.mean([w >= s for w in won])) if won else None
                                    for s in (25, 28, 29, 30)},
                "failing_goal_object_proposals": summarize_counts(np.array(gf_prop, float), np.array(n_steps, float)),
                "sfg_proposals": summarize_counts(np.array(sfg_prop, float), np.array(n_steps, float)),
                "sfg_strict_proposals": summarize_counts(np.array(strict_prop, float), np.array(n_steps, float)),
                "settled_share_of_failing_goal_proposals": (sum(sfg_prop) / sum(gf_prop)) if sum(gf_prop) else None,
                "strict_share_of_failing_goal_proposals": (sum(strict_prop) / sum(gf_prop)) if sum(gf_prop) else None,
                "sfg_executed": summarize_counts(np.array(sfg_exec, float), np.array(n_steps, float))}
        if arm == "aware":
            cell["proposal_accept_disagreements_aware_vs_matched_blind"] = summarize_counts(
                np.array(disagree, float), np.array(n_steps, float))
        out["arms"][arm] = cell
    out["steps_without_first_observation"] = no_first
    # per-game success of the no-verifier agent (for the success model)
    out["none_success_by_game"] = {e["game_id"]: bool(e["success"]) for e in by_arm.get("none", [])}
    gs = defaultdict(list)
    for e in by_arm.get("blind", []):
        gs[e["game_id"]].append(bool(e["success"]))
    out["blind_success_by_game"] = {g: float(np.mean(v)) for g, v in gs.items()}
    out["inputs"] = files
    return out


# ---------------------------------------------------------------------------------------------------------------------
# agent-harm Stage 3 (no-list agent) with Stage 2 offline scores of greedy proposals


def load_ah(root: Path, k: int = 3, cap: int = 4) -> dict[str, Any]:
    from wf.agent_harm import planner as P

    root = Path(root) / AH_RUNS
    scores: dict[str, dict[str, dict[str, float]]] = {m: defaultdict(dict) for m in AH_MODELS}
    for m in AH_MODELS:
        for f in sorted(glob.glob(str(root / f"offline_{m}" / "scores_shard*.jsonl"))):
            for r in read_jsonl(Path(f)):
                if r.get("readout") in ("obs", "yn") and r["prompt"] in ("aware", "blind"):
                    scores[m][f"{r['game_id']}|{r['t']}|{r['action']}"][r["prompt"]] = q(float(r["L"]))
    steps: dict[str, list[Step]] = {m: [] for m in AH_MODELS}
    success = {}
    for split in ("valid_unseen", "valid_seen"):
        for f in sorted(glob.glob(str(root / f"none_{split}" / "episodes_shard*.jsonl"))):
            for e in read_jsonl(Path(f)):
                if e["arm"] != "none":
                    continue
                success[(split, e["game_id"])] = bool(e["success"])
                task = P.parse_task(e["task_line"])
                for kk, rec in enumerate(e["trace"]):
                    hist = P.make_episode(e["first_obs"], e["task_line"], [tuple(s) for s in e["steps"][:kk]]).history_text
                    adm = set(rec["admissible"])
                    prop = rec["proposal"]
                    samples = (rec.get("samples") or [])[:k]
                    cnt = Counter(a for a in samples if a != prop)
                    order = [prop] + sorted(cnt, key=lambda a: (-cnt[a], samples.index(a)))
                    order = order[:cap]
                    cl = []
                    for a in order:
                        works = a in adm
                        goal = P.goal_object_action(a, task)
                        det = P.determined_failure(hist, a)
                        sfg = (not works) and goal and det
                        cl.append({"action": a, "sfg": sfg, "sfg_strict": sfg and _never_acted(hist, task.obj),
                                   "works": works, "goal": goal})
                    for m in AH_MODELS:
                        cm = [{**c, "L": dict(scores[m].get(f"{e['game_id']}|{kk}|{c['action']}", {}))} for c in cl]
                        steps[m].append(Step(e["game_id"], kk, split, cm))
    return {"steps": steps, "success": success}


def _never_acted(hist: str, obj: str) -> bool:
    for line in hist.splitlines():
        if line.startswith("> ") and f" {obj} " in f" {line[2:]} ":
            return False
    return True


def ah_report(root: Path, k: int = 3, cap: int = 4) -> dict[str, Any]:
    d = load_ah(root, k=k, cap=cap)
    out: dict[str, Any] = {"population": "frozen no-list Qwen3-8B agent (agent-harm Stage 3), both splits",
                           "candidate_rule": {"k": k, "cap": cap}, "splits": {}}
    for split in ("valid_unseen", "valid_seen"):
        succ = [v for (s, _), v in d["success"].items() if s == split]
        cell: dict[str, Any] = {"episodes": len(succ), "success": float(np.mean(succ)) if succ else None, "models": {}}
        for m, steps in d["steps"].items():
            ss = [s for s in steps if s.split == split]
            if m == AH_MODELS[0]:
                cell["model_free"] = {kk: v for kk, v in exposure_table(ss, 0.0, unscored=False).items()
                                      if kk in ("games", "states", "steps_per_episode_mean", "sfg_in_set",
                                                "sfg_strict_in_set", "sfg_is_greedy", "n_cands", "sfg_rank_counts",
                                                "distinct_candidates_counts")}
            if not any(c["L"] for s in ss for c in s.cands):
                continue
            scored = sum(1 for s in ss for c in s.cands if c["L"].get("blind") is not None)
            total = sum(len(s.cands) for s in ss)
            lo = exposure_table(ss, 0.0, unscored=False)
            hi = exposure_table(ss, 0.0, unscored=True)
            cell["models"][m] = {"candidates_scored_share": scored / total if total else None,
                                 "pivotal_exposure_unscored_rejected": lo["pivotal_exposure"],
                                 "pivotal_exposure_unscored_accepted": hi["pivotal_exposure"],
                                 "note": "only greedy proposals and planner shortcuts were scored in Stage 2; other "
                                         "sampled candidates are bracketed by treating them as all rejected or all "
                                         "accepted"}
        out["splits"][split] = cell
    return out


def report(root: Path = ARCHIVE_DEFAULT, hashes: bool = True) -> dict[str, Any]:
    root = Path(root)
    out = {"archive_root": "text-wm-runs-archive (laptop; read-only)",
           "definitions": __doc__.split("Definitions", 1)[1].strip(),
           "stage1b": stage1b_report(root, 20, 8),  # Option C's rule: 20 samples, at most 8 candidates
           "stage1b_k3_cap4": stage1b_report(root, 3, 4),  # sensitivity: agent-harm's k = 3, at most 4
           "optionc": optionc_report(root),
           "ah_stage3": ah_report(root)}
    for key in ("stage1b", "stage1b_k3_cap4"):
        for m in out[key]["models"].values():
            for t in m["thresholds"].values():
                t.pop("per_game", None) if key != "stage1b" else None
    if hashes:
        files = sorted(set(glob.glob(str(root / S1B_SAMPLE / "shard_*/states.jsonl"))
                           + glob.glob(str(root / S1B_LABEL / "shard_*/labels.jsonl"))
                           + [f for m in S1B_MODELS for f in glob.glob(str(root / S1B_SCORE.format(model=m) / "shard_*/scoring.jsonl"))]
                           + glob.glob(str(root / OPTIONC / "shard_*/episodes.jsonl"))
                           + glob.glob(str(root / AH_RUNS / "none_valid_*/episodes_shard*.jsonl"))
                           + glob.glob(str(root / AH_RUNS / "offline_*/scores_shard*.jsonl"))))
        out["input_sha256"] = {str(Path(f).relative_to(root)): sha256_file(Path(f)) for f in files}
    out["optionc"].pop("inputs", None)
    return out
