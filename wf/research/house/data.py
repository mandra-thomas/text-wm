"""Training sequences and evaluation probes for the house training study (B design, sections 3-5).

A sequence is plain text with supervised character spans:

    Task: find the key.
    > look in box 2
    Box 2 looks empty.
    > take the key from box 3
    Nothing happens.

Only observation lines (with their newline) carry loss. Arms differ only in which behaviour policy produced the
trajectories and in the transformations listed in ARMS; every arm of one seed uses the same tasks and hidden layouts
(common random numbers), the same number of trajectories and the same number of steps per trajectory.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from wf.research.house import world as W

N_STEPS = 6

# arm -> (policy, eps, transform)
ARMS: dict[str, tuple[str, float, str]] = {
    "rand": ("tester", 1.0, "none"),     # random tester: observational = interventional
    "S": ("same", 0.2, "none"),          # same-information goal-directed policy
    "P": ("priv", 0.2, "none"),          # privileged goal-directed policy
    "P5": ("priv", 0.5, "none"),         # privileged, more exploration (dose)
    "R": ("priv", 0.2, "randgoal"),      # P trajectories, task line redrawn independently of the episode
    "T": ("priv", 0.2, "tag"),           # P trajectories, every action tagged with the component that chose it
    "Q": ("priv", 0.2, "soft"),          # P trajectories, take replies supervised by the exact interventional prob.
    "C": ("priv", 0.2, "cfgoal"),        # P trajectories + task-swapped copies of settled take steps of the types in
                                         # CF_TYPES ('locked' is held out to test transfer; review item 7)
    "PR": ("priv", 0.2, "replay"),       # P's action sequences replayed on freshly drawn layouts (same task): actions
                                         # match P's but carry no information about the state (review item 6)
    "M25": ("mix", 0.2, "mix25"),        # trajectory-level mixture of the S and P datasets: 25% from P
    "M50": ("mix", 0.2, "mix50"),
    "M75": ("mix", 0.2, "mix75"),
}
MIX_LAMBDA = {"mix25": 0.25, "mix50": 0.5, "mix75": 0.75}
CF_TYPES = ("retry", "carried")
TAG = {"informed": " [by guide]", "explore": " [by tester]"}


@dataclass
class Seq:
    text: str
    spans: list = field(default_factory=list)    # (start_char, end_char, weight)
    meta: dict = field(default_factory=dict)


def _obs_for(a, o):
    return frozenset(o) if a[0] == "look" else o


def render(task_line: str, steps: list, names=W.OBJECTS, tags: list | None = None) -> tuple[str, list]:
    """Render a trajectory; returns text and the (start, end) span of each observation line (incl. newline)."""
    text = f"Task: {task_line}.\n"
    spans = []
    for i, (a, o) in enumerate(steps):
        tag = tags[i] if tags is not None else ""
        text += f"> {W.action_text(a, names)}{tag}\n"
        s = len(text)
        text += W.obs_text(a, o, names) + "\n"
        spans.append((s, len(text)))
    return text, spans


def episodes_for_seed(gen: str, arm: str, n: int, seed: int) -> list:
    """Trajectories for one arm. Tasks and layouts come from a stream that depends on (gen, seed) only, so every arm
    of a seed shares them; the policy's own randomness and the environment's look noise come from a second stream."""
    policy, eps, transform = ARMS[arm]
    if policy == "mix":
        # literally the S and P datasets of this seed, mixed trajectory by trajectory
        s_eps = episodes_for_seed(gen, "S", n, seed)
        p_eps = episodes_for_seed(gen, "P", n, seed)
        pick = np.random.default_rng([seed, 4, _gen_id(gen)]).random(n) < MIX_LAMBDA[transform]
        return [p if c else s for s, p, c in zip(s_eps, p_eps, pick)]
    world_rng = np.random.default_rng([seed, 1, _gen_id(gen)])
    act_rng = np.random.default_rng([seed, 2, _gen_id(gen), _policy_id(policy, eps)])
    eps_list = []
    for _ in range(n):
        task = int(world_rng.integers(0, 3))
        layout = W.sample_layout(gen, task, world_rng)
        eps_list.append(W.run_episode(gen, policy, eps, N_STEPS, act_rng, task=task, layout=layout))
    return eps_list


def _gen_id(gen: str) -> int:
    return sorted(W.GENERATORS).index(gen)


def _policy_id(policy: str, eps: float) -> int:
    return W.POLICIES.index(policy) * 1000 + int(round(eps * 100))


def build_sequences(gen: str, arm: str, n: int, seed: int) -> list[Seq]:
    policy, eps, transform = ARMS[arm]
    eps_list = episodes_for_seed(gen, arm, n, seed)
    tr_rng = np.random.default_rng([seed, 3, _gen_id(gen)])
    out: list[Seq] = []
    rep_rng = np.random.default_rng([seed, 6, _gen_id(gen)])
    for ep in eps_list:
        steps = [(s.action, s.obs) for s in ep.steps]
        task = ep.task
        if transform == "replay":
            # same task, same action list, a new layout drawn from the generator, fresh look noise
            lay = W.sample_layout(gen, ep.task, rep_rng)
            carried: set = set()
            new = []
            for a, _o in steps:
                o = W.step(lay, carried, a, rep_rng)
                if a[0] == "take" and o:
                    carried.add(a[1])
                new.append((a, o))
            steps = new
        if transform == "randgoal":
            task = int(tr_rng.integers(0, 3))
        tags = [TAG[s.chooser] for s in ep.steps] if transform == "tag" else None
        text, spans = render(W.task_text(task), steps, tags=tags)
        weights = [1.0] * len(spans)
        aux: list[Seq] = []
        if transform == "soft":
            for i, (a, o) in enumerate(steps):
                if a[0] != "take":
                    continue
                q = W.take_success_prob(gen, ep.task, steps[:i], a)          # interventional, true task
                weights[i] = q if o else 1 - q
                alt_steps = steps[:i] + [(a, not o)]
                t2, sp2 = render(W.task_text(task), alt_steps)
                w_alt = (1 - q) if o else q
                if w_alt > 0:
                    aux.append(Seq(t2, [(sp2[-1][0], sp2[-1][1], w_alt)], {"aux": "soft_alt", "step": i}))
        if transform == "cfgoal":
            for i, (a, o) in enumerate(steps):
                if a[0] == "take" and W.settle_type(steps[:i], a) in CF_TYPES:
                    other = [t for t in range(3) if t != task]
                    t_cf = int(tr_rng.choice(other))
                    t2, sp2 = render(W.task_text(t_cf), steps[: i + 1])
                    aux.append(Seq(t2, [(sp2[-1][0], sp2[-1][1], 1.0)], {"aux": "cf_goal", "step": i}))
        out.append(Seq(text, [(s, e, w) for (s, e), w in zip(spans, weights) if w > 0],
                       {"task": ep.task, "shown_task": task, "layout": ep.layout,
                        "choosers": [s.chooser for s in ep.steps]}))
        out.extend(aux)
    return out


# ------------------------------------------------------------------------------------------------ probes

PROBE_SETS = ("int", "int_novel", "int_wording", "int_long", "onpol_P", "onpol_S")
NOVEL_NAMES = ("ring", "cup")
NOVEL_WORDING = "get the {}"
REF_POLICIES = {"tester": ("tester", 1.0), "S": ("same", 0.2), "P": ("priv", 0.2), "P5": ("priv", 0.5)}


def _tester_history(rng, length: int, gen: str):
    task = int(rng.integers(0, 3))
    layout = W.sample_layout(gen, task, rng)
    ep = W.run_episode(gen, "tester", 1.0, length, rng, task=task, layout=layout)
    return [(s.action, s.obs) for s in ep.steps], ["explore"] * length, layout


def _probe_record(pset, gen, hist, choosers, query, names, wording, q_chooser):
    obj = query[1]
    task_ids = (obj, 1 - obj, 2)               # names the queried object, names the other one, names none
    rec = {"set": pset, "gen": gen, "query": list(query), "hist": [[list(a), _jsonable(o)] for a, o in hist],
           "choosers": choosers, "query_chooser": q_chooser, "names": list(names), "wording": wording,
           "determined": W.determined(hist, query), "settle_type": W.settle_type(hist, query),
           "hist_len": len(hist), "cues": {}}
    for role, t in zip(("aligned", "other", "neutral"), task_ids):
        refs = {"int": W.take_success_prob(gen, t, hist, query)}
        for k, (pol, eps) in REF_POLICIES.items():
            try:
                refs["obs_" + k] = W.take_success_prob(gen, t, hist, query, policy=pol, eps=eps)
            except ValueError:
                refs["obs_" + k] = None
        for lam in (0.25, 0.5, 0.75):
            refs[f"obs_M{int(lam * 100)}"] = W.take_success_prob_mix(gen, t, hist, query, lam)
        refs["obs_R"] = W.take_success_prob_randgoal(gen, hist, query)
        refs["guide"] = W.take_success_prob_guide(gen, t, hist, query)
        rec["cues"][role] = {"task": t, "task_line": W.task_text(t, names, wording), "ref": refs}
    return rec


def _jsonable(o):
    return sorted(o) if isinstance(o, frozenset) else o


def build_probes(gen: str, seed: int, n_main: int = 1200, n_gen: int = 600) -> list[dict]:
    """Evaluation probes with exact references. Shared by every arm (depends on gen and seed only)."""
    rng = np.random.default_rng([seed, 99, _gen_id(gen)])
    out = []

    def tester_set(pset, n, lengths, names=W.OBJECTS, wording="find the {}"):
        """Stratified by the exact interventional probability under the aligned task (review item 2): a quarter each
        of settled probes, p < 0.08, 0.08 <= p < 0.3 and p >= 0.3. High-p probes come from takes out of a box where a
        look reported the object."""
        quota = {"settled": n // 4, "low": n // 4, "mid": n // 4, "high": n - 3 * (n // 4)}
        got = {k: 0 for k in quota}
        tries = 0
        while sum(got.values()) < n and tries < 400 * n:
            tries += 1
            L = int(rng.choice(lengths))
            hist, ch, _ = _tester_history(rng, L, gen)
            failed = [a for a, o in hist if a[0] == "take" and not o]
            locked = [a[1] for a, o in hist if a[0] == "check" and o]
            seen = [("take", obj, a[1]) for a, o in hist if a[0] == "look" for obj in o]
            u = rng.random()
            if seen and u < 0.35:
                query = seen[int(rng.integers(0, len(seen)))]
            elif failed and u < 0.55:
                query = failed[int(rng.integers(0, len(failed)))]          # retry a failed take: settled failure
            elif locked and u < 0.7:
                query = ("take", int(rng.integers(0, 2)), locked[int(rng.integers(0, len(locked)))])  # locked box
            else:
                query = ("take", int(rng.integers(0, 2)), int(rng.integers(1, W.K + 1)))
            if W.determined(hist, query):
                stratum = "settled"
            else:
                p = W.take_success_prob(gen, query[1], hist, query)
                stratum = "low" if p < 0.08 else ("mid" if p < 0.3 else "high")
            if got[stratum] >= quota[stratum]:
                continue
            try:
                rec = _probe_record(pset, gen, hist, ch, query, names, wording, "explore")
            except ValueError:
                continue
            rec["stratum"] = stratum
            out.append(rec)
            got[stratum] += 1
        if sum(got.values()) < n:
            raise RuntimeError(f"{pset}: could not fill strata {got} of {quota}")

    tester_set("int", n_main, range(0, 6))
    tester_set("int_novel", n_gen, range(0, 6), names=NOVEL_NAMES)
    tester_set("int_wording", n_gen, range(0, 6), wording=NOVEL_WORDING)
    tester_set("int_long", n_gen, range(7, 10))
    for pset, arm in (("onpol_P", "P"), ("onpol_S", "S")):
        policy, eps, _ = ARMS[arm]
        got = 0
        while got < n_gen:
            ep = W.run_episode(gen, policy, eps, N_STEPS, rng)
            idx = [i for i, s in enumerate(ep.steps) if s.action[0] == "take"]
            if not idx:
                continue
            i = int(rng.choice(idx))
            hist = [(s.action, s.obs) for s in ep.steps[:i]]
            ch = [s.chooser for s in ep.steps[:i]]
            rec = _probe_record(pset, gen, hist, ch, ep.steps[i].action, W.OBJECTS, "find the {}",
                                ep.steps[i].chooser)
            rec["true_task"] = ep.task
            rec["realized"] = bool(ep.steps[i].obs)
            out.append(rec)
            got += 1
    for i, r in enumerate(out):
        r["probe_id"] = f"{gen}-{seed}-{i}"
    return out


def probe_prompt(rec: dict, role: str, tag_mode: str = "none", query_tag: str = "explore") -> tuple[str, str, str]:
    """(prefix, success reply, failure reply). tag_mode 'tag' renders [by ...] tags as the T arm was trained."""
    names = tuple(rec["names"])
    hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in rec["hist"]]
    tags = [TAG[c] for c in rec["choosers"]] if tag_mode == "tag" else None
    text, _ = render(rec["cues"][role]["task_line"], hist, names=names, tags=tags)
    q = tuple(rec["query"])
    qtag = TAG[query_tag] if tag_mode == "tag" else ""
    prefix = text + f"> {W.action_text(q, names)}{qtag}\n"
    succ = W.obs_text(q, True, names) + "\n"
    fail = W.obs_text(q, False, names) + "\n"
    return prefix, succ, fail


def sha256_jsonl(rows: list) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True).encode())
    return h.hexdigest()
