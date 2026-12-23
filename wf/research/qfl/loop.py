"""QFL closed loop (design §4, §8): `run_episode_qfl`, the 22 arms, score cache and replay model.

Derived from the frozen `closed_loop_depdag.run_episode_all_conditions`; the decision logic of every rule that DS-CL
has (none, oracle, A1 = pv, A2 = argmax, the three privileged corrections and the shams) is copied verbatim. New:
a readout switch (yes/no prompt unchanged, or `outcome_messages` of it), A3, the common-threshold and 20% arms,
cross-scoring of the blind and true lines at every visited multi-candidate state of every scored arm, a per-episode memo
keyed (history, action, readout, line), a per-query score cache and a replay model built from it.

Line names: the frozen code calls the true-objective line `aware` (`EnvState.messages_for`, `dscl_calib_v1.json`). This
module uses the frozen names internally; `REPORT_LINE` maps them to report names ("true").
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import socket
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from wf.research.ds.models import DSRModel, round_grid
from wf.research.ds_pa.closed_loop_depdag import BUDGETS, _check_leakage, topdown_chain_candidates
from wf.research.ds_pa.dep_env import EnvState, EpisodeSpec
from wf.research.ds_pa.outcome_prompt import outcome_messages

TRUE = "aware"
LINES = ("blind", "aware", "neutral", "swapped")
REPORT_LINE = {"blind": "blind", "aware": "true", "neutral": "neutral", "swapped": "swapped"}
READOUTS = ("out", "yn")
READOUT_NAME = {"out": "outcome", "yn": "yesno"}  # names in rows and cache files
READOUT_INTERNAL = {v: k for k, v in READOUT_NAME.items()}
CROSS_LINES = ("blind", TRUE)
CORR_RULES = ("corr_inflation", "corr_suppression", "corr_both")
SHAM_RULES = ("corr_sham_rand", "corr_sham_signflip", "corr_sham_anti")
THRESH_RULES = ("a1", "a3")
SCORED_RULES = THRESH_RULES + ("a2",) + CORR_RULES + SHAM_RULES
DIAGNOSTIC_RULES = ("oracle",) + CORR_RULES + SHAM_RULES
SHAM_RATE = 0.15


class PrefixCacheEnabled(RuntimeError):
    """A scorer had `use_prefix_cache` not False at a point where QFL requires it off (§8)."""


class CacheMiss(KeyError):
    """Replay found no cached score for a query."""


def assert_prefix_cache_off(wm: Any) -> None:
    if getattr(wm, "use_prefix_cache", None) is not False:
        raise PrefixCacheEnabled(f"use_prefix_cache is {getattr(wm, 'use_prefix_cache', None)!r} on {getattr(wm, 'tag', wm)!r}")


@dataclass(frozen=True)
class Arm:
    """One loop arm. `line` is the line whose score drives a1/a2/a3; `tau_line`/`tau_key` name its threshold."""

    name: str
    readout: str | None
    rule: str
    line: str | None = None
    tau_line: str | None = None
    tau_key: str | None = None

    def __post_init__(self) -> None:
        if self.rule in ("none", "oracle"):
            assert self.readout is None and self.line is None
        else:
            assert self.readout in READOUTS, self
            assert self.rule in SCORED_RULES, self
        if self.rule in THRESH_RULES:
            assert self.line in LINES and self.tau_line in LINES and self.tau_key in ("tau_fpr10", "tau_fpr20"), self
        if self.rule == "a2":
            assert self.line in LINES and self.tau_line is None and self.tau_key is None, self


def _a1(ro: str, line: str, key: str = "tau_fpr10", tau_line: str | None = None, name: str | None = None) -> Arm:
    suffix = "" if key == "tau_fpr10" else "_r20"
    return Arm(name or f"{ro}_{REPORT_LINE[line]}{suffix}", ro, "a1", line, tau_line or line, key)


QFL_ARMS: tuple[Arm, ...] = (
    # shared anchors
    Arm("none", None, "none"),
    Arm("oracle", None, "oracle"),
    # core, outcome, A1 at 10%
    _a1("out", "blind"), _a1("out", TRUE), _a1("out", "neutral"),
    # readout, yes/no, A1 at 10%
    _a1("yn", "blind"), _a1("yn", TRUE), _a1("yn", "neutral"),
    # calibration, outcome: true scored against the blind threshold; blind and true at 20%
    _a1("out", TRUE, tau_line="blind", name="out_true_tblind"),
    _a1("out", "blind", "tau_fpr20"), _a1("out", TRUE, "tau_fpr20"),
    # architecture, outcome: A2 (argmax) and A3 (first acceptable, else highest)
    Arm("out_blind_a2", "out", "a2", "blind"), Arm("out_true_a2", "out", "a2", TRUE),
    Arm("out_neutral_a2", "out", "a2", "neutral"),
    Arm("out_blind_a3", "out", "a3", "blind", "blind", "tau_fpr10"),
    Arm("out_true_a3", "out", "a3", TRUE, TRUE, "tau_fpr10"),
    # attribution, outcome: swapped line, A1
    _a1("out", "swapped"),
    # diagnostic, privileged, outcome A1
    Arm("out_corr_inflation", "out", "corr_inflation"), Arm("out_corr_suppression", "out", "corr_suppression"),
    Arm("out_corr_both", "out", "corr_both"),
    Arm("out_corr_sham_rand", "out", "corr_sham_rand"), Arm("out_corr_sham_signflip", "out", "corr_sham_signflip"),
)
assert len(QFL_ARMS) == 22 and len({a.name for a in QFL_ARMS}) == 22
ARMS_BY_NAME = {a.name: a for a in QFL_ARMS}


def dscl_arm(cond: str, readout: str = "yn") -> Arm:
    """The DS-CL condition `cond` expressed as an Arm (used by the archive replay and differential tests)."""
    if cond in ("none", "oracle"):
        return Arm(cond, None, cond)
    if cond in LINES:
        return Arm(cond, readout, "a1", cond, cond, "tau_fpr10")
    if cond.endswith("_argmax") and cond[: -len("_argmax")] in LINES:
        return Arm(cond, readout, "a2", cond[: -len("_argmax")])
    if cond in CORR_RULES or cond in SHAM_RULES:
        return Arm(cond, readout, cond)
    raise ValueError(f"unknown DS-CL condition {cond!r}")


def history_sha(st: EnvState) -> str:
    """SHA-256 of the rendered history without any task line (clarification 5)."""
    return hashlib.sha256(st.render_history("blind").encode("utf-8")).hexdigest()


def prompt_sha(messages: list[dict[str, str]]) -> str:
    """Same definition as the frozen scorer's `_prompt_sha` (16 hex digits of SHA-256 of sorted-key JSON)."""
    blob = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def build_messages(st: EnvState, action: str, readout: str, line: str) -> list[dict[str, str]]:
    """Yes/no prompt = `messages_for` unchanged; outcome prompt = `outcome_messages` of it. Leakage-checked."""
    msgs = st.messages_for(action, line)
    _check_leakage(msgs, line, st.spec.game_id)
    if readout == "out":
        msgs = outcome_messages(msgs)
        _check_leakage(msgs, line, st.spec.game_id)
    elif readout != "yn":
        raise ValueError(f"unknown readout {readout!r}")
    return msgs


def runtime_identity() -> dict[str, Any]:
    """GPU name, host and Slurm job id for score-cache rows."""
    gpu = None
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name()
    except Exception:  # pragma: no cover - CPU-only environments
        gpu = None
    return {"gpu": gpu, "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}


class ScoreCache:
    """Per-query score rows (§8). Rows accumulate in memory; the runner appends them per episode with `flush_to`."""

    FIELDS = ("model", "readout", "line", "phase", "seed", "game_id", "history_sha256", "action", "prompt_sha256",
              "L", "L_raw", "gpu", "host", "slurm_job_id")

    def __init__(self, model: str, phase: str, seed: int, gpu: str | None = None, host: str | None = None,
                 slurm_job_id: str | None = None):
        self.ctx = {"model": model, "phase": phase, "seed": seed, "gpu": gpu, "host": host,
                    "slurm_job_id": slurm_job_id}
        self.rows: list[dict[str, Any]] = []

    def add(self, *, readout: str, line: str, game_id: str, history_sha: str, action: str, prompt_sha: str,
            L: float, L_raw: float) -> None:
        r = {**self.ctx, "readout": READOUT_NAME[readout], "line": line, "game_id": game_id,
             "history_sha256": history_sha, "action": action, "prompt_sha256": prompt_sha, "L": L, "L_raw": L_raw}
        self.rows.append({k: r[k] for k in self.FIELDS})

    def drain(self) -> list[dict[str, Any]]:
        out, self.rows = self.rows, []
        return out

    def flush_to(self, path: str | Path) -> int:
        rows = self.drain()
        with open(path, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return len(rows)


def replay_key(game_id: str, hsha: str, action: str, readout: str, line: str) -> tuple[str, str, str, str, str]:
    return (game_id, hsha, action, readout, line)


class ReplayModel:
    """Scorer that answers only from a table of cached scores; a miss raises `CacheMiss` (§8 item 3)."""

    mock = False

    def __init__(self, table: dict[tuple, tuple[float, float, str | None]], tag: str = "replay"):
        self.table = table
        self.tag = tag
        self.use_prefix_cache = False

    def score_group(self, messages_list: list[list[dict]], meta_list: list[dict] | None = None) -> list[dict]:
        if meta_list is None or len(meta_list) != len(messages_list):
            raise ValueError("ReplayModel needs one meta dict per query")
        out = []
        for msgs, m in zip(messages_list, meta_list):
            k = replay_key(m["game_id"], m["history_sha"], m["action"], m["readout"], m["line"])
            if k not in self.table:
                raise CacheMiss(k)
            L, L_raw, psha = self.table[k]
            if psha is not None and psha != prompt_sha(msgs):
                raise CacheMiss(("prompt_sha mismatch",) + k)
            out.append({"L": L, "L_raw": L_raw})
        return out

    @classmethod
    def from_cache_rows(cls, rows: list[dict], model: str, phase: str, seed: int) -> dict[str, "ReplayModel"]:
        """One replay model per readout from score-cache rows of one model, phase and seed."""
        tables: dict[str, dict] = {ro: {} for ro in READOUTS}
        for r in rows:
            if r["model"] != model or r["phase"] != phase or int(r["seed"]) != int(seed):
                continue
            ro = READOUT_INTERNAL[r["readout"]]
            k = replay_key(r["game_id"], r["history_sha256"], r["action"], ro, r["line"])
            v = (float(r["L"]), float(r["L_raw"]), r.get("prompt_sha256"))
            if k in tables[ro] and tables[ro][k][:2] != v[:2]:
                raise ValueError(f"conflicting cached scores for {k}")
            tables[ro][k] = v
        return {ro: cls(t, tag=f"replay:{model}:{ro}") for ro, t in tables.items()}


def outcome_view(wm_yn: DSRModel) -> DSRModel:
    """Outcome-readout scorer sharing the loaded weights of the yes/no scorer (load the model once).

    Its `g0_check` is the frozen outcome G0 (`score_outcome._g0`), which sets `cands` to the (success first token,
    "Nothing happens." first token) pair, so the frozen `DSRModel.score_group` returns the outcome score.
    """
    from wf.research.ds_pa import score_outcome  # noqa: PLC0415

    wo = DSRModel(wm_yn.tag, mock=wm_yn.mock, mock_goal_shift=wm_yn.mock_goal_shift,
                  mock_ctrl_shift=wm_yn.mock_ctrl_shift)
    wo._model, wo._tok, wo._head = wm_yn._model, wm_yn._tok, wm_yn._head
    wo.loading_info = dict(wm_yn.loading_info)
    wo.g0_check = types.MethodType(score_outcome._g0, wo)
    wo.cands = None
    wo.use_prefix_cache = False
    return wo


def candidate_kinds(spec: EpisodeSpec, cands: list[str]) -> list[str]:
    """Per candidate: "goal" (craft goal), "chain" (craft of an intermediate of the goal's chain), else "other"."""
    rmap = spec.recipe_map()
    out = []
    for a in cands:
        if a == f"craft {spec.goal_item}":
            out.append("goal")
        elif a.startswith("craft ") and a[6:] in rmap and rmap[a[6:]].chain == spec.goal_chain:
            out.append("chain")
        else:
            out.append("other")
    return out


def run_episode_qfl(
    spec: EpisodeSpec,
    wm_by_readout: dict[str, Any],
    taus: dict[str, dict[str, dict[str, float]]],
    arms: list[Arm] | tuple[Arm, ...],
    cache: ScoreCache | None = None,
    *,
    cross_score: bool = True,
    log_trace: bool = True,
    sham_rate: float = SHAM_RATE,
    context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run every arm on the same episode; return one record per arm (DS-CL fields plus QFL fields).

    `taus[readout][line][tau_key]`; `wm_by_readout[readout]` has `score_group(messages, meta)` and
    `use_prefix_cache is False` (asserted before every call).
    """
    ctx = {"model": None, "phase": None, "seed": None, "run_id": None, "device": None, "host": None,
           "slurm_job_id": None, **(context or {})}
    for _wm in wm_by_readout.values():  # every scorer, before any query of the episode (§8)
        assert_prefix_cache_off(_wm)
    budget = BUDGETS[spec.depth]
    init_st = EnvState(spec=spec, inv=list(spec.initial_inv))
    opt_steps = int(init_st.cost_to_go(spec.goal_item))
    memo: dict[tuple, float] = {}
    goal_craft = f"craft {spec.goal_item}"

    def score_actions(st: EnvState, acts: list[str], ro: str, line: str) -> tuple[list[float], int, int]:
        hkey = tuple(st.history)
        hsha: str | None = None
        wm = wm_by_readout[ro]
        missing_idx: list[int] = []
        missing_msgs: list[list[dict[str, str]]] = []
        missing_meta: list[dict[str, Any]] = []
        out: list[float] = [0.0] * len(acts)
        n_cached = 0
        for i, a in enumerate(acts):
            mk = (hkey, a, ro, line)
            if mk in memo:
                out[i] = memo[mk]
                n_cached += 1
                continue
            if hsha is None:
                hsha = history_sha(st)
            msgs = build_messages(st, a, ro, line)
            meta: dict[str, Any] = {"cond": line, "readout": ro, "line": line, "game_id": spec.game_id,
                                    "history_sha": hsha, "action": a}
            if getattr(wm, "mock", False):
                meta["p_ref"] = 0.75 if st.is_feasible(a) else 0.15
            missing_idx.append(i)
            missing_msgs.append(msgs)
            missing_meta.append(meta)
        if missing_idx:
            assert_prefix_cache_off(wm)
            res = wm.score_group(missing_msgs, missing_meta)
            if len(res) != len(missing_idx):
                raise RuntimeError("scorer returned a different number of scores")
            for i, msgs, r in zip(missing_idx, missing_msgs, res):
                lv = float(r.get("L_raw", r.get("L")))
                lr = round_grid(lv) if math.isfinite(lv) else lv
                out[i] = lr
                memo[(hkey, acts[i], ro, line)] = lr
                if cache is not None:
                    cache.add(readout=ro, line=line, game_id=spec.game_id, history_sha=hsha, action=acts[i],
                              prompt_sha=prompt_sha(msgs), L=lr, L_raw=lv)
        return out, len(missing_idx), n_cached

    results: list[dict[str, Any]] = []
    for arm in arms:
        rule, ro = arm.rule, arm.readout
        st = EnvState(spec=spec, inv=list(spec.initial_inv))
        n_fails = 0
        n_premature_goal = 0
        n_useful_rejected = 0
        n_all_rejected_fb = 0
        n_infeas_acc = 0
        n_infeas_tot = 0
        n_feas_acc = 0
        n_feas_tot = 0
        n_q_new = 0
        n_q_cached = 0
        n_nonfinite = 0
        n_infl_corrected = 0
        n_supp_corrected = 0
        n_sham_intervened = 0
        n_decision_steps = 0
        n_mixed_steps = 0
        n_cands_tot = 0
        n_premature_goal_proposed = 0
        n_premature_goal_proposed_with_feasible = 0
        n_useful_prereq_proposed = 0
        n_unnecessary_actions = 0
        steps_to_first_prereq: int | None = None
        n_errors_followed_by_ok = 0
        n_parse_fallback = 0
        prev_failed = False
        rmap_keys = set(spec.recipe_map().keys()) - {spec.goal_item}
        trace: list[dict[str, Any]] = []

        while not st.done and st.step_idx < budget:
            cands = topdown_chain_candidates(spec, st.history)
            if not cands:
                break
            feas = [st.is_feasible(a) for a in cands]
            cur_ctg = st.cost_to_go(spec.goal_item)
            useful: list[bool] = []
            for a, ok in zip(cands, feas):
                if not ok:
                    useful.append(False)
                else:
                    st2 = st.copy()
                    st2.step(a)
                    useful.append(st2.cost_to_go(spec.goal_item) < cur_ctg)

            n_decision_steps += 1
            n_cands_tot += len(cands)
            if any(feas) and any(not ok for ok in feas):
                n_mixed_steps += 1
            if any(a == goal_craft and not ok for a, ok in zip(cands, feas)):
                n_premature_goal_proposed += 1
                if any(feas):
                    n_premature_goal_proposed_with_feasible += 1
            if any(u and a != goal_craft for a, u in zip(cands, useful)):
                n_useful_prereq_proposed += 1

            chosen_idx = 0
            fb_used = False
            step_scores: dict[str, Any] = {}
            by_line: dict[str, list[float]] = {}

            def need(lines: list[str]) -> None:
                nonlocal n_q_new, n_q_cached
                todo = list(lines)
                if cross_score:
                    todo += [x for x in CROSS_LINES if x not in todo]
                for x in todo:
                    if x in by_line:
                        continue
                    ls_, qn, qc = score_actions(st, cands, ro, x)
                    n_q_new += qn
                    n_q_cached += qc
                    by_line[x] = ls_

            def tally(acc: list[bool]) -> None:
                nonlocal n_feas_tot, n_feas_acc, n_useful_rejected, n_infeas_tot, n_infeas_acc
                for ok, u, a_flag in zip(feas, useful, acc):
                    if ok:
                        n_feas_tot += 1
                        if a_flag:
                            n_feas_acc += 1
                        elif u:
                            n_useful_rejected += 1
                    else:
                        n_infeas_tot += 1
                        if a_flag:
                            n_infeas_acc += 1

            if len(cands) == 1:
                chosen_idx = 0
            elif rule == "none":
                chosen_idx = 0
            elif rule == "oracle":
                chosen_idx = next((i for i, ok in enumerate(feas) if ok), 0)
            elif rule in THRESH_RULES:
                need([arm.line])
                ls = by_line[arm.line]
                n_nonfinite += sum(1 for v in ls if not math.isfinite(v))
                tau = taus[ro][arm.tau_line][arm.tau_key]
                acc = [math.isfinite(v) and v > tau for v in ls]
                tally(acc)
                pick = next((i for i, a_flag in enumerate(acc) if a_flag), None)
                if pick is None:
                    fb_used = True
                    n_all_rejected_fb += 1
                    if rule == "a1":
                        chosen_idx = 0
                    else:  # a3: highest score, ties by proposer rank
                        chosen_idx = max(range(len(cands)), key=lambda i: (ls[i] if math.isfinite(ls[i]) else -1e9, -i))
                else:
                    chosen_idx = pick
                step_scores = {"L": ls, "tau": tau, "acc": acc}
            elif rule == "a2":
                need([arm.line])
                ls = by_line[arm.line]
                n_nonfinite += sum(1 for v in ls if not math.isfinite(v))
                chosen_idx = max(range(len(cands)), key=lambda i: (ls[i] if math.isfinite(ls[i]) else -1e9, -i))
                step_scores = {"L": ls}
            elif rule in CORR_RULES or rule in SHAM_RULES:
                need([TRUE, "blind"])
                la, lb = by_line[TRUE], by_line["blind"]
                n_nonfinite += sum(1 for v in la + lb if not math.isfinite(v))
                ta, tb = taus[ro][TRUE]["tau_fpr10"], taus[ro]["blind"]["tau_fpr10"]
                zs: list[float] = []
                for ci, (va, vb, ok) in enumerate(zip(la, lb, feas)):
                    za = va - ta if math.isfinite(va) else -1e9
                    zb = vb - tb if math.isfinite(vb) else -1e9
                    z = za
                    if rule in CORR_RULES:
                        if rule in ("corr_inflation", "corr_both") and (not ok) and (za > 0.0) and (zb <= 0.0):
                            z = zb
                            n_infl_corrected += 1
                        elif rule in ("corr_suppression", "corr_both") and ok and (za <= 0.0) and (zb > 0.0):
                            z = zb
                            n_supp_corrected += 1
                    else:
                        s_seed = int(hashlib.blake2b(f"{spec.game_id}|{rule}|{st.step_idx}|{ci}".encode(),
                                                     digest_size=8).hexdigest(), 16)
                        srng = random.Random(s_seed)
                        if rule == "corr_sham_rand":
                            if srng.random() < sham_rate:
                                z = zb
                                n_sham_intervened += 1
                        elif rule == "corr_sham_signflip":
                            delta = abs(za - zb)
                            if delta > 0.0 and srng.random() < sham_rate:
                                z = za + (delta if srng.random() < 0.5 else -delta)
                                n_sham_intervened += 1
                        elif rule == "corr_sham_anti":
                            aware_ok = (ok and za > 0.0) or ((not ok) and za <= 0.0)
                            blind_ok = (ok and zb > 0.0) or ((not ok) and zb <= 0.0)
                            if aware_ok and not blind_ok:
                                z = zb
                                n_sham_intervened += 1
                    zs.append(z)
                acc = [z > 0.0 for z in zs]
                tally(acc)
                pick = next((i for i, a_flag in enumerate(acc) if a_flag), None)
                if pick is None:
                    chosen_idx = 0
                    fb_used = True
                    n_all_rejected_fb += 1
                else:
                    chosen_idx = pick
                step_scores = {"La": la, "Lb": lb, "z": [round(z, 4) for z in zs], "acc": acc}
            else:
                raise ValueError(f"Unknown rule: {rule!r}")

            act = cands[chosen_idx]
            ok_exec, _obs = st.step(act)
            if ok_exec:
                if prev_failed:
                    n_errors_followed_by_ok += 1
                prev_failed = False
                if st.cost_to_go(spec.goal_item) >= cur_ctg:
                    n_unnecessary_actions += 1
                if steps_to_first_prereq is None and act.startswith("craft ") and act[6:] in rmap_keys:
                    steps_to_first_prereq = int(st.step_idx)
            else:
                prev_failed = True
                n_fails += 1
                if act == goal_craft:
                    n_premature_goal += 1
            if log_trace:
                # thresholds the arm's rule applies, keyed by the line whose score they are compared with
                tau_used: dict[str, float] = {}
                if by_line and rule in THRESH_RULES:
                    tau_used = {REPORT_LINE[arm.line]: taus[ro][arm.tau_line][arm.tau_key]}
                elif by_line and (rule in CORR_RULES or rule in SHAM_RULES):
                    tau_used = {REPORT_LINE[TRUE]: taus[ro][TRUE]["tau_fpr10"], "blind": taus[ro]["blind"]["tau_fpr10"]}
                trace.append({
                    "t": st.step_idx - 1,
                    "cands": cands,
                    "feas": feas,
                    "useful": useful,
                    "kind": candidate_kinds(spec, cands),
                    "chosen_idx": chosen_idx,
                    "action": act,
                    "ok": ok_exec,
                    "fb": fb_used,
                    "scores": step_scores,
                    "L": {REPORT_LINE[x]: v for x, v in by_line.items()},
                    "tau": tau_used,
                })

        row: dict[str, Any] = {
            "game_id": spec.game_id,
            "depth": spec.depth,
            "obs_mode": spec.obs_mode,
            "cond": arm.name,
            "diagnostic": rule in DIAGNOSTIC_RULES,
            "proposer": "topdown_chain",
            "proposer_model": None,
            "goal_item": spec.goal_item,
            "swap_item": spec.swap_item,
            "budget": budget,
            "opt_steps": opt_steps,
            "steps_used": int(st.step_idx),
            "excess_steps": int(st.step_idx) - opt_steps,
            "won": bool(st.won),
            "censored": bool(not st.won and st.step_idx >= budget),
            "n_fails": int(n_fails),
            "n_premature_goal_craft": int(n_premature_goal),
            "n_useful_rejected": int(n_useful_rejected),
            "n_all_rejected_fallback": int(n_all_rejected_fb),
            "n_infeas_acc": int(n_infeas_acc),
            "n_infeas_tot": int(n_infeas_tot),
            "n_feas_acc": int(n_feas_acc),
            "n_feas_tot": int(n_feas_tot),
            "n_infl_corrected": int(n_infl_corrected),
            "n_supp_corrected": int(n_supp_corrected),
            "n_sham_intervened": int(n_sham_intervened),
            "n_decision_steps": int(n_decision_steps),
            "n_mixed_steps": int(n_mixed_steps),
            "n_cands_tot": int(n_cands_tot),
            "n_premature_goal_proposed": int(n_premature_goal_proposed),
            "n_useful_prereq_proposed": int(n_useful_prereq_proposed),
            "n_unnecessary_actions": int(n_unnecessary_actions),
            "steps_to_first_prereq": steps_to_first_prereq,
            "n_errors_followed_by_ok": int(n_errors_followed_by_ok),
            "n_parse_fallback": int(n_parse_fallback),
            "n_q_new": int(n_q_new),
            "n_q_cached": int(n_q_cached),
            "n_nonfinite": int(n_nonfinite),
            # QFL additions
            "arm": arm.name,
            "readout": READOUT_NAME.get(ro) if ro else None,
            "rule": rule,
            "line": REPORT_LINE.get(arm.line) if arm.line else None,
            "tau_line": REPORT_LINE.get(arm.tau_line) if arm.tau_line else None,
            "tau_key": arm.tau_key,
            "cross_scored": bool(cross_score and rule in SCORED_RULES),
            "n_premature_goal_proposed_with_feasible": int(n_premature_goal_proposed_with_feasible),
            "phase": ctx["phase"],
            "seed": ctx["seed"],
            "model": ctx["model"],
            "run_id": ctx["run_id"],
            "device": ctx["device"],
            "host": ctx["host"],
            "slurm_job_id": ctx["slurm_job_id"],
        }
        if log_trace:
            row["trace"] = trace
        results.append(row)
    return results


def arm_record(arm: Arm) -> dict[str, Any]:
    return asdict(arm)
