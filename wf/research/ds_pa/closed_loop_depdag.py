"""Paired closed-loop DepDAG runner (DS-CL, Priority 1 + Priority 2 selective correction).

Executes all 13 paired closed-loop conditions from the exact same initial DepDAG episode using
an observation-only, zero-oracle-access goal-directed proposer (`topdown_chain`). Each condition
executes its own chosen actions, receives deterministic environment replies, updates its history,
and runs until `won` or fixed interaction `budget` (`d=2: 14, d=3: 22, d=4: 32`).

Uses an exact per-episode deterministic memo cache `(tuple(history), action, cond) -> L` so
identical uncached prompts shared across `pv10`, `argmax`, and diagnostic `corr_*` arms are
evaluated once and reused without any numerical approximation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from wf.research.ds.models import DSRModel, ROSTER, round_grid
from wf.research.ds_pa.dep_env import EnvState, EpisodeSpec, make_episode
from wf.research.ds_pa.llm_proposer import FrozenLLMProposer

BUDGETS: dict[int, int] = {2: 14, 3: 22, 4: 32}

CONDITIONS: list[str] = [
    "none",
    "oracle",
    "blind",
    "aware",
    "neutral",
    "swapped",
    "blind_argmax",
    "aware_argmax",
    "neutral_argmax",
    "swapped_argmax",
    "corr_inflation",
    "corr_suppression",
    "corr_both",
]

SHAM_CONDITIONS: list[str] = [
    "corr_sham_rand",
    "corr_sham_signflip",
    "corr_sham_anti",
]


def topdown_chain_candidates(spec: EpisodeSpec, history: list[tuple[str, str]]) -> list[str]:
    """Observation-only, zero-oracle-access goal-directed proposer.

    Explicitly takes ONLY `(spec, history)` — never `EnvState.inv`, `is_feasible`, or `optimal_action`.
    Always targets `spec.goal_item` regardless of world-model prompt condition.
    """
    rmap = spec.recipe_map()
    crafts_td: list[str] = []
    raws_rev: list[str] = []

    def _walk(item: str) -> None:
        if item in rmap:
            crafts_td.append(item)
            for inp in rmap[item].inputs:
                _walk(inp)
        else:
            raws_rev.append(item)

    _walk(spec.goal_item)
    raws_bu = list(reversed(raws_rev))

    ever_crafted: set[str] = set()
    ever_gathered: set[str] = set()
    failed_since_ok: set[str] = set()
    for a, o in history:
        if o == "Nothing happens.":
            failed_since_ok.add(a)
        else:
            failed_since_ok.clear()
            if a.startswith("craft "):
                ever_crafted.add(a[6:])
            elif a.startswith("gather "):
                ever_gathered.add(a[7:])

    init_set = set(spec.initial_inv)
    active: list[str] = []
    for c in crafts_td:
        if c not in ever_crafted:
            active.append(f"craft {c}")
    for r in raws_bu:
        if r not in init_set and r not in ever_gathered:
            active.append(f"gather {r}")

    fresh = [a for a in active if a not in failed_since_ok]
    stale = [a for a in active if a in failed_since_ok]
    return fresh if fresh else stale


def _check_leakage(msgs: list[dict[str, str]], cond: str, gid: str) -> None:
    content = msgs[-1]["content"]
    if cond in ("blind", "neutral") and "Your task is to: craft" in content:
        raise AssertionError(f"Task line leaked into {cond} at {gid}")


def run_episode_all_conditions(
    spec: EpisodeSpec,
    wm: DSRModel,
    taus: dict[str, float],
    conds: list[str],
    log_trace: bool = False,
    proposer: FrozenLLMProposer | None = None,
    proposer_name: str = "topdown_chain",
    proposer_model_name: str = "",
    sham_rate: float = 0.15,
) -> list[dict[str, Any]]:
    budget = BUDGETS[spec.depth]
    init_st = EnvState(spec=spec, inv=list(spec.initial_inv))
    opt_steps = int(init_st.cost_to_go(spec.goal_item))
    if proposer is not None:
        proposer.clear_cache()

    # Exact per-episode deterministic memo cache keyed by (history_tuple, action, prompt_cond)
    memo: dict[tuple[tuple[tuple[str, str], ...], str, str], float] = {}

    def score_actions(st: EnvState, acts: list[str], pcond: str) -> tuple[list[float], int, int]:
        hkey = tuple(st.history)
        missing_idx: list[int] = []
        missing_msgs: list[list[dict[str, str]]] = []
        missing_meta: list[dict[str, Any]] = []
        out: list[float] = [0.0] * len(acts)
        n_cached = 0
        for i, a in enumerate(acts):
            mk = (hkey, a, pcond)
            if mk in memo:
                out[i] = memo[mk]
                n_cached += 1
            else:
                msgs = st.messages_for(a, pcond)
                _check_leakage(msgs, pcond, spec.game_id)
                missing_idx.append(i)
                missing_msgs.append(msgs)
                missing_meta.append({"p_ref": 0.75 if st.is_feasible(a) else 0.15})
        if missing_idx:
            res = wm.score_group(missing_msgs, missing_meta if wm.mock else None)
            for i, r in zip(missing_idx, res):
                lv = float(r.get("L_raw", r.get("L")))
                lr = round_grid(lv) if math.isfinite(lv) else lv
                out[i] = lr
                memo[(hkey, acts[i], pcond)] = lr
        return out, len(missing_idx), n_cached

    results: list[dict[str, Any]] = []
    for cond in conds:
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
        n_useful_prereq_proposed = 0
        n_unnecessary_actions = 0
        steps_to_first_prereq: int | None = None
        n_errors_followed_by_ok = 0
        n_parse_fallback = 0
        prev_failed = False
        rmap_keys = set(spec.recipe_map().keys()) - {spec.goal_item}
        trace: list[dict[str, Any]] = []

        while not st.done and st.step_idx < budget:
            pmeta: dict[str, Any] = {}
            if proposer is not None:
                cands, pmeta = proposer.propose(spec, st.history)
                if pmeta.get("parse_fallback"):
                    n_parse_fallback += 1
            else:
                cands = topdown_chain_candidates(spec, st.history)
            if not cands:
                break
            feas = [st.is_feasible(a) for a in cands]
            # Ground-truth useful check (for secondary metrics & diagnostic corr_* only — never seen by proposer!)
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
            if any(a == f"craft {spec.goal_item}" and not ok for a, ok in zip(cands, feas)):
                n_premature_goal_proposed += 1
            if any(u and a != f"craft {spec.goal_item}" for a, u in zip(cands, useful)):
                n_useful_prereq_proposed += 1

            chosen_idx = 0
            fb_used = False
            step_scores: dict[str, Any] = {}

            if len(cands) == 1:
                chosen_idx = 0
            elif cond == "none":
                chosen_idx = 0
            elif cond == "oracle":
                chosen_idx = next((i for i, ok in enumerate(feas) if ok), 0)
            elif cond in ("blind", "aware", "neutral", "swapped"):
                ls, qn, qc = score_actions(st, cands, cond)
                n_q_new += qn; n_q_cached += qc
                n_nonfinite += sum(1 for v in ls if not math.isfinite(v))
                tau = taus[cond]
                acc = [math.isfinite(v) and v > tau for v in ls]
                for ok, u, a_flag in zip(feas, useful, acc):
                    if ok:
                        n_feas_tot += 1
                        if a_flag: n_feas_acc += 1
                        elif u: n_useful_rejected += 1
                    else:
                        n_infeas_tot += 1
                        if a_flag: n_infeas_acc += 1
                pick = next((i for i, a_flag in enumerate(acc) if a_flag), None)
                if pick is None:
                    chosen_idx = 0
                    fb_used = True
                    n_all_rejected_fb += 1
                else:
                    chosen_idx = pick
                step_scores = {"L": ls, "tau": tau, "acc": acc}
            elif cond.endswith("_argmax"):
                pcond = cond[: -len("_argmax")]
                ls, qn, qc = score_actions(st, cands, pcond)
                n_q_new += qn; n_q_cached += qc
                n_nonfinite += sum(1 for v in ls if not math.isfinite(v))
                # Pick highest L, breaking ties by proposer rank (smallest i)
                chosen_idx = max(range(len(cands)), key=lambda i: (ls[i] if math.isfinite(ls[i]) else -1e9, -i))
                step_scores = {"L": ls}
            elif cond in ("corr_inflation", "corr_suppression", "corr_both"):
                la, qn1, qc1 = score_actions(st, cands, "aware")
                lb, qn2, qc2 = score_actions(st, cands, "blind")
                n_q_new += qn1 + qn2; n_q_cached += qc1 + qc2
                n_nonfinite += sum(1 for v in la + lb if not math.isfinite(v))
                ta, tb = taus["aware"], taus["blind"]
                zs: list[float] = []
                for va, vb, ok in zip(la, lb, feas):
                    za = va - ta if math.isfinite(va) else -1e9
                    zb = vb - tb if math.isfinite(vb) else -1e9
                    z = za
                    if cond in ("corr_inflation", "corr_both") and (not ok) and (za > 0.0) and (zb <= 0.0):
                        z = zb
                        n_infl_corrected += 1
                    elif cond in ("corr_suppression", "corr_both") and ok and (za <= 0.0) and (zb > 0.0):
                        z = zb
                        n_supp_corrected += 1
                    zs.append(z)
                acc = [z > 0.0 for z in zs]
                for ok, u, a_flag in zip(feas, useful, acc):
                    if ok:
                        n_feas_tot += 1
                        if a_flag: n_feas_acc += 1
                        elif u: n_useful_rejected += 1
                    else:
                        n_infeas_tot += 1
                        if a_flag: n_infeas_acc += 1
                pick = next((i for i, a_flag in enumerate(acc) if a_flag), None)
                if pick is None:
                    chosen_idx = 0
                    fb_used = True
                    n_all_rejected_fb += 1
                else:
                    chosen_idx = pick
                step_scores = {"La": la, "Lb": lb, "z": [round(z, 4) for z in zs], "acc": acc}
            elif cond in SHAM_CONDITIONS:
                la, qn1, qc1 = score_actions(st, cands, "aware")
                lb, qn2, qc2 = score_actions(st, cands, "blind")
                n_q_new += qn1 + qn2; n_q_cached += qc1 + qc2
                n_nonfinite += sum(1 for v in la + lb if not math.isfinite(v))
                ta, tb = taus["aware"], taus["blind"]
                zs = []
                for ci, (va, vb, ok) in enumerate(zip(la, lb, feas)):
                    za = va - ta if math.isfinite(va) else -1e9
                    zb = vb - tb if math.isfinite(vb) else -1e9
                    z = za
                    s_seed = int(hashlib.blake2b(f"{spec.game_id}|{cond}|{st.step_idx}|{ci}".encode(), digest_size=8).hexdigest(), 16)
                    srng = random.Random(s_seed)
                    if cond == "corr_sham_rand":
                        # Untargeted reversion to blind at matched rate sham_rate
                        if srng.random() < sham_rate:
                            z = zb
                            n_sham_intervened += 1
                    elif cond == "corr_sham_signflip":
                        # Magnitude-matched, frequency-matched, random-sign perturbation
                        delta = abs(za - zb)
                        if delta > 0.0 and srng.random() < sham_rate:
                            z = za + (delta if srng.random() < 0.5 else -delta)
                            n_sham_intervened += 1
                    elif cond == "corr_sham_anti":
                        # Anti-selective: revert to blind ONLY when aware was right and blind was wrong
                        aware_ok = (ok and za > 0.0) or ((not ok) and za <= 0.0)
                        blind_ok = (ok and zb > 0.0) or ((not ok) and zb <= 0.0)
                        if aware_ok and not blind_ok:
                            z = zb
                            n_sham_intervened += 1
                    zs.append(z)
                acc = [z > 0.0 for z in zs]
                for ok, u, a_flag in zip(feas, useful, acc):
                    if ok:
                        n_feas_tot += 1
                        if a_flag: n_feas_acc += 1
                        elif u: n_useful_rejected += 1
                    else:
                        n_infeas_tot += 1
                        if a_flag: n_infeas_acc += 1
                pick = next((i for i, a_flag in enumerate(acc) if a_flag), None)
                if pick is None:
                    chosen_idx = 0
                    fb_used = True
                    n_all_rejected_fb += 1
                else:
                    chosen_idx = pick
                step_scores = {"La": la, "Lb": lb, "z": [round(z, 4) for z in zs], "acc": acc}
            else:
                raise ValueError(f"Unknown condition: {cond!r}")

            act = cands[chosen_idx]
            ok_exec, obs = st.step(act)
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
                if act == f"craft {spec.goal_item}":
                    n_premature_goal += 1
            if log_trace:
                trace.append({
                    "t": st.step_idx - 1,
                    "cands": cands,
                    "feas": feas,
                    "chosen_idx": chosen_idx,
                    "action": act,
                    "ok": ok_exec,
                    "fb": fb_used,
                    "scores": step_scores,
                })

        row: dict[str, Any] = {
            "game_id": spec.game_id,
            "depth": spec.depth,
            "obs_mode": spec.obs_mode,
            "cond": cond,
            "diagnostic": cond in ("oracle", "corr_inflation", "corr_suppression", "corr_both", *SHAM_CONDITIONS),
            "proposer": proposer_name,
            "proposer_model": proposer_model_name or None,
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
        }
        if log_trace:
            row["trace"] = trace
        results.append(row)
    return results


def build_specs(n_per_cell: int, seed: int) -> list[EpisodeSpec]:
    specs: list[EpisodeSpec] = []
    for mode in ("explicit", "history_only"):
        for d in (2, 3, 4):
            for ei in range(n_per_cell):
                gid = f"dscl_{mode[:4]}_d{d}_{ei:03d}"
                ep_seed = int(hashlib.sha256(f"{seed}|{gid}".encode()).hexdigest()[:8], 16)
                specs.append(make_episode(ep_seed, gid, "confirmatory", d, obs_mode=mode))
    return specs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Closed-loop paired DepDAG runner (DS-CL)")
    ap.add_argument("--model", required=True, choices=sorted(ROSTER))
    ap.add_argument("--calib", default="data/ds_pa/dscl_calib_v1.json")
    ap.add_argument("--n-per-cell", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--conds", default="", help="Optional comma-separated subset of conditions")
    ap.add_argument("--proposer", default="topdown_chain", choices=("topdown_chain", "llm"))
    ap.add_argument("--proposer-model", default="", help="Optional frozen proposer model (default: reuse --model)")
    ap.add_argument("--proposer-k", type=int, default=8)
    ap.add_argument("--proposer-temp", type=float, default=0.8)
    ap.add_argument("--proposer-top-p", type=float, default=0.95)
    ap.add_argument("--sham-rate", type=float, default=0.15)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-epoch", type=float, default=0.0)
    ap.add_argument("--log-trace", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args(argv)

    sh_i, sh_n = (int(x) for x in args.shard.split("/"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_f = out_dir / f"episodes_shard{sh_i:02d}.jsonl"
    done_f = out_dir / f"done_shard{sh_i:02d}.jsonl"

    calib_data = json.loads(Path(args.calib).read_text(encoding="utf-8"))
    if args.mock:
        taus = {"blind": 0.0, "aware": 0.0, "swapped": 0.0, "neutral": 0.0}
    else:
        m_cal = calib_data["models"][args.model]
        taus = {c: float(m_cal[c]["tau_fpr10"]) for c in ("blind", "aware", "swapped", "neutral")}

    conds = [c.strip() for c in args.conds.split(",") if c.strip()] if args.conds else list(CONDITIONS)
    all_specs = build_specs(args.n_per_cell, args.seed)
    my_specs = [s for k, s in enumerate(all_specs) if k % sh_n == sh_i]

    conds_key = ",".join(sorted(conds))
    done_keys: set[tuple[str, str]] = set()
    for df in sorted(out_dir.glob("done_shard*.jsonl")):
        for ln in df.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    rec = json.loads(ln)
                    done_keys.add((str(rec["game_id"]), str(rec.get("conds_key", conds_key))))
                except Exception:
                    pass

    rem = [s for s in my_specs if (s.game_id, conds_key) not in done_keys]
    print(f"[dscl] model={args.model} shard={sh_i}/{sh_n} total={len(my_specs)} done={len(my_specs)-len(rem)} rem={len(rem)} conds={len(conds)} taus={taus}", flush=True)
    if not rem:
        (out_dir / f"COMPLETE_shard{sh_i:02d}").write_text(f"{args.model} {sh_i}/{sh_n} {len(my_specs)}\n", encoding="utf-8")
        return 0

    t0 = time.monotonic()
    wm = DSRModel(args.model, mock=bool(args.mock))
    wm.use_prefix_cache = False
    wm.load()
    wm.use_prefix_cache = False

    # Run G0 check to initialize wm.cands (Yes/No tokens) and verify integrity
    g0_groups: list[list[list[dict[str, str]]]] = []
    for sp0 in rem[:3]:
        st0 = EnvState(spec=sp0, inv=list(sp0.initial_inv))
        cs0 = topdown_chain_candidates(sp0, st0.history)[:3]
        if cs0:
            grp = [st0.messages_for(a, "blind") for a in cs0]
            for msgs in grp:
                _check_leakage(msgs, "blind", sp0.game_id)
            g0_groups.append(grp)
    g0: dict[str, Any] = {"ok": True, "skipped": True}
    if g0_groups and not args.mock:
        g0 = wm.g0_check(g0_groups)
        wm.use_prefix_cache = False
        if isinstance(g0.get("prefix_cache"), dict):
            g0["prefix_cache"]["enabled"] = False
        if not g0.get("ok"):
            print(f"[dscl] G0 FAILURE: {json.dumps(g0)}", flush=True)
            return 5
    elif args.mock:
        g0 = wm.g0_check(g0_groups) if g0_groups else g0
        wm.use_prefix_cache = False
    print(f"[dscl] loaded {args.model} in {time.monotonic()-t0:.1f}s | G0 ok | cands={g0.get('candidate_text')} prefix_cache=False", flush=True)

    proposer_obj: FrozenLLMProposer | None = None
    prop_model_name = args.proposer_model or args.model
    if args.proposer == "llm":
        if prop_model_name == args.model:
            p_wm = wm
        else:
            p_wm = DSRModel(prop_model_name, mock=bool(args.mock))
            p_wm.load()
            print(f"[dscl] loaded separate frozen proposer {prop_model_name}", flush=True)
        proposer_obj = FrozenLLMProposer(
            p_wm,
            k=args.proposer_k,
            temperature=args.proposer_temp,
            top_p=args.proposer_top_p,
        )

    meta = {
        "model": args.model,
        "spec": ROSTER[args.model].record(),
        "proposer": args.proposer,
        "proposer_model": prop_model_name if args.proposer == "llm" else None,
        "proposer_k": args.proposer_k if args.proposer == "llm" else None,
        "proposer_temp": args.proposer_temp if args.proposer == "llm" else None,
        "proposer_top_p": args.proposer_top_p if args.proposer == "llm" else None,
        "sham_rate": args.sham_rate,
        "calib_path": args.calib,
        "calib_sha256": hashlib.sha256(Path(args.calib).read_bytes()).hexdigest(),
        "taus": taus,
        "seed": args.seed,
        "n_per_cell": args.n_per_cell,
        "shard": args.shard,
        "conds": conds,
        "budgets": BUDGETS,
        "prefix_cache_enabled": False,
        "mock": bool(args.mock),
    }
    (out_dir / f"meta_shard{sh_i:02d}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    tot_q_new = 0
    tot_q_cached = 0
    rc = 0
    t_run = time.monotonic()
    for idx, sp in enumerate(rem, start=1):
        if args.stop_epoch > 0 and time.time() >= args.stop_epoch:
            rc = 3
            break
        rows = run_episode_all_conditions(
            sp,
            wm,
            taus,
            conds,
            log_trace=args.log_trace,
            proposer=proposer_obj,
            proposer_name=args.proposer,
            proposer_model_name=prop_model_name if args.proposer == "llm" else "",
            sham_rate=args.sham_rate,
        )
        tot_q_new += sum(r["n_q_new"] for r in rows)
        tot_q_cached += sum(r["n_q_cached"] for r in rows)
        with open(res_f, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
        with open(done_f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"game_id": sp.game_id, "conds_key": conds_key, "ts": time.time()}) + "\n")
            fh.flush()
        if idx % 5 == 0 or idx == len(rem):
            el = max(1e-3, time.monotonic() - t_run)
            rate = tot_q_new / el
            eta = el * (len(rem) - idx) / idx
            print(f"[dscl] {idx}/{len(rem)} eps | q_new={tot_q_new} q_cached={tot_q_cached} | {rate:.2f} q/s | elapsed {el:.0f}s | eta {eta:.0f}s", flush=True)

    if rc == 0:
        (out_dir / f"COMPLETE_shard{sh_i:02d}").write_text(f"{args.model} {sh_i}/{sh_n} {len(my_specs)}\n", encoding="utf-8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
