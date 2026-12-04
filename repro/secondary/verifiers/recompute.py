"""Recompute the agent-decision (verifier) studies' committed metrics from the numeric per-step data in data/.

    python repro/secondary/verifiers/recompute.py            (from the top level of the extracted ZIP)

Each study is recomputed by its own analysis code at the commit that produced its committed metrics, run in a
subprocess with that code first on sys.path (main and snapshot modules share names, so they never meet in one
process). The result is compared leaf by leaf with the committed notes/*_metrics.json, exactly (equal floats; NaN
equals NaN). Exit status 1 on any mismatch.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = HERE.parents[2]
DATA = HERE / "data"
NOTES = TOP / "notes"
SNAPSHOTS = TOP / "repro" / "snapshots"

STUDIES = {  # name -> (worker, code, committed metrics file)
    "optionc": ("optionc", ("snapshot", "optionc-01cad81"), "optionc_metrics.json"),
    "optionc_step0": ("optionc_step0", ("snapshot", "optionc-01cad81"), "optionc_step0_metrics.json"),
    "decisionsim": ("decisionsim", ("main", None), "decisionsim_metrics.json"),
    "decisionsim_agent": ("agent", ("main", None), "decisionsim_agent_metrics.json"),
    "decisionsim_agent_exposure": ("agent_exposure", ("main", None), "decisionsim_agent_exposure_metrics.json"),
}
# Leaves not recomputable from the per-item data, never compared: run provenance (paths, hosts, file hashes),
# the waiting list (which score runs had finished when the analysis ran), and the sample digest (hashes the
# swap-object names; extract.py checks it).
# Stage 1b's committed disagreement list names the aware and blind choices by their action text; the data carry
# tokens instead, so those two fields are not compared (every other field of each disagreement is).
NOT_COMPARED = {"decisionsim_metrics.json": (r"/provenance/", r"/waiting/", r"/states/sample_digest$"),
                "decisionsim_agent_metrics.json": (r"/provenance/", r"/models/[^/]+/disagreements\[\d+\]/(aware|blind)$"),
                "decisionsim_agent_exposure_metrics.json": (r"/meta/provenance_sha256/",)}


def read_gz(name: str) -> list[dict]:
    with gzip.open(DATA / name, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


# ---------------- workers (run in a subprocess with the study's code first on sys.path) ----------------


def worker_optionc() -> dict:
    """wf.optionc.run_optionc_analysis at 01cad81, minus file I/O: run_report per run, the primary block and drift.
    Action strings are opaque per-game tokens whose suffix G/N records whether the action names the game's real goal
    object (computed at extraction with the study's names_object), so the two text helpers matched_states uses are
    replaced by readers of that flag; every other function runs unchanged."""
    from types import SimpleNamespace

    import wf.optionc as o

    o.parse_task_line = lambda task_line: SimpleNamespace(goal_object=None)
    o.names_object = lambda action, goal: action.endswith("G")
    loaded: dict[str, list[dict]] = {}
    for e in read_gz("optionc_episodes.jsonl.gz"):
        name = e.pop("run")
        e["task_line"] = ""
        e.update(o.episode_summary(e, 30))  # step_cap 30 in every run's config
        loaded.setdefault(name, []).append(e)
    runs = {n: n for n in ("optionc_qwen3-8b_obs", "optionc_qwen3-8b_yn", "optionc_qwen3-8b_yn_argmax")}
    primary = "optionc_qwen3-8b_obs"
    none_eps = [e for e in loaded[primary] if e["arm"] == o.NONE]
    out: dict = {"runs": {}}
    for name in runs:
        eps = loaded[name]
        meta = sorted({(e["model"], e["readout"]) for e in eps if e["arm"] != o.NONE})
        out["runs"][name] = {"source": runs[name], "verifier": meta, **o.run_report(eps, none_eps)}
    prim = out["runs"][primary]["rules"].get(o.PRIMARY["rule"], {})
    out["primary"] = {"run": primary, "verdict_success": prim.get("verdict_success"),
                      "aware_minus_blind_success": prim.get("contrasts", {}).get("aware_minus_blind", {}).get("success"),
                      "key_secondaries": {k: prim.get("verdicts", {}).get(k)
                                          for k in ("override_net_harm", "n_invalid_first10")},
                      "verdict_invalid_secondary": prim.get("verdict_invalid"),
                      "obstruction": prim.get("obstruction", {}).get("state")}
    out["drift"] = o.drift(none_eps, read_gz("optionc_rq3_none_episodes.jsonl.gz"))
    return out


def worker_optionc_step0() -> dict:
    """wf.optionc.run_optionc_step0_analysis at 01cad81, minus file I/O. Candidates carry flags instead of text: an
    action string is rebuilt as "#k" (or "go to #k" for a go-to action, the one property step0_cell reads from it) and
    the true observation as "Nothing happens." exactly when the candidate failed."""
    import wf.optionc as o

    states = []
    for s in read_gz("optionc_step0_states.jsonl.gz"):
        cands = []
        for k, c in enumerate(s["candidates"]):
            cands.append({"id": c["id"], "action": ("go to #%d" if c["goto"] else "#%d") % k,
                          "true_obs": "ok" if c["ok"] else o.NOTHING, "targets_goal_object": c["targets_goal_object"]})
        prop = next(cands[k]["action"] for k, c in enumerate(s["candidates"]) if c["is_proposal"])
        states.append({"game_id": s["game_id"], "state_idx": s["state_idx"], "proposal": prop, "candidates": cands})
    recs, s1a = {}, {}
    for r in read_gz("optionc_step0_scores.jsonl.gz"):
        recs.setdefault(r.pop("model"), []).append(r)
    for r in read_gz("optionc_step0_stage1a.jsonl.gz"):
        s1a.setdefault(r.pop("model"), []).append(r)
    out: dict = {"n_states": len(states), "models": {}}
    for tag in ("llama3.1-8b", "qwen3-8b"):
        out["models"][tag] = o.step0_report(states, recs[tag], s1a[tag])
    return out


def worker_decisionsim() -> dict:
    """wf.decisionsim.run_decisionsim_analysis (main; the file is unchanged since eeeb7dd), minus file I/O. Candidates
    carry flags instead of text: the action string is rebuilt as "#k" (unique within its state; only its identity and
    whether it is the proposal are read) and the true observation as "Nothing happens." exactly when it failed. The
    two text helpers are replaced: tie_key returns the candidate's stored rank of the original seeded hash within its
    state (choose_max only orders candidates of one state), and make_swapped_task_line, which only builds a prompt
    when counting score jobs, returns a placeholder. The swap object is kept as a flag; its name only feeds
    sample_digest, which is therefore not recomputed (extract.py asserts it)."""
    import wf.decisionsim as d

    d.tie_key = lambda t, seed=d.TIE_SEED: "%06d" % t["_tie"]
    d.make_swapped_task_line = lambda *a, **k: ""
    states = []
    for s in read_gz("decisionsim_states.jsonl.gz"):
        cands = [{"id": c["id"], "game_id": s["game_id"], "state_idx": s["state_idx"], "action": "#%d" % k,
                  "true_obs": "ok" if c["ok"] else d.NOTHING, "context_determined": c["context_determined"],
                  "targets_goal_object": c["targets_goal_object"], "_tie": c["tie_rank"],
                  "task_line": "", "goal_object": ""}
                 for k, c in enumerate(s["candidates"])]
        prop = next(cands[k]["action"] for k, c in enumerate(s["candidates"]) if c["is_proposal"])
        states.append({"game_id": s["game_id"], "state_idx": s["state_idx"], "proposal": prop, "candidates": cands,
                       "swap": "swap" if s["has_swap"] else None})
    sel = d.select_states(states, "all", 20260924)
    recs: dict[str, list[dict]] = {}
    for r in read_gz("decisionsim_scores.jsonl.gz"):
        recs.setdefault(r.pop("model"), []).append(r)
    report: dict = {
        "design": "notes/decisionsim_design.md (committed before any decision result, amended after review 1 and in "
                  "Stage 1a before any score); decision-level diagnostic, not end-to-end planning harm",
        "states": {**d.state_counts(states, sel)}, "models": {}}
    for tag in ("llama3.1-8b", "qwen3-8b"):  # the committed analysis's order (config.json, the others waiting)
        rep, problems = d.analyse_model(sel, recs[tag])
        assert rep is not None, problems
        report["models"][tag] = rep
    primary = ("qwen3-8b", "llama3.1-8b")
    report["option_c"] = d.option_c(report["models"], primary, d.OPTION_C_BASE)
    report["option_c_secondary_neutral"] = d.option_c(report["models"], primary, d.OPTION_C_SECONDARY_BASE)
    report["option_c_format_blind_all"] = d.option_c(report["models"], primary, d.OPTION_C_FORMAT_BASE)
    fmt = report["option_c_format_blind_all"]["verdict"]
    report["option_c_sensitive_to_prompt_format"] = (None if "waiting" in fmt or "waiting" in report["option_c"]["verdict"]
                                                     else fmt != report["option_c"]["verdict"])
    return report


def _agent_inputs():
    """Stage 1b labels and scores, with wf.decisionsim_agent.akey replaced by the identity: actions and keys are
    already the per-state tokens extract.py wrote (the original akey hashes the normalised action text)."""
    import wf.decisionsim_agent as D

    D.akey = lambda action: action
    labs = read_gz("agent_labels.jsonl.gz")  # sorted by (game, step), as load_labels returns them
    recs: dict[str, list[dict]] = {}
    for r in read_gz("agent_scores.jsonl.gz"):
        recs.setdefault(r.pop("model"), []).append(r)
    return D, labs, recs


def worker_agent() -> dict:
    """wf.decisionsim_agent.run_decisionsim_agent_analysis (main; the file is unchanged since 2a05707), minus file
    I/O and the shard and gate checks (the committed run had no model waiting and no failed gate)."""
    D, labs, recs = _agent_inputs()
    return _agent_report(D, labs, recs)


def _agent_report(D, labs, recs) -> dict:
    good = [s for s in labs if D.usable(s)]
    report: dict = {
        "design": "notes/decisionsim_agent_design.md (committed before any data of this stage; amended after review 1, "
                  "before any data)",
        "states": {"n_labelled": len(labs), "n_usable": len(good),
                   "rank1_replay_mismatch": sum(not s.get("rank1_replay_ok") for s in labs),
                   "history_replay_mismatch": sum(not s.get("history_replay_ok", True) for s in labs)},
        "sampling": D.label_bookkeeping(good),
        "encounter": D.encounter_report(D.views(good, D.PRIMARY_LIST)),
        "encounter_t1_list": D.encounter_report(D.views(good, D.T1_LIST)),
        "models": {}, "waiting": {}, "gate_failed": []}
    for tag in ("llama3.1-8b", "mistral-7b-v0.3", "qwen3-8b"):  # config.json order
        L, Lraw = D.scores_by_arm(recs[tag])
        sts, short = D.complete_labs(good, L)
        report["models"][tag] = {"n_states_incomplete": short, **D.model_report(sts, L, Lraw)}
    report["primary"] = {**D.primary_blocks(report["models"], ["llama3.1-8b", "mistral-7b-v0.3"], set()),
                         "futility": report["encounter"]["futility"]}
    report["stage2_feed"] = {t: D.stage2_feed(m["disagreements"]) for t, m in report["models"].items()}
    return report


def worker_agent_exposure() -> dict:
    """scripts/decisionsim_agent_exposure.py (main) main(), minus file I/O. Its `frozen` input is, as in the original,
    the Stage 1b analysis metrics: notes/decisionsim_agent_metrics.json, byte-identical to the analysis run's
    metrics.json and itself recomputed by the decisionsim_agent study above."""
    import importlib.util

    D, labs, recs = _agent_inputs()
    spec = importlib.util.spec_from_file_location("dx_exposure", Path(sys.path[0]) / "scripts" / "decisionsim_agent_exposure.py")
    X = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(X)
    assert X.D is D
    frozen = json.loads((NOTES / "decisionsim_agent_metrics.json").read_text(encoding="utf-8"))
    good = [s for s in labs if D.usable(s)]
    res: dict = {"meta": {"note": "notes/decisionsim_agent_exposure.md (exploratory)", "n_usable": len(good)}}
    prim, t1 = D.views(good, D.PRIMARY_LIST), D.views(good, D.T1_LIST)
    res["exposure"] = {"primary": X.exposure(prim), "t1": X.exposure(t1)}
    res["models"] = {}
    for t in X.MODELS:
        L, Lraw = D.scores_by_arm(recs[t])
        sts, short = D.complete_labs(good, L)
        res["models"][t] = {"n_states_incomplete": short,
                            "primary": X.model_block(D.views(sts, D.PRIMARY_LIST), L, Lraw, frozen["models"][t]),
                            "t1_sensitivity": X.model_block(D.views(sts, D.T1_LIST), L, Lraw, None, full=False)}
    return json.loads(json.dumps(X._r(res), indent=1))


# ---------------- comparison ----------------


def leaves(x, path=""):
    if isinstance(x, dict):
        for k in sorted(x):
            yield from leaves(x[k], f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return type(a) is type(b) and a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float))
                                             and not isinstance(a, bool) and not isinstance(b, bool) and a == b)


def rel(a, b) -> float:
    try:
        if a == b or (math.isnan(a) and math.isnan(b)):
            return 0.0
        return abs(a - b) / max(abs(a), abs(b))
    except TypeError:
        return float("nan")


def compare(name: str, got: dict, committed: dict) -> tuple[int, int, float]:
    skip = re.compile("^(?:" + "|".join(NOT_COMPARED.get(name, ())) + ")") if name in NOT_COMPARED else None
    g, c = dict(leaves(got)), dict(leaves(committed))
    if skip is not None:
        for p in sorted(c):
            if skip.match(p):
                print(f"NOT COMPARED {name}{p} (not in the per-item data)")
        g = {p: v for p, v in g.items() if not skip.match(p)}
        c = {p: v for p, v in c.items() if not skip.match(p)}
    n = m = 0
    worst = 0.0
    for p in sorted(set(g) | set(c)):
        n += 1
        if p not in g or p not in c:
            print(f"MISMATCH {name}{p}: committed {c.get(p, '<missing>')!r} recomputed {g.get(p, '<missing>')!r}")
            continue
        if same(g[p], c[p]):
            m += 1
            print(f"MATCH {name}{p} = {c[p]!r}")
        else:
            d = rel(g[p], c[p])
            worst = max(worst, d) if d == d else worst
            print(f"MISMATCH {name}{p}: committed {c[p]!r} recomputed {g[p]!r}")
    return n, m, worst


def snapshot_dir(tmp: Path, name: str) -> Path:
    d = tmp / name
    if not d.exists():
        with tarfile.open(SNAPSHOTS / f"{name}.tar.gz") as t:
            t.extractall(tmp, filter="data")
    return d


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        sys.path.insert(0, sys.argv[3])
        res = globals()["worker_" + sys.argv[2]]()
        Path(sys.argv[4]).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")  # as wf.util.write_json
        return 0
    t0 = time.time()
    total = matched = 0
    worst = 0.0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        only = sys.argv[1:]  # optional: study names to run (default: all)
        for study, (worker, (kind, code), metrics) in STUDIES.items():
            if only and study not in only:
                continue
            code_dir = snapshot_dir(tmp, code) if kind == "snapshot" else TOP
            out = tmp / f"{study}.json"
            subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--worker", worker, str(code_dir),
                            str(out)], check=True, cwd=str(tmp))
            got = json.loads(out.read_text())
            committed = json.loads((NOTES / metrics).read_text())
            n, m, w = compare(metrics, got, committed)
            print(f"verifiers/{metrics}: {n} compared, {m} match (max relative difference {w:g})")
            total, matched, worst = total + n, matched + m, max(worst, w)
    print(f"verifiers: {total} compared, {matched} match (max relative difference {worst:g}); "
          f"{time.time() - t0:.0f} s")
    return 0 if total == matched else 1


if __name__ == "__main__":
    sys.exit(main())
