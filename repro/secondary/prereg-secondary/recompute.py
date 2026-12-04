"""Recompute the prereg-secondary group's committed metrics from per-item numbers, on a CPU.

    python repro/secondary/prereg-secondary/recompute.py [--quiet]

Run from the top of the repository (or the extracted submission ZIP). Python 3.11 with numpy, scipy, PyYAML
(repro/requirements-rq2.txt); no GPU, no network.

1. notes/audit_metrics.json (2026-11-20 audit analyses; run audit_analysis, commit 28b4d30). The body of
   wf.audit.run_audit_analysis is rerun with this repository's own functions (exclusion_flow, items_per_game,
   twin_plan_wins_report, seen_without_split, headline_ratios, size_yes_shares, first_token_report,
   top_candidate_ties), without its file I/O. Items and the RQ2 scores come from repro/rq2-headline-inputs.tar.gz;
   the other scores from data/ (see data/SOURCES.json and README.md).
2. notes/rq1_v2_metrics.json (run rq1_analysis_v2, 28b4d30, final parser) and notes/rq1_metrics.json (run
   rq1_analysis, de40795, first parser): the body of wf.rq1.run_rq1_analysis for the two few-shot models, on scores
   from data/ and written-prediction class labels computed by extract.py with each commit's parser. Not compared:
   the Word2World blocks (per_model/w2w-*, not shipped) and per_model/<model>/rq2_secondary (scores only; recomputed
   by the alfworld-readouts group).
3. notes/rq3_metrics.json (runs rq3 and rq3_analysis, ddeabc2): the design check of wf.rq3.run_rq3_analysis and
   wf.analysis.rq3_stats.rq3_summary on the episodes rebuilt from data/.

Floats must be equal; a relative difference up to 1e-9 is printed as MATCH with the difference and counted in the
summary's maximum, anything larger is a MISMATCH. Exits 1 on any mismatch. Not compared: `provenance` (paths, hosts,
times of the original run) and the parts listed in README.md as not covered.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = HERE.parents[2]
DATA = HERE / "data"
GROUP = "prereg-secondary"
REL_TOL = 1e-9
INPUTS = TOP / "repro" / "rq2-headline-inputs.tar.gz"
ITEM_SOURCES = ("rq12_transitions_s0", "rq12_transitions_s1", "rq12_transitions_s2")
QUIET = "--quiet" in sys.argv
sys.path.insert(0, str(TOP))


def rows(name: str) -> list[dict]:
    with gzip.open(DATA / name, "rt", encoding="utf-8") as f:
        cols = json.loads(f.readline())["columns"]
        return [dict(zip(cols, json.loads(line))) for line in f]


def unpack(dest: Path) -> None:
    with tarfile.open(INPUTS, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.split("/")[0] in ITEM_SOURCES + ("rq2_score",)
                   and m.name.endswith(("transitions.jsonl", "scoring.jsonl", "config.json", "git_sha", "STATUS.md"))]
        for m in members:
            if m.name.startswith("/") or ".." in m.name.split("/"):
                raise SystemExit(f"unsafe path in archive: {m.name}")
        tf.extractall(dest, members=members, filter="data")


class Compare:
    def __init__(self) -> None:
        self.n = self.match = 0
        self.max_rel = 0.0

    def out(self, s: str) -> None:
        if not QUIET or s.startswith("MISMATCH"):
            print(s)

    def leaf(self, path: str, got, exp) -> None:
        self.n += 1
        if isinstance(got, (int, float)) and isinstance(exp, (int, float)) and not isinstance(got, bool) \
                and not isinstance(exp, bool) and (isinstance(got, float) or isinstance(exp, float)):
            got, exp = float(got), float(exp)
            if got == exp or (math.isnan(got) and math.isnan(exp)):
                self.match += 1
                self.out(f"MATCH {path} = {exp!r}")
                return
            rel = abs(got - exp) / max(abs(got), abs(exp)) if not (math.isnan(got) or math.isnan(exp)) else math.inf
            self.max_rel = max(self.max_rel, rel)
            if rel <= REL_TOL:
                self.match += 1
                self.out(f"MATCH {path} = {exp!r} (recomputed {got!r}, relative difference {rel:.1e})")
            else:
                self.out(f"MISMATCH {path}: recomputed {got!r}, committed {exp!r} (relative difference {rel:.1e})")
            return
        if type(got) is type(exp) and got == exp:
            self.match += 1
            self.out(f"MATCH {path} = {exp!r}")
        else:
            self.out(f"MISMATCH {path}: recomputed {got!r}, committed {exp!r}")

    def walk(self, got, exp, path: str) -> None:
        if isinstance(got, dict) and isinstance(exp, dict):
            for k in sorted(set(got) | set(exp)):
                if k not in got or k not in exp:
                    self.n += 1
                    self.out(f"MISMATCH {path}/{k}: only in the {'committed' if k in exp else 'recomputed'} file")
                else:
                    self.walk(got[k], exp[k], f"{path}/{k}")
        elif isinstance(got, list) and isinstance(exp, list):
            if len(got) != len(exp):
                self.n += 1
                self.out(f"MISMATCH {path}: list lengths {len(got)} (recomputed) and {len(exp)} (committed)")
                return
            for i, (a, b) in enumerate(zip(got, exp)):
                self.walk(a, b, f"{path}[{i}]")
        else:
            self.leaf(path, got, exp)


def roundtrip(obj):
    return json.loads(json.dumps(obj, sort_keys=True))


# ---------------- 1. audit analyses ----------------

def audit_report(tmp: Path) -> tuple[dict, list[str]]:
    """wf.audit.run_audit_analysis without its file I/O; config: inputs rq1_score, rq1v_score, rq1x_score, rq2_score,
    size_scores qwen3-{0.6b,1.7b,4b,8b,14b,32b}, thinking_probe; sources rq12_transitions_s0..s2; thinking_n_items 1000."""
    import hashlib

    from wf import audit as Au
    from wf import rq1x, thinking
    from wf.rq2 import load_items, primary_set
    from wf.util import read_jsonl

    transitions = load_items(tuple(str(tmp / s) for s in ITEM_SOURCES))
    games = {t["id"]: t["game_id"] for t in transitions}
    primary = primary_set(transitions)
    xsets = rq1x.rq1x_sets(transitions)
    report: dict = {"exclusion_flow": Au.exclusion_flow(transitions), "items_per_game": Au.items_per_game(primary),
                    "twin_plan_wins": Au.twin_plan_wins_report(transitions)}
    rq2 = [s for p in sorted((tmp / "rq2_score").glob("shard_*_of_*")) for s in read_jsonl(p / "scoring.jsonl")]
    report["seen_without_object"] = Au.seen_without_split(
        primary, {m: [s for s in rq2 if s["model"] == m and s["condition"] in ("aligned", "swapped")] for m in Au.FEWSHOT})

    def scores(name: str) -> list[dict]:
        return [{**r, "game_id": games[r["transition_id"]]} for r in rows(name)]

    rq1 = scores("rq1_score.jsonl.gz")
    rq1x_scores = scores("rq1x_score.jsonl.gz")
    # checks.jsonl stores the object name; data/ keeps sha256("tw|"+name)[:12], mapped back through the items' goal objects
    names = {o for t in transitions for o in (t.get("goal_object"), t.get("swapped_goal_object")) if o}
    unhash = {hashlib.sha256(("tw|" + o).encode()).hexdigest()[:12]: o for o in names}
    checks = [{"model": c["model"], "object": unhash.get(c["object_sha12"], "#" + c["object_sha12"]),
               "correct": c["correct"]} for c in rows("rq1x_checks.jsonl.gz")]
    think = rows("thinking_probe.jsonl.gz")
    think_items = thinking.sample_items(xsets["primary"], 1000)
    report["ratios"] = Au.headline_ratios(xsets["primary"], primary, rq1, rq1x_scores, checks, think, think_items)
    sizes: dict[str, list[dict]] = {}
    for r in scores("size_scores.jsonl.gz"):
        sizes.setdefault(r["model"], []).append(r)
    order = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-14b", "qwen3-32b", "qwen3-4b", "qwen3-8b")  # config order
    sizes = {t: sizes[t] for t in order}
    report["size_yes_share"] = Au.size_yes_shares(sizes, xsets["primary"], xsets["successes"])
    first = {"rq2_score": Au.first_token_report(rq2)}
    rq1v = scores("rq1v_score.jsonl.gz")
    ties = {}
    cands = xsets["primary"] + xsets["successes"]
    for role, sc, arms in (("rq1x_score", rq1 + rq1x_scores, ("aligned", "absent")),
                           ("rq1v_score", rq1v, ("yn_aligned", "yn_absent"))):
        ties[role] = {m: {a: Au.top_candidate_ties(Au._by(sc, m), cands, a) for a in arms} for m in Au.FEWSHOT}
    report["first_token"] = {"by_source": first, "top_candidate_ties": ties}
    report["not_computed"] = {}
    not_covered = ["/first_token/by_source/rq1_score", "/first_token/by_source/rq1v_score",
                   "/first_token/by_source/rq1x_score"] + [f"/first_token/by_source/size_score_{t}" for t in order]
    return report, not_covered


# ---------------- 2. RQ1 written-prediction lean and RQ2 secondary decompositions ----------------

def rq1_report(tmp: Path, label: str) -> dict:
    """wf.rq1.run_rq1_analysis without its file I/O, for the two few-shot models only (config models also listed the
    Word2World checkpoints, whose records are not shipped). `label` picks the written-prediction class column:
    class_parser_28b4d30 (rq1_analysis_v2, notes/rq1_v2_metrics.json) or class_parser_de40795 (rq1_analysis,
    notes/rq1_metrics.json); the classes were computed by extract.py with that commit's parse_prediction."""
    import statistics

    from wf import rq1 as R
    from wf.analysis.stats import asymmetry_A
    from wf.rq2 import load_items
    sets = R.rq1_sets(load_items(tuple(str(tmp / s) for s in ITEM_SOURCES)))
    failures, successes, primary = sets["failures"], sets["successes"], sets["primary"]
    items = failures + successes
    games = {t["id"]: t["game_id"] for t in load_items(tuple(str(tmp / s) for s in ITEM_SOURCES))}
    scores = rows("rq1_score.jsonl.gz")  # (model, item, condition) keys for the missing-score count
    gens = [{"model": r["model"], "transition_id": r["transition_id"], "condition": r["condition"],
             "generated_class": r[label], "game_id": games[r["transition_id"]]} for r in rows("rq1_prediction_labels.jsonl.gz")]
    models = [m for m in R.MODELS if m[1] in ("qwen3-8b-fewshot", "llama3.1-8b-fewshot")]
    wanted_g = {(tag, t["id"], a) for _, tag, ft in models for t in items for a in (R.FT_GEN_ARMS if ft else R.FEWSHOT_GEN_ARMS)}
    wanted_s = {(tag, t["id"], a) for _, tag, ft in models for t in primary for a in (R.FT_SCORE_ARMS if ft else R.FEWSHOT_SCORE_ARMS)}
    missing = (len(wanted_g - {(g["model"], g["transition_id"], g["condition"]) for g in gens}),
               len(wanted_s - {(s["model"], s["transition_id"], s["condition"]) for s in scores}))
    per_model: dict = {}
    for _, tag, ft in models:
        mg = [g for g in gens if g["model"] == tag]
        rep: dict = {"rq1_history_only": R._rq1_block(R._as_aligned(mg, "aligned"), items, failures)}
        rep["rq1_full_state"] = R._rq1_block(R._as_aligned(mg, "aligned_full"), items, failures)
        per_set_A = {f"set{k}": asymmetry_A(R._as_aligned(mg, arm), items)["A"]
                     for k, arm in ((1, "aligned"), (2, "aligned_set2"), (3, "aligned_set3"))}
        rep["A_per_example_set"] = per_set_A
        rep["A_sd_across_sets"] = statistics.stdev(per_set_A.values()) if all(x == x for x in per_set_A.values()) else float("nan")
        rep["H1_history_vs_full_state"] = R.a_difference(R._as_aligned(mg, "aligned"), R._as_aligned(mg, "aligned_full"),
                                                         items, absolute=True)
        rep["H1_history_vs_full_state_signed"] = R.a_difference(R._as_aligned(mg, "aligned"), R._as_aligned(mg, "aligned_full"),
                                                                items, absolute=False)
        # rq2_secondary (R._secondary, scores only) is recomputed by the alfworld-readouts group; not repeated here
        per_model[tag] = rep
    qwen, llama = (R._as_aligned([g for g in gens if g["model"] == m], "aligned") for m in R.FEWSHOT)
    return {"items": {"n_failures": len(failures), "n_successes": len(successes), "n_primary": len(primary),
                      "n_games": len({t["game_id"] for t in items}), "missing_predictions": missing[0],
                      "missing_scores": missing[1], "parser_version": None},
            "H1_llama_minus_qwen": R.a_difference(llama, qwen, items, absolute=False),
            "per_model": per_model}


# ---------------- 3. RQ3 injected-error study ----------------

def rq3_report() -> dict:
    """wf.rq3.run_rq3_analysis without its file I/O: the design check (every planned episode present once), then
    wf.analysis.rq3_stats.rq3_summary(episodes, step_cap, seed=C.RNG_SEED) on the rebuilt episodes."""
    from wf import constants as C
    from wf.analysis.rq3_stats import rq3_summary
    from wf.rq3 import episode_key, game_jobs

    recs = [r["episode"] for r in rows("rq3_episodes.jsonl.gz")]
    meta = recs.pop()["_meta"]
    episodes = []
    for r in recs:
        ep = {k: v for k, v in r.items() if k not in ("executed", "proposal_format_error", "executed_format_error")}
        ep["trace"] = [{"executed": x, "proposal_format_error": bool(p), "executed_format_error": bool(e)}
                       for x, p, e in zip(r["executed"], r["proposal_format_error"], r["executed_format_error"])]
        episodes.append(ep)
    seeds = [int(s) for s in meta["schedule_seeds"]]
    expected = {job for g in meta["games"] for job in game_jobs(g, seeds)}
    keys = [episode_key(ep) for ep in episodes]
    if set(keys) != expected or len(keys) != len(set(keys)):
        raise SystemExit(f"RQ3 episodes do not match the design: {len(set(keys))} distinct of {len(expected)}")
    return rq3_summary(episodes, step_cap=int(meta.get("step_cap") or C.STEP_CAP), seed=C.RNG_SEED)


def strip_added(got, exp, path: str = "", found: list | None = None) -> list:
    """Remove `n_dropped` where the committed file has none: main's wf.analysis.stats.cluster_bootstrap gained that key
    (number of resamples with an undefined statistic) in commit 8bb87cf, after the RQ3 analysis ran at ddeabc2. Its
    values are returned so the caller can show them; nothing else in the function changed."""
    found = [] if found is None else found
    if isinstance(got, dict) and isinstance(exp, dict):
        if "n_dropped" in got and "n_dropped" not in exp:
            found.append((path, got.pop("n_dropped")))
        for k in got:
            if k in exp:
                strip_added(got[k], exp[k], f"{path}/{k}", found)
    elif isinstance(got, list) and isinstance(exp, list):
        for i, (a, b) in enumerate(zip(got, exp)):
            strip_added(a, b, f"{path}[{i}]", found)
    return found


def drop(d: dict, paths: list[str]) -> None:
    for p in paths:
        parts = p.strip("/").split("/")
        x = d
        for k in parts[:-1]:
            x = x.get(k, {})
        x.pop(parts[-1], None)


def main() -> int:
    start = time.time()
    total = Compare()
    with tempfile.TemporaryDirectory() as tmp:
        unpack(Path(tmp))
        got, not_covered = audit_report(Path(tmp))
    exp = json.loads((TOP / "notes" / "audit_metrics.json").read_text())
    got = roundtrip(got)
    drop(exp, ["/provenance"] + not_covered)
    c = Compare()
    c.walk(got, exp, "audit_metrics.json")
    print(f"audit_metrics.json: {c.n} compared, {c.match} match (max relative difference {c.max_rel:.1e}); "
          f"not compared: provenance, {', '.join(not_covered)}")
    for k in ("n", "match"):
        setattr(total, k, getattr(total, k) + getattr(c, k))
    total.max_rel = max(total.max_rel, c.max_rel)

    from wf.tools.parser_audit import parser_version
    sources = json.loads((DATA / "SOURCES.json").read_text())
    old_parser = next(x["parser_version"] for x in sources["_rq1_parsers"] if x["commit"] == "de40795")
    for fname, label, pv, how in (
            ("rq1_v2_metrics.json", "class_parser_28b4d30", parser_version(), "this repository's parser_version()"),
            ("rq1_metrics.json", "class_parser_de40795", old_parser, "the de40795 parser's version, recorded by extract.py")):
        with tempfile.TemporaryDirectory() as tmp:
            unpack(Path(tmp))
            got = rq1_report(Path(tmp), label)
        got["items"]["parser_version"] = pv
        exp = json.loads((TOP / "notes" / fname).read_text())
        w2w = sorted(k for k in exp.get("per_model", {}) if k.startswith("w2w-"))
        drop(exp, ["/provenance"] + [f"/per_model/{k}" for k in w2w]
             + [f"/per_model/{k}/rq2_secondary" for k in exp.get("per_model", {}) if not k.startswith("w2w-")])
        got = roundtrip(got)
        added = strip_added(got, exp)
        c = Compare()
        c.walk(got, exp, fname)
        print(f"{fname}: {c.n} compared, {c.match} match (max relative difference {c.max_rel:.1e}); not compared: "
              f"provenance, {', '.join('per_model/' + k for k in w2w)} (Word2World checkpoints, not shipped), "
              f"per_model/<few-shot model>/rq2_secondary (recomputed by the alfworld-readouts group); "
              f"parser_version taken from {how}"
              + (f"; {len(added)} `n_dropped` keys from main's cluster_bootstrap left out (values "
                 f"{sorted({v for _, v in added})})" if added else ""))
        for k in ("n", "match"):
            setattr(total, k, getattr(total, k) + getattr(c, k))
        total.max_rel = max(total.max_rel, c.max_rel)

    exp = json.loads((TOP / "notes" / "rq3_metrics.json").read_text())
    drop(exp, ["/provenance"])
    got = roundtrip(rq3_report())
    added = strip_added(got, exp)
    c = Compare()
    c.walk(got, exp, "rq3_metrics.json")
    print(f"rq3_metrics.json: {c.n} compared, {c.match} match (max relative difference {c.max_rel:.1e}); "
          f"not compared: provenance; {len(added)} `n_dropped` keys added by main's cluster_bootstrap after "
          f"ddeabc2 left out (values: {sorted({v for _, v in added})})")
    for k in ("n", "match"):
        setattr(total, k, getattr(total, k) + getattr(c, k))
    total.max_rel = max(total.max_rel, c.max_rel)
    print(f"{GROUP}: {total.n} compared, {total.match} match (max relative difference {total.max_rel:.1e}) "
          f"[{time.time() - start:.0f} s]")
    return 0 if total.n == total.match else 1


if __name__ == "__main__":
    sys.exit(main())
