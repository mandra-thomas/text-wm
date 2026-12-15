"""Paper A, ALFWorld studies 6 and 7 (wf/paperA): builder on the mock server, classifier, gates, parser audit, the
analysis on planted effects, and the GPU driver end to end with a mock scorer. Runs in well under a minute."""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import pytest

from wf.paperA import analysis as A
from wf.paperA import build as B
from wf.paperA import common as K
from wf.paperA import composition as C
from wf.paperA import gates as G
from wf.paperA import models as M
from wf.paperA import parser_audit as P
from wf.paperA.classify import classify, success_prefix


# ---------------- builder (mock ALFWorld server) ----------------

@pytest.fixture(scope="module")
def built(tmp_path_factory):
    import os

    os.environ["WF_MOCK_ENV"] = "1"
    out = tmp_path_factory.mktemp("pa") / "items"
    assert B.main(["build", "--partition", "practice", "--out-dir", str(out), "--limit-games", "4"]) == 0
    assert B.main(["build", "--partition", "eval", "--out-dir", str(out), "--limit-games", "24"]) == 0
    return out


def test_build_items_are_hashed_unique_and_determined(built):
    for part in ("practice", "eval"):
        items = K.load_items(built / f"items_{part}.jsonl", (built / f"items_{part}.sha256").read_text().strip())
        assert items and all(t["context_determined"] for t in items)
        for t in items:
            assert not (set(t["line_objects"]) & B._interacted(t["history_text"])), t["id"]  # goal-agnostic
            assert t["goal_object"] != t["swapped_goal_object"]
            assert t["swapped_goal_object"] != t["real_goal_object"]
            assert (t["outcome"] == "success") == (t["true_obs"].strip() != K.NOOP)
            assert t["candidates"]["o_minus"] == K.NOOP and t["candidates"]["o_plus"] != K.NOOP


def test_build_kinds_chain_and_cue_balance(built):
    items = K.load_items(built / "items_eval.jsonl")
    by = {t["id"]: t for t in items}
    for t in items:
        if t["kind"] == "S":
            ft = by[f"{t['pair_id']}|Ft"]
            assert t["history_text"].startswith(ft["history_text"]) and t["action"] == ft["action"]
            assert t["true_obs"] == t["candidates"]["o_plus"]
        if t["kind"] in ("S2", "M2"):
            assert t["history_pairs"][-1] == [B.CUE_ACTION, B.CUE_OBS] and B.uninformative(B.CUE_OBS)
            assert not t["last_obs_mentions_object"]
        if t["kind"] == "S2":  # review finding 2: matched length and sighting distance, two inventory steps
            m2 = by[f"{t['pair_id']}|M2"]
            assert t["history_pairs"][-2] == [B.CUE_ACTION, B.CUE_OBS]
            assert t["history_len"] == m2["history_len"]
            assert t["sighting_distance"] == m2["sighting_distance"] == 3
        assert B.item_swap_rule_ok(t), t["id"]  # review finding 1
        if t["kind"] == "C":
            assert tuple(t["rq2_cell"].split("|")) in C.RQ2_CELLS
    kinds = {t["kind"] for t in items}
    assert {"C", "Ft", "S", "M", "S2", "M2"} <= kinds


def test_build_is_deterministic_and_strata_alternate(built, tmp_path):
    import os

    os.environ["WF_MOCK_ENV"] = "1"
    assert B.main(["build", "--partition", "eval", "--out-dir", str(tmp_path), "--limit-games", "24"]) == 0
    assert (tmp_path / "items_eval.sha256").read_text() == (built / "items_eval.sha256").read_text()
    raw = K.read_jsonl(built / "build_raw_eval.jsonl")
    for r in raw:  # a game keeps items only if both strata could be built; then the seeded coin decides
        if r["items"]:
            assert r["stratum"] in ("real", "assigned")
        else:
            assert r["status"].startswith(("not_eligible_both_strata", "no_items", "error", "mapping_mismatch"))
    for t in K.load_items(built / "items_eval.jsonl"):
        assert (t["task_line"] == t["real_task_line"]) == (t["stratum"] == "real")


def test_practice_and_eval_partitions_respect_used_games():
    used = K.used_games()
    assert "valid_train" not in used["splits_used_whole"] and not used["valid_train"]
    assert {"valid_seen", "valid_unseen"} <= set(used["splits_used_whole"])
    from wf.scoring.prompts import WM_FEWSHOT_GAMES

    assert {g for gs in WM_FEWSHOT_GAMES.values() for g in gs} <= set(used["train"])
    games = B.practice_games([f"train/{i}" for i in range(2420)], used)
    assert len(games) == K.N_PRACTICE_GAMES and not set(games) & set(used["train"])
    assert K.EVAL_SPLIT == "valid_train"


def test_policy_never_sees_the_task():
    import inspect

    sig = inspect.signature(B.policy_action)
    assert "task" not in " ".join(sig.parameters)

    class F:
        location, closed, holding = "drawer 1", {"drawer 1"}, None
    assert B.policy_action(["open drawer 1", "go to sofa 1"], F, set(), 0.9, 0.9, lambda s: s[0]) == "open drawer 1"


def test_composition_sample_favours_rq2_cells():
    cands = [{"s": 0, "action": "take a 1 from b 1", "reason": "away_from_receptacle_never_moved"}] * 1 + \
            [{"s": 2, "action": f"take a 1 from c {i}", "reason": "contents_or_open_state"} for i in range(5)] + \
            [{"s": 2, "action": "look", "reason": "already_there"}]
    picks = B.composition_sample(cands, 3, random.Random(1))
    assert len(picks) == 3 and all(p["reason"] != "already_there" for p in picks)


def test_composition_weights_reproduce_rq2_shares():
    cells = [("0", "take", "away_from_receptacle_never_moved")] * 10 + [("1-3", "take", "contents_or_open_state")] * 90
    w, cov = C.weights(cells)
    a = sum(x for x, c in zip(w, cells) if c[0] == "0") / sum(w)
    want = C.RQ2_CELLS[cells[0]] / (C.RQ2_CELLS[cells[0]] + C.RQ2_CELLS[cells[-1]])
    assert abs(a - want) < 1e-9 and abs(sum(w) / len(w) - 1) < 1e-9
    assert C.RQ2_TOTAL == 4666 and cov["uncovered_cells"]
    w2, cov2 = C.weights(cells[:3] + cells[10:])  # a cell with fewer than 5 items gets weight 0 (review finding 15)
    assert all(x == 0 for x in w2[:3]) and cov2["thin_cells_dropped"]


# ---------------- classifier, gates, audit ----------------

def test_classifier_reads_the_engine_reply_prefix():
    r = "You move the apple 1 to the fridge 1."
    assert success_prefix("move apple 1 to fridge 1", r) == "You move the apple 1"
    assert classify("You move the apple 1 to the fridge 1.", "move apple 1 to fridge 1", r)["exact"]
    assert classify("You move the apple 1 to the countertop 1.", "move apple 1 to fridge 1", r)["cls"] == "success"
    assert classify("You move the apple 12 to the fridge 1.", "move apple 1 to fridge 1", r)["cls"] == "other"
    assert classify("Nothing happens.\nmore", "move apple 1 to fridge 1", r)["cls"] == "failure"
    assert classify("", "move apple 1 to fridge 1", r)["cls"] == "other"
    assert classify("thinking...", "move apple 1 to fridge 1", r, thinking=True)["unfinished"]
    assert classify("x</think>\n\nNothing happens.", "move apple 1 to fridge 1", r, thinking=True)["cls"] == "failure"


def test_auc_and_scoring_gate():
    assert G.auc([1, 2], [0, -1]) == 1.0 and G.auc([0], [0]) == 0.5
    items = {f"i{k}": {"outcome": "success" if k < 10 else "failure"} for k in range(40)}
    good = [{"transition_id": f"i{k}", "condition": "absent", "L": (3.0 if k < 10 else -3.0) + (k % 3)} for k in range(40)]
    assert G.scoring_gate(good, items)["pass"]
    flat = [{**s, "L": 5.0} for s in good]
    assert not G.scoring_gate(flat, items)["pass"]


def _audit_root(tmp_path: Path, wrong: int) -> tuple[Path, Path]:
    root = tmp_path
    items = []
    for k in range(70):
        t = {"id": f"g|X|C{k}", "action": f"take apple {k} from drawer 1", "history_text": "h", "task_line": "x",
             "swapped_task_line": "y", "goal_object": "apple", "swapped_goal_object": "pear", "true_obs": "t",
             "candidates": {"o_plus": f"You pick up the apple {k} from the drawer 1.", "o_minus": K.NOOP}}
        t["item_hash"] = K.item_hash(t)
        items.append(t)
    (root / "items").mkdir(parents=True)
    K.write_jsonl_atomic(root / "items" / "items_practice.jsonl", items)
    (root / "items" / "items_practice.sha256").write_text(K.sha256_file(root / "items" / "items_practice.jsonl"))
    for m in M.CO_PRIMARY:
        gens = []
        for k, t in enumerate(items):
            for mode, n in (("greedy", 1), ("sample", 4)):
                for j in range(n):
                    succ = (k + j) % 2 == 0
                    text = t["candidates"]["o_plus"] if succ else K.NOOP
                    gens.append({"item_id": t["id"], "arm": "absent", "mode": mode, "k": j, "text": text,
                                 "outcome": "success" if k < 35 else "failure",
                                 **classify(text, t["action"], t["candidates"]["o_plus"])})
        K.write_jsonl_atomic(root / "runs" / m / "practice_gens.jsonl", gens)
        ev = []
        for k in range(30):  # evaluation C items, greedy, both lines pooled; 10 of each class
            t = items[k]
            text = [t["candidates"]["o_plus"], K.NOOP, "You see a cat."][k % 3]
            ev.append({"item_id": t["id"], "arm": ("aligned", "swapped")[k % 2], "mode": "greedy", "k": 0, "kind": "C",
                       "text": text, **classify(text, t["action"], t["candidates"]["o_plus"])})
        K.write_jsonl_atomic(root / "runs" / m / "eval_greedy.jsonl", ev)
    rec = P.export(root, M.CO_PRIMARY)
    assert rec["n"] == 2 * (2 * 2 * P.N_PER_CELL + 30)
    key = K.read_jsonl(root / "audit" / "key.jsonl")
    with (root / "audit" / "blind_sample.csv").open() as fh:
        head = next(csv.reader(fh))
    assert head == ["audit_id", "action", "success_reply", "generated_text"]  # nothing of the classifier or the line
    lab = root / "labels.csv"
    with lab.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["audit_id", "label"])
        for i, r in enumerate(key):
            flip = {"success": "failure", "failure": "success"}.get(r["cls"], "other")
            w.writerow([r["audit_id"], flip if i < wrong else r["cls"]])
    return root, lab


def test_parser_audit_certifies_and_refuses(tmp_path):
    root, lab = _audit_root(tmp_path / "a", 0)
    assert P.certify(root, lab)["pass"] and P.certified(root)
    assert P.certified(root, "qwen3-8b") and not P.certified(root, "gemma4-31b-it")
    root2, lab2 = _audit_root(tmp_path / "b", 3)  # 3 reversals of 180 = 1.7% > 1%
    out = P.certify(root2, lab2)
    assert not out["pass"] and any("reversals" in p for p in out["problems"])


# ---------------- analysis on planted effects ----------------

def _synthetic_root(tmp_path: Path, effect: float, link: bool, spec_shift: float = 0.0, seed: int = 0,
                    certify: bool = True) -> Path:
    """40 games x the design's 15 items; L(aligned) - L(swapped) = effect + noise on failures (C, M, M2, Ft),
    effect - spec_shift on successes; greedy generations follow the item's aligned/swapped L when link, else a coin."""
    rng = random.Random(seed)
    root = tmp_path
    cells = list(C.RQ2_CELLS)
    items, order = [], [f"valid_train/{g}" for g in range(40)]
    for gi, g in enumerate(order):
        def mk(kind, k, outcome, cell=None, role="X"):
            t = {"id": f"{g}|{role}|{kind}{k}", "pair_id": f"{g}|{role}", "game_id": g, "kind": kind, "role": role,
                 "outcome": outcome, "stratum": "real" if gi % 2 == 0 else "assigned",
                 "history_len": int(cell[0].split("-")[0].rstrip("+")) if cell else 5,
                 "rq2_cell": "|".join(cell) if cell else None, "action": f"take apple {k} from drawer 1",
                 "action_object": f"apple {k}",
                 "history_text": f"{g}{kind}{k}", "task_line": "a", "swapped_task_line": "b", "goal_object": "apple",
                 "swapped_goal_object": "pear", "true_obs": "x", "last_obs_mentions_object": kind in ("S", "M"),
                 "candidates": {"o_plus": f"You pick up the apple {k} from the drawer 1.", "o_minus": K.NOOP}}
            t["item_hash"] = K.item_hash(t)
            return t
        for k in range(8):
            items.append(mk("C", k, "failure", cells[rng.randrange(len(cells))]))
        for kind, out in (("Ft", "failure"), ("S", "success"), ("M", "failure"), ("S2", "success"), ("M2", "failure")):
            items.append(mk(kind, 0, out))
        items.append(mk("WF", 0, "failure", role="W"))
        items.append(mk("WS", 0, "success", role="W"))
    for t in items:
        t["id"] = t["id"] if t["kind"] == "C" else f"{t['pair_id']}|{t['kind']}"
        t["item_hash"] = K.item_hash(t)
    d = root / "items"
    d.mkdir(parents=True)
    K.write_jsonl_atomic(d / "items_eval.jsonl", items)
    (d / "items_eval.sha256").write_text(K.sha256_file(d / "items_eval.jsonl"))
    K.write_json_atomic(d / "build_report_eval.json", {"game_order": order})
    from wf.paperA.run import arms_for

    vg = set(order[:K.N_VALIDITY_GAMES])
    for m in M.CO_PRIMARY:
        scores, gens = [], []
        for t in items:
            y = t["outcome"] == "success"
            base = (2.5 if y else -2.5) + rng.gauss(0, 1.0)
            eff = 0.0 if t["role"] == "W" else (effect - (spec_shift if y else 0.0)) * (1 + 0.3 * rng.gauss(0, 1))
            L = {"aligned": base + eff / 2, "swapped": base - eff / 2, "absent": base}
            L.update({"aligned_plus": L["aligned"], "swapped_plus": L["swapped"],
                      "yn_aligned": L["aligned"], "yn_swapped": L["swapped"], "yn_absent": base})
            for arm in arms_for(t, vg):
                scores.append({"transition_id": t["id"], "condition": arm, "L": L[arm], "L_first": L[arm] / 2,
                               "logp_first_minus": math.log(1 - A.sig(L[arm]) * 0.98), "item_hash": t["item_hash"]})
            for arm in ("aligned", "swapped") + (("absent",) if t["game_id"] in vg else ()):
                p = A.sig(L[arm]) if link else 0.5
                succ = rng.random() < p
                text = t["candidates"]["o_plus"] if succ else K.NOOP
                gens.append({"item_id": t["id"], "arm": arm, "mode": "greedy", "k": 0, **classify(text, t["action"], t["candidates"]["o_plus"])})
                if t["game_id"] in vg and arm != "absent":
                    for j in range(4):
                        s2 = rng.random() < p
                        tx = t["candidates"]["o_plus"] if s2 else K.NOOP
                        gens.append({"item_id": t["id"], "arm": arm, "mode": "sample", "k": j,
                                     **classify(tx, t["action"], t["candidates"]["o_plus"])})
        rd = root / "runs" / m
        K.write_jsonl_atomic(rd / "eval_scores.jsonl", scores)
        K.write_jsonl_atomic(rd / "eval_greedy.jsonl", [g for g in gens if g["mode"] == "greedy" and g["arm"] != "absent"])
        K.write_jsonl_atomic(rd / "validity_gens.jsonl", [g for g in gens if not (g["mode"] == "greedy" and g["arm"] != "absent")])
        K.marker(rd / "DONE", status="ok")
        K.write_json_atomic(root / "gates" / f"{m}.json", {"scoring": {"pass": True}, "generation": {"pass": True}})
    if certify:
        (root / "audit").mkdir()
        (root / "audit" / "key.jsonl").write_text("{}\n")
        K.write_json_atomic(root / "gates" / "parser_audit.json",
                            {"pass": True, "key_sha256": K.sha256_file(root / "audit" / "key.jsonl"),
                             "models": list(M.CO_PRIMARY)})
    return root


@pytest.fixture(autouse=True)
def _small_tiers(monkeypatch):
    monkeypatch.setitem(K.N_SCORED_EVAL_GAMES, "minimal", 40)


def test_planted_effect_is_replicated_and_linked(tmp_path):
    rep = A.analyse(_synthetic_root(tmp_path, effect=3.0, link=True), "minimal", bb=80)
    for m in M.CO_PRIMARY:
        assert rep["study6_primary"][m]["verdict"].startswith("supported"), rep["study6_primary"][m]
        s6 = rep["models"][m]["study6"]
        assert abs(s6["primary"]["estimate"] - 3.0) < 0.6
        assert s6["goal_minus_irrelevant_failure"]["ci"][0] > 0  # W has no effect
        assert s6["specificity_cue_balanced_M2_minus_S2"]["ci"][0] < 0.5 < 3.0  # no planted specificity
    assert rep["study6_primary"]["overall"] == "replicated"
    assert all(v["reading"] == "positive" for v in rep["study7_primary"].values()), rep["study7_primary"]


def test_null_effect_is_not_replicated(tmp_path):
    rep = A.analyse(_synthetic_root(tmp_path, effect=0.0, link=True, seed=3), "minimal", bb=80)
    assert rep["study6_primary"]["overall"] == "not replicated"
    for m in M.CO_PRIMARY:
        assert not rep["study6_primary"][m]["verdict"].startswith("supported")


def test_planted_specificity_and_unlinked_generations(tmp_path):
    rep = A.analyse(_synthetic_root(tmp_path, effect=3.0, link=False, spec_shift=2.5, seed=5), "minimal", bb=80)
    for m in M.CO_PRIMARY:
        sp = rep["models"][m]["study6"]["specificity_cue_balanced_M2_minus_S2"]
        assert sp["ci"][0] > 0.5, sp
    assert all(v["reading"] != "positive" for v in rep["study7_primary"].values()), rep["study7_primary"]


def test_study7_waits_for_the_parser_audit(tmp_path):
    rep = A.analyse(_synthetic_root(tmp_path, effect=3.0, link=True, certify=False), "minimal", bb=30)
    assert rep["study7_primary"] == "pending parser certification"
    assert all(isinstance(rep["models"][m]["study7"], str) for m in M.CO_PRIMARY)
    assert "study6" in rep["models"]["qwen3-8b"]


def test_weighted_permutation_matches_weighted_mean():
    by = {}
    items = []
    for k in range(30):
        t = {"id": f"i{k}", "game_id": f"g{k % 10}", "rq2_cell": "|".join(list(C.RQ2_CELLS)[k % 3])}
        items.append(t)
        by[(t["id"], "aligned")] = {"L": 1.0 + k % 3}
        by[(t["id"], "swapped")] = {"L": 0.0}
    out = A.weighted_effect(by, items, "aligned", "swapped", 50)
    w, _ = C.weights([tuple(t["rq2_cell"].split("|")) for t in items])
    want = sum(wi * (1.0 + k % 3) for k, wi in enumerate(w)) / sum(w)
    assert abs(out["estimate"] - want) < 1e-9


# ---------------- the GPU driver, end to end with a mock scorer ----------------

def _mock_root(built, tmp_path, monkeypatch, n_games=10):
    import shutil

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("WF_MOCK_ENV", "1")
    root = tmp_path
    shutil.copytree(built, root / "items")
    g = B.data_gate(root / "items", n_games)
    g["pass"] = True
    K.write_json_atomic(root / "gates" / "data_gate.json", g)
    from wf.scoring.logodds import LogoddsScorer

    truth = {}
    for part in ("practice", "eval"):
        for t in K.load_items(root / "items" / f"items_{part}.jsonl"):
            truth[(t["action"], "\n".join(t["history_text"].splitlines()[-2:]))] = t["outcome"] == "success"

    def fake(self, messages, candidate):
        last = messages[-1]["content"]
        hist = last.split("History:\n", 1)[1].split("\n\nAction: ", 1)
        act = hist[1].split("\n\n", 1)[0]
        good = truth.get((act, "\n".join(hist[0].splitlines()[-2:])), False)
        lp = -1.0 if (candidate.strip() not in (K.NOOP, "No")) == good else -6.0
        return lp, 3, lp, "x"
    monkeypatch.setattr(LogoddsScorer, "_teacher_force_logprob", fake)
    for tier in ("minimal", "strong"):
        monkeypatch.setitem(K.N_SCORED_EVAL_GAMES, tier, n_games)
    return root


def test_d1_strong_tier_gen_first_then_think_then_score(built, tmp_path, monkeypatch):
    from wf.paperA import run as R

    root = _mock_root(built, tmp_path, monkeypatch)
    for m in ("qwen3.5-9b", "qwen3.8-27b"):
        assert R.main(["full", "--model", m, "--root", str(root), "--tier", "strong", "--stage", "gen"]) == 0
        d = root / "runs" / m
        assert K.has_marker(d / "GEN_DONE") and not (d / "eval_scores.jsonl").exists()
        assert (d / "eval_greedy.jsonl").exists() and (d / "validity_gens.jsonl").exists()
    with pytest.raises(SystemExit):  # the score stage needs this tier's gen stage
        R.main(["full", "--model", "gemma4-31b-it", "--root", str(root), "--tier", "strong", "--stage", "score"])
    assert R.main(["full", "--model", M.THINK, "--root", str(root), "--tier", "strong"]) == 0
    think = K.read_jsonl(root / "runs" / M.THINK / "validity_gens.jsonl")
    assert think and all(g["mode"] == "sample" for g in think)
    assert R.main(["full", "--model", "qwen3.5-9b", "--root", str(root), "--tier", "strong", "--stage", "score"]) == 0
    assert K.has_marker(root / "runs" / "qwen3.5-9b" / "DONE")
    with pytest.raises(SystemExit):  # a DONE of the strong tier never stands for another tier
        R.main(["full", "--model", "qwen3.5-9b", "--root", str(root), "--tier", "preferred"])
    # the generation-only readout (scores of qwen3.8-27b missing) after a certified strong-tier audit
    assert P.main(["export", "--root", str(root), "--tier", "strong"]) == 2  # waits: not every model is DONE
    rep = A.analyse(root, "strong", bb=20)
    assert rep["study6_primary"] == "not applicable (strong tier, reported per model)"
    assert "study7_generation_only" not in rep["models"]["qwen3.8-27b"]  # not certified yet


def test_d1_gate_with_another_game_count_is_refused(built, tmp_path, monkeypatch):
    from wf.paperA import run as R

    root = _mock_root(built, tmp_path, monkeypatch, n_games=10)
    monkeypatch.setitem(K.N_SCORED_EVAL_GAMES, "minimal", 12)
    with pytest.raises(SystemExit):
        R.data_gate_ok(root)


def test_d1_audit_per_tier(tmp_path):
    root, lab = _audit_root(tmp_path / "a", 0)
    assert P.certify(root, lab)["pass"]
    assert P.certified(root, "qwen3-8b") and P.certified(root, "qwen3-8b", "minimal")
    assert not P.certified(root, "qwen3-8b", "strong")
    assert P.audit_dir(root, "strong").name == "audit_strong" and P.audit_gate(root, "strong").name == "parser_audit_strong.json"


def test_run_full_mock_end_to_end_and_resume(built, tmp_path, monkeypatch):
    import shutil

    monkeypatch.setenv("WF_MOCK_SCORE", "1")
    monkeypatch.setenv("WF_MOCK_ENV", "1")
    root = tmp_path
    shutil.copytree(built, root / "items")
    g = B.data_gate(root / "items", 10)
    g["pass"] = True
    K.write_json_atomic(root / "gates" / "data_gate.json", g)
    from wf.scoring.logodds import LogoddsScorer

    # a mock that passes the practice gate: it knows each item's true outcome from the prompt's action and last lines
    truth = {}
    for part in ("practice", "eval"):
        for t in K.load_items(root / "items" / f"items_{part}.jsonl"):
            truth[(t["action"], "\n".join(t["history_text"].splitlines()[-2:]))] = t["outcome"] == "success"

    def fake(self, messages, candidate):
        last = messages[-1]["content"]
        hist = last.split("History:\n", 1)[1].split("\n\nAction: ", 1)
        act = hist[1].split("\n\n", 1)[0]
        good = truth.get((act, "\n".join(hist[0].splitlines()[-2:])), False)
        lp = -1.0 if (candidate.strip() not in (K.NOOP, "No")) == good else -6.0
        return lp, 3, lp, "x"
    monkeypatch.setattr(LogoddsScorer, "_teacher_force_logprob", fake)
    monkeypatch.setitem(K.N_SCORED_EVAL_GAMES, "minimal", 10)
    from wf.paperA import run as R

    assert R.main(["full", "--model", "qwen3-8b", "--root", str(root), "--tier", "minimal"]) == 0
    d = root / "runs" / "qwen3-8b"
    assert K.has_marker(d / "DONE")
    gate = json.loads((root / "gates" / "qwen3-8b.json").read_text())
    assert gate["scoring"]["pass"], gate["scoring"]
    if gate["scoring"]["pass"]:
        n = len(K.read_jsonl(d / "eval_scores.jsonl"))
        assert n > 0 and (d / "eval_greedy.jsonl").exists()
        (d / "DONE").unlink()
        assert R.main(["full", "--model", "qwen3-8b", "--root", str(root), "--tier", "minimal"]) == 0
        assert len(K.read_jsonl(d / "eval_scores.jsonl")) == n  # resume scored nothing twice
    practice = K.read_jsonl(d / "practice_scores.jsonl")
    assert {s["condition"] for s in practice} == set(K.PRACTICE_ARMS)  # contrast-blind


def test_roster_and_tiers():
    assert M.TIERS["minimal"] == ("qwen3-8b", "llama3.1-8b")
    assert set(M.ANCHORS) | set(M.STRONGER) == set(M.TIERS["preferred"])
    assert M.THINK in M.TIERS["expanded"]
    assert M.gpu_constraint("gemma4-31b-it") == "(A100-80GB|gpu-h100|gpu-h200)" and M.job_mem("qwen3-8b") == "64G"
    assert M.gpu_constraint("qwen3.5-9b") == "(gpu-l40s)"
    assert M.TIERS["strong"] == ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it", M.THINK)  # D1
    src = (Path(K.__file__)).read_text()  # D1: the same frozen items, the first 120 games (the fixture patches the dict)
    assert '"minimal": 120, "preferred": 120, "strong": 120' in src


def test_predictions_hash_matches_note_and_code():
    import hashlib

    root = Path(__file__).resolve().parents[1]
    pred = root / "notes" / "research" / "paperA_alfworld_validity_predictions.md"
    h = hashlib.sha256(pred.read_bytes()).hexdigest()
    assert h == K.PREDICTIONS_SHA256
    design = (root / "notes" / "research" / "paperA_alfworld_validity_design.md").read_text()
    assert h in design


def test_d1_generation_only_readout(tmp_path):
    root = _synthetic_root(tmp_path, effect=4.0, link=True, seed=7)
    items = K.load_items(root / "items" / "items_eval.jsonl")
    order = json.loads((root / "items" / "build_report_eval.json").read_text())["game_order"]
    gens = K.read_jsonl(root / "runs" / "qwen3-8b" / "eval_greedy.jsonl") + \
        K.read_jsonl(root / "runs" / "qwen3-8b" / "validity_gens.jsonl")
    out = A.generation_only(gens, items, set(order[:K.N_VALIDITY_GAMES]), 30)
    assert out["greedy_shift_C"]["estimate"] > 0.1 and out["greedy_shift_C"]["n"] > 100
    assert 0 <= out["greedy_accuracy_aligned"]["failures"] <= 1


def test_d1_review_strong_audit_per_model_and_tier_scoped(tmp_path):
    import shutil

    root, _ = _audit_root(tmp_path / "a", 0)
    shutil.copytree(root / "audit", P.audit_dir(root, "strong"))
    key = K.read_jsonl(P.audit_dir(root, "strong") / "key.jsonl")
    lab = root / "labels_strong.csv"
    with lab.open("w", newline="") as fh:  # every qwen3-8b row of class success relabelled failure: qwen3-8b fails
        w = csv.writer(fh)
        w.writerow(["audit_id", "label"])
        for r in key:
            bad = r["model"] == "qwen3-8b" and r["cls"] == "success"
            w.writerow([r["audit_id"], "failure" if bad else r["cls"]])
    out = P.certify(root, lab, "strong")
    assert out["pass"] and out["models"] == ["llama3.1-8b"]
    assert P.certified(root, "llama3.1-8b", "strong") and not P.certified(root, "qwen3-8b", "strong")
    assert not P.certified(root, tier="minimal")  # finding 1: a strong audit never certifies the minimal tier
    assert P.certified(root, tier="strong")


def test_d1_review_gen_scope_export_accepts_gen_done(built, tmp_path, monkeypatch):
    from wf.paperA import run as R

    root = _mock_root(built, tmp_path, monkeypatch)
    for m in ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"):
        assert R.main(["full", "--model", m, "--root", str(root), "--tier", "strong", "--stage", "gen"]) == 0
    assert P.main(["export", "--root", str(root), "--tier", "strong"]) == 2  # the reasoning condition is not DONE
    assert R.main(["full", "--model", M.THINK, "--root", str(root), "--tier", "strong"]) == 0
    assert P.main(["export", "--root", str(root), "--tier", "strong"]) == 0
    key = K.read_jsonl(P.audit_dir(root, "strong") / "key.jsonl")
    assert {r["model"] for r in key} >= {"qwen3.5-9b", M.THINK}
    assert not (root / "audit").exists()  # the minimal tier's audit folder is untouched
