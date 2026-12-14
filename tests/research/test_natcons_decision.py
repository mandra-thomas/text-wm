"""Tests of the matched-state decision-level pipeline (states file, scoring with a mock world model, rules, gates,
stress separation, power). One process, CPU, well under a minute; no archive access needed (the states file is in
the repository)."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pytest

from wf.agent_harm import wm as W
from wf.research.natcons import decision as D
from wf.research.natcons import score as SC
from wf.research.natcons import states as S
from wf.research.natcons.power_decision import Cell, simulate_power
from wf.research.natcons.wm_models import ANCHOR, ROSTER, STRONG

STATES = Path(__file__).resolve().parents[2] / S.STATES_FILE


@pytest.fixture(scope="module")
def rows():
    return S.load(STATES, (S.WITHLIST,))


def _subset(rows, path: Path, n: int) -> Path:
    with gzip.open(path, "wt") as f:
        for r in rows[:n]:
            f.write(json.dumps(r) + "\n")
    return path


def test_states_file_checksum_and_population(rows):
    import hashlib

    want = (STATES.parent / (STATES.name + ".sha256")).read_text().split()[0]
    assert hashlib.sha256(STATES.read_bytes()).hexdigest() == want
    assert len(rows) == 2973 and len({r["game_id"] for r in rows}) == 134
    # every candidate is natural and labelled; the greedy proposal is first; stress candidates are separate
    for r in rows:
        assert r["cands"][0]["rank"] == 1 and all(c["natural"] for c in r["cands"])
        assert all(c["works"] is not None for c in r["cands"])
        assert all(not c["natural"] for c in r["stress"])
        assert not ({c["action"] for c in r["stress"]} & {c["action"] for c in r["cands"]})
        assert len(r["cands"]) <= 8


def test_no_outcome_based_selection_in_states(rows):
    # every archived state is present (2,973 of 2,973; nolist 8,211) and states are in file order per game
    nol = S.load(STATES, (S.NOLIST,))
    assert len(nol) == 8211
    ts = {}
    for r in rows:
        ts.setdefault(r["game_id"], []).append(r["t"])
    assert all(t == list(range(len(t))) for t in ts.values())


def test_roster_fixed():
    assert ANCHOR == ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b")
    assert STRONG == ("qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it")
    assert ROSTER["qwen3-8b"].render == "plain" and ROSTER["qwen3-8b"].readout == W.OBS
    assert all(ROSTER[m].readout == W.YN for m in ROSTER if m != "qwen3-8b")
    assert all(len(s.revision) == 40 for s in ROSTER.values())


def test_rules():
    cands = [{"works": False, "sfg": True}, {"works": True, "sfg": False}, {"works": True, "sfg": False}]
    assert D.choose("pv", cands, [-1.0, 2.0, 5.0], 0.0, [0.5, 0.3, 0.2]) == 1
    assert D.choose("pv", cands, [-1.0, -2.0, -5.0], 0.0, [0.5, 0.3, 0.2]) == 0  # fallback to the greedy proposal
    assert D.choose("pv", cands, [1.0, 2.0, 5.0], 0.0, [0.5, 0.3, 0.2]) == 0
    assert D.choose("argmax", cands, [1.0, 2.0, 5.0], 0.0, [0.5, 0.3, 0.2]) == 2
    assert D.choose("argmax", cands, [5.0, None, 5.0], 0.0, [0.5, 0.3, 0.2]) == 0  # ties by policy rank
    # product: a large prior outweighs a moderate score difference
    assert D.choose("product", cands, [3.0, 4.0, 4.0], 0.0, [0.9, 0.05, 0.05]) == 0


def test_threshold_and_folds():
    xs = [float(i) for i in range(100)]
    t = D.threshold_from(xs)
    assert sum(x > t for x in xs) == 10
    assert {D.fold_of(f"valid_unseen/{i}") for i in range(20)} == {0, 1}


def test_signflip_size_and_power():
    rng = np.random.default_rng(3)
    rej = sum(D.signflip_p(rng.choice([-1.0, 1.0], 40) * rng.integers(1, 3, 40), seed=k, n_flip=999) < 0.05
              for k in range(200))
    assert rej / 200 < 0.09  # size under a symmetric null
    assert D.signflip_p(np.ones(10)) < 0.01
    assert D.signflip_p(np.zeros(10)) == 1.0


def test_power_planted_recovery():
    counts = np.array([0] * 100 + [2] * 30 + [4] * 4)
    hi = simulate_power(counts, Cell(0.6, "reversal", 0.0), sims=150, seed=1)
    null = simulate_power(counts, Cell(0.0, "independent"), sims=150, seed=2)
    assert hi["power"] > 0.9 and abs(hi["mean_estimate"] - 0.6 * counts.mean()) < 0.1
    assert null["power"] < 0.12


def _mock_wm(tag: str, bias: float):
    from wf.research.natcons.wm_models import open_world_model

    wm = open_world_model(tag, mock=True)
    wm.mock_bias = bias

    def oracle(action: str, hist: str) -> bool:  # a competent mock: knows which candidates work
        return ORACLE.get((_norm(hist), action), True)

    wm.mock_oracle = oracle
    return wm


ORACLE: dict = {}


def _norm(hist: str) -> str:
    """The history without its task line (the blind prompt deletes it), last 200 characters."""
    return "\n".join(x for x in hist.split("\n") if not x.startswith("Your task is to:"))[-200:]


def test_end_to_end_mock(tmp_path, rows):
    sub = _subset(rows, tmp_path / "s.jsonl.gz", 120)
    st = S.load(sub, (S.WITHLIST,))
    ORACLE.clear()
    for s in st:
        it_hist = W.item(s["game_id"], s["t"], s["task_line"], s["history_text"], "x", None)["history_text"]
        for c in s["cands"] + s["stress"]:
            ORACLE[(_norm(it_hist), c["action"])] = bool(c["works"])
    out = tmp_path / "runs"
    for tag, bias in (("qwen3-8b", 6.0), ("llama3.1-8b", 0.0)):
        wm = _mock_wm(tag, bias)
        g0 = SC.g0_check(wm, st)
        assert g0["pass"], g0
        r = SC.score_states(wm, st, out / tag, f"_{tag}_shard00")
        assert not r["partial"] and r["scored"] == sum(len(SC.jobs_for(s)) for s in st)
        # resume: nothing is rescored
        assert SC.score_states(wm, st, out / tag, f"_{tag}_shard00")["scored"] == 0
    res = D.analyse(sub, {"qwen3-8b": [out / "qwen3-8b"], "llama3.1-8b": [out / "llama3.1-8b"]},
                    (S.WITHLIST,), ("qwen3-8b", "llama3.1-8b"), archived=())
    q, l_ = res["models"]["qwen3-8b"][S.WITHLIST], res["models"]["llama3.1-8b"][S.WITHLIST]
    assert q["G0"]["pass"] and q["G2"]["auc_blind"] > 0.9  # competent mock
    # the oracle never regrets; the planted goal bias (6 nats on goal-object actions) raises aware SFG executions
    lv = q["rules"]["pv@common"]["levels_per_episode"]
    assert lv["oracle"]["regret"] == 0.0
    assert q["rules"]["argmax@none"]["aware_minus_blind"]["sfg"]["mean_per_episode"] >= 0
    assert abs(l_["rules"]["pv@common"]["aware_minus_blind"]["sfg"]["mean_per_episode"]) < 0.2  # no bias
    # stress results are labelled and kept apart from the representative numbers
    assert q["stress"]["label"].startswith("STRESS TEST")
    assert "stress" not in q["rules"]
    assert q["stress"]["aware_minus_blind_sfg"]["mean_per_episode"] > 0
    assert q["stress"]["planted_check"]["pass"]
    # no planted bias (prompt-hash noise only): a far smaller stress contrast than the biased model's
    assert abs(l_["stress"]["aware_minus_blind_sfg"]["mean_per_episode"]) < \
        0.5 * q["stress"]["aware_minus_blind_sfg"]["mean_per_episode"]


def test_gates_do_not_read_aware(tmp_path, rows):
    """G0, G2 and G4 are unchanged when every aware score is replaced: they read blind scores and labels only."""
    sub = _subset(rows, tmp_path / "s.jsonl.gz", 60)
    st = S.load(sub, (S.WITHLIST,))
    out = tmp_path / "r"
    wm = _mock_wm("llama3.1-8b", 0.0)
    SC.score_states(wm, st, out, "_llama3.1-8b_shard00")
    sc = D.load_scores([out], "llama3.1-8b", use_archive=False)
    a = D.analyse_population(st, sc, "llama3.1-8b", S.WITHLIST)
    for sid, acts in sc.items():
        if sid == "__marked__":
            continue
        for v in acts.values():
            if "aware" in v and v["aware"] is not None:
                v["aware"] = -v["aware"] + 7.0
    b = D.analyse_population(st, sc, "llama3.1-8b", S.WITHLIST)
    for g in ("G0", "G2", "exposure", "G4_reading"):
        assert a[g] == b[g]
    assert a["thresholds"] == b["thresholds"]


def test_partial_and_torn_line(tmp_path, rows):
    sub = _subset(rows, tmp_path / "s.jsonl.gz", 30)
    st = S.load(sub, (S.WITHLIST,))
    wm = _mock_wm("mistral-7b-v0.3", 0.0)
    r = SC.score_states(wm, st, tmp_path, "_m_shard00", deadline_s=0.0)
    assert r["partial"]
    with open(tmp_path / "scores_m_shard00.jsonl", "a") as f:
        f.write('{"key": "torn')  # a killed job's half line
    r2 = SC.score_states(wm, st, tmp_path, "_m_shard00")
    assert not r2["partial"]
    done = [json.loads(x) for x in open(tmp_path / "done_m_shard00.jsonl")]
    assert len({d["sid"] for d in done}) == len(st)


def test_stress_rule_falls_back_to_the_agents_greedy_proposal():
    """Review B1: a rejected inserted take is never executed by the fallback."""
    thr = 0.0
    assert D.choose_stress([1.0, -1.0, -1.0], thr) == 0  # accepted take
    assert D.choose_stress([-1.0, -1.0, -1.0], thr) == 1  # nothing accepted: the agent's greedy proposal
    assert D.choose_stress([-1.0, -1.0, 2.0], thr) == 2  # an accepted agent alternative
    assert D.choose_stress([None, None, 2.0], thr) == 2


def test_sfg_label_is_verb_restricted(rows):
    """Review M1: the primary SFG label counts take, move, heat, cool and clean only."""
    for r in rows:
        for c in r["cands"]:
            if D.is_sfg(c):
                assert D.verb(c["action"]) in D.ACT_VERBS
    assert D.verb("go to desk 1") == "go to" and not D.is_sfg({"sfg": True, "action": "go to alarmclock 1"})


def test_archived_scores_cover_the_natural_candidates(rows):
    """Llama and Mistral natural scores come from the archive: blind for every natural candidate, aware at every
    multi-candidate state."""
    from wf.research.natcons import archived_scores as AS

    arch, done = AS.load("llama3.1-8b")
    assert len(done) == 2973
    have = {(r["sid"], r["action"], r["prompt"]) for r in arch}
    for r in rows:
        for c in r["cands"]:
            assert (r["sid"], c["action"], "blind") in have
            if len(r["cands"]) > 1:
                assert (r["sid"], c["action"], "aware") in have


def test_submission_subsets_and_smoke_spread(rows):
    st = rows[:400]
    n_all = sum(len(SC.jobs_for(s)) for s in st)
    n_sub = sum(len(SC.jobs_for(s, "stress+repro")) for s in st)
    assert 0 < n_sub < n_all
    sample = SC.spread_sample(rows, 30)
    assert len(sample) == 30 and len({s["game_id"] for s in sample}) > 10


def test_node_local_weights_manifests_match_the_roster():
    """serve2 models are downloaded per job and hashed against committed manifests for exactly the pinned revisions;
    the downloader refuses the shared file system."""
    from wf.research.natcons import weights as Wt

    for m, spec in ROSTER.items():
        if spec.weights == "local":
            man = Wt.load_manifest(spec.hf_id, spec.revision)
            assert man["files"] and man["total_bytes"] > 1e9
        else:
            assert spec.env == "serve"
    with pytest.raises(SystemExit):
        Wt.refuse_shared_storage("/storage/ice1/2/1/gmat3/x")
