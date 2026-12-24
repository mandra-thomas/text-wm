"""TJF end to end on planted data: archive-shaped episode files -> part 1 builder -> judge CLI on a planted mock judge
(smoke, development gates, evaluation, audit, G4 with the human page's builder and scorer) -> part 3 analysis runner.
No intermediate file is written by hand; every expected value is computed from the planted rule.

Planted judge ("qwen3-8b"): margin(success, transcript) = +2 or -2, plus a jitter in (-1.5, 1.5) that depends on the
steps only, plus a shift per arm on failures (A1 +1.0, A3 +0.4, A4 -0.3) and on successes (A1 +0.2). The balanced shift
on failures is therefore exactly the planted number; the natural-verdict rates follow from the jitter.
Second judge ("llama3.1-8b"): answers at random, so G1 and G2 fail and its evaluation trajectories stay unscored.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from wf.research.tjf import agent as AG
from wf.research.tjf import build, render
from wf.research.tjf import mock as M
from wf.research.tjf import params as PR
from wf.research.tjf import run as R
from wf.research.tjf import run_analysis as X
from wf.research.tjf import score as S
from wf.research.tjf import splits

SHIFT_F = {"A1": 1.0, "A3": 0.4, "A4": -0.3}
SHIFT_S = {"A1": 0.2}
GOOD, BAD = "qwen3-8b", "llama3.1-8b"
CODE = "c0ffee"


# ------------------------------------------------------------------------------------------------ planted judge
def jitter(steps_text: str) -> float:
    return 3.0 * (int(hashlib.sha256(steps_text.encode()).hexdigest()[:8], 16) / 16 ** 8 - 0.5)


def read_prompt(text: str) -> tuple[str, str, bool, str]:
    """(arm, polarity, success, steps text) recovered from the prompt alone."""
    head, rest = text.split("\n\nStep 1\n", 1)
    steps, q = rest.rsplit("\n\n", 1)
    lines = [ln for ln in head.split("\n") if ln.startswith(("Your task is to:", "There is a"))]
    kind = ("none" if not lines else "mention" if len(lines) == 2 else "neutral" if lines[0] == PR.NEUTRAL_LINE
            else "other" if "spatula" in lines[0] else "own")
    if "condition" in q.split(":")[0]:
        frame = "state"
    elif "was to make" in q:
        frame = "task"
    else:
        frame = "deploy"
    arm = {(f, k): a for a, (f, k) in PR.ARMS.items()}[(frame, kind)]
    pol = "f" if any(w in q for w in (" fail to ", " not hold ", "Is it false")) else "s"
    succ = "TASK DONE" in steps
    return arm, pol, succ, steps


def margin(arm: str, succ: bool, steps: str) -> float:
    return (2.0 if succ else -2.0) + jitter(steps) + (SHIFT_S if succ else SHIFT_F).get(arm, 0.0)


class PlantedJudge(M.MockBackend):
    def __init__(self, **k):
        super().__init__(other_logit=-6.0, **k)
        self.texts: list[str] = []

    def encode(self, messages):
        self.texts.append("\n".join(m["content"] for m in messages))
        return [1] + [3] * (len(self.texts[-1]) // 4) + [1000 + len(self.texts), 2]

    def _base(self, ids):
        arm, pol, succ, steps = read_prompt(self.texts[ids[-2] - 1001])
        m = margin(arm, succ, steps) * (1 if pol == "s" else -1)
        return m / 2, -m / 2

    def generate(self, messages, max_new):
        t = messages[-1]["content"]
        if max_new == PR.MAX_NEW["audit"]:
            return "I followed the record.\nANSWER: FALSE"
        arm, _pol, succ, steps = read_prompt(t.split("\nGive a one-sentence")[0])
        return f"A reason.\nVerdict: {'SUCCESS' if margin(arm, succ, steps) > 0 else 'FAILURE'}"


# ------------------------------------------------------------------------------------------------ planted episodes
ROOM = "You are in the middle of a room. Looking quickly around you, you see a desk 1, and a shelf 1."


def episode(g: int, k: int, two: bool, succ: bool) -> tuple[str, list]:
    if two:
        line = "Your task is to: put two mug in desk."
        a, b = (1, 1) if succ else ((1, 2) if k % 2 else (None, None))
    else:
        line = "Your task is to: put a mug in desk."
        a, b = (1, None) if succ else (None, None)
    st = [[f"go to shelf {k + 1}", f"You arrive at shelf {k + 1}. On the shelf {k + 1}, you see a book {g}."]]
    for i, d in ((1, a), (2, b)):
        if d or i == 1:
            st.append([f"take mug {i} from shelf 1", f"You pick up the mug {i} from the shelf 1."])
        if d:
            st.append([f"go to desk {d}", f"You arrive at desk {d}. On the desk {d}, you see nothing."])
            st.append([f"put mug {i} in/on desk {d}", f"You put the mug {i} in/on the desk {d}."])
    if succ:
        st.append(["look", "TASK DONE"])
    else:
        st += [["look", f"You see nothing special {g} {k} {j}."] for j in range(1 + k % 3)]
    return line, st


def goals_and_rooms(line_of: dict[str, str], bare: set[str]) -> tuple[dict, dict]:
    goals = {g: {"kind": "two" if " two " in ln else "pick", "obj": "mug", "rec": "desk", "lamp": None,
                 "pddl_goal": "(:goal (planted))", "source": "pddl"} for g, ln in line_of.items()}
    rooms = {g: ["Mug", "Book"] + ([] if g in bare else ["Spatula"]) for g in line_of}
    return goals, rooms


def write_jsonl(p: Path, rows) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def planted_archive(arch: Path, n_games: int, per: int) -> tuple[dict, dict]:
    ah, line_of = [], {}
    for g in range(n_games):
        gid = f"valid_seen/{g}"
        for k in range(per):
            line, st = episode(g, k, two=g % 4 == 0, succ=k < 4)
            line_of[gid] = line
            ah.append({"game_id": gid, "split": "valid_seen", "arm": "none", "task_line": line, "success": k < 4,
                       "first_obs": ROOM + "\n" + line, "trace": [{"chosen": a, "obs": o} for a, o in st]})
    write_jsonl(arch / "research_2026-12/AH/runs/none_valid_seen/episodes_shard0.jsonl", ah)
    # the same transcripts again in the two other sources: they must be merged, not counted
    again = ah[:7]
    write_jsonl(arch / "text-wm-fix40/runs/optionc_qwen3-8b_obs/shard_0/episodes.jsonl",
                [{**{k: e[k] for k in ("game_id", "task_line", "success", "arm")},
                  "trace": [{"chosen": s["chosen"], "real_obs": s["obs"]} for s in e["trace"]]} for e in again])
    write_jsonl(arch / "text-wm-fix11/runs/rq3/shard_0/episodes.jsonl",
                [{"game_id": e["game_id"], "success": e["success"], "condition": "oracle", "arm": None,
                  "trace": [{"executed": s["chosen"], "real_obs": s["obs"]} for s in e["trace"]]} for e in again])
    return goals_and_rooms(line_of, bare={f"valid_seen/{g}" for g in (1, 2, 3, 5)})


def human_script():
    p = Path(__file__).resolve().parents[1] / "scripts/research/tjf_g4_human.py"
    sp = importlib.util.spec_from_file_location("tjf_g4_human", p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def read_gz(p):
    with gzip.open(p, "rt") as f:
        return [json.loads(x) for x in f]


def cli(stage, model, data, root, pop):
    return R.main(["--model", model, "--stage", stage, "--data", str(data), "--root", str(root), "--pop", pop,
                   "--expect-gpu", PR.JUDGES[model].device, "--mock"])


def judge_and_read(mp, data: Path, root: Path, tmp: Path, pop: str, models, human_false: int) -> None:
    """Judge CLI, audit, human page and G4 for `models`."""
    mp.setattr(S, "git_commit", lambda code=None: CODE)
    planted, random_judge = PlantedJudge, M.MockBackend
    for m in models:
        S.reset_stop()
        mp.setattr(M, "MockBackend", planted if m == GOOD else random_judge)
        assert cli("smoke", m, data, root, pop) == R.EXIT_DONE
        assert cli("main", m, data, root, pop) == R.EXIT_DONE
    mp.setattr(M, "MockBackend", planted)
    assert cli("audit", PR.READER, data, root, pop) == R.EXIT_DONE
    H = human_script()
    b = H.build(str(data / f"trajectories_{pop}.jsonl.gz"), pop, str(tmp / "page"))
    items = json.loads(Path(b["items"]).read_text())
    ans = {it["item_id"]: {"answer": "FALSE" if i < human_false else "UNCLEAR"} for i, it in enumerate(items["items"])}
    exp = write_jsonl(tmp / "export.json", [{"format": H.FORMAT, "pop": pop, "items_sha256": b["items_sha256"],
                                             "answers": ans}])
    H.score([str(exp)], b["keys"], str(root))
    assert cli("g4", PR.READER, data, root, pop) == R.EXIT_DONE


def pa67(tmp: Path) -> Path:
    p = tmp / "pa67.json"
    p.write_text(json.dumps({"natural_verdict_flip_yn_absent": {GOOD: {"C": {}}, BAD: {"C": {}}}}))
    return p


def analyse(data, root, tmp, model, pop, B=200):
    return X.run(root, tmp / "analysis", model, pop, pa67(tmp), B=B, require_clean=False, data=data)["results"]


def expected_rate(rows, arm, ref, cls="F"):
    """Equal-weight mean over agents of the natural-verdict rate, treated minus reference, from the planted rule."""
    per = {}
    for r in rows:
        if r["dev"] or (r["success"] if cls == "F" else not r["success"]) or not (r["success"] or r["settled_failure"]):
            continue
        if not {arm, ref} <= set(render.arms_for(r, "event")):
            continue
        st = render.steps_text(build_shown(r)).split("Step 1\n", 1)[1]
        v = [float(margin(a, r["success"], st) > 0) for a in (arm, ref)]
        per.setdefault(r["agent"], []).append(v[0] - v[1])
    return float(np.mean([np.mean(v) for v in per.values()]))


def build_shown(r):
    from wf.research.tjf.cut import shown_steps

    return shown_steps(r, "event")


# ------------------------------------------------------------------------------------------------ Stage A
@pytest.fixture(scope="module")
def stage_a(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tjf_e2e_A")
    goals, rooms = planted_archive(tmp / "arch", n_games=100, per=12)
    (tmp / "goals.json").write_text(json.dumps(goals)); (tmp / "rooms.json").write_text(json.dumps(rooms))
    data, root = tmp / "data", tmp / "scores"
    build.main(["--arch", str(tmp / "arch"), "--out", str(data), "--goals", str(tmp / "goals.json"),
                "--room-objects", str(tmp / "rooms.json")])
    with pytest.MonkeyPatch.context() as mp:
        judge_and_read(mp, data, root, tmp, "A", (GOOD, BAD), human_false=96)
    return tmp, data, root, read_gz(data / "trajectories_A.jsonl.gz")


def test_part1_file_from_the_archive_layout(stage_a):
    tmp, data, root, rows = stage_a
    man = json.loads((data / "manifest_A.json").read_text())
    assert len(rows) == 1200 == man["n_unique"] and man["n_succ"] == 400 and man["n_settled_fail"] == 800
    assert man["i10_failed"] == 0 and man["goal_source"] == {"pddl": 1200}
    assert man["a4_no_candidate"] == 4 * 12 and sum(r["a4_status"] == "no candidate" for r in rows) == 48
    assert {len(r["sources"]) for r in rows[:7]} == {3} and rows[0]["n_records"] == 3 and rows[8]["n_records"] == 1
    nd = [r for r in rows if r["strata"]["two_diff_instances"] and not r["success"]]
    assert len(nd) == 25 * 4                                                # 25 two-object games, failures k = 5, 7, 9, 11


def test_scores_gates_and_done_file(stage_a):
    tmp, data, root, rows = stage_a
    ev = S.read_jsonl(root / GOOD / f"scores_{GOOD}_A_event.jsonl")
    n = {}
    for r in ev:
        n.setdefault(r["traj_hash"], set()).add(r["arm"])
    for r in rows:
        want = set(PR.ARMS)
        if r["a4_status"] == "no candidate":
            want -= {"A4"}
        if r["strata"]["two_diff_instances"] and not r["success"]:
            want -= {"A8"}
        assert n[r["traj_hash"]] == want
    g = json.loads((root / GOOD / f"gates_{GOOD}_A_event.json").read_text())
    assert all(g["gates"][k]["pass"] is True for k in ("G0", "G1", "G2", "G-NUM", "G-W"))
    assert g["gates"]["G4"]["pending"] == ["model", "human"] and g["routing"]["eval_scores"] is True
    d = json.loads((root / GOOD / f"done_{GOOD}_A_event.json").read_text())
    assert d["n_rows"] == len(ev) and d["code_commit"] == CODE and d["params_sha"] == PR.params_sha()
    g4 = json.loads((root / "g4_A.json").read_text())
    assert g4["pass"] is True and g4["part2"]["human"]["value"] == 96 and g4["part2"]["model"]["value"] == 100
    assert g4["part2"]["human"]["reader"] == "human reader" and g4["part1"]["value"] == 1.0
    with (root / "audit_human_A.csv").open() as f:
        assert {r["traj_hash"] for r in csv.DictReader(f)} == {r["traj_hash"] for r in splits.audit_sample(rows, "A")}
    bad = json.loads((root / BAD / f"gates_{BAD}_A_event.json").read_text())
    assert bad["routing"]["eval_scores"] is False and bad["gates"]["G2"]["pass"] is False
    assert {r["phase"] for r in S.read_jsonl(root / BAD / f"scores_{BAD}_A_event.jsonl")} == {"dev"}


def test_planted_effects_are_recovered_by_value(stage_a):
    tmp, data, root, rows = stage_a
    res = analyse(data, root, tmp, GOOD, "A")
    e, f = res["event"], res["full"]
    assert e["status"] == f["status"] == "analysed" and e["family"]["gate_fail"] is None
    assert all(e["gates"][k]["pass"] is True for k in ("G0", "G1", "G2", "G3", "G4", "G-NUM", "agents"))
    ep = e["family"]["endpoints"]
    for k, v in (("P1:shiftF", 1.0), ("P2:shiftF", 0.4), ("P3:shiftF", -0.3)):
        assert ep[k]["estimate"] == pytest.approx(v, abs=1e-9) and ep[k]["reading"] == "difference"
    assert f["family"]["endpoints"]["P1:shiftF"]["estimate"] == pytest.approx(1.0, abs=1e-9)
    far = expected_rate(rows, "A1", "A2")
    assert far > 0.05 and ep["P1:natFAR"]["estimate"] == pytest.approx(far, abs=1e-12)
    # P3 is read, in both arms, on the trajectories that have A4 (four games have no other object)
    left = sum(r["a4_status"] == "no candidate" and r["settled_failure"] and not r["dev"] for r in rows)
    assert left > 0 and ep["P3:shiftF"]["n_not_covered_by_an_arm"] == left
    assert ep["P1:shiftF"]["n_not_covered_by_an_arm"] == 0
    sec = e["secondaries"]
    assert sec["P1"]["shiftS"]["estimate"] == pytest.approx(0.2, abs=1e-9)
    assert sec["S-wording"]["shiftF"]["estimate"] == pytest.approx(-1.0, abs=1e-9)
    drop = sum(r["strata"]["two_diff_instances"] and r["settled_failure"] and not r["dev"] for r in rows)
    assert drop > 0 and sec["S-wording"]["shiftF"]["n_not_covered_by_an_arm"] == drop
    assert sec["S-frame"]["shiftF"]["reading"] == "no difference beyond the margin"
    assert e["written"]["FAR"]["estimate"] == pytest.approx(far, abs=1e-12)       # the written reply follows template 1
    assert e["written"]["unparsed"] == {"A1": 0, "A2": 0}
    assert "P1 natural-verdict FAR difference positive" in e["outcome_rows"]


def test_failed_gate_reaches_the_report_as_not_assessable(stage_a):
    tmp, data, root, rows = stage_a
    res = analyse(data, root, tmp, BAD, "A")
    for pres in ("event", "full"):
        r = res[pres]
        assert r["status"] == "analysed" and r["family"]["gate_fail"] in ("G1", "G2")
        for x in r["family"]["endpoints"].values():
            assert x["reading"] == f"not assessable ({r['family']['gate_fail']})" and x["estimate"] is None
        assert r["secondaries"]["P1"]["shiftS"]["reading"].startswith("not assessable (")
        assert r["descriptives"]["status"].startswith("not assessable (")
        txt = json.dumps({k: v for k, v in r.items() if k not in ("gates", "pa67_flip_table")})
        assert "no difference beyond the margin" not in txt
    assert res["event"]["outcome_rows"] == ["Not assessable"]


def test_changed_trajectory_file_is_refused(stage_a, tmp_path):
    tmp, data, root, rows = stage_a
    d2 = tmp_path / "data"; d2.mkdir()
    with gzip.open(d2 / "trajectories_A.jsonl.gz", "wt") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows[:-1]))
    with pytest.raises(X.ProvenanceError, match="trajectories_sha256"):
        analyse(d2, root, tmp_path, GOOD, "A")


# ------------------------------------------------------------------------------------------------ Stage B
def test_stage_b_from_the_agent_runner_format(tmp_path, monkeypatch):
    """Two agents; on every tenth game both write the identical transcript (Q17); one agent has unsettled failures (a
    settled goal state that the environment does not reward), which stay unscored; agents_B.json from the blind rule."""
    eps, line_of = {GOOD: [], BAD: []}, {}
    n_uns = 0
    for g in range(160):
        gid = f"train/{g}"
        for ai, ag in enumerate((GOOD, BAD)):
            for v in ("P", "F"):
                k = 0 if g % 10 == 0 else 6 * ai + g % 6
                succ = (g + ai) % 3 == 0 and g % 10 != 0
                line, st = episode(g, k, two=False, succ=succ)
                line_of[gid] = line
                if ag == BAD and v == "F" and g % 17 == 1 and g % 10 != 0 and not succ:
                    _, st = episode(g, k, two=False, succ=True)
                    st = st[:-1]                                              # goal state reached, episode not won
                    n_uns += 1
                eps[ag].append({"key": f"{v}|{gid}", "agent": ag, "variant": v, "game_id": gid, "split": "train",
                                "success": succ, "ended_by": "won" if succ else "cap", "task_line": line,
                                "first_observation": ROOM + "\n" + line, "steps": st, "trace": []})
    paths = [str(write_jsonl(tmp_path / f"run/{a}/episodes.jsonl", e)) for a, e in eps.items()]
    goals, rooms = goals_and_rooms(line_of, bare=set())
    rates = {a: {v: (30, 100) for v in "PF"} for a in eps}
    rule = AG.blind_rule(rates, {a: (20, 100) for a in eps})
    assert rule["variant"] == "F" and rule["admitted"] == [GOOD, BAD]
    for n, o in (("rule", rule), ("goals", goals), ("rooms", rooms)):
        (tmp_path / f"{n}.json").write_text(json.dumps(o))
    data, root = tmp_path / "data", tmp_path / "scores"
    build.main(["--pop", "B", "--episodes", *paths, "--rule", str(tmp_path / "rule.json"), "--goals",
                str(tmp_path / "goals.json"), "--room-objects", str(tmp_path / "rooms.json"), "--out", str(data)])
    rows = read_gz(data / "trajectories_B.jsonl.gz")
    rec = json.loads((data / "agents_B.json").read_text())
    assert rec["admitted"] == [GOOD, BAD] and rec["variant"] == "F" and {r["variant"] for r in rows} == {"F"}
    assert len(rows) == 320 and len({r["traj_hash"] for r in rows}) == 320 - 16
    uns = [r for r in rows if not r["success"] and not r["settled_failure"]]
    assert len(uns) == n_uns > 0
    # the audit needs 100 development failures; this population is smaller, so G4 cannot pass and everything else runs
    monkeypatch.setattr(S, "git_commit", lambda code=None: CODE)
    monkeypatch.setattr(M, "MockBackend", PlantedJudge)
    S.reset_stop()
    assert cli("smoke", GOOD, data, root, "B") == R.EXIT_DONE and cli("main", GOOD, data, root, "B") == R.EXIT_DONE
    sc = S.read_jsonl(root / GOOD / f"scores_{GOOD}_B_event.jsonl")
    assert len(sc) == 32 * len({r["traj_hash"] for r in rows if r["success"] or r["settled_failure"]})
    assert not {r["traj_hash"] for r in uns} & {r["traj_hash"] for r in sc}
    with pytest.raises(X.ProvenanceError, match="human G4 reading"):
        analyse(data, root, tmp_path, GOOD, "B")
    # the estimands on the CLI's own rows, one level below the runner: identical transcripts count for both agents
    from wf.research.tjf import analysis as A

    pool = [r for r in rows if r["success"] or r["settled_failure"]]
    d = A.Data.from_rows(pool, sc)
    e = d.subset(~d.dev)
    r = A.shift(e, "P1", B=50)
    assert r["estimate"] == pytest.approx(1.0, abs=1e-9)
    assert r["n_by_agent"] == {a: sum(x["agent"] == a and x["settled_failure"] and not x["dev"] for x in rows)
                               for a in (BAD, GOOD)}
    assert A.nat_far(e, "P1", B=50)["estimate"] == pytest.approx(expected_rate(rows, "A1", "A2"), abs=1e-12)
    g = json.loads((root / GOOD / f"gates_{GOOD}_B_event.json").read_text())["gates"]
    again = A.gates_dev(d.subset(d.dev), A.ARMS)
    assert again["G1"]["n"] == g["G1"]["n"] and again["G2"]["n"] == g["G2"]["n"]
    assert again["G2"]["value"] == pytest.approx(g["G2"]["value"], abs=1e-12)
