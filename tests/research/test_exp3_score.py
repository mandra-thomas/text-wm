"""EXP3 design Section 13: test 15 (scorer part: refusals and the parameter hash), test 11 (scorer part: Stage 2
refused unless the gates pass) and test 14 (time-limit stop and resume), all through `exp3_score.main --mock`
(deterministic MockQF, no model). Real item files; a fake stored yes/no directory for the bridge."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from exp3_mock import write_params  # noqa: E402

from wf.research.ds_pa import exp3_analyze as A  # noqa: E402
from wf.research.ds_pa import exp3_bridge as B  # noqa: E402
from wf.research.ds_pa import exp3_gates as GT  # noqa: E402
from wf.research.ds_pa import exp3_params as PR  # noqa: E402
from wf.research.ds_pa import exp3_prompts as P  # noqa: E402
from wf.research.ds_pa import exp3_score as E  # noqa: E402
from wf.research.ds_pa.exp3_mockqf import mock_yn  # noqa: E402

M = "qwen3-8b"
ITEMS = Path("data/ds_pa/withlist_fresh_v1.jsonl.gz")
STATIC = ("key", "state_id", "game_id", "partition", "cond", "cand_id", "action", "model", "L", "L_raw", "stage",
          "gpu_type", "mock") + E.READ_KEYS


def run(*args, mock_config=None, env=None) -> int:
    argv = [str(a) for a in args] + ["--mock"]
    if mock_config is not None:
        argv += ["--mock-config", json.dumps(mock_config)]
    try:
        return E.main(argv)
    except SystemExit as e:
        return int(e.code)


@pytest.fixture(scope="module", autouse=True)
def _c4_option():
    """The shipped C16 value (fixed by the owner 2026-12-20: nonmatch); restored after the module."""
    old = GT.C4_UNTEMPLATED
    assert old == "nonmatch"
    GT.C4_UNTEMPLATED = "nonmatch"
    yield
    GT.C4_UNTEMPLATED = old


@pytest.fixture(scope="module")
def items():
    return E.load_items(ITEMS)


@pytest.fixture(scope="module")
def base(tmp_path_factory, items):
    """Addendum (three models, no swap) and a fake stored yes/no directory whose shard 2 (L40S) equals the mock."""
    root = tmp_path_factory.mktemp("exp3score")
    par = write_params(root / "EXP3_parameters.md", "three", "no")
    stored = root / "stored"
    (stored / M).mkdir(parents=True)
    dev = [(s, c) for s in items if s["partition"] == "dev" for c in s["cands"]]
    for sh, sl in ((0, dev[:60]), (1, dev[60:120]), (2, dev[120:420])):
        rows = [{"key": P.score_key(s["state_id"], c["action"], "blind"), "state_id": s["state_id"],
                 "action": c["action"], "cond": "blind", "partition": "dev", "L": mock_yn(s["state_id"], c["action"]),
                 "L_raw": mock_yn(s["state_id"], c["action"])} for s, c in sl]
        (stored / M / f"scores_{M}_shard{sh}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"root": root, "par": par, "stored": stored, "sha": PR.load(par)["sha256"]}


def stage1(base, out: Path, cfg=None) -> list[int]:
    rcs = [run("--params", base["par"], "--model", M, "--stage", "1", "--out", out, "--shard", "0/2",
               "--bridge-stored", base["stored"], mock_config=cfg),
           run("--params", base["par"], "--model", M, "--stage", "1", "--out", out, "--shard", "1/2", mock_config=cfg),
           run("--params", base["par"], "--model", M, "--stage", "gates", "--out", out)]
    return rcs


# ------------------------------------------------------------------------------------------------ test 15
def test15_params_refusals(base, tmp_path):
    o = tmp_path / M
    assert run("--model", M, "--stage", "smoke", "--out", o) == 2                       # no addendum
    bad = tmp_path / "bad.md"
    bad.write_text("```json\n{\"MODELS\": \"three\"}\n```\n")
    assert run("--params", bad, "--model", M, "--stage", "smoke", "--out", o) == 2      # invalid addendum
    assert run("--params", base["par"], "--model", "gemma4-31b-it", "--stage", "smoke", "--out", o) == 2
    small = tmp_path / "items.jsonl.gz"
    with gzip.open(ITEMS, "rt") as f, gzip.open(small, "wt") as g:
        for _ in range(30):
            g.write(f.readline())
    assert run("--params", base["par"], "--model", M, "--stage", "smoke", "--out", o, "--items", small) == 2
    assert not o.exists() or not list(o.glob("scores_*"))


@pytest.mark.parametrize("card,mem,code", [("NVIDIA L40S", 48, 0), ("NVIDIA A40", 48, 6),
                                           ("NVIDIA Tesla T4", 16, 6), ("NVIDIA A100-SXM4-80GB", 80, 6)])
def test15_gpu_type(base, tmp_path, card, mem, code):
    o = tmp_path / M
    rc = run("--params", base["par"], "--model", M, "--stage", "smoke", "--out", o, "--mock-gpu", card,
             "--mock-gpu-mem-gb", mem)
    assert rc == code
    if code:
        assert not (o / f"smoke_{M}.json").exists()


@pytest.mark.parametrize("cfg,what", [({"bad_tokens": True}, "tokens"), ({"head_ok": False}, "head"),
                                      ({"gen_flip": True}, "gen")])
def test15_g0_failures_exit5(base, tmp_path, cfg, what):
    o = tmp_path / M
    assert run("--params", base["par"], "--model", M, "--stage", "smoke", "--out", o, mock_config=cfg) == 5
    meta = json.loads(next(o.glob(f"run_meta_{M}_smoke_*.json")).read_text())
    assert meta["status"] == "g0_failed"
    if what == "gen":
        sm = json.loads((o / f"smoke_{M}.json").read_text())
        v = sm["gen_consistency_violations"]
        assert v and all(set(x) == {"first_gap", "top2_gap"} and x["top2_gap"] > 1e-3 for x in v)   # gaps only
        assert sm["replies"] == 4 and not sm["g0"]["gen_consistency"]   # stops after the first candidate's unit
        sv = json.loads((o / E.SEALED_DIR / f"smoke_sealed_{M}.json").read_text())["gen_consistency_violations"]
        assert len(sv) == len(v) and all(x["first_id"] != x["argmax_id"] and "cond" in x for x in sv)
    else:
        assert meta["g0"][what]["ok"] is False and not list(o.glob("scores_*"))


def test15_smoke_records_params_sha_and_no_scores(base, tmp_path):
    o = tmp_path / M
    assert run("--params", base["par"], "--model", M, "--stage", "smoke", "--out", o) == 0
    meta = json.loads(next(o.glob(f"run_meta_{M}_smoke_*.json")).read_text())
    sm = json.loads((o / f"smoke_{M}.json").read_text())
    assert meta["params_sha256"] == sm["params_sha256"] == base["sha"] and meta["mock"] is True
    assert meta["gpu_type"] == "L40S" and meta["status"] == "done"
    assert all(sm["g0"][k] for k in ("leakage", "tokens", "head", "gen_consistency"))
    assert not list(o.glob(f"scores_{M}_*.jsonl"))                     # smoke rows stay outside the analysis glob
    assert not any(k.startswith("L_") for k in sm)                      # no score summaries


def test_cluster_refuses_mock(base, tmp_path, monkeypatch):
    monkeypatch.setenv("EXP3_CLUSTER", "1")
    assert run("--params", base["par"], "--model", M, "--stage", "smoke", "--out", tmp_path / M) == 2


# ------------------------------------------------------------------------------------------------ test 11
@pytest.fixture(scope="module")
def s1_ok(base):
    out = base["root"] / "ok" / M
    rcs = stage1(base, out)
    return out, rcs


def test11_stage1_gates_pass_and_stage2_allowed(base, s1_ok):
    out, rcs = s1_ok
    assert rcs == [0, 0, 0]
    g = json.loads((out / f"gates_{M}.json").read_text())
    assert g["stage2_allowed"] is True and g["params_sha256"] == base["sha"] and not g["failed"]
    br = json.loads((out / f"bridge_{M}.json").read_text())
    assert br["status"] == "matched" and br["ok"] is True and br["matched_shards"] == [2]
    assert br["main"]["n"] == B.N_MAIN and br["main"]["max"] == 0.0
    assert set(br["descriptive"]) == {"0", "1"}
    rows = [r for f in out.glob(f"scores_{M}_s1dev_shard*.jsonl") for r in E.read_jsonl(f)]
    dev = {(s["state_id"], c["action"]) for s in E.load_items(ITEMS) if s["partition"] == "dev" for c in s["cands"]}
    assert {(r["state_id"], r["action"]) for r in rows} == dev and len(rows) == len(dev)
    assert {r["cond"] for r in rows} == {"blind"}
    gen = [r for f in out.glob(f"gen_{M}_shard*.jsonl") for r in E.read_jsonl(f)]
    assert len(gen) == 2 * E.N_GEN * 4 and all(r["consistent"] for r in gen)
    # Stage 2 passes the gate check: one unit, then the deterministic limit stop (exit 3)
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", out, "--shard", "19/20",
               "--stop-after-units", 1) == 3


def test_blinding_stage1_and_gates_stdout(base, capsys):
    """Review B1 and round 2 finding 1 (Section 6): nothing printed by Stage 1 or the gates stage (stdout or stderr,
    i.e. the job log), and nothing in the operator-read gates file, may reveal a per-condition quantity. Planted:
    criterion-3/4 shares below 1 that differ between conditions, and in the second run a true-task shift that turns
    many true-task replies into the failure reply plus different miss rates. Log and gates file must be byte-identical
    while the sealed shares and counts differ."""
    outs, recs = [], []
    for name, cfg in (("blind_ref", {"reply_miss": {"blind": .02, "aware": .03, "neutral": .025, "note": .035}}),
                      ("aware_shift", {"cond_shift": {"aware": -1.5},
                                       "reply_miss": {"blind": .02, "aware": .04, "neutral": .02, "note": .025}})):
        out = base["root"] / name / M
        capsys.readouterr()
        assert stage1(base, out, cfg) == [0, 0, 0]
        cap = capsys.readouterr()
        outs.append((cap.out + "\n--stderr--\n" + cap.err).encode())
        g = (out / f"gates_{M}.json").read_bytes()
        sealed = json.loads((out / E.SEALED_DIR / f"gates_sealed_{M}.json").read_text())
        recs.append((g, sealed))
    (g0, s0), (g1, s1) = recs
    c0, c1 = s0["g2_shares_counts"], s1["g2_shares_counts"]
    assert c0["aware"]["c3a_n"] < c1["aware"]["c3a_n"]                                   # the contrast exists
    for c in (c0, c1):
        assert all(c[k]["c3a_share"] < 1 and c[k]["c3b_share"] < 1 for k in c), {     # shares below 1
            k: (c[k]["c3a_share"], c[k]["c3b_share"]) for k in c}
        assert len({round(c[k]["c3a_share"], 6) for k in c}) > 1                         # differ across conditions
    assert c0["blind"]["c4_share"] < 1
    assert json.loads(g0)["stage2_allowed"] is True
    assert s0["class_sign_agreement_descriptive"] is not None and b"class_sign_agreement" not in g0
    assert outs[0] == outs[1], (outs[0], outs[1])
    assert g0 == g1
    for k in (b"c3a_n", b"c3b_n", b"c4_n", b"share"):
        assert k not in g0 and k not in outs[0]
    assert b"n=" not in outs[0]


def test_smoke_record_keeps_only_gaps(base, tmp_path, capsys):
    """Review round 2, finding 2: the committed smoke record and the job log carry no condition, token id or argmax id
    of a generation-consistency violation; those go to the sealed smoke file. Stage 1 run metadata likewise."""
    o = tmp_path / M
    capsys.readouterr()
    assert run("--params", base["par"], "--model", M, "--stage", "smoke", "--out", o, mock_config={"gen_flip": True}) == 5
    cap = capsys.readouterr()
    txt = (o / f"smoke_{M}.json").read_text()
    log = cap.out + cap.err
    for k in ("cond", "first_id", "argmax_id"):
        assert f'"{k}"' not in txt and k not in log, k
    for c in PR.load(base["par"])["conds"]:                   # no condition named as a value in the record
        assert f'"{c}"' not in txt and f'"{c}"' not in log, c
    sm = json.loads(txt)
    gaps = [(x["top2_gap"], x["first_gap"]) for x in sm["gen_consistency_violations"]]
    assert gaps and gaps == sorted(gaps)                                    # order does not follow the condition order
    sv = json.loads((o / E.SEALED_DIR / f"smoke_sealed_{M}.json").read_text())
    assert {x["cond"] for x in sv["gen_consistency_violations"]} <= set(PR.load(base["par"])["conds"])
    o1 = tmp_path / "s1" / M
    assert run("--params", base["par"], "--model", M, "--stage", "1", "--out", o1, "--shard", "1/2",
               mock_config={"gen_flip": True}) == 5
    meta = json.loads(next(o1.glob(f"run_meta_{M}_1_*.json")).read_text())
    assert all(set(x) == {"first_gap", "top2_gap"} for x in meta["g0"]["gen_consistency"]["violations"])
    assert all(set(x) == {"first_gap", "top2_gap"} for x in meta["record"]["gen"]["violations"])
    assert list((o1 / E.SEALED_DIR).glob(f"violations_{M}_1_shard01_*.json"))


def test_gates_refused_while_c4_untemplated_unset(base, s1_ok, tmp_path):
    """C16: the gates stage refuses (exit 4) while exp3_gates.C4_UNTEMPLATED is None; nothing is written."""
    import shutil
    out = tmp_path / M
    shutil.copytree(s1_ok[0], out)
    for f in [out / f"gates_{M}.json", out / E.SEALED_DIR / f"gates_sealed_{M}.json"]:
        f.unlink()
    old, GT.C4_UNTEMPLATED = GT.C4_UNTEMPLATED, None
    try:
        assert run("--params", base["par"], "--model", M, "--stage", "gates", "--out", out) == 4
    finally:
        GT.C4_UNTEMPLATED = old
    assert not (out / f"gates_{M}.json").exists()


def test_g0_final_status_file(base, tmp_path):
    """Review round 2, finding 3: a final G0 failure gets an explicit status file (reason required, needs a
    g0_failed run metadata file, refused when the gates passed); the gates stage is then refused."""
    o = tmp_path / M
    assert run("--params", base["par"], "--model", M, "--stage", "g0final", "--out", o,
               "--g0-final-reason", "x") == 2                                         # no g0_failed record yet
    assert run("--params", base["par"], "--model", M, "--stage", "smoke", "--out", o,
               mock_config={"bad_tokens": True}) == 5
    assert run("--params", base["par"], "--model", M, "--stage", "g0final", "--out", o) == 2   # reason required
    assert run("--params", base["par"], "--model", M, "--stage", "g0final", "--out", o,
               "--g0-final-reason", "owner: tokenizer merges Nothing with the quote; not a bug") == 0
    rec = json.loads((o / E.G0_FINAL.format(model=M)).read_text())
    assert rec["status"] == "not assessable (G0)" and rec["failed"] == ["G0 token check"]
    assert rec["params_sha256"] == base["sha"] and rec["stages"] == ["smoke"]
    assert run("--params", base["par"], "--model", M, "--stage", "gates", "--out", o) == 2


def test_g0_final_refused_when_gates_passed(base, s1_ok):
    assert run("--params", base["par"], "--model", M, "--stage", "g0final", "--out", s1_ok[0],
               "--g0-final-reason", "x") == 2
    assert not (s1_ok[0] / E.G0_FINAL.format(model=M)).exists()


def test_test_only_flags_refused_before_any_file(base, tmp_path):
    """Review m3: --no-item-sha / --stop-after-units without --mock are refused before the model load and before
    any run metadata is written."""
    o = tmp_path / M
    for extra in (["--no-item-sha"], ["--stop-after-units", "1"]):
        with pytest.raises(SystemExit) as e:
            E.main(["--params", str(base["par"]), "--model", M, "--stage", "1", "--out", str(o), "--shard", "1/2"]
                   + extra)
        assert e.value.code == 2
    assert not o.exists() or not list(o.iterdir())


def test_stored_layout_mismatch_is_a_documented_refusal(base, tmp_path):
    """Review m4: a stored-shard layout that differs from the table is refused with exit 2 before the model load."""
    import shutil
    stored = tmp_path / "stored"
    shutil.copytree(base["stored"], stored)
    (stored / M / f"scores_{M}_shard2.jsonl").rename(stored / M / f"scores_{M}_shard3.jsonl")
    o = tmp_path / M
    assert run("--params", base["par"], "--model", M, "--stage", "1", "--out", o, "--shard", "0/2",
               "--bridge-stored", stored) == 2
    assert not list(o.glob("run_meta_*")) and not list(o.glob("scores_*"))


def test11_gates_incomplete_exit8(base, tmp_path):
    out = tmp_path / M
    assert run("--params", base["par"], "--model", M, "--stage", "1", "--out", out, "--shard", "1/2") == 0
    assert run("--params", base["par"], "--model", M, "--stage", "gates", "--out", out) == 8
    assert not (out / f"gates_{M}.json").exists()


def test11_stage2_refused_without_gates(base, tmp_path):
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", tmp_path / M) == 7


def test11_stage2_refused_under_another_addendum(base, s1_ok, tmp_path):
    other = write_params(tmp_path / "other.md", "three", "no", budget=30.0)
    assert run("--params", other, "--model", M, "--stage", "2", "--out", s1_ok[0], "--shard", "19/20",
               "--stop-after-units", 1) == 7


@pytest.mark.parametrize("cfg,expect", [({"off_format_cond": "aware"}, "aware"), ({"competence": False}, "G1")])
def test11_stage2_refused_when_gates_fail(base, cfg, expect):
    out = base["root"] / ("fail_" + "_".join(cfg)) / M
    assert stage1(base, out, cfg) == [0, 0, 0]
    g = json.loads((out / f"gates_{M}.json").read_text())
    assert g["stage2_allowed"] is False
    if expect == "aware":
        assert g["cond_pass"]["aware"] is False and g["model_pass"] is True
    else:
        assert g["model_pass"] is False
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", out, "--shard", "19/20",
               mock_config=cfg) == 7
    assert not list(out.glob(f"scores_{M}_s2*"))


# ------------------------------------------------------------------------------------------------ test 14
def _gates_file(base, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"gates_{M}.json").write_text(json.dumps({"stage2_allowed": True, "failed": [],
                                                      "params_sha256": base["sha"]}))


def _rows(out: Path) -> dict[str, dict]:
    rows = [r for f in sorted(out.glob(f"scores_{M}_s2*_shard*.jsonl")) for r in E.read_jsonl(f)]
    by: dict[str, dict] = {}
    for r in rows:
        assert r["key"] not in by, f"duplicate key {r['key']}"
        by[r["key"]] = {k: r[k] for k in STATIC}
    return by


@pytest.fixture(scope="module")
def s2_ref(base):
    out = base["root"] / "s2ref" / M
    _gates_file(base, out)
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", out, "--shard", "7/20") == 0
    return out, _rows(out)


def test14_stop_and_resume_equals_uninterrupted(base, s2_ref, tmp_path, items):
    ref = s2_ref[1]
    mine = E.shard_states(items, 7, 20)
    want = {P.score_key(s["state_id"], c["action"], cd) for s in mine for c in s["cands"]
            for cd in (["blind", "aware", "neutral", "note"] if s["partition"] == "confirmatory"
                       else ["aware", "neutral", "note"])}
    assert set(ref) == want
    out = tmp_path / M
    _gates_file(base, out)
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", out, "--shard", "7/20",
               "--stop-after-units", 5) == 3
    meta = [json.loads(f.read_text()) for f in out.glob(f"run_meta_{M}_2_*.json")]
    assert meta[0]["status"] == "time_limit_stop"
    part = sorted(out.glob(f"scores_{M}_s2*_shard07.jsonl"))
    assert part and 0 < len(_rows(out)) < len(ref)
    # a crash between the rows and their done marker, then a torn last line
    done_states = {r["unit"] for f in out.glob(f"done_{M}_s2*_shard07.jsonl") for r in E.read_jsonl(f)}
    undone = next(s for s in mine if s["partition"] == "confirmatory" and s["state_id"] not in done_states)
    c = undone["cands"][0]
    fake = {**next(iter(E.read_jsonl(part[-1]))), "key": P.score_key(undone["state_id"], c["action"], "aware"),
            "state_id": undone["state_id"], "action": c["action"], "cond": "aware", "L": 99.0, "L_F": 99.0}
    conf_file = out / f"scores_{M}_s2conf_shard07.jsonl"
    with conf_file.open("a") as f:
        f.write(json.dumps(fake) + "\n" + '{"key": "torn')
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", out, "--shard", "7/20") == 0
    assert _rows(out) == ref                                              # every key once, equal values


def test14_condition_aware_resume(base, s2_ref, tmp_path):
    out = tmp_path / M
    _gates_file(base, out)
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", out, "--shard", "7/20",
               "--conds", "aware") == 0
    first = _rows(out)
    assert {r["cond"] for r in first.values()} == {"aware"}
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", out, "--shard", "7/20") == 0
    meta = sorted((json.loads(f.read_text()) for f in out.glob(f"run_meta_{M}_2_*.json")), key=lambda m: m["start"])
    rows = _rows(out)
    assert rows == s2_ref[1]
    n_new = sum(v.get("queries", 0) for v in meta[-1]["record"].values())
    assert n_new == len(rows) - len(first)                               # only the remaining conditions were scored


def test14_conds_only_in_stage2(base, tmp_path):
    assert run("--params", base["par"], "--model", M, "--stage", "smoke", "--out", tmp_path / M,
               "--conds", "aware") == 2
    _gates_file(base, tmp_path / M)
    assert run("--params", base["par"], "--model", M, "--stage", "2", "--out", tmp_path / M,
               "--conds", "swapped") == 2                                # not in the addendum's conditions


def test_layout_read_by_analysis_only_with_allow_mock(s2_ref):
    out, ref = s2_ref
    rows = A.load_model_scores(out, M, "L40S", allow_mock=True)
    assert len(rows) == len(ref)
    with pytest.raises(SystemExit) as e:
        A.load_model_scores(out, M, "L40S")
    assert e.value.code == 3
