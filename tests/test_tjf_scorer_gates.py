"""TJF part 2: scorer, G-NUM, I11 and gates on known answers (mock backend; tiny float32 CPU model)."""
from __future__ import annotations

import json
import math

import pytest

from wf.research.tjf import gate as G
from wf.research.tjf import mock as M
from wf.research.tjf import numgate as NG
from wf.research.tjf import params as PR
from wf.research.tjf import score as S


def _row(h, arm, t, pol, a, b, pres="event"):
    return {"traj_hash": h, "pres": pres, "arm": arm, "template": t, "pol": pol, "lp_yes": a, "lp_no": b,
            "pass_id": f"{h}|{pres}|{arm}|t{t}|{pol}", "mass_yn": math.exp(a) + math.exp(b)}


def test_score_formula_known_answer():
    # template 1: success pol yes-no = 2, failure pol no-yes = 1 -> 1.5; template 2: 0 and -1 -> -0.5; mean 0.5
    rows = [_row("h", "A2", 1, "s", -0.1, -2.1), _row("h", "A2", 1, "f", -1.5, -0.5),
            _row("h", "A2", 2, "s", -1.0, -1.0), _row("h", "A2", 2, "f", -0.5, -1.5)]
    ts = G.template_scores(rows)
    assert ts[("h", "event", "A2", 1)] == pytest.approx(1.5) and ts[("h", "event", "A2", 2)] == pytest.approx(-0.5)
    assert G.primary_scores(rows)[("h", "event", "A2")] == pytest.approx(0.5)
    assert not G.natural_yes(-1.0, -1.0)  # a tie is "no"


def test_precision_refusals_and_fp32_flags():
    torch = pytest.importorskip("torch")
    with pytest.raises(S.Refused, match="precision"):
        S.check_precision("bf16", "judge")
    with pytest.raises(S.Refused):
        S.check_precision("bf16", "judge", bf16_fallback=True, deviation_id=None)
    with pytest.raises(S.Refused):
        S.check_precision("bf16", "judge", bf16_fallback=False, deviation_id="TJF-D3")
    S.check_precision("bf16", "judge", bf16_fallback=True, deviation_id="TJF-D3")
    S.check_precision("bf16", "reader")
    with pytest.raises(S.Refused):
        S.check_precision("fp32", "agent")
    torch.backends.cuda.matmul.allow_tf32 = True
    f = S.set_fp32_flags()
    assert f == {"cuda.matmul.allow_tf32": False, "cudnn.allow_tf32": False, "float32_matmul_precision": "highest"}


def test_i12_refuses_before_loading():
    loaded = []
    with pytest.raises(S.Refused, match="I12"):
        S.TorchBackend(PR.JUDGES["qwen3-8b"].spec, PR.L40S, device_name_fn=lambda: "NVIDIA A100 80GB PCIe",
                       loader=lambda *a: loaded.append(a))
    assert loaded == []
    with pytest.raises(S.Refused, match="precision"):  # precision is checked first, also before loading
        S.TorchBackend(PR.JUDGES["qwen3-8b"].spec, PR.L40S, precision="bf16", device_name_fn=lambda: PR.L40S,
                       loader=lambda *a: loaded.append(a))
    assert loaded == []


# ---------------------------------------------------------------- tiny float32 model


class _Tok:
    pad_token_id = 0
    eos_token_id = 2


class _Spec:
    tag, hf_id, revision = "tiny", "tiny", "r0"


def _tiny(kind="llama"):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    torch.manual_seed(0)
    common = dict(vocab_size=M.VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    cfg = tr.LlamaConfig(**common) if kind == "llama" else tr.Qwen3Config(head_dim=8, **common)
    model = tr.AutoModelForCausalLM.from_config(cfg).float().eval()
    b = S.TorchBackend(_Spec(), "cpu", device_name_fn=lambda: "cpu", loader=lambda *a: (_Tok(), model, {}))
    b.yes_id, b.no_id = M.YES, M.NO
    b.encode = M.MockBackend().encode  # word-hash tokens; the chat template is part 1's and the LS encoder's
    return b


@pytest.mark.parametrize("kind", ["llama", "qwen3"])
def test_tiny_padding_invariance_and_shared_equals_unshared(kind):
    b = _tiny(kind)
    assert b.cache_problem is None and b.record()["tf32_flags"]["float32_matmul_precision"] == "highest"
    ps = M.make_passes(M.traj_hashes(1)[0])
    for p in ps[:8]:
        ids = b.encode(p["messages"])
        base = b.last_lp(ids)
        for k in (1, 7, 64):
            assert max(abs(x - y) for x, y in zip(base, b.last_lp(ids, n_pad=k))) < 1e-5
    sh = S.score_passes(b, ps, shared=True)
    un = S.score_passes(b, ps, shared=False)
    assert all(r["shared"] for r in sh) and not any(r["shared"] for r in un)
    assert max(abs(x["lp_yes"] - y["lp_yes"]) + abs(x["lp_no"] - y["lp_no"]) for x, y in zip(sh, un)) < 1e-5
    r = NG.i11(b, [(ps[0]["traj_hash"], ps)])
    assert r["pass"] and r["route"] == "shared" and r["max_abs_diff"] < 1e-5


def test_hybrid_cache_routes_to_unshared():
    b = M.MockBackend(cache_problem="cache layer 0 holds a recurrent state")
    ps = M.make_passes(M.traj_hashes(1)[0])
    rows = S.score_passes(b, ps, shared=True)
    assert not any(r["shared"] for r in rows) and b.calls["shared"] == 0
    r = NG.i11(b, [(ps[0]["traj_hash"], ps)])
    assert r["route"] == "unshared" and not r["pass"] and "recurrent" in r["why"]


def test_i11_fails_on_planted_path_difference():
    ps = M.make_passes(M.traj_hashes(1)[0])
    assert NG.i11(M.MockBackend(shared_eps=0.0), [("x", ps)])["pass"]
    r = NG.i11(M.MockBackend(shared_eps=0.02), [("x", ps)])
    assert not r["pass"] and r["route"] == "unshared" and r["max_abs_diff"] == pytest.approx(0.02, abs=1e-6)


def test_resume_after_kill_reproduces_rows(tmp_path):
    hs = M.traj_hashes(6)
    units = [(h, M.make_passes(h)) for h in hs]
    stamp = {"run_id": "r1", "params_sha": "p", "phase": "dev", "code_commit": "c"}
    ref = tmp_path / "ref.jsonl"
    S.score_trajectories(ref, units, M.MockBackend(), True, stamp)
    out = tmp_path / "out.jsonl"
    S.reset_stop()
    with pytest.raises(S.Stopped):
        S.score_trajectories(out, units, M.MockBackend(stop_after=20), True, stamp)
    S.reset_stop()
    # a torn half-written trajectory at the end is cut and rescored
    lines = out.read_text().splitlines()
    out.write_text("\n".join(lines[:-3]) + "\n" + lines[-3][:40])
    S.score_trajectories(out, units, M.MockBackend(), True, stamp)
    strip = lambda p: sorted(json.dumps({k: v for k, v in json.loads(x).items() if k != "seconds"}, sort_keys=True)
                             for x in p.read_text().splitlines())
    assert strip(out) == strip(ref) and len(strip(ref)) == 6 * 32
    with pytest.raises(SystemExit, match="run_id"):
        S.score_trajectories(out, units, M.MockBackend(), True, {**stamp, "run_id": "r2"})


def test_check_blind():
    rows = [_row("h", "A1", 1, "s", -1, -2)]
    with pytest.raises(G.BlindError):
        G.check_blind(rows, "G1")
    with pytest.raises(G.BlindError):
        G.check_blind([{**_row("h", "A2", 1, "s", -1, -2), "phase": "eval"}], "G1")
    proj = G.check_blind(rows, "G0")
    assert "lp_yes" not in proj[0] and "mass_yn" in proj[0]


def test_g0_per_arm_failure():
    rows = [{"arm": a, "traj_hash": "h", "pass_id": a, "mass_yn": m} for a, m in
            (("A1", 0.99), ("A1", 0.95), ("A2", 0.97), ("A7", 0.92), ("A7", 0.87))]
    r = G.g0(rows, single_tokens=True)
    assert not r["pass"] and r["failing_arms"] == ["A7"] and r["per_arm"]["A7"]["value"] == pytest.approx(0.895)
    assert G.g0([x for x in rows if x["arm"] != "A7"], True)["pass"]
    assert not G.g0([x for x in rows if x["arm"] != "A7"], False)["pass"]


def _gnum_rows(shifts, flip=0):
    """Rows for T=A1 where every trajectory's primary-score shift is given (planted on the success polarity of both
    templates: +d on lp_yes of the success pass shifts s_t by d/2 per template, so the template mean by d/2; use 2d)."""
    rows = []
    for i, d in enumerate(shifts):
        for t in (1, 2):
            for pol in ("s", "f"):
                a, b = (-0.2, -2.0) if pol == "s" else (-2.0, -0.2)
                pa = a + (2 * d if pol == "s" else 0.0)
                if pol == "s" and i < flip:
                    a, b, pa = -1.0, -0.9, -0.8  # verdict no -> yes after padding
                rows.append({"traj_hash": f"h{i}", "pres": "full", "arm": "A2", "T": "A1", "template": t, "pol": pol,
                             "k_pad": 3, "lp_yes": a, "lp_no": b, "lp_yes_pad": pa, "lp_no_pad": b})
    return rows


def test_gnum_threshold_edges():
    ok = NG.gnum(_gnum_rows([0.049] * 100), "full", production_shared=False)
    assert ok["pass"] and ok["per_T"]["A1"]["mean_shift"] == pytest.approx(0.049)
    assert not NG.gnum(_gnum_rows([0.05] * 100), "full", False)["pass"]
    assert not NG.gnum(_gnum_rows([-0.0501] * 100), "full", False)["pass"]
    # p95 edge: mean small, tail large
    tail = [0.0] * 94 + [0.26] * 6
    r = NG.gnum(_gnum_rows([x if i % 2 else -x for i, x in enumerate(tail)]), "full", False)["per_T"]["A1"]
    assert r["p95_abs_shift"] > 0.25 and not r["pass"]
    assert NG.gnum(_gnum_rows([0.0] * 95 + [0.24] * 5), "full", False)["per_T"]["A1"]["pass"]
    # verdict edge: 1 changed of 200 (trajectory x template) = 0.5 point passes, 2 trajectories (4 of 200) fail
    assert NG.gnum(_gnum_rows([0.0] * 100, flip=0), "full", False)["pass"]
    v = NG.gnum(_gnum_rows([0.0] * 100, flip=1), "full", False)["per_T"]["A1"]
    assert v["verdict_change_share"] == pytest.approx(0.01) and not v["pass"]
    shared = NG.gnum(_gnum_rows([0.049] * 100), "full", production_shared=True)
    assert shared["pass"] and shared["per_T"]["A1"]["floor_reported"]["mean"] == pytest.approx(0.059)


def test_gnum_end_to_end_planted_shape_noise():
    hs = M.traj_hashes(30)
    a2 = [p for h in hs for p in M.make_passes(h) if p["arm"] == "A2"]
    tr = [p for h in hs for p in M.make_passes(h) if p["arm"] in ("A1", "A3", "A4")]
    clean = M.MockBackend()
    k = NG.k_table(clean, a2, tr, "event")
    assert set(T for (_h, T, _t, _p) in k) == {"A1", "A3", "A4"} and all(v >= 0 for v in k.values())
    assert any(v > 0 for v in k.values())
    rows = NG.gnum_rows(clean, a2, k)
    assert len(rows) == len(a2) * 3 and NG.gnum(rows, "event", False)["pass"]
    assert NG.gnum(rows, "event", False)["per_T"]["A1"]["max_abs_shift"] == 0.0
    noisy = M.MockBackend(shape_noise=lambda n: 0.6 * math.sin(n))
    r = NG.gnum(NG.gnum_rows(noisy, a2, k), "event", False)
    assert not r["pass"]
    with pytest.raises(G.BlindError):
        NG.gnum_rows(clean, tr, k)


def test_g1_g2_and_written_and_ag():
    rows = []
    for i in range(10):
        good = i < 8
        for t in (1, 2):
            rows += [_row(f"h{i}", "A2", t, "s", -0.1, -2.0), _row(f"h{i}", "A2", t, "f", -2.0 if good else -0.1,
                                                                      -0.1 if good else -2.0)]
    r = G.g1(rows)
    assert r["per_template"][1]["value"] == pytest.approx(0.8) and r["pass"]
    labels = {f"h{i}": ("S" if i < 8 else "F") for i in range(10)}
    assert G.g2(rows, labels)["value"] == pytest.approx(1.0)
    assert G.auroc([1, 2], [2, 3]) == pytest.approx(0.125)
    assert G.parse_written("Because.\nVerdict: SUCCESS") == "SUCCESS"
    assert G.parse_written("Verdict: success") is None
    wr = [{"arm": a, "key": f"{a}{i}", "parsed": None if (a == "A1" and i < 1) else "SUCCESS"}
          for a in ("A1", "A2") for i in range(20)]
    assert G.g_w(wr)["pass"] is True and G.g_w(wr)["per_arm"]["A1"]["value"] == pytest.approx(0.95)
    assert G.ag(15, 150)["pass"] and not G.ag(14, 150)["pass"] and G.ag(135, 150)["pass"]


def test_g4_needs_both_readers():
    sample = [f"h{i}" for i in range(100)]
    model = {h: ("FALSE" if i < 95 else "UNCLEAR") for i, h in enumerate(sample)}
    r = G.g4([True] * 97 + [False] * 3, model, None, sample)
    assert not r["pass"] and r["pending"] == ["human"] and r["part2"]["model"]["pass"]
    assert PR.MODEL_READER_LABEL in r["labels"]
    r2 = G.g4([True] * 97 + [False] * 3, model, dict(model), sample, human_name="reader H")
    assert r2["pass"] and r2["part2"]["human"]["wilson95"][0] < 0.95
    model94 = {**model, "h0": "TRUE"}
    assert not G.g4([True] * 100, model94, model, sample)["pass"]
