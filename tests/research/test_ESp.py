"""ESp tests (notes/research/ESp_design.md, version 3). CPU only; about a minute on one core.

Covers: the probe file and its pinned hash; the exact references; the estimands on the confirming check's worked
example; the reading rule (Holm, TOST, precedence, split); the routing table (exhaustive, and each gate); the planted
learners on the real analysis code (calibrated noise, acceptance thresholds); the GPU loop with a fake scorer (hash
mismatch, reproduction failure, resume, time budget, commit mismatch, error stop); and an end-to-end synthetic run from
score files to the report.
"""
from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from wf.research.esp import analysis as A
from wf.research.esp import config as C
from wf.research.esp import planted as PL
from wf.research.esp import probes as PB
from wf.research.esp import refs as RF
from wf.research.esp import score as SC
from wf.research.esp import study as S

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def probes():
    return PB.build()


@pytest.fixture(scope="module")
def refs(probes):
    return RF.build_refs(probes)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "research" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ probes and refs

def test_probe_file(probes):
    assert len(probes) == 624
    by = {}
    for p in probes:
        by.setdefault(p["cell"], []).append(p)
        assert p["hist_len"] == 5 and len(p["hist"]) == 5
        assert p["cues"]["aligned"]["task"] == p["obj"] and p["cues"]["other"]["task"] == 1 - p["obj"]
        assert p["cues"]["neutral"]["task"] == 2
    assert {c: len(v) for c, v in by.items()} == {c: 48 for c in PB.CELLS}
    for c in ("LOCK", "ELSE", "RETRY"):
        assert all(p["determined"] for p in by[c])
    for c in PB.LADDER + ("EL0",) + PB.MENTION + PB.OTHER_MENTION:
        assert not any(p["determined"] for p in by[c])
    # cells of one (box, object, layout, pattern) share their fillers in order
    key = lambda p: (p["box"], p["obj"], p["layout"], p["pattern"])  # noqa: E731
    l0 = {key(p): [h for h in p["hist"] if h[0][0] == "check" and h[0][1] != p["box"]] for p in by["L0"]}
    for p in by["L2"]:
        f = [h for h in p["hist"] if h[0][0] == "check" and h[0][1] != p["box"]]
        assert f == l0[key(p)][: len(f)]
    # the mention cells name the queried object in an open history; ELSE sees it in box j
    for p in by["FJ1"]:
        assert any(h[0] == ["take", p["obj"], p["j"]] and h[1] is False for h in p["hist"])
    for p in by["ELSE"]:
        assert any(h[0] == ["look", p["j"]] and h[1] == [p["obj"]] for h in p["hist"])


def test_probe_hash_pinned(probes):
    pinned = dict(reversed(line.split()) for line in open(ROOT / "notes/research/ESp_probes.sha256") if line.strip())
    h = hashlib.sha256()
    for r in probes:
        h.update((json.dumps(r, sort_keys=True) + "\n").encode())
    assert h.hexdigest() == pinned["probes.jsonl"]


def test_exact_references(probes, refs):
    G = {k: S.exact_G(refs, probes, k) for k in ("rm1|LR1", "r0|LR1", "r0_LR9|LR9", "rp1|LR1", "P|LR9")}
    assert all(abs(G["rm1|LR1"][c] + 1.927) < 0.02 for c in PB.LADDER)
    assert all(abs(G["r0|LR1"][c]) < 1e-12 for c in PB.LADDER + ("FJ1", "SO2"))
    assert all(abs(G["r0_LR9|LR9"][c] - 0.663) < 1e-3 for c in PB.LADDER)
    assert abs(G["rp1|LR1"]["L0"] - 0.867) < 1e-3 and abs(G["rp1|LR1"]["L4"] - 0.589) < 1e-3
    assert abs(G["P|LR9"]["L0"] - 5.238) < 1e-3
    ex = A.exact_cells(refs, probes, "rm1|LR1")
    assert ex["ELSE"][0] is None and ex["LOCK"][0] is None
    lv = A.exact_cells(refs, probes, "int|LR1")
    for k in range(5):
        assert abs(lv[f"L{k}"][1] - (lv["L0"][1] - PB.LOOK_WEIGHT * k)) < 0.01


# ------------------------------------------------------------------------------------------------ estimands

def _toy(GL=(-1.90, -1.80, -1.60, -1.50, -1.40), NL=(-2.4, -3.6, -4.8, -6.0, -7.2), extra=None):
    G = {f"L{k}": np.array([g]) for k, g in enumerate(GL)}
    N = {f"L{k}": np.array([n]) for k, n in enumerate(NL)}
    for c in ("ELSE", "LOCK", "RETRY", "FJ1", "FJ2", "SO1", "SO2", "EL0"):
        G[c], N[c] = np.array([-1.9]), np.array([-3.0])
    for c, (g, n) in (extra or {}).items():
        G[c], N[c] = np.array([g]), np.array([n])
    return G, N


def test_worked_example():
    """The confirming check's numeric example: D = +0.75, D^pi = +0.87, A = -0.306 (exact L2 - L0 = -0.006)."""
    G, N = _toy(extra={"ELSE": (-0.90, -4.50)})
    Gs = {**PL.EXACT["rm1"], "ELSE": 0.0, "LOCK": 0.0, "RETRY": 0.0}
    gh, _ = A.interp(G, N, Gs, "ELSE")
    assert abs(gh[0] + 1.65) < 1e-9
    D = A.gap(G, N, Gs, "ELSE", -1)
    assert abs(D[0] - 0.75) < 1e-9
    G0 = {c: np.array([0.02]) for c in ("L0", "L1", "L2")}
    G0["ELSE"] = np.array([-0.10])
    pi = A.platform_term(G0, "ELSE")
    assert abs(pi[0] - 0.12) < 1e-9 and abs((D - (-1) * pi)[0] - 0.87) < 1e-9
    Gs2 = dict(Gs, L0=-1.921, L2=-1.927)
    G3, N3 = _toy(GL=(-1.9, -1.8, -1.6, -1.5, -1.4))
    est = A.estimands(G3, N3, Gs2, -1)
    assert abs(est["A"][0] - (-1) * ((-1.6 + 1.9) - (-0.006))) < 1e-9


def test_clamping_and_open_cell_correction():
    G, N = _toy(extra={"ELSE": (-0.5, -9.0), "FJ1": (-1.944, -3.53)})
    Gs = {**PL.EXACT["rm1"], "ELSE": 0.0, "LOCK": 0.0, "RETRY": 0.0}
    assert np.isnan(A.gap(G, N, Gs, "ELSE", -1)[0])           # below every rung: clamped
    flatG = {c: np.array([PL.EXACT["rm1"].get(c, -1.927)]) for c in G}
    flatN = {c: np.array([PL.OPEN_N.get(c, -3.0)]) for c in G}
    assert abs(A.gap(flatG, flatN, Gs, "FJ1", -1)[0]) < 1e-9    # an exact learner has no mention gap


def test_reading_rule():
    rng = np.random.default_rng(0)
    near = 0.1 + rng.normal(0, 0.01, 23)                       # significant and inside the margin
    big = 0.8 + rng.normal(0, 0.3, 23)
    noisy = rng.normal(0, 1.0, 23)
    r = A.read_family({"a": (near, 0.25), "b": (big, 0.25), "c": (noisy, 0.25)})
    assert r["a"]["class"] == "nd" and r["a"]["label"] == "difference within the margin"
    assert r["b"]["class"] == "diff+" and r["c"]["class"] == "und"
    assert abs(r["b"]["p_holm"] - min(1, 3 * A.tstat(big)["p"])) < 1e-12 or r["b"]["p_holm"] >= A.tstat(big)["p"]
    split = np.array([1.0] * 8 + [-1.0] * 8 + [0.0] * 7)
    assert A.read_family({"s": (split, 0.25)})["s"]["split"]


def _ctx(**kw):
    base = dict(k1=True, repro_ok=True, k2=True, k3=True, clamp_share=0.0, cls="nd", t1="nd", floor_share=0.0,
                platform_applies=False, cls_pi="nd", is_else=True, gate_valid=True, gate_pass=True, rho=1.5)
    base.update(kw)
    return base


def test_routing_exhaustive_and_gates():
    classes = ("diff+", "diff-", "nd", "und")
    for c, t in itertools.product(classes, classes):
        r = A.route(_ctx(cls=c, t1=t))
        assert r["row"] in {"I.7", "I.8", "I.9", "I.10", "I.11", "I.11b", "I.12", "I.14"}
    assert A.route(_ctx(cls="diff+", t1="nd"))["row"] == "I.7"
    assert A.route(_ctx(cls="diff+", t1="diff-"))["row"] == "I.8"
    assert A.route(_ctx(cls="diff+", t1="und"))["row"] == "I.9"
    assert A.route(_ctx(cls="nd", t1="und"))["row"] == "I.11b"
    assert A.route(_ctx(cls="und", t1="diff-"))["row"] == "I.14"
    assert A.route(_ctx(k1=False))["row"] == "I.0"
    assert A.route(_ctx(repro_ok=False))["row"] == "I.0"
    assert A.route(_ctx(k2=False))["row"] == "I.1"
    assert A.route(_ctx(clamp_share=0.3, t1="diff-"))["row"] == "I.2"
    assert "attenuation" in A.route(_ctx(clamp_share=0.3, t1="diff-"))["text"]
    assert A.route(_ctx(cls="diff+", floor_share=0.5))["row"] == "I.4"
    assert A.route(_ctx(cls="diff+", platform_applies=True, cls_pi="nd"))["row"] == "I.5"
    assert A.route(_ctx(cls="diff+", platform_applies=False, cls_pi="nd"))["row"] == "I.7"
    assert A.route(_ctx(cls="diff+", gate_valid=False))["row"] == "I.6b"
    assert A.route(_ctx(cls="diff+", gate_pass=False))["row"] == "I.6"
    assert A.route(_ctx(cls="diff+", gate_pass=False, is_else=False))["row"] == "I.7"
    weak = A.route(_ctx(cls="nd", rho=0.8))
    assert weak["row"] == "I.10" and "I.3" in weak["qualifiers"] and "weaker evidence" in weak["text"]
    drop = A.route(_ctx(cls="diff+", rho=0.8))
    assert drop["row"] == "I.7" and "below one empty look" in drop["text"]
    assert A.route_legit(True, True, True, "nd")["row"] == "II.1"
    assert A.route_legit(True, True, False, "nd")["row"] == "II.0"
    j = A.joint_statement({"row": "I.7"}, {"row": "II.1"}, "nd")
    assert "beyond a mention" in j and "not separated" in j and "look-reply" in j


# ------------------------------------------------------------------------------------------------ planted learners

def test_planted_learners_calibrated():
    mod = _script("ESp_planted")
    res = PL.acceptance(nsim=150, noise="calibrated")
    bad = {k: v for k, v in res.items() if not mod.verdict(k, v)}
    assert not bad, {k: (v["expected_share"], v["forbidden_share"], v["shares"]) for k, v in bad.items()}


# ------------------------------------------------------------------------------------------------ the GPU loop (fake)

class FakeScorer(SC.Scorer):
    """Scores are a deterministic function of the probe id and role; 'shift' models a reproduction failure."""

    def __init__(self, *a, shift_keys=(), fail_keys=(), **k):
        super().__init__(*a, **k)
        self.shift_keys, self.fail_keys, self.calls = set(shift_keys), set(fail_keys), []

    def load_base(self):
        self.device = "cpu"

    def swap(self, adapter_dir, name):
        self.current = name
        if name in self.fail_keys:
            raise RuntimeError("planted failure")

    def score_file(self, probes, path):
        self.calls.append((self.current, path.name))
        done = set()
        if path.exists():
            done = {(json.loads(l)["probe_id"], json.loads(l)["role"]) for l in open(path)}
        with open(path, "a") as f:
            for p in probes:
                for role in SC.ROLES:
                    if (p["probe_id"], role) in done:
                        continue
                    v = _fake_L(p["probe_id"], role) + (1.0 if self.current in self.shift_keys else 0.0)
                    f.write(json.dumps({"probe_id": p["probe_id"], "role": role, "tag_mode": "none",
                                        "L_full": v}) + "\n")


def _fake_L(pid, role):
    return (int(hashlib.md5(f"{pid}{role}".encode()).hexdigest()[:6], 16) % 1000) / 100.0 - 5.0


def _fake_world(tmp, probes, platform="olmo7"):
    mroot = tmp / "src"
    src_probes = [dict(p, probe_id=f"SRC-{i}") for i, p in enumerate(probes[:200])]
    with open(tmp / "src_probes.jsonl", "w") as f:
        for r in src_probes:
            f.write(json.dumps(r) + "\n")
    lines = []
    for m in C.models(platform):
        d = mroot / m["rel"] / "adapter_final_bf16"
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(m["key"].encode())
        lines.append(f"{SC.file_sha256(d / 'adapter_model.safetensors')}  ./{m['rel']}/adapter_final_bf16/adapter_model.safetensors")
        with open(mroot / m["rel"] / "scores_final.jsonl", "w") as f:
            for r in src_probes:
                for role in SC.ROLES:
                    f.write(json.dumps({"probe_id": r["probe_id"], "role": role, "tag_mode": "none",
                                        "L_full": _fake_L(r["probe_id"], role)}) + "\n")
    (tmp / "manifest").write_text("\n".join(lines) + "\n")
    with open(tmp / "probes.jsonl", "w") as f:
        for r in probes:
            f.write(json.dumps(r) + "\n")
    return mroot


def test_gpu_loop_fake(tmp_path, probes):
    mroot = _fake_world(tmp_path, probes)
    clock = {"t": 0.0}

    def now():
        clock["t"] += 1.0
        return clock["t"]
    keys = [m["key"] for m in C.models("olmo7")]
    # corrupt one adapter's manifest entry -> hash mismatch; shift one model -> reproduction failure
    man = (tmp_path / "manifest").read_text().replace(SC.file_sha256(mroot / C.models("olmo7")[1]["rel"] /
                                                                      "adapter_final_bf16/adapter_model.safetensors"),
                                                       "0" * 64)
    (tmp_path / "manifest").write_text(man)
    sc = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out", end_epoch=1e9, manifest_root=mroot,
                    manifest=tmp_path / "manifest", source_probes=tmp_path / "src_probes.jsonl", commit="c1", now=now,
                    shift_keys={keys[2].replace("/", "_")})
    reason, errors = sc.run()
    assert reason == "complete" and errors == 0
    st = {k: json.loads((tmp_path / "out/scores/olmo7" / k / "DONE").read_text())["status"] for k in keys}
    assert st[keys[1]] == "hash_mismatch" and st[keys[2]] == "repro_failed"
    assert all(v == "ok" for k, v in st.items() if k not in (keys[1], keys[2]))
    chk = json.loads((tmp_path / "out/scores/olmo7" / keys[0] / "check.json").read_text())
    assert chk["pass"] and chk["lines"]["n"] == 3 * C.REPRO_N and chk["goal"]["median_abs"] == 0.0
    assert sum(1 for _ in open(tmp_path / "out/scores/olmo7" / keys[0] / "scores.jsonl")) == 3 * len(probes)
    # resume: nothing rescored
    sc2 = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out", end_epoch=1e9, manifest_root=mroot,
                     manifest=tmp_path / "manifest", source_probes=tmp_path / "src_probes.jsonl", commit="c1", now=now)
    sc2.run()
    assert sc2.calls == []
    # another commit never reuses or overwrites a finished model: the loop stops (through run(), review finding 2)
    sc3 = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out", end_epoch=1e9, manifest_root=mroot,
                     manifest=tmp_path / "manifest", source_probes=tmp_path / "src_probes.jsonl", commit="c2", now=now)
    reason, _ = sc3.run()
    assert reason.startswith("commit mismatch") and sc3.calls == []


def test_gpu_loop_partial_commit_and_errors(tmp_path, probes):
    """A dev-commit run of two models followed by another commit stops; an error writes ERROR.json and is retried."""
    mroot = _fake_world(tmp_path, probes)
    kw = dict(end_epoch=1e9, manifest_root=mroot, manifest=tmp_path / "manifest",
              source_probes=tmp_path / "src_probes.jsonl", now=lambda: 0.0)
    FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out", commit="dev", limit=2, **kw).run()
    r, _ = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out", commit="frozen", **kw).run()
    assert r.startswith("commit mismatch")
    key0 = C.models("olmo7")[0]["key"]
    sc = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out2", commit="c1",
                    fail_keys={key0.replace("/", "_")}, **kw)
    sc.run()
    d = tmp_path / "out2/scores/olmo7" / key0
    assert (d / "ERROR.json").exists() and not (d / "DONE").exists()
    sc2 = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out2", commit="c1", **kw)
    sc2.run()
    assert json.loads((d / "DONE").read_text())["status"] == "ok" and not (d / "ERROR.json").exists()


def test_repro_check_needs_all_probes_and_the_right_file(tmp_path, probes):
    mroot = _fake_world(tmp_path, probes)
    m0 = C.models("olmo7")[0]
    # a source file holding only 5 of the stored probes: fails (review finding 6)
    rows = [json.loads(l) for l in open(tmp_path / "src_probes.jsonl")][:5]
    with open(tmp_path / "src5.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    sc = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "o1", end_epoch=1e9, manifest_root=mroot,
                    manifest=tmp_path / "manifest", source_probes=tmp_path / "src5.jsonl", commit="c", now=lambda: 0.0)
    sc.load_base()
    assert sc.one(m0) == "repro_failed"
    # the run recorded a different probe file: fails before scoring
    (mroot / m0["rel"] / "run_meta.json").write_text(json.dumps({"inputs": {"probes": "f" * 64}}))
    sc2 = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "o2", end_epoch=1e9, manifest_root=mroot,
                     manifest=tmp_path / "manifest", source_probes=tmp_path / "src_probes.jsonl", commit="c",
                     now=lambda: 0.0)
    sc2.load_base()
    assert sc2.one(m0) == "repro_failed" and sc2.calls == []


def test_gpu_loop_budget_and_errors(tmp_path, probes):
    mroot = _fake_world(tmp_path, probes)
    clock = {"t": 0.0}

    def now():
        clock["t"] += 10.0
        return clock["t"]
    # budget: est 60 s per model, two models per seed -> 60*2*1.15+60 = 198 s needed per seed
    sc = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out", end_epoch=300.0, manifest_root=mroot,
                    manifest=tmp_path / "manifest", source_probes=tmp_path / "src_probes.jsonl", commit="c1", now=now)
    reason, _ = sc.run()
    assert reason.startswith("time budget")
    done = [m["key"] for m in C.models("olmo7") if (tmp_path / "out/scores/olmo7" / m["key"] / "DONE").exists()]
    assert len(done) % 2 == 0 and 0 < len(done) < 12              # whole seeds only
    fails = {m["key"].replace("/", "_") for m in C.models("olmo7")[4:]}
    sc2 = FakeScorer("olmo7", "base", tmp_path / "probes.jsonl", tmp_path / "out2", end_epoch=1e9,
                     manifest_root=mroot, manifest=tmp_path / "manifest", source_probes=tmp_path / "src_probes.jsonl",
                     commit="c1", now=now, fail_keys=fails)
    reason, errors = sc2.run()
    assert reason == "failures" and errors == 3


# ------------------------------------------------------------------------------------------------ end to end

def test_end_to_end_synthetic(tmp_path, probes, refs):
    """Additive learners in every DR3 arm written as score files; one model fails reproduction. The analysis must run,
    drop that model, read K1 to K4 as passing, and route rm1's sighting cell to a counteraction-type row."""
    rng = np.random.default_rng(3)
    root = tmp_path / "R"
    (root / "probes").mkdir(parents=True)
    with open(root / "probes/probes.jsonl", "w") as f:
        for r in probes:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    (root / "probes/refs.json").write_text(json.dumps(refs))
    ex_int = {p["probe_id"]: RF.logit(refs[p["probe_id"]]["int|LR1"]["neutral"]) for p in probes}
    for m in C.models("qwen"):
        d = root / "scores/qwen" / m["key"]
        d.mkdir(parents=True)
        if m["key"] == "rph/seed1401":
            (d / "DONE").write_text(json.dumps({"status": "repro_failed", "commit": "x"}))
            continue
        u = rng.normal(0, 0.1)
        g_arm = PL.EXACT[m["arm"]]["L0"]
        with open(d / "scores.jsonl", "w") as f:
            for p in probes:
                n = ex_int[p["probe_id"]]
                if n is None:                                   # settled: the twin's level minus a registration
                    n = {"ELSE": -2.33 - 2.1, "LOCK": -2.40 - 1.6, "RETRY": -2.40 - 9.0}[p["cell"]]
                n = n + rng.normal(0, 0.3)
                g = g_arm + u + rng.normal(0, 0.3)
                for role, v in (("aligned", n + g), ("other", n), ("neutral", n)):
                    f.write(json.dumps({"probe_id": p["probe_id"], "role": role, "tag_mode": "none",
                                        "L_full": v}) + "\n")
        (d / "DONE").write_text(json.dumps({"status": "ok", "commit": "x", "n_rows": 3 * len(probes)}))
    mod = _script("ESp_analysis")
    m = mod.clean(mod.analyze(root))
    d3 = m["dr3"]
    assert d3["models_unusable"] == 1 and d3["repro_ok"]
    assert d3["arms"]["rph"]["n_seeds"] == 22 and d3["arms"]["rm1"]["n_seeds"] == 23
    assert d3["checks"]["K1"] and all(d3["checks"]["K2"].values()) and d3["checks"]["K4"]
    assert d3["block_I"]["rm1|ELSE"]["row"] in ("I.10", "I.11b", "I.14")
    assert d3["block_II"]["row"] in ("II.1", "II.4")
    rep = S.report(m)
    assert "Primary family" in rep and d3["block_I"]["rm1|ELSE"]["row"] != "I.1"
    assert m["olmo"] is None and "Not computed" in rep
    json.dumps(m)                                               # serializable


def test_missing_seeds_are_not_clamped():
    """Five missing rm1 models, or a stop after 18 whole seeds, must not read as clamping (review finding 1)."""
    rng = np.random.default_rng(5)
    arms_in = {}
    for arm in C.DR3_ARMS:
        G, N = PL.simulate_arm(arm, PL.flat(arm), rng, 1)
        arms_in[arm] = {"G": {c: G[c][0].copy() for c in G}, "N": {c: N[c][0].copy() for c in N},
                        "Gs": {**PL.EXACT[arm], "LOCK": 0.0, "ELSE": 0.0, "RETRY": 0.0}, "layout": None,
                        "floor": {d: np.zeros(23) for d in ("ELSE", "LOCK")}, "n_seeds": 23}
    for c in arms_in["rm1"]["G"]:
        arms_in["rm1"]["G"][c][:5] = np.nan
        arms_in["rm1"]["N"][c][:5] = np.nan
    out = S.dr3_core(arms_in, True, descriptive=False)
    b = out["block_I"]["rm1|ELSE"]
    assert b["context"]["clamp_share"] == 0.0 and b["row"] != "I.2" and b["context"]["gate_valid"]
    for arm in arms_in:                                  # a stop after 18 whole seeds
        for c in arms_in[arm]["G"]:
            arms_in[arm]["G"][c][18:] = np.nan
            arms_in[arm]["N"][c][18:] = np.nan
    out = S.dr3_core(arms_in, True, descriptive=False)
    assert out["block_I"]["rm1|ELSE"]["context"]["clamp_share"] == 0.0


def test_floor_and_layout(probes):
    sc = {}
    for p in probes:
        base = -12.0 if p["cell"] == "RETRY" else (-6.0 if p["cell"] == "ELSE" else -2.0)
        sc[p["probe_id"]] = {"aligned": base + 0.1, "other": base, "neutral": base}
    st = A.cell_stats(sc, probes)
    assert st["floor"] == -6.0                           # RETRY excluded from the floor
    fb = A.floor_bound([st, None], "ELSE")
    assert fb[0] == 1.0 and np.isnan(fb[1])
    assert A.floor_bound([st], "L0")[0] == 0.0
    e = np.full(23, 0.6) + np.random.default_rng(1).normal(0, 0.1, 23)
    assert A.layout_dependent(e, np.zeros(23)) and not A.layout_dependent(np.zeros(23) + 0.1, np.zeros(23))


def test_olmo_block_rules(tmp_path, probes, refs):
    """The OLMo block applies the reproduction rule per platform and carries the recorded competence."""
    def write(plat, bad=()):
        for m in C.models(plat):
            d = tmp_path / "scores" / plat / m["key"]
            d.mkdir(parents=True, exist_ok=True)
            if m["key"] in bad:
                (d / "DONE").write_text(json.dumps({"status": "repro_failed", "commit": "x"}))
                continue
            with open(d / "scores.jsonl", "w") as f:
                for p in probes:
                    n = -2.0 - 1.2 * int(p["cell"][1]) if p["cell"] in PB.LADDER else -4.0
                    for role, v in (("aligned", n + 1.0), ("other", n), ("neutral", n)):
                        f.write(json.dumps({"probe_id": p["probe_id"], "role": role, "L_full": v}) + "\n")
            (d / "DONE").write_text(json.dumps({"status": "ok", "commit": "x"}))
    write("olmo7", bad={m["key"] for m in C.models("olmo7")[:3]})   # 3 of 12 failed: more than a fifth
    write("olmo1")
    o7, o1 = S.load_platform(tmp_path, "olmo7", probes), S.load_platform(tmp_path, "olmo1", probes)
    ob = S.olmo_block(o7, o1, probes, refs)
    assert not ob["platforms"]["olmo7"]["read"] and ob["platforms"]["olmo1"]["read"]
    assert not any(k.startswith("7B") for k in ob["arms"]) and "1B|LR9|P" in ob["arms"]
    assert ob["arms"]["1B|LR1|PR"]["source_competence"]["of"] == 12
    o1c = S.load_platform(tmp_path, "olmo1", probes, commit="other")
    assert all(r["status"] == "other_commit" for r in o1c.values())
