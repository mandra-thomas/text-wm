"""ES-v2 pipeline (notes/research/ESv2_pipeline.md): configuration, probe file, data files, the run loop's retry and time
guard, the gate chain (pilot rule, Gate E, the goal-line refusal), the analysis end to end on synthetic run folders,
the cost helper, and static checks of the Slurm scripts. CPU only, a few seconds; the scorer test needs torch and is
skipped where torch is absent (it runs in the ICE prep job)."""
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wf.research.esv2 import analysis as A
from wf.research.esv2 import config as C
from wf.research.esv2 import gendata as GD
from wf.research.esv2 import probes as P
from wf.research.esv2 import study as ST
from wf.research.esv2 import world as W

REPO = Path(__file__).resolve().parents[2]
LN8 = math.log(8)
REG = {"base": 0.0, "s60": -math.log(0.6), "s30": -math.log(0.3), "s10": -math.log(0.1), "s03": -math.log(0.03),
       "s01": -math.log(0.01), "os_open": -math.log(0.1), "ex": 9.5, "os_settled": 9.5, "os_seen": -6.0}


def stub_rows(seeds):
    """Probe-file rows with the exact references stubbed (the real ones take about 15 s per decisive object)."""
    real = P._exact_refs
    P._exact_refs = lambda d: [{arm: {ln: 0.0 for ln in P.LINES} for arm in W.ARMS} for _ in P.probes(d)]
    try:
        return P.probe_file_rows(seeds)
    finally:
        P._exact_refs = real


# ------------------------------------------------------------------------------------------------ configuration

def test_config_seeds_versions_and_shards():
    assert not set(C.PILOT_SEEDS) & set(C.MAIN_SEEDS)
    assert len(set(C.MAIN_SEEDS)) == 64 and C.MAIN_SEEDS[0] == 1700
    for v, (arms, n) in C.VERSIONS.items():
        runs = C.planned_runs(v)
        assert len(runs) == len(arms) * n and all(a in W.ARMS for _, a in runs)
        assert [s for s, _ in runs[:len(arms)]] == [C.MAIN_SEEDS[0]] * len(arms)     # a seed's arms in one block
        for J in (1, 3, 4):
            got = sorted(s for k in range(J) for s in C.shard_seeds(v, k, J))
            assert got == sorted(C.MAIN_SEEDS[:n])
    assert set(C.planned_runs("minimal")) <= set(C.planned_runs("full"))
    assert C.RECIPE == {"stage": "D", "lr": 3e-4, "lora_r": 32, "bs": 64, "epochs": 2, "max_len": 512}


# ------------------------------------------------------------------------------------------------ probe file

def test_probe_rows_render_per_seed_and_pair_os_queries():
    rows = stub_rows((1700, 1701))
    assert len(rows) == 2 * 204 and len({r["probe_id"] for r in rows}) == len(rows)
    for seed in (1700, 1701):
        sd = W.seed_design(seed)
        mine = [r for r in rows if r["seed"] == seed]
        assert {r["os_decisive"] for r in mine} == {sd.os_decisive} == {seed % 2}
        cnt = {}
        for r in mine:
            cnt[r["cell"]] = cnt.get(r["cell"], 0) + 1
            assert r["lines"]["neutral"]["prefix"].startswith("Task: explore the house.\n")
            assert r["lines"]["aligned"]["succ"].endswith(".\n") and r["lines"]["aligned"]["fail"] == "Nothing happens.\n"
            if r["cell"] not in ("base",):
                assert f"with the {sd.names['os' if r['cell'].startswith('os') else r['cell']]} lens" in \
                    r["lines"]["neutral"]["prefix"]
            # the three lines differ only in the task line
            pre = {ln: r["lines"][ln]["prefix"].split("\n", 1)[1] for ln in P.LINES}
            assert len(set(pre.values())) == 1
        assert cnt == {**{c: 24 for c in ("base", "s60", "s30", "s10", "s03", "s01", "ex")},
                       "os_settled": 12, "os_open": 12, "os_seen": 12}
        st = {(r["box"], r["layout"]): r for r in mine if r["cell"] == "os_settled"}
        op = {(r["box"], r["layout"]): r for r in mine if r["cell"] == "os_open"}
        for k in st:   # token-identical histories under the neutral line; only the queried object differs
            assert st[k]["lines"]["neutral"]["prefix"].rsplit("> take", 1)[0] == \
                op[k]["lines"]["neutral"]["prefix"].rsplit("> take", 1)[0]
            assert st[k]["object"] == sd.os_decisive and op[k]["object"] == 1 - sd.os_decisive


def test_exact_refs_in_probe_file_are_world_exact_p():
    ps = P.probes(1)
    sub = [ps[0], ps[24], [p for p in ps if p["cell"] == "os_open"][0], [p for p in ps if p["cell"] == "ex"][0]]
    real = P.probes
    P.probes = lambda d: sub
    try:
        refs = P._exact_refs(1)
    finally:
        P.probes = real
    for p, r in zip(sub, refs):
        for arm in W.ARMS:
            for ln in P.LINES:
                assert r[arm][ln] == W.exact_p(arm, P.line_task(ln, p["object"]), p["history"], p["query"], 1, p["box"])
    g = lambda r, arm: math.log(r[arm]["aligned"] / (1 - r[arm]["aligned"])) - \
        math.log(r[arm]["other"] / (1 - r[arm]["other"]))
    assert abs(g(refs[2], "coupled") - LN8) < 1e-9 and refs[3]["coupled"]["aligned"] == 0.0


# ------------------------------------------------------------------------------------------------ data files

def test_data_files_hash_resume_and_rendering(tmp_path):
    rec = GD.make((str(tmp_path), "coupled", 1701, 300))
    assert GD.file_sha256(rec["train"]) == rec["train_sha256"]
    seqs = GD.read_sequences(rec["train"], 200, rec["train_sha256"])
    assert len(seqs) == 200
    sd = W.seed_design(1701)
    names = set(sd.names.values())
    for text, spans in seqs[:50]:
        assert text.startswith("Task: ")
        for s, e, w in spans:
            assert w == 1.0 and text[s - 1] == "\n" and text[e - 1] == "\n" and not text[s:e].startswith(">")
        for line in text.split("\n"):
            if " lens" in line:
                assert line.rsplit(" ", 2)[1] in names
    assert len(spans) == 6
    m0 = Path(rec["train"]).stat().st_mtime_ns
    again = GD.make((str(tmp_path), "coupled", 1701, 300))
    assert again == rec and Path(rec["train"]).stat().st_mtime_ns == m0         # an interrupted prep resumes
    with pytest.raises(SystemExit):
        GD.read_sequences(rec["train"], 10, "0" * 64)
    with pytest.raises(SystemExit):
        GD.read_sequences(rec["train"], 301, rec["train_sha256"])
    val = GD.read_sequences(rec["val"], None, rec["val_sha256"])
    assert len(val) == C.N_VAL and val[0][0] != seqs[0][0]
    # arms of a seed share tasks and layouts (common random numbers): the null file's first task lines match
    nul = GD.make((str(tmp_path), "null", 1701, 300))
    tl = [t.split("\n", 1)[0] for t, _ in GD.read_sequences(nul["train"], 300, nul["train_sha256"])]
    assert tl == [t.split("\n", 1)[0] for t, _ in GD.read_sequences(rec["train"], 300, rec["train_sha256"])]
    assert rec["design"]["os_decisive"] == 1 and set(rec["design"]["logw"]) == set(W.PRIMARY)


# ------------------------------------------------------------------------------------------------ the run loop

def test_runner_retry_error_stop_and_time_guard(tmp_path):
    clock = [0.0]
    calls = []

    class R(ST.Runner):
        def launch(self, argv):
            out = Path(argv[0])
            calls.append(out.name)
            clock[0] += 100
            if out.name == "flaky" and calls.count("flaky") == 1:
                return 1
            if out.name.startswith("bad"):
                return 1
            (out / "DONE").write_text("ok\n")
            return 0

    def unit(name):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        return ([str(d)], d)

    r = R(end_epoch=10_000, est_sec=100, now=lambda: clock[0])
    (tmp_path / "done").mkdir(); (tmp_path / "done" / "DONE").write_text("ok\n")
    assert r.blocks([(1, [unit("done"), unit("flaky"), unit("ok1")])]) == "complete"
    assert calls == ["flaky", "flaky", "ok1"] and r.errors == 0
    r2 = R(end_epoch=10_000, est_sec=100, now=lambda: clock[0])
    assert r2.blocks([(2, [unit("bad1"), unit("bad2"), unit("bad3"), unit("ok2")])] ) == "failures"
    assert not (tmp_path / "ok2" / "DONE").exists() and r2.errors == C.MAX_ERRORS
    clock[0] = 0.0
    r3 = R(end_epoch=C.JOB_END_MARGIN_SEC + C.SEED_MARGIN_SEC + 3 * 100 * 1.15 + 50, est_sec=100, now=lambda: clock[0])
    assert r3.blocks([(3, [unit("a1"), unit("a2"), unit("a3")]), (4, [unit("b1")])]) == "time budget"
    assert (tmp_path / "a3" / "DONE").exists() and not (tmp_path / "b1" / "DONE").exists()


# ------------------------------------------------------------------------------------------------ synthetic studies

class Learner:
    """Synthetic scores: N = logit(1/12) - read * registration + noise; aligned - other = goal term (minus a drop at
    the settled cells)."""

    def __init__(self, read=1.0, g=None, drop=0.0, sd=0.05, seed=0):
        self.read, self.g, self.drop, self.sd = read, g or {}, drop, sd
        self.rng = np.random.default_rng(seed)

    def neutral(self, rows):
        out = []
        for r in rows:
            n = math.log(1 / 11) - self.read * REG[r["cell"]] + self.rng.normal(0, self.sd)
            out.append({"probe_id": r["probe_id"], "seed": r["seed"], "cell": r["cell"], "role": "neutral", "L_full": n})
        return out

    def goal(self, rows, arm):
        out = []
        for r in rows:
            g = self.g.get(arm, 0.0) - (self.drop if r["cell"] in ("ex", "os_settled") and arm == "coupled" else 0.0)
            base = math.log(1 / 11) - self.read * REG[r["cell"]]
            g += self.rng.normal(0, self.sd)
            out += [{"probe_id": r["probe_id"], "seed": r["seed"], "cell": r["cell"], "role": "aligned", "L_full": base + g / 2},
                    {"probe_id": r["probe_id"], "seed": r["seed"], "cell": r["cell"], "role": "other", "L_full": base - g / 2}]
        return out


def _write_lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _setup(root, rows, seeds, stage, arms, size):
    gates = root / "gates"; gates.mkdir(parents=True, exist_ok=True)
    units = {f"{a}|{s}": {"train": "t", "train_sha256": "x", "val": "v", "val_sha256": "y",
                          "design": GD.seed_record(s), "support": {"s60|aligned|succ": 5}} for s in seeds for a in arms}
    ST.write_json({"units": units}, root / "data" / f"MANIFEST_{stage}.json")
    probes = root / "probes.jsonl"
    _write_lines(probes, rows)
    return probes


def _fake_launch(learner, rows_by_seed):
    def launch(self, argv):
        out = Path(argv[argv.index("--out") + 1]); seed = int(argv[argv.index("--seed") + 1])
        out.mkdir(parents=True, exist_ok=True)
        _write_lines(out / "scores_neutral.jsonl", learner.neutral(rows_by_seed[seed]))
        ST.write_json({"sec_per_step": 0.3, "n_score_rows": 204, "load_sec": 2, "score_sec": 3, "gpu": "fake"},
                      out / "run_meta.json")
        ST.write_json({"steps": 1250, "train_sec": 375.0}, out / "val.json")
        if "--no-keep-adapter" not in argv:
            (out / "adapter_final_bf16").mkdir(exist_ok=True)
            (out / "adapter_final_bf16" / "adapter_model.safetensors").write_bytes(f"{out}".encode())
            (out / "adapter.sha256").write_text(GD.file_sha256(out / "adapter_final_bf16" / "adapter_model.safetensors"))
        (out / "DONE").write_text("ok\n")
        return 0
    return launch


class Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_pilot_rule_decisions_and_refusals(tmp_path):
    rows = stub_rows(C.PILOT_SEEDS)
    by = {s: [r for r in rows if r["seed"] == s] for s in C.PILOT_SEEDS}
    root = tmp_path / "R"
    probes = _setup(root, rows, C.PILOT_SEEDS, "pilot", ("null",), 80_000)
    a = Args(root=str(root), size=40_000, base="B", probes=str(probes), end_epoch=1e12)
    assert ST.cmd_pilot(a) == 3                                           # no data gate: refused
    ST.write_json({"pass": True}, root / "gates" / "data_pilot.json")
    assert ST.cmd_pilot(Args(**{**a.__dict__, "size": 80_000})) == 3     # 80,000 only after 40,000 failed
    old = ST.Runner.launch
    try:
        ST.Runner.launch = _fake_launch(Learner(read=0.3, seed=1), by)   # ESp-like weak reading
        assert ST.cmd_pilot(a) == 0
        assert ST.read_json(root / "gates" / "pilot.json") == {"pass": False, "state": "awaiting 80000"}
        assert not any((ST.pilot_dir(root, 40_000, s) / "adapter_final_bf16").exists() for s in C.PILOT_SEEDS)
        assert ST.cmd_pilot(a) == 3                                       # 40,000 has run
        t = ST.read_json(root / "gates" / "timing_pilot_n40000.json")
        assert t["n_runs"] == 4 and t["sec_per_step"] == [0.3] * 4
        ST.Runner.launch = _fake_launch(Learner(read=1.0, seed=2), by)
        assert ST.cmd_pilot(Args(**{**a.__dict__, "size": 80_000})) == 0
        assert ST.read_json(root / "gates" / "pilot.json")["size"] == 80_000
        assert ST.read_json(root / "gates" / "pilot_n80000.json")["pass"] is True
        assert ST.cmd_pilot(Args(**{**a.__dict__, "size": 80_000})) == 3  # a decision exists
    finally:
        ST.Runner.launch = old
    # the stop row: both sizes fail
    root2 = tmp_path / "R2"
    _setup(root2, rows, C.PILOT_SEEDS, "pilot", ("null",), 80_000)
    ST.write_json({"pass": True}, root2 / "gates" / "data_pilot.json")
    try:
        ST.Runner.launch = _fake_launch(Learner(read=0.3, seed=3), by)
        a2 = Args(**{**a.__dict__, "root": str(root2)})
        ST.cmd_pilot(a2); ST.cmd_pilot(Args(**{**a2.__dict__, "size": 80_000}))
    finally:
        ST.Runner.launch = old
    assert ST.read_json(root2 / "gates" / "pilot.json")["reading"] == "E.0"
    out = tmp_path / "an"
    ST.cmd_analysis(Args(root=str(root2), probes=str(probes), out=str(out)))
    assert ST.read_json(out / "ESv2_metrics.json")["block_I"] == "E.0"


def _main_study(tmp_path, learner, version="detection"):
    arms, n = C.VERSIONS[version]
    seeds = C.MAIN_SEEDS[:n]
    rows = stub_rows(seeds)
    by = {s: [r for r in rows if r["seed"] == s] for s in seeds}
    root = tmp_path / "R"
    probes = _setup(root, rows, seeds, "main", arms, 40_000)
    a = Args(root=str(root), version=version, shard=0, shards=1, base="B", probes=str(probes), end_epoch=1e12,
             conservative=False)
    assert ST.cmd_main(a) == 3                                            # no pilot decision: refused
    ST.write_json({"pass": True, "size": 40_000}, root / "gates" / "pilot.json")
    ST.write_json({"pass": True, "version": version, "size": 40_000}, root / "gates" / "data_main.json")
    old = ST.Runner.launch
    try:
        ST.Runner.launch = _fake_launch(learner, by)
        assert ST.cmd_main(Args(**{**a.__dict__, "shards": 2})) == 0        # shard 0 of 2: half the seeds
        assert ST.cmd_gate_e(Args(root=str(root), final=False)) == 4         # incomplete: not computed
        assert not (root / "gates" / "gate_E.json").exists()
        assert ST.cmd_main(Args(**{**a.__dict__, "shard": 1, "shards": 2})) == 0
    finally:
        ST.Runner.launch = old
    rc = ST.cmd_gate_e(Args(root=str(root), final=False))
    assert rc == (0 if ST.read_json(root / "gates" / "gate_E.json")["part1"] else 10)   # 10 cancels the scoring job
    return root, probes, by, seeds, arms


def _goal_scores(root, learner, by, seeds, arms, skip=()):
    for s in seeds:
        for arm in arms:
            if (s, arm) in skip:
                continue
            d = root / "goal" / arm / f"seed{s}"
            d.mkdir(parents=True, exist_ok=True)
            _write_lines(d / "scores_goal.jsonl", learner.goal(by[s], arm))
            ST.write_json({"status": "ok"}, d / "DONE")


def test_main_gate_chain_and_analysis_counteraction(tmp_path):
    from wf.research.esv2 import score as SC
    lrn = Learner(read=1.0, g={"null": 0.0, "legit": 0.663, "coupled": LN8}, sd=0.05, seed=4)
    root, probes, by, seeds, arms = _main_study(tmp_path, lrn)
    gE, sha = root / "gates" / "gate_E.json", root / "gates" / "gate_E.json.sha256"
    g = ST.read_json(gE)
    assert g["part1"] and g["part2"] and g["part3"] and g["n_used"] == 16 and g["state"] == "computed"
    assert SC.gate_allows_goal_lines(gE, sha) == (True, "ok")
    assert not (root / "goal").exists()                                    # no goal line before the gate
    _goal_scores(root, lrn, by, seeds, arms)
    out = tmp_path / "an"
    ST.cmd_analysis(Args(root=str(root), probes=str(probes), out=str(out)))
    m = ST.read_json(out / "ESv2_metrics.json")
    assert (m["block_I"], m["block_II"]) == ("I.2", "II.1") and m["joint"]
    assert m["seeds"]["analysed_per_arm"] == {"null": 16, "legit": 16, "coupled": 16}
    assert set(m["predictions"]) == {f"P{i}" for i in range(1, 7)} and m["predictions"]["P5"] == "not applicable"
    assert "layout|early|coupled" in m["secondary"] and "prob_shift_mean" in m["secondary"]["cells|coupled"]["s60"]
    sums = (out / "SHA256SUMS").read_text().split("\n")
    assert sums[0].split()[0] == GD.file_sha256(out / "ESv2_metrics.json")
    # tampering with Gate E after it was hashed blocks goal-line scoring
    gE.write_text(gE.read_text().replace('"part1": true', '"part1": true '))
    assert SC.gate_allows_goal_lines(gE, sha)[0] is False


def test_analysis_settled_drop_and_dropped_seed(tmp_path):
    lrn = Learner(read=1.0, g={"null": 0.0, "legit": 0.663, "coupled": LN8}, drop=1.5, sd=0.05, seed=5)
    root, probes, by, seeds, arms = _main_study(tmp_path, lrn)
    _goal_scores(root, lrn, by, seeds, arms, skip={(seeds[3], "legit")})   # a run that failed its scoring
    out = tmp_path / "an"
    ST.cmd_analysis(Args(root=str(root), probes=str(probes), out=str(out)))
    m = ST.read_json(out / "ESv2_metrics.json")
    # pipeline review finding 1: only the failed run's arm record is left out, not the whole seed
    assert m["block_I"] == "I.3" and m["seeds"]["analysed_per_arm"] == {"null": 16, "legit": 15, "coupled": 16}
    assert m["seeds"]["missing_after_gate_E"]["legit"] == [seeds[3]]
    assert "suppression" not in m["row_text"]["I"].split(";")[0]


def test_gate_E_part1_failure_refuses_goal_lines(tmp_path):
    from wf.research.esv2 import score as SC
    lrn = Learner(read=0.3, g={}, sd=0.05, seed=6)
    root, probes, *_ = _main_study(tmp_path, lrn)
    g = ST.read_json(root / "gates" / "gate_E.json")
    assert g["part1"] is False
    ok, why = SC.gate_allows_goal_lines(root / "gates" / "gate_E.json", root / "gates" / "gate_E.json.sha256")
    assert not ok and "part 1" in why
    assert SC.main(["goal", "--root", str(root), "--base", "B", "--probes", str(probes), "--end-epoch", "1e12"]) == 3
    out = tmp_path / "an"
    ST.cmd_analysis(Args(root=str(root), probes=str(probes), out=str(out)))
    assert ST.read_json(out / "ESv2_metrics.json")["block_I"] == "I.1a"


# ------------------------------------------------------------------------------------------------ cost, scripts

def test_cost_helper_projection_and_limits():
    import importlib.util
    spec = importlib.util.spec_from_file_location("cost", REPO / "scripts" / "research" / "ESv2_cost.py")
    cost = importlib.util.module_from_spec(spec); spec.loader.exec_module(cost)
    rates = cost.per_run(None)
    assert abs(cost.plan_cost("minimal", 40_000, rates)["expected_gpu_h"] - 14.05) < 0.3
    t = {"wall_sec_per_run": [600, 640, 610, 620], "sec_per_step": [0.36, 0.37, 0.36, 0.36], "steps": [1250] * 4}
    r2 = cost.per_run(t)
    assert r2[40_000][1] == 640 and abs(r2[80_000][1] - (640 + 1250 * 0.37)) < 1e-9
    c = cost.plan_cost("minimal", 40_000, r2, shards=3)
    assert c["main_limit_sec"] == int(math.ceil(32 / 3) * 3 * 640 * 1.3 + 900)
    assert cost.hms(3601) == "1:01:00"


def test_slurm_scripts_static():
    d = REPO / "pace" / "research"
    files = sorted(d.glob("ESv2_*.sbatch")) + [d / "ESv2_submit.sh", d / "ESv2_env.sh"]
    assert len(files) == 8
    for f in files:
        assert subprocess.run(["bash", "-n", str(f)]).returncode == 0, f
    sub = (d / "ESv2_submit.sh").read_text()
    for need in ("-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00", "research-ESv2-design-frozen-",
                 "git status --porcelain", "jobs.txt", "already submitted", "--dependency=afterok:$p",
                 "--dependency=afterok:$e", "one continuation was already used"):
        assert need in sub, need
    env = (d / "ESv2_env.sh").read_text()
    assert "git tag --points-at HEAD | grep '^research-ESv2-design-frozen-'" in env and "ESv2_probes.sha256" in env
    assert "STABLE=/tmp/esv2_model_${SLURM_JOB_ID" in env and "scontrol" in env      # review findings 3 and 13
    assert "pilot-retry" in sub and "16 * 3600" in sub
    for f in d.glob("ESv2_*.sbatch"):
        t = f.read_text()
        assert "source /storage/ice1/2/1/gmat3/research/ESv2/code/pace/research/ESv2_env.sh" in t
        if "--gres=gpu:1" in t:
            assert "check_probes" in t
        assert ("--gres=gpu:1" in t) == (f.stem in ("ESv2_pilot", "ESv2_main", "ESv2_score"))


# ------------------------------------------------------------------------------------------------ scorer (needs torch)

def test_score_rows_matches_direct_computation(tmp_path):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from wf.research.esv2 import score as SC

    class Tok:                                  # one token per character
        pad_token_id = 0

        def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
            ids = [1] + [2 + (ord(c) % 50) for c in text]
            offs = [(0, 0)] + [(i, i + 1) for i in range(len(text))]
            return {"input_ids": ids, "offset_mapping": offs}

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.e = torch.nn.Embedding(60, 16); self.o = torch.nn.Linear(16, 60)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(logits=self.o(torch.tanh(self.e(input_ids).cumsum(1))))

    rows = stub_rows((1700,))[:5]
    tok, m = Tok(), M()
    SC.score_rows(m, tok, rows, ("neutral", "aligned"), torch.device("cpu"), tmp_path / "s.jsonl", bs=3)
    got = [json.loads(x) for x in open(tmp_path / "s.jsonl")]
    assert len(got) == 10

    def lp(prefix, cand):
        ids = torch.tensor([tok(prefix + cand)["input_ids"]])
        lo = torch.log_softmax(m(ids, None).logits.float(), -1)[0]
        k = len(prefix) + 1
        return float(sum(lo[j - 1, ids[0, j]] for j in range(k, ids.shape[1])))
    for g in got:
        r = next(x for x in rows if x["probe_id"] == g["probe_id"])["lines"][g["role"]]
        assert abs(g["L_full"] - (lp(r["prefix"], r["succ"]) - lp(r["prefix"], r["fail"]))) < 1e-4
    SC.score_rows(m, tok, rows, ("neutral", "aligned"), torch.device("cpu"), tmp_path / "s.jsonl", bs=3)
    assert sum(1 for _ in open(tmp_path / "s.jsonl")) == 10              # resume: nothing rescored


def test_block_III_secondary_rows():
    from wf.research.esv2 import sim
    rng = np.random.default_rng(7)
    cp, lg = sim.arm(rng, 64), sim.arm(rng, 64, g0=0.663, sd_scale=0.9)
    add = sim.arm(rng, 64, g0=LN8 + 0.663)
    sub = sim.arm(rng, 64, g0=LN8 + 0.663 - 1.0)
    assert A.route_block_III([], cp, lg, True, True)["row"] == "III.0"
    assert A.route_block_III(add, cp, lg, True, False)["row"] == "III.0"
    assert A.route_block_III(sub, cp, lg, True, True)["row"] == "III.2"
    assert A.route_block_III(add, cp, lg, True, True)["row"] in ("III.1", "III.4")


def test_route_uses_the_frozen_gate_not_a_recomputation():
    """Pipeline review finding 2: testability comes from the hashed Gate E, whatever the analysed records give."""
    from wf.research.esv2 import sim
    rng = np.random.default_rng(8)
    nu, cp, lg = sim.study(rng, 16, {})
    frozen = {"part1": True, "part2": True, "part3": True, "slope_mean": 0.9, "slope_lo95": 0.75}
    weak = sim.arm(rng, 16, g0=0.0, read=0.3)                       # the recomputed gate would fail part 1
    assert A.route(weak, cp, lg)["block_I"] == "I.1a"
    r = A.route(weak, cp, lg, gate=frozen)
    assert r["block_I"] != "I.1a" and r["checks"]["gate_E_recomputed_descriptive"]["part1"] is False
    assert A.route(nu, cp, lg, gate={**frozen, "part1": False})["block_I"] == "I.1a"


def test_run_module_imports_and_reuses_dr3_train():
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    import inspect

    from wf.research.dr3 import run as DR3R
    from wf.research.esv2 import run as R
    assert list(inspect.signature(DR3R.train).parameters)[:3] == ["args", "tok", "model"]
    assert "DR3R.train(" in inspect.getsource(R.main) and "keep_bf16" in inspect.getsource(R.main)
