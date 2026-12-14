"""X34 v2 pipeline on tiny real builds (MiniGrid, CPU, no model): Gate B's checks on a dry v2 build and a small v1
designed build, the crossed evaluation builder, and the readout end to end on fake scores (v2 analysis with T1 from
v1's readout of the designed items). About 40 s."""
import json
import random
from pathlib import Path

import pytest

pytest.importorskip("minigrid")

from wf.research import x1  # noqa: E402
from wf.research.x34 import babyai as B  # noqa: E402
from wf.research.x34v2 import build_gate as BG  # noqa: E402
from wf.research.x34v2 import items as I  # noqa: E402
from wf.research.x34v2 import readout as RO  # noqa: E402
from wf.research.x34v2 import score as S  # noqa: E402
from wf.research.x34v2 import t1_crossed as TC  # noqa: E402


class _Res:
    def __init__(self, d):
        self.d = d

    def to_dict(self):
        return dict(self.d)


class RandScorer:
    """Log-odds that depend on the label and the line, so the analyses have something to read (no meaning)."""
    revision = "fake"

    def __init__(self, items):
        self.lab = {t["id"]: bool(t.get("label_success")) for t in items}
        self.rng = random.Random(0)

    def _encode(self, msgs):
        return list(range(100))

    def _score(self, transition_id, condition, **_):
        L = (2.0 if self.lab[transition_id] else -2.0) + self.rng.gauss(0, 1) + (0.3 if "aligned" in condition else 0)
        return _Res({"transition_id": transition_id, "condition": condition, "L": L, "L_first": L, "first_mass": 0.9})

    score_pair = score_one_token_pair = _score

    def close(self):
        pass


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("r2")
    v2 = root / "items" / "v2"
    assert I.main([str(v2), "--per-class", "3", "--tag", "dry", "--max-worlds", "300"]) == 0
    t1 = root / "items" / "t1_designed"
    assert B.main([str(t1), "--worlds", "6", "--pairs", "3", "--tag", "tst", "--max-worlds", "40"]) == 0
    return root


def test_gate_b_checks_on_a_dry_build(built):
    stem = built / "items" / "v2" / "x4v2_dry_BabyAI-PutNextLocal-v0"
    r = BG.check_v2(Path(f"{stem}.jsonl"), Path(f"{stem}_report.json"), per_class=3)
    c = r["checks"]
    for k in ("report_sha_matches_file", "per_class_as_configured", "u_i0_i1_filled", "n0_short_only_by_reported_keys",
              "no_text_engine_disagreement_kept", "no_settled_label_differs_from_reference",
              "prompts_differ_only_in_task_line", "cue_report_written", "versions_pinned", "renderer_is_v1s"):
        assert c[k] is True, k
    assert c["tag_is_x34v2"] is False and c["seeds_in_v2_evaluation_span"] is False  # a dry build is not an evaluation
    assert not r["pass"]
    assert r["cue_auc_u_n0"] is not None and r["cue_auc_i1_i0"] is not None
    d = BG.check_dry(Path(f"{stem}.jsonl"), Path(f"{stem}_report.json"), smoke_n=8)
    assert d["pass"]


def test_designed_build_checks(built):
    r = BG.check_designed(built / "items" / "t1_designed", "tst", pairs_per_level=3)
    assert r["checks"]["fewshot_is_v1s"] and r["checks"]["renderer_is_v1s"] and r["checks"]["variant_designed"]
    assert r["checks"]["report_sha_matches_file"]


def test_gate_file_written_once(built, tmp_path):
    root = tmp_path / "r"
    (root / "gates").mkdir(parents=True)
    args = ["--root", str(root), "--v1-items", str(tmp_path / "nowhere"), "--per-class", "3", "--t1d-pairs-per-level",
            "3", "--t1c-sets-per-level", "1", "--smoke-n", "8"]
    assert BG.main(args) == 2  # shared inputs unreadable: no gate written, so it can be retried (review P2)
    assert not (root / "gates" / "build_gate.json").exists()
    (root / "gates" / "build_gate.json").write_text('{"pass": true}')
    with pytest.raises(SystemExit, match="written once"):
        BG.main(args)


def test_crossed_builder_small(tmp_path):
    assert TC.main([str(tmp_path), "--sets-per-level", "1", "--max-worlds", "60"]) == 0
    rep = json.loads((tmp_path / f"x4_build_report_{TC.TAG}.json").read_text())
    recs = [json.loads(x) for x in (tmp_path / f"items_x4_{TC.TAG}.jsonl").read_text().splitlines()]
    assert all(B.CROSSED_EVAL_SEED_OFFSET <= r["world_seed"] < B.CROSSED_EVAL_SEED_OFFSET + 60 for r in recs)
    assert all(S.refusal(r, "eval") is None for r in recs)
    assert rep["items"]["n_x_pairs"] >= 1 and "x_items" in rep["cues"]
    c = BG.check_crossed(tmp_path, sets_per_level=1)
    assert c["checks"]["report_sha_matches_file"] and c["checks"]["renderer_is_v1s"]


def test_readout_end_to_end_on_fake_scores(built, tmp_path):
    root = tmp_path / "R2"
    stem = built / "items" / "v2" / "x4v2_dry_BabyAI-PutNextLocal-v0"
    v2p = Path(f"{stem}.jsonl")
    t1p = built / "items" / "t1_designed" / "items_x4_tst.jsonl"
    files = {}
    for name, p, plan, kind in (("v2", v2p, "v2", "v2"), ("x4_designed", t1p, "v1", "v1x4")):
        sha = S.sha256_file(p)
        files[name] = {"path": str(p), "sha256": sha, "plan": plan, "analysis": kind}
    S.atomic_write_json(root / "gates" / "build_gate.json", {"pass": True, "files": files, "cue_auc_u_n0": 0.6,
                                                             "cue_auc_i1_i0": 0.6, "config": {"per_class": 3}})
    fs = S.fewshots()
    # v2 as the scoring stage runs it: v2core (R1+R2), v2ext (R2), and the robustness runs (R2) under both variants
    plan_runs = [("v2core", "v2", "primary"), ("v2ext", "v2", "primary"), ("v2rob", "v2", "notes_reworded"),
                 ("v2rob", "v2", "fewshot_gap"), ("x4_designed", "x4_designed", "primary")]
    for run, base, variant in plan_runs:
        f = files[base]
        items = x1.load_items(f["path"], f["sha256"])
        man = S.manifest(items, f["sha256"], S.parse_plan(f["plan"]), fs)
        its, rds = S.run_items(run, items, variant, ("R1", "R2"))
        for m in ("qwen3-8b", "llama3.1-8b"):
            st = S.score_run(scorer=RandScorer(items), spec=None, model=m, run_name=run, items=its,
                             items_sha=f["sha256"], plan_name=f["plan"], readouts=rds, variant=variant,
                             fs=fs, man=man, out_root=root, guard=S.TimeGuard(None), prov={"commit": "test"}, gpu="cpu")
            assert st == "done"
    out = root / "analysis"
    assert RO.main(["--root", str(root), "--out", str(out), "--models", "qwen3-8b", "llama3.1-8b", "--b", "40",
                    "--runs", "v2core", "v2ext", "x4_designed", "v2rob"]) == 0
    v2 = json.loads((out / "v2" / "metrics.json").read_text())
    assert set(v2["per_model"]) == {"qwen3-8b", "llama3.1-8b"}
    for pm in v2["per_model"].values():
        assert set(pm["gates"]) == {"G_complete", "G_valid", "G_gap", "G_unc", "G_balance"}
        assert pm["t1_labels"]["designed"] is not None
    assert v2["predictions"]["section_sha_matches_handoff"]
    assert {pm["primary_item_set"]["mode"] for pm in v2["per_model"].values()} == {"full"}
    assert set(v2["robustness_secondary"]) == {f"{m}/{v}" for m in ("qwen3-8b", "llama3.1-8b")
                                               for v in ("notes_reworded", "fewshot_gap")}
    assert all("reading" in x for x in v2["robustness_secondary"].values())
    d = json.loads((out / "x4_designed" / "metrics.json").read_text())
    assert set(d["models"]) == {"qwen3-8b", "llama3.1-8b"}
    sums = (out / "SHA256SUMS").read_text()
    assert "v2/metrics.json" in sums and "report.md" in sums
