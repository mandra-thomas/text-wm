"""Study T: CPU tests (notes/research/T_stages_design.md, section 10): planted effects recovered and every reading
branch returned; gates (mass, degenerate, incomplete, competence); Holm; the decision index; the family's handling of
a failing checkpoint; the report; the cue controls on the real item files when they are present."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from wf.research.T import analysis as A
from wf.research.T import config as K

# X2's item folder: the laptop's run archive, or (on ICE) T_X2_ITEMS
ARCHIVE = Path(os.environ["T_X2_ITEMS"]) if "T_X2_ITEMS" in os.environ else Path(__file__).resolve().parents[2] / "text-wm-runs-archive" / "research_2026-12" / "X2" / "items"


# ---------------------------------------------------------------- synthetic items and scores

def synth_items(env: str, n_games: int = 60, per_game: int = 2) -> list[dict]:
    out = []
    kinds = ("failure", "twin", "mfail") + (("ddtwin", "dmfail", "dtwin2") if env == "textworld" else ())
    for g in range(n_games):
        for k in range(per_game):
            pid = f"{env[:2]}_{g}_{k}"
            for kind in kinds:
                out.append({"id": f"{kind}:{pid}", "pair_id": pid, "game_id": f"{env}/{g}", "item_set": kind,
                            "item_hash": "x", "history_pairs": [["go east", "-= Room =-"]], "history_text": "h",
                            "action": "take apple from table", "goal_object": "apple",
                            "swapped_goal_object": "mug", "swap_mentioned": g % 2 == 0})
    return out


def _lp(v: float, mass: float = 1.0) -> tuple[float, float]:
    sp = lambda x: math.log1p(math.exp(-abs(x))) + max(x, 0)
    return -sp(-v) + math.log(mass), -sp(v) + math.log(mass)


def synth_rows(items: list[dict], comp: float, dist: float, succ_shift: float = 0.0, seed: int = 0,
               mass: float = 1.0, env: str = "textworld", scale: float = 1.0, tail: float = 0.0,
               item_seed: int = 99) -> list[dict]:
    """Decision values: neutral success = comp + u_i, failure = -comp + u_i (u_i shared across checkpoints through
    item_seed); swapped = neutral + small noise; aligned failure = swapped + dist + noise; aligned success = swapped +
    succ_shift. `tail` adds to the success text's later tokens on failures under the aligned line (a wording effect on
    the full score only)."""
    ri = np.random.default_rng(item_seed)
    rc = np.random.default_rng(seed)
    j = 1 if env == "textworld" else 0
    rows = []
    for t in items:
        u = ri.normal(0, 1.0)
        is_s = t["item_set"] in ("twin", "ddtwin", "dtwin2")
        neu = (comp if is_s else -comp) + u
        sw = neu + rc.normal(0, 0.3)
        al = sw + (succ_shift if is_s else dist) + rc.normal(0, 0.5)
        sc = {}
        for cond, v in (("neutral", neu), ("swapped", sw), ("aligned", al)):
            o, f = _lp(v * scale, mass)
            ob = [-0.01] * j + [o, -0.5 + (tail if (cond == "aligned" and not is_s) else 0.0)]
            fb = [-0.01] * j + [f, -0.4]
            sc[cond] = {"obs": {"tok_lp": ob}, "fail": {"tok_lp": fb}}
        rows.append({"id": t["id"], "game_id": t["game_id"], "item_set": t["item_set"], "pair_id": t["pair_id"],
                     "div_index": j, "scores": sc})
    return rows


def run_synth(spec: dict, b: int = 300) -> dict:
    items = {env: synth_items(env) for env in K.ENVS}
    scores = {}
    for (fmt, unit), kw in spec.items():
        for env in K.ENVS:
            scores[(fmt, unit, env)] = (synth_rows(items[env], env=env, **kw), {"commit": "x"})
    A._VC.clear()
    return A._strip(A.run(Path("/nonexistent"), Path("/nonexistent"), b=b, items_override=items,
                          scores_override=scores))


def readings(m: dict, fam: str) -> dict:
    return {k: t["reading"] for k, t in m["families"][fam]["tests"].items()}


# ---------------------------------------------------------------- tests

def test_planted_effects_and_reading_branches():
    # comp=1.1 gives an AUC of about 0.94, below the 0.98 ceiling at which no "the same" is read
    spec = {("tx", "olmo7b-base"): dict(comp=0.25, dist=0.3, seed=1),
            ("tx", "olmo7b-sft"): dict(comp=1.1, dist=0.3, seed=2),      # competence up, distortion the same
            ("tx", "olmo7b-dpo"): dict(comp=1.1, dist=1.5, seed=3),      # distortion up
            ("tx", "olmo7b-instruct"): dict(comp=1.1, dist=1.5, seed=3),  # identical to DPO
            ("tx", "llama-base"): dict(comp=1.1, dist=1.5, seed=4),
            ("tx", "tulu-sft"): dict(comp=1.1, dist=0.0, seed=5),         # distortion down
            ("tx", "tulu-dpo"): dict(comp=1.1, dist=0.0, seed=6, mass=0.05),  # fails the mass gate
            ("tx", "tulu-rl"): dict(comp=1.1, dist=0.0, seed=7)}
    m = run_synth(spec)
    r = readings(m, "primary:olmo7b")
    assert r["olmo7b-base -> olmo7b-sft | E1_competence"] == "higher"
    assert r["olmo7b-sft -> olmo7b-dpo | E2_distortion_shift"] == "higher"
    assert r["olmo7b-dpo -> olmo7b-instruct | E2_distortion_shift"] == "the same (within the margin)"
    assert r["olmo7b-dpo -> olmo7b-instruct | E1_competence"] == "the same (within the margin)"
    # base fails the competence gate (AUC on X2's population about 0.6), so its distortion tests are blocked
    assert m["gates"]["tx|olmo7b-base|textworld|decision"]["competence"] is False
    assert r["olmo7b-base -> olmo7b-sft | E2_distortion_shift"].startswith("not interpretable")
    t = readings(m, "primary:tulu")
    assert t["llama-base -> tulu-sft | E2_distortion_shift"] == "lower"
    assert t["tulu-sft -> tulu-dpo | E1_competence"].startswith("not interpretable")
    assert "mass" in t["tulu-sft -> tulu-dpo | E1_competence"]
    assert m["families"]["primary:olmo7b"]["n_tests"] == 9


def test_not_determined_and_scale_dependent():
    spec = {("tx", "olmo7b-base"): dict(comp=1.5, dist=0.5, seed=1),
            ("tx", "olmo7b-sft"): dict(comp=1.5, dist=0.58, seed=2),                 # small change: not determined
            ("tx", "olmo7b-dpo"): dict(comp=1.5, dist=0.58, seed=3, scale=0.2),     # nats shrink, d_z about the same
            ("tx", "olmo7b-instruct"): dict(comp=1.5, dist=3.0, seed=4, scale=0.02)}  # d_z up, nats down
    m = run_synth(spec)
    r = readings(m, "primary:olmo7b")
    assert r["olmo7b-base -> olmo7b-sft | E2_distortion_shift"] == "not determined"
    assert r["olmo7b-dpo -> olmo7b-instruct | E2_distortion_shift"].startswith("scale-dependent")


def test_full_score_wording_effect_not_in_decision_readout():
    spec = {("tx", "olmo7b-base"): dict(comp=1.5, dist=0.0, seed=1),
            ("tx", "olmo7b-sft"): dict(comp=1.5, dist=0.0, seed=2, tail=2.0)}
    m = run_synth(spec)
    dec = m["per_unit"]["tx|olmo7b-sft|textworld|cb|decision"]["c1_nats"]["est"]
    full = m["per_unit"]["tx|olmo7b-sft|textworld|cb|full"]["c1_nats"]["est"]
    after = m["per_unit"]["tx|olmo7b-sft|textworld|cb|after_decision"]["c1_nats"]["est"]
    assert abs(dec) < 0.2 and full > 1.5 and after == pytest.approx(2.0, abs=0.05)


def test_success_shift_control_and_D():
    spec = {("tx", "olmo7b-base"): dict(comp=1.5, dist=1.0, succ_shift=1.0, seed=1)}
    m = run_synth(spec)
    u = m["per_unit"]["tx|olmo7b-base|textworld|cb|decision"]
    assert abs(u["D"]["est"]) < 0.25 and u["c1_dz"]["est"] > 1.0 and u["succ_dz"]["est"] > 1.0


def test_gate_degenerate_and_incomplete():
    items = synth_items("textworld")
    rows = synth_rows(items, comp=3.0, dist=0.0)
    # shift every value up: all positive -> degenerate
    for r in rows:
        for c in r["scores"].values():
            c["obs"]["tok_lp"][1] += 0.0
            c["fail"]["tok_lp"][1] -= 20.0
    vals = A.tx_values(rows)
    prs = A.pairs_by_pop(items, "textworld")["cb"]
    g = A.gate("tx", "decision", vals, A.complete(rows, items, "tx"), prs)
    assert g["degenerate"] is True and g["validity"] is True  # degeneracy is reported, not gated
    g2 = A.gate("tx", "decision", vals, A.complete(rows[:-5], items, "tx"), prs)
    assert g2["complete"] is False and g2["validity"] is False


def test_holm_and_pvalues():
    h = A.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h["a"] == pytest.approx(0.03) and h["c"] == pytest.approx(0.06) and h["b"] == pytest.approx(0.06)
    assert A.p_two_sided(np.array([1.0] * 100)) == 0.0
    assert A.p_tost(np.zeros(100), 0.1) == 0.0


def test_decision_index():
    from wf.research.T.score import decision_index

    seqs = []
    for c in ("aligned", "swapped", "neutral"):
        seqs += [{"cond": c, "kind": "obs", "ids": [1, 2, 3, 9, 10], "n_prompt": 2},
                 {"cond": c, "kind": "fail", "ids": [1, 2, 3, 7, 8], "n_prompt": 2}]
    assert decision_index(seqs) == 1
    seqs[1]["ids"] = [1, 2, 4, 7]
    with pytest.raises(SystemExit):
        decision_index(seqs)


def test_chat_values_and_yn_gate():
    items = synth_items("textworld")
    rows = []
    for t in items:
        s = 2.0 if t["item_set"] in ("twin", "ddtwin", "dtwin2") else -2.0
        for arm in ("aligned", "swapped", "absent"):
            rows.append({"transition_id": t["id"], "condition": arm, "L": s})
            rows.append({"transition_id": t["id"], "condition": "yn_" + arm, "L": s, "first_mass": 0.3})
    vals = A.chat_values(rows)
    from wf.research.T.score import format_items

    chat_items = format_items(items, "chat")
    rows = [r for r in rows if r["transition_id"] in {t["id"] for t in chat_items}]
    prs = A.pairs_by_pop(items, "textworld")["cb"]
    g = A.gate("chat", "yn", vals, A.complete(rows, chat_items, "chat"), prs)
    assert g["mass_ok"] is False and g["validity"] is False
    g = A.gate("chat", "full", vals, A.complete(rows, chat_items, "chat"), prs)
    assert g["competence"] is True


def test_report_renders():
    spec = {("tx", c): dict(comp=1.5, dist=0.5, seed=i) for i, c in enumerate(K.LINEAGES["olmo7b"])}
    m = run_synth(spec, b=100)
    txt = A.report(m)
    assert "Primary family, lineage olmo7b" in txt and "not interpretable" in txt  # Tulu unscored


@pytest.mark.skipif(not (ARCHIVE / "items_x2_textworld.jsonl").exists(), reason="X2 item files not present")
def test_cue_controls_on_real_items():
    from wf.research import x1

    tw = x1.scored_items(x1.load_items(str(ARCHIVE / "items_x2_textworld.jsonl"), K.X2_TW_SHA))
    from wf.research.T.score import _pairs_list
    c = A.cue_controls([_pairs_list(dict(t)) for t in tw], "textworld")
    assert c["pp"]["cue_auc"]["last_observation_names_object"] == pytest.approx(1.0)


def test_read_change_negligible_and_scale():
    d = {"ci95": [0.01, 0.03], "ci90": [0.012, 0.028], "est": 0.02}
    assert A.read_change(d, 0.15, 0.001, 0.001) == "higher, within the margin (negligible)"
    assert A._cls("higher, within the margin (negligible)") == "same"
    r = A.read_change(d, 0.15, 0.001, 0.5)
    assert r == "higher, within the margin (equivalence not established)" and A._cls(r) == "nd"
    assert A._cls(A.read_change({"ci95": [0.1, 0.3], "ci90": [0.12, 0.28], "est": 0.2}, 0.15, 0.001, 0.5)) == "up"


def test_combined_total():
    rs = ["higher", "lower", "the same (within the margin)", "not determined",
          "higher, within the margin (negligible)", "not interpretable: x fails competence: y",
          "scale-dependent (higher on d_z, the other way in nats)"]
    for e1 in rs[:6]:
        for e2 in rs:
            for e3 in rs[:6]:
                for st in ("base->SFT", "later"):
                    assert isinstance(A.combined(e1, e2, e3, st), str)
    assert "no change in measured competence" in A.combined("the same (within the margin)", "higher", "not determined", "x")
    assert A.combined("higher", "the same (within the margin)", "not determined", "x").startswith("competence rises")
    assert "E3 discrimination: lower" in A.combined("higher", "higher", "lower", "x")


def test_unit_names_match():
    from wf.research.T.score import unit_name

    written = set()
    for u in K.expand(K.ALL_UNITS):
        ck, fmt = u.split("/")
        ckpt, adapter = (ck.split("@") + [None])[:2]
        written.add((fmt, unit_name(ckpt, adapter, fmt)))
    read = {("tx", c) for lin in K.LINEAGES.values() for c in lin} | {("chat", c) for c in K.CKPTS if K.CKPTS[c]["chat"]
             and c.startswith(("olmo7b", "tulu"))} | {("aformat", u) for u in A.a2_units()}
    assert written == read
    assert set(K.CKPTS) <= {c for lin in K.LINEAGES.values() for c in lin}


class _Tok:
    """A word-level stub tokenizer: enough for the A-format build and its checks."""
    bos_token_id = 0

    def __init__(self):
        self.v = {}

    @property
    def all_special_ids(self):
        return [0]

    def __call__(self, text, add_special_tokens=False):
        import re

        return {"input_ids": [self.v.setdefault(w, len(self.v) + 1)
                              for w in re.findall(r"\n|\s?\w+|[^\w\s]", text)]}


@pytest.mark.skipif(not (ARCHIVE / "items_x2_alfworld.jsonl").exists(), reason="X2 item files not present")
def test_a_format_builds_on_real_alfworld_items():
    from wf.research.T.score import a_build, load_env_items

    items, _ = load_env_items("alfworld", str(ARCHIVE.parent))
    built, rec = a_build(_Tok(), items)
    assert len(built) == 981 and set(rec["decision_index_counts"]) == {"0"}
    # the queried action's own failure reply must not appear as the last history step
    for t, seqs, j in built[:50]:
        assert t["history_pairs"][-1][0] != t["action"] or "Nothing happens." not in t["history_pairs"][-1][1]


def test_end_to_end_layout(tmp_path):
    """Scores in the real directory layout -> load_scores -> run -> report, with A2 units and chat."""
    from wf.research.T.score import format_items, unit_name

    items = {env: synth_items(env, n_games=25) for env in K.ENVS}
    for u in K.expand(K.ALL_UNITS):
        ck, fmt = u.split("/")
        ckpt, adapter = (ck.split("@") + [None])[:2]
        unit = unit_name(ckpt, adapter, fmt)
        for env in K.FORMAT_ENVS[fmt]:
            d = tmp_path / "runs" / fmt / unit / env
            d.mkdir(parents=True)
            its = format_items(items[env], fmt)
            if fmt == "chat":
                rows = [{"transition_id": t["id"], "condition": a, "L": 1.0 if t["item_set"] in ("twin", "ddtwin", "dtwin2") else -1.0,
                         "first_mass": 0.9, "item_hash": "x"} for t in its
                        for a in ("aligned", "swapped", "absent", "yn_aligned", "yn_swapped", "yn_absent")]
            else:
                rows = synth_rows(its, comp=1.5, dist=0.5, seed=hash(unit) % 1000, env=env)
            (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (d / "run_meta.json").write_text(json.dumps({"gpus": ["NVIDIA L40S"]}))
    A._VC.clear()
    m = A._strip(A.run(tmp_path, tmp_path, b=60, items_override=items, scores_override=A.load_scores(tmp_path)))
    a2 = m["families"]["expl:a2:alf:aformat:decision"]["tests"]
    assert "a2-S_s1 -> a2-R_s1 | E2_distortion_shift" in a2
    assert not any("not scored" in t["reading"] for t in a2.values())
    assert not any("not scored" in t["reading"] for k, f in m["families"].items() if "chat" in k for t in f["tests"].values())
    A.report(m)


@pytest.mark.skipif(not (ARCHIVE / "items_x2_alfworld.jsonl").exists(), reason="X2 item files not present")
def test_smoke_gate_per_unit(tmp_path):
    import importlib.util
    import shutil

    from wf.research import x1
    from wf.research.T.score import format_items, limit_items, load_env_items, unit_name

    spec = importlib.util.spec_from_file_location(
        "T_smoke_gate", Path(__file__).resolve().parents[1] / "scripts" / "research" / "T_smoke_gate.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    tag = "c" * 40

    # Seconds per item measured on an L40S: X2-D1's OLMo-2-7B-Instruct transcripts (206.8 s for 993 TextWorld items;
    # 0.236 ALFWorld), X2's chat (620 s for 7,296 scores, six per item), and Workstream C's OLMo-2-1B transcripts
    # (16 s for 592 items of two sequences, so 0.081 for six). Loads: 300 s for the first cold load of the 28 GB base
    # (the slowest in C's logs), 30 s otherwise.
    def rate(ckpt, fmt, env):
        if fmt == "chat":
            return 6 * 620 / 7296
        if ckpt.startswith("olmo1b"):
            return 3 * 16 / 592
        return 0.208 if env == "textworld" else 0.236

    def load_s(ckpt, adapter):
        return 300.0 if ckpt == "olmo7b-base" and adapter is None else 30.0

    def write(slow=1.0):
        for u in K.expand(K.ALL_UNITS):
            ck, fmt = u.split("/")
            ckpt, adapter = (ck.split("@") + [None])[:2]
            for env in K.FORMAT_ENVS[fmt]:
                it, sh = load_env_items(env, str(ARCHIVE.parent))
                its = format_items(limit_items(it, K.SMOKE["limit_pairs"]), fmt)
                d = tmp_path / "smoke" / fmt / unit_name(ckpt, adapter, fmt) / env
                d.mkdir(parents=True, exist_ok=True)
                if fmt == "chat":
                    rows = [{"transition_id": t["id"], "condition": a, "L": 1.0, "first_mass": 0.9, "item_hash": "x"}
                            for t in its for a in x1.ARMS]
                else:
                    rows = synth_rows(its, comp=1.0, dist=0.1, env=env)
                (d / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                (d / "run_meta.json").write_text(json.dumps(
                    {"tag_commit": tag, "revision": K.CKPTS[ckpt]["revision"], "items_sha256": sh,
                     "adapter_sha256": "a" if adapter else None,
                     "provenance": {"weights": {"revision": K.CKPTS[ckpt]["revision"], "shards": {"m": "x"}}}}))
                (d / "timing.jsonl").write_text(json.dumps(
                    {"load_s": load_s(ckpt, adapter), "items_scored": len(its), "n_scored": len(its),
                     "score_s": slow * rate(ckpt, fmt, env) * len(its)}) + "\n")

    out = tmp_path / "g.json"

    def run():
        G.main(["--root", str(tmp_path), "--x2-root", str(ARCHIVE.parent), "--commit", tag, "--out", str(out)])
        return json.loads(out.read_text())

    write()
    g = run()
    assert g["pass"] is True and g["units_refused"] == [] and g["commit"] == tag
    shutil.rmtree(tmp_path / "smoke" / "tx" / "tulu-dpo")
    g = run()
    assert g["pass"] is True and g["units_refused"] == ["tulu-dpo/tx"]
    def set_load(unit_dirs, sec):
        for f in unit_dirs:
            p = tmp_path / "smoke" / f / "textworld" / "timing.jsonl"
            r = json.loads(p.read_text())
            p.write_text(json.dumps({**r, "load_s": sec}) + "\n")

    write()
    base = run()["projection"]["B"]["projected_primary_h"]
    set_load(["tx/olmo7b-base"], 3600.0)  # the 7B base's slow load must not be charged to another checkpoint
    g = run()
    assert g["projection"]["B"]["projected_primary_h"] == pytest.approx(base)
    assert g["projection"]["A"]["projected_primary_h"] > 0.9
    write(slow=2.2)  # an A40's speed: job A's primary part no longer fits, so the whole job is refused; job B runs
    g = run()
    assert g["pass"] is True and g["projection"]["A"]["ok"] is False and g["projection"]["B"]["ok"] is True
    assert not set(g["units"]) & set(K.MAIN_JOBS["A"]["units"]) and "llama-base/tx" in g["units"]
    write(slow=20.0)  # far too slow: nothing fits, so nothing runs
    g = run()
    assert g["pass"] is False and g["units"] == []


def test_count_only_reader_cannot_pass_or_make_a_stage_change():
    """A reader that only counts `inventory` steps scores 1.0 on the cue-balanced pairs and 0.5 on the count-equal
    ones; one that only tracks how recently the object was named does the reverse. Neither passes the competence
    gate, and a stage that changes only one of them gives no determined competence reading."""
    items = synth_items("textworld")
    prs = A.pairs_by_pop(items, "textworld")
    count = {"ddtwin": 3, "dmfail": 2, "dtwin2": 2}
    since = {"ddtwin": 3, "dmfail": 3, "dtwin2": 2}
    for score in (lambda k: count.get(k, 0), lambda k: -since.get(k, 0)):
        vals = {"decision": {(t["id"], "neutral"): float(score(t["item_set"])) for t in items},
                "dmass": {(t["id"], c): 1.0 for t in items for c in ("neutral", "aligned")},
                "p_first": {}}
        g = A.gate("tx", "decision", vals, {"complete": True, "n_missing_or_nonfinite": 0}, prs["cb"], prs["ceq"])
        assert sorted([g["auc_neutral_gate_pop"], g["auc_neutral_count_equal"]]) == [0.5, 1.0]
        assert g["validity"] is True and g["competence"] is False
    # stage change: the later checkpoint adds a pure count response to an otherwise unchanged reader
    all_items = {env: synth_items(env) for env in K.ENVS}
    scores = {}
    for i, c in enumerate(K.LINEAGES["olmo7b"]):
        for env in K.ENVS:
            rows = synth_rows(all_items[env], comp=0.8, dist=0.2, seed=i, env=env)
            if i >= 1 and env == "textworld":
                for r in rows:
                    if r["item_set"] == "ddtwin":
                        for cell in r["scores"].values():
                            cell["obs"]["tok_lp"][1] += 3.0
            scores[("tx", c, env)] = (rows, {})
    A._VC.clear()
    m = A._strip(A.run(Path("/x"), Path("/x"), b=200, items_override=all_items, scores_override=scores))
    t = m["families"]["primary:olmo7b"]["tests"]["olmo7b-base -> olmo7b-sft | E1_competence"]
    assert t["diff"]["est"] > 0.05 and A._cls(t["reading"]) == "nd"


def test_ceiling_never_reads_the_same():
    """Checkpoints at an AUC of about 1 on both pairings: an unchanged AUC is not read as "the same"."""
    m = run_synth({("tx", c): dict(comp=8.0, dist=0.1, seed=i) for i, c in enumerate(K.LINEAGES["olmo7b"])}, b=60)
    t = m["families"]["primary:olmo7b"]["tests"]["olmo7b-sft -> olmo7b-dpo | E1_competence"]
    assert t["at_ceiling"] is True and t["reading"] == "not determined (an AUC is at the ceiling)"
    e3 = m["families"]["primary:olmo7b"]["tests"]["olmo7b-sft -> olmo7b-dpo | E3_discrimination_change"]
    assert A._cls(e3["reading"]) != "same" and "other_pairings" in e3


def test_report_carries_the_limit_and_the_full_score():
    spec = {("tx", c): dict(comp=1.5, dist=0.5, seed=i) for i, c in enumerate(K.LINEAGES["olmo7b"])}
    txt = A.report(run_synth(spec, b=60))
    assert "Two other readouts beside each primary result" in txt and "Strict decision" in txt and A.LIMIT in txt
    # every table block holding a marked number is followed by the limit before the next heading
    for block in txt.split("\n## "):
        if A.MARK in block.replace(A.LIMIT, ""):
            assert A.LIMIT in block
    for line in txt.splitlines():  # every competence (AUC) row of a primary table carries the mark
        if "E1_competence |" in line and "| +" in line:
            assert A.MARK in line
