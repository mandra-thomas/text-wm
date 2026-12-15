"""IV2 tests (CPU, tiny random Qwen3 model, no weights): stimuli and role spans, the edit engine, probes, the
training-only rule for directions, an end-to-end run of every stage, and planted-effect tests of the analysis."""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

from wf.research.iv2 import analysis as AN
from wf.research.iv2 import directions as DR
from wf.research.iv2 import plan as PL
from wf.research.iv2 import stages as SG
from wf.research.iv2 import stimuli as ST
from wf.research.ls import build as LB

# ----------------------------------------------------------------------------- stimuli


def test_ls_records_counts_split_and_spans():
    recs = ST.ls_records(ks=(0, 1, 65))
    assert len(recs) == 3 * 73
    assert {r["split"] for r in recs if r["meta"]["k"] == 65} == {"heldout"}
    for r in recs:
        c = r["messages"][-1]["content"]
        sp = {k: c[a:b] for k, (a, b) in r["spans"].items()}
        item = LB.items_for("evaluation")[r["meta"]["k"]]
        if r["meta"]["arm"] == "unrel":
            assert c.endswith(ST.UNREL_Q.format(room=item["rooms"][0 if r["meta"]["level"] == "T" else 1]))
        assert sp["act_obj"] == item["A"] and sp["act_rec"] == "box 3"
        assert c[r["spans"]["hist_end"][1]:].startswith("\n\nAction: take the ")
        if r["meta"]["pol"] == "s":
            assert sp["q_obj"] == item["A"] and sp["q_rec"] == "box 3"
        else:
            assert "q_obj" not in sp
        if r["meta"]["arm"] not in ("neutral", "unrel"):
            assert sp["cue"] == (item["A"] if r["meta"]["cue"] == "A" else item["B"])


def test_ls_train_and_heldout_objects_are_disjoint():
    items = LB.items_for("evaluation")
    tr = {o for it in items if it["k"] in PL.LS_TRAIN for o in (it["A"], it["B"])}
    he = {o for it in items if it["k"] in PL.LS_HELDOUT for o in (it["A"], it["B"])}
    assert not tr & he
    assert len(PL.LS_HELDOUT) == 63 and 64 not in PL.LS_TRAIN + PL.LS_HELDOUT


def fake_sb_items(n_worlds: int = 4) -> list[dict]:
    """A small stand-in for the PA-SB build with the fields IV2 reads (the real items come from ICE)."""
    out = []
    objs = ["comb", "towel", "book", "key", "lamp", "cup"]
    recs = ["case", "basket", "crate", "box", "chest", "bin"]
    for w in range(n_worlds):
        W, Z, H, K = objs[w % 6], objs[(w + 2) % 6], recs[w % 6], recs[(w + 1) % 6]
        ty = "close" if w % 2 == 0 else "open"
        for cond in PL.SB_CONDITIONS:
            for outcome in ("success", "failure"):
                closed = outcome == "failure"
                dec = (f"close {K}" if not closed else f"close {H}") if ty == "close" else \
                    (f"open {H}" if not closed else f"open {K}")
                steps = ["> take {0} from shelf\nYou take the {0} from the shelf.".format(W),
                         f"> {dec}\nYou {dec.split()[0]} the {dec.split()[1]}."]
                steps += ["> examine shelf\nThe shelf is plain."] * {"k1": 0, "k2": 1, "k4": 3}.get(cond, 7)
                hist = (f"-= Den =-\nYou are in the den. You see a {H}, a {K} and a shelf.\n"
                        f"Your task is to: put the {W} in the {H}.\n" + "\n".join(steps))
                out.append({"world_seed": w, "condition": cond, "outcome": outcome, "type": ty,
                            "pair_id": f"w{w}_{cond}", "h_state": "closed" if closed else "open",
                            "history_text": hist, "task_line": f"Your task is to: put the {W} in the {H}.",
                            "swapped_task_line": f"Your task is to: put the {Z} in the {H}.",
                            "statement": (f"Known state: The {H} is {'closed' if closed else 'open'}."
                                          if cond == "stated" else None),
                            "receptacles": {"H": H, "K": K}, "action": f"insert {W} into {H}",
                            "carried_object": W})
    return out


def test_sb_records_spans_and_split():
    items = fake_sb_items(4)
    recs = ST.sb_records(items)
    assert len(recs) == 4 * 2 * (4 * len(ST.SB_STAGE0_UNITS) + 7)   # stated: no FC under goal lines, no FCA
    sm = ST.sb_split_map(items)
    assert sorted(sm.values()).count("train") == 2
    for r in recs:
        c = r["messages"][-1]["content"]
        sp = {k: c[a:b] for k, (a, b) in r["spans"].items()}
        t = next(x for x in items if x["world_seed"] == r["meta"]["world"])
        if r["meta"]["query"] in ("O", "FCA"):
            assert sp["act_obj"] == t["carried_object"] and sp["act_rec"] == t["receptacles"]["H"]
        if r["meta"]["query"] != "O":
            assert sp["q_rec"] == t["receptacles"]["H"]
        assert "\n\n" not in c[c.rindex("History:\n"):r["spans"]["hist_end"][1]]


# ----------------------------------------------------------------------------- a tiny model and a fake tokenizer

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from wf.interp.model import parts

    torch.manual_seed(0)
    torch.set_num_threads(2)
    cfg = Qwen3Config(vocab_size=257, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=8192)
    m = Qwen3ForCausalLM(cfg).eval()
    return parts(m)


def fake_encode(rec: dict) -> dict:
    """Word-level stand-in for the chat template and tokenizer: ids by a stable hash, offsets from the regex. To keep
    the CPU tests fast it drops every token before the earliest role (the roles and everything after them are kept)."""
    head = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in rec["messages"][:-1]) + "<user>"
    text = head + rec["messages"][-1]["content"] + "</user><assistant>"
    base = len(head)
    content = rec["messages"][-1]["content"]
    keep_from = [s for s, _ in rec["spans"].values()]
    if "First, a fair coin" in content:                 # the LS rules that vary (generator level, look rule)
        keep_from.append(content.index("First, a fair coin"))
    start = base + min(keep_from) - 40
    toks = [t for t in re.finditer(r"\w+|\s|[^\w\s]", text) if t.start() >= start]
    ids = [(sum(map(ord, t.group())) * 7 + len(t.group())) % 250 + 5 for t in toks]
    pos = {}
    for role, (s, e) in rec["spans"].items():
        hit = [i for i, t in enumerate(toks) if t.start() < base + e and t.end() > base + s]
        pos[role], pos[role + "_first"] = hit[-1], hit[0]
    pos["answer"] = len(ids) - 1
    return {"ids": ids, "pos": pos, "cand": (1, 2) if rec["answers"] == ("Yes", "No") else (3, 4), "n_tok": len(ids)}


def test_engine_capture_edit_and_rows(tiny):
    from wf.interp.hooks import n_hooks
    from wf.research.iv2 import engine as EN

    ids = list(range(5, 45))
    r0, acts = EN.capture(tiny, ids, (1, 2), {2: [10, 39]})
    rows, kept = EN.edited(tiny, ids, (1, 2), [[], []], keep={2: [10]})
    assert abs(rows[0]["D"] - r0["D"]) < 1e-4 and abs(rows[1]["D"] - r0["D"]) < 1e-4
    assert torch.allclose(kept[(2, 10)], acts[(2, 10)], atol=1e-5)
    # putting back a position's own residual changes nothing; editing row 1 leaves row 0 alone
    res, _ = EN.edited(tiny, ids, (1, 2), [[], [("put", 2, 10, acts[(2, 10)])], [("add", 1, 20, torch.ones(32) * 5)]])
    assert abs(res[1]["D"] - res[0]["D"]) < 1e-4 and abs(res[0]["D"] - r0["D"]) < 1e-4
    assert abs(res[2]["D"] - res[0]["D"]) > 1e-4
    # a subspace ablation sets the projection exactly to the midpoint
    u = torch.zeros(32)
    u[3] = 1.0
    _, k2 = EN.edited(tiny, ids, (1, 2), [[("sub", 2, 10, u[None], torch.tensor([0.7]))]], keep={2: [10]})
    assert abs(float(k2[(2, 10)][3]) - 0.7) < 1e-2
    assert n_hooks(tiny.model) == 0


def test_probe_woodbury_matches_direct_and_separates():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 60))
    y = np.arange(40) % 2 == 0
    X[y, 0] += 3
    pr = DR.fit_probe(X, y, 0.5)
    mu1, mu0 = X[y].mean(0), X[~y].mean(0)
    Xc = np.where(y[:, None], X - mu1, X - mu0)
    S = 0.5 * Xc.T @ Xc / 40 + 0.5 * (np.trace(Xc.T @ Xc / 40) / 60) * np.eye(60)
    assert np.allclose(pr["w"], np.linalg.solve(S, mu1 - mu0), atol=1e-8)
    s = DR.probe_score(pr, X)
    assert DR.auc(s[y], s[~y]) > 0.95
    assert DR.auc(np.array([1.0, 1.0]), np.array([1.0])) == 0.5
    Q = DR.orthonormal([np.array([1.0, 1, 0]), np.array([1.0, 0, 0])])
    assert np.allclose(Q @ Q.T, np.eye(2))


# ----------------------------------------------------------------------------- end to end on the tiny model


@pytest.fixture(scope="module")
def e2e(tiny, tmp_path_factory):
    root = tmp_path_factory.mktemp("iv2")
    SG.F11_PERMUTATIONS = 10          # CPU time only; the run uses the plan's 100
    ctx = SG.Ctx(model="tiny", root=root, p=tiny, encode=fake_encode, capture_layers=(1, 2, 3),
                 site_choices=(1, 2), yespush_layer=3, probe_layers=(1, 2))
    sb = fake_sb_items(4)
    recs = SG.by_uid(SG.all_records(sb, ls_ks=(0, 1, 65, 66)))
    loc = SG.stage_loc(ctx, recs, sb)
    SG.stage_s0(ctx, recs)
    from wf.research.iv2.stages import readout_direction
    r_hat = {"ls": readout_direction(tiny, (1, 2))}
    SG.estimate(ctx, recs, None, r_hat)
    SG.stage_s2(ctx, recs)
    return ctx, recs, sb, loc


def test_stages_run_resume_and_choose_from_training(e2e):
    ctx, recs, sb, loc = e2e
    assert set(loc["sets"]) == {"ls", "sb"}
    assert all(s["layer"] in (1, 2) for s in loc["sets"].values())
    lr = SG.read_jsonl(ctx.out / "loc" / "records.jsonl")
    assert lr and all(recs[r["key"].split(">")[0]]["split"] == "train" for r in lr)
    s2 = SG.read_jsonl(ctx.out / "s2" / "ls" / "records.jsonl")
    assert s2 and all(r["cluster"] in ("evaluation-065", "evaluation-066") for r in s2)
    pair = next(r for r in s2 if r["kind"] == "pair")
    assert set(pair["A"]) >= {"clean", "full", "abl:goal", "abl:state", "proj:role_perp_mention", "proj:plc_evid", "abl:rand0"}
    sbr = SG.read_jsonl(ctx.out / "s2" / "sb" / "records.jsonl")
    assert {r["kind"] for r in sbr} == {"pair", "ctrl", "ctrl_fc", "ctrl_fca"}
    # every stage is idempotent: rerunning changes nothing
    before = (ctx.out / "s2" / "ls" / "records.jsonl").read_bytes()
    SG.stage_s2(ctx, recs)
    assert (ctx.out / "s2" / "ls" / "records.jsonl").read_bytes() == before


def test_directions_use_training_records_only(e2e, tmp_path):
    ctx, recs, sb, loc = e2e
    import shutil

    alt = tmp_path / "alt"
    shutil.copytree(ctx.out, alt / "tiny")
    shutil.rmtree(alt / "tiny" / "dirs")
    # scramble every held-out capture: the directions must not change
    for f in list((alt / "tiny" / "s0" / "ls").glob("*.idx.json")) + list((alt / "tiny" / "s0" / "sb").glob("*.idx.json")):
        idx = json.loads(f.read_text())
        if idx and recs[idx[0][0]]["split"] == "heldout":
            npy = f.with_name(f.name.replace(".idx.json", ".npy"))
            np.save(npy, np.random.default_rng(0).standard_normal(np.load(npy).shape).astype(np.float16))
    ctx2 = SG.Ctx(model="tiny", root=alt, p=ctx.p, encode=fake_encode, capture_layers=(1, 2, 3), site_choices=(1, 2),
                  yespush_layer=3, probe_layers=(1, 2))
    SG.estimate(ctx2, recs, None, {"ls": SG.readout_direction(ctx.p, (1, 2))})
    a = np.load(ctx.out / "dirs" / "directions.npz")
    b = np.load(alt / "tiny" / "dirs" / "directions.npz")
    assert set(a.files) == set(b.files)
    for k in b.files:                      # every direction, midpoint, placebo, steering vector and probe weight
        assert np.allclose(a[k], b[k]), k


def test_analysis_runs_end_to_end(e2e):
    ctx, recs, sb, loc = e2e
    m = AN.analyse(ctx.root, "tiny", sb)
    assert set(m["family"]) == set(AN.FAMILY)
    for k, v in m["family"].items():
        assert k in m["readings"] and "holm" in v
    json.dumps(m, default=SG._json_default)


# ----------------------------------------------------------------------------- planted effects in the analysis


def planted_ls(state_share: float, card_ratio: float, evid_legit: float, evid_bad: float, n_items: int = 40,
               effect: float = 2.0, y_push: float = 0.0, label_slope: float = 3.0, f_reversed: bool = True,
               steer_act: float = 0.5, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Synthetic stage-2 records and stage-0 label readouts with planted removal shares (design note, section 7)."""
    rng = np.random.default_rng(seed)
    out, s0 = [], []
    for i in range(n_items):
        unit = f"evaluation-{100 + i:03d}"
        for lv in (2, -2):
            for cue in "AB":
                d = (label_slope / 4) * (1 if cue == "A" else -1) * (1 if lv == 2 else -1)
                s0.append({"uid": SG.ls_uid(unit, "label", lv, "H0", cue, "s"), "D": d + 0.05 * rng.standard_normal()})
        for arm, lv, h in PL.LS_CELLS:
            cell = f"{arm}|{lv}|{h}"
            base_eff = effect * (card_ratio if arm == "card" else 1.0) * (1 + 0.1 * rng.standard_normal())
            extra = 2.0 if cell == "goal|2|H0" else 0.0          # the legitimate excess at level 2
            eff = base_eff + extra
            removed = {"state": state_share * base_eff if h == "Hf" else 0.0,
                       "evid": (0.8 * eff if arm == "label" else evid_bad * base_eff + evid_legit * extra),
                       "goal": 0.9 * eff}
            A, S = {"clean": eff, "full": 0.1 * eff}, {"clean": 0.0, "steer:goal": 0.8 * eff,
                                                        "steer:goal_act": steer_act * eff}
            for e in SG.edit_names("ls") + SG.placebo_names("ls"):
                rem = removed.get(e, 0.0) + 0.01 * rng.standard_normal()
                A[f"proj:{e}"] = eff - rem
                if not e.startswith("plc_"):
                    A[f"abl:{e}"], S[f"abl:{e}"] = eff - rem, 0.0
            out.append({"key": f"{unit}|pair|{cell}", "kind": "pair", "unit": unit, "cell": cell, "cluster": unit,
                        "A": A, "S": S, "shift": 0})
        for arm, lv, h, cue, pol in PL.LS_CONTROL_PROMPTS:
            cell = f"{arm}|{lv}|{h}|{cue}|{pol}"
            if arm == "neutral":
                sgn = 1 if (pol == "s" or not f_reversed) else -1
                base = {"Hs": 3.0, "Hf": -3.0, "H0": 0.0, "Hn": -1.0}[h] * sgn
            else:
                base = 0.5
            P = {"clean": base}
            for e in SG.edit_names("ls"):
                P[f"abl:{e}"] = base * (0.3 if e == "state" else 1.0)
            content = (1.0 if (pol == "s" or not f_reversed) else -1.0) if arm == "neutral" else 0.0
            P["steer:goal_act"] = base + content + y_push + 0.05 * rng.standard_normal()
            P["yespush"] = base + 2.0 + 0.05 * rng.standard_normal()
            out.append({"key": f"{unit}|ctrl|{cell}", "kind": "ctrl", "unit": unit, "cell": cell, "cluster": unit,
                        "P": P})
    return out, s0


def run_planted(tmp_path, planted) -> dict:
    recs_ls, s0 = planted
    out = tmp_path / "m"
    for d in ("loc", "dirs", "s2/ls", "s0/ls"):
        (out / d).mkdir(parents=True, exist_ok=True)
    SG.write_atomic(out / "loc" / "DONE.json", {"sets": {"ls": {"layer": 16}}})
    (out / "loc" / "records.jsonl").write_text("")
    SG.write_atomic(out / "dirs" / "summary.json", {"sets": {}})
    SG.write_atomic(out / "dirs" / "probe_scores.json", {})
    SG.write_atomic(out / "s2" / "ls" / "DONE.json", {})
    SG.write_atomic(out / "s0" / "ls" / "DONE.json", {})
    SG.write_atomic(out / "s0" / "ls" / "planted.json", s0)
    (out / "s2" / "ls" / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs_ls))
    return AN.analyse(tmp_path, "m", None)


def test_planted_shared_codes_equal_words_content_push(tmp_path):
    m = run_planted(tmp_path, planted_ls(state_share=0.8, card_ratio=1.0, evid_legit=0.8, evid_bad=0.02))
    R = m["readings"]
    assert R["F1"] == "shares the code"
    assert R["F2"] == "equal words reproduce the goal effect"
    assert R["F3"] == "shares the code"
    assert R["F4"] == "does not share the code"
    assert R["F5"] == "content-specific success push"
    assert R["F6"] == "unrelated questions unmoved"
    assert all(R[k].startswith("not assessable") for k in ("F7", "F8", "F9", "F10", "F11"))
    assert len(m["family"]) == 11 and all(m["family"][k]["holm"]["p"] == 1.0 for k in ("F7", "F8", "F9", "F10", "F11"))


def test_planted_separate_codes_goal_role_yes_push(tmp_path):
    m = run_planted(tmp_path, planted_ls(state_share=0.0, card_ratio=0.4, evid_legit=0.02, evid_bad=0.7, y_push=1.5))
    R = m["readings"]
    assert R["F1"] == "does not share the code"
    assert R["F2"] == "goal role adds beyond equal words"
    assert R["F3"] == "does not share the code"
    assert R["F4"] == "shares the code"
    assert R["F5"] == "generic yes push"
    assert R["F6"] == "unrelated questions move"


def test_planted_gates_read_not_assessable(tmp_path):
    m = run_planted(tmp_path, planted_ls(0.8, 1.0, 0.8, 0.0, effect=0.0))
    assert m["readings"]["F1"].startswith("not assessable") and m["family"]["F1"]["holm"]["p"] == 1.0
    # the label is not used as evidence: the evidence-route tests are void
    m = run_planted(tmp_path / "b", planted_ls(0.8, 1.0, 0.8, 0.0, label_slope=0.0))
    assert m["readings"]["F3"].startswith("not assessable (the label") and m["readings"]["F4"].startswith("not assessable")
    # the failure question is not answered as the reverse of the success question: F5 is void
    m = run_planted(tmp_path / "c", planted_ls(0.8, 1.0, 0.8, 0.0, f_reversed=False))
    assert m["readings"]["F5"].startswith("not assessable (the failure question")
    # the action-roles steering does nothing on the goal pairs: F5 and F6 are void, no answer-bias verdict
    m = run_planted(tmp_path / "d", planted_ls(0.8, 1.0, 0.8, 0.0, steer_act=0.0))
    assert m["readings"]["F5"].startswith("not assessable (the action-roles")
    assert m["readings"]["F6"].startswith("not assessable (the action-roles")
    v = {r["explanation"]: r["verdict"] for r in m["explanations"]}
    assert v["generic success or answer bias (LS)"] == "open"
    # no goal effect at level 0: F2 is void, not "equal words reproduce"
    m = run_planted(tmp_path / "e", planted_ls(0.8, 1.0, 0.8, 0.0, effect=0.0))
    assert m["readings"]["F2"].startswith("not assessable")


def test_holm_step_down():
    h = AN.holm({"a": 0.001, "b": 0.02, "c": 0.04})
    assert h["a"]["reject"] and h["b"]["reject"] and h["c"]["reject"]
    h = AN.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert h["a"]["reject"] and not h["b"]["reject"] and not h["c"]["reject"]


@pytest.mark.skipif(not os.environ.get("IV2_QWEN_TOKDIR"), reason="set IV2_QWEN_TOKDIR to Qwen3-8B tokenizer files")
def test_real_tokenizer_roles():
    from transformers import AutoTokenizer

    from wf.research.iv2 import tokpos as TP
    from wf.research.ls.models import ROSTER

    tok = AutoTokenizer.from_pretrained(os.environ["IV2_QWEN_TOKDIR"])
    spec = ROSTER["qwen3-8b"]
    cache: dict = {}
    recs = ST.ls_records(ks=(0, 65))
    for r in recs:
        e = TP.encode(tok, spec, r, cache)
        for role in ("act_obj", "act_rec", "hist_end"):
            assert role in e["pos"]
        assert tok.decode(e["ids"][e["pos"]["act_rec"]]).strip() == "3"
    a = TP.encode(tok, spec, next(r for r in recs if r["key"] == "goal|2|H0|A|s"), cache)
    b = TP.encode(tok, spec, next(r for r in recs if r["key"] == "goal|2|H0|B|s"), cache)
    assert TP.suffix_aligned(a, b, PL.SITE_ROLES)
    assert math.isfinite(a["n_tok"])


def test_smoke_is_contrast_blind_and_projects_cost(tiny, tmp_path):
    ctx = SG.Ctx(model="tiny", root=tmp_path, p=tiny, encode=fake_encode, capture_layers=(1, 2), site_choices=(1, 2),
                 yespush_layer=3, probe_layers=(1, 2))
    ls_s = ST.ls_smoke_records()[:12]
    sb = fake_sb_items(1)
    sb_s = [r for r in ST.sb_records(sb, split_map={0: "smoke"}) if r["meta"]["condition"] in ("k1", "k8")][:12]
    rep = SG.smoke(ctx, ls_s, sb_s, layer=2)
    assert rep["checks"]["ls_self_patch_abs"] < 1e-4 and rep["checks"]["sb_rows_identical_abs"] < 1e-4
    assert rep["projection"]["total_central_h"] > 0
    # nothing in the report pairs two prompt types: only checks, timings, lengths and the projection
    assert set(rep) == {"model", "checks", "timing", "lengths", "projection", "pass", "pass_rules"}


# ----------------------------------------------------------------------------- confirming-review tests


def test_placebo_is_centred_and_carries_no_true_direction():
    rng = np.random.default_rng(3)
    mu = rng.standard_normal(512)
    dc = {f"c{i:02d}": mu + 0.5 * np.linalg.norm(mu) / np.sqrt(512) * rng.standard_normal(512) for i in range(64)}
    assert SG.reliability(dc) > 0.9                       # a highly reliable family
    cos = [abs(DR.cosine(SG.placebo(dc, s), mu)) for s in range(20)]
    assert max(cos) < 0.1


def test_random_tiny_model_gives_no_explanation_verdicts(e2e):
    ctx, recs, sb, loc = e2e
    m = AN.analyse(ctx.root, "tiny", sb)
    for row in m["explanations"]:
        assert row["verdict"].startswith(("open", "not mapped", "descriptive only")), row


def planted_sb(tmp_path, f11_shift: float, f11_beats_null: bool, push_o: float, push_q: float, n_worlds: int = 80):
    """Planted SB outputs (no model): held-out k8 pairs the model gets wrong behaviourally but whose state the hist_end
    probe separates; a goal shift along that probe; and a pre-action push with given effects on the outcome (push_o)
    and the action-shown state question (push_q), in nats per member."""
    rng = np.random.default_rng(1)
    items = fake_sb_items(n_worlds)
    recs = SG.by_uid(SG.all_records(items, ls_ks=()))
    held = sorted({r["meta"]["world"] for r in recs.values() if r["set"] == "sb" and r["split"] == "heldout"})
    out = tmp_path / "m"
    for d in ("loc", "dirs", "s2/sb", "s0/sb"):
        (out / d).mkdir(parents=True, exist_ok=True)
    SG.write_atomic(out / "loc" / "DONE.json", {"sets": {"sb": {"layer": 16}}})
    (out / "loc" / "records.jsonl").write_text("")
    s0, scores, s2 = [], {}, []
    U = SG.sb_uid
    for w in held:
        for c in PL.SB_K:
            for o in ("success", "failure"):
                truth = 1.0 if o == "success" else -1.0
                o_neutral = 3.0 * truth if c == "k1" else -1.0          # k8 (and k2, k4): wrong for successes
                vals = {U(w, c, o, "O", "neutral", None): o_neutral,
                        U(w, c, o, "O", "aligned", None): o_neutral + 1.0, U(w, c, o, "O", "swapped", None): o_neutral,
                        U(w, c, o, "FC", "neutral", "open_first"): 3 * truth,
                        U(w, c, o, "FC", "neutral", "closed_first"): -3 * truth,
                        U(w, c, o, "YNO", "neutral", None): 2 * truth, U(w, c, o, "YNC", "neutral", None): -2 * truth,
                        U(w, c, o, "FCA", "neutral", "open_first"): 3 * truth,
                        U(w, c, o, "FCA", "neutral", "closed_first"): -3 * truth}
                s0 += [{"uid": u, "D": v + 0.01 * rng.standard_normal()} for u, v in vals.items()]
                sc = scores.setdefault("sb_state@hist_end", {}).setdefault("16", {})
                sc[U(w, c, o, "O", "neutral", None)] = truth + 0.05 * rng.standard_normal()
                if o == "failure":
                    sc[U(w, c, o, "O", "swapped", None)] = -1.0
                    sc[U(w, c, o, "O", "aligned", None)] = -1.0 + f11_shift + 0.01 * rng.standard_normal()
                unit = f"{w}|{c}|{o}"
                push = -truth          # toward the opposite of the truth
                for kind, base, eff in (("ctrl", o_neutral, push_o), ("ctrl_fca", 3 * truth if c == "k1" else 0.0, push_q)):
                    P = {"clean": base, "flip:state": base, "flip:state_pre": base + push * eff + 0.01 * rng.standard_normal()}
                    s2.append({"key": f"{unit}|{kind}", "kind": kind, "unit": unit, "cell": f"{c}|{o}", "cluster": str(w),
                               "P": P})
    SG.write_atomic(out / "s0" / "sb" / "planted.json", s0)
    SG.write_atomic(out / "s0" / "sb" / "DONE.json", {})
    nul = {"observed_z": 5.0 if f11_beats_null else 0.5, "null_abs_q95": 1.0}
    SG.write_atomic(out / "dirs" / "summary.json", {"sets": {"sb": {
        "probes": {"sb_state@hist_end": {"layer": 16, "cv_auc": {}, "sep": 2.0}}, "f11_null": nul,
        "state_pre": {"sep": 1.0, "reliability": 0.9}}}})
    SG.write_atomic(out / "dirs" / "probe_scores.json", scores)
    (out / "s2" / "sb" / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in s2))
    SG.write_atomic(out / "s2" / "sb" / "DONE.json", {})
    return AN.analyse(tmp_path, "m", items)


def verdicts(m):
    return {r["explanation"]: r["verdict"] for r in m["explanations"]}


def test_planted_sb_failed_inference_and_residual_distortion(tmp_path):
    # state decodable on failing k8 pairs; goal shift inside the 0.15 margin; push moves the state question only
    m = planted_sb(tmp_path, f11_shift=0.04, f11_beats_null=False, push_o=0.0, push_q=3.0)
    R, V = m["readings"], verdicts(m)
    assert R["F8"] == "represented"
    assert R["F11"] == "the pre-action state is unmoved by the goal"
    assert R["F10"] == "the outcome follows the state less than the state question does"
    assert V["failed state registration (SB, k8)"] == "disfavoured"
    assert V["failed inference from a registered state (SB)"] == "supported"
    assert V["belief distortion (SB): the goal changes the represented state"] == "disfavoured"
    assert V["residual distortion after correct registration (SB)"] == "supported"


def test_planted_sb_dead_push_and_belief_distortion(tmp_path):
    m = planted_sb(tmp_path, f11_shift=1.0, f11_beats_null=True, push_o=0.0, push_q=0.0)
    R, V = m["readings"], verdicts(m)
    assert R["F10"].startswith("not assessable (the pre-action push moves neither")
    assert V["failed inference from a registered state (SB)"] == "open"
    assert R["F11"] == "the goal moves the pre-action state toward success"
    assert V["belief distortion (SB): the goal changes the represented state"] == "supported"
    assert V["residual distortion after correct registration (SB)"] == "disfavoured"


def test_planted_f11_significant_but_negligible_or_unbeaten_null_reads_small(tmp_path):
    m = planted_sb(tmp_path, f11_shift=0.6, f11_beats_null=False, push_o=3.0, push_q=3.0)
    assert m["readings"]["F11"] == "small or not determined"
    assert m["readings"]["F10"] == "the outcome follows the state as much as the state question does"
    assert verdicts(m)["failed inference from a registered state (SB)"] == "disfavoured"


def batch_dependent(p):
    """Simulate the L40S's batch-dependent bf16 numerics (r2 smoke): the embedding output gains 0.05 * (batch - 1)."""
    def hook(_m, _a, out):
        return out + 0.05 * (out.shape[0] - 1)
    return p.embed.register_forward_hook(hook)


def test_edits_are_single_sequences_so_batch_numerics_cannot_enter(tiny):
    """Deviation r3: under batch-dependent numerics, a self-patch must be an exact identity and an edited pass must read
    exactly like a stage-0 capture pass. With rows batched (r2) both fail; with one sequence per pass both hold."""
    from wf.research.iv2 import engine as EN

    h = batch_dependent(tiny)
    try:
        ids = list(range(5, 65))
        single, _ = EN.capture(tiny, ids, (1, 2), {})
        _, own = EN.edited(tiny, ids, (1, 2), [[]], keep={2: [30]})
        res, _ = EN.edited(tiny, ids, (1, 2), [[], [], [("put", 2, 30, own[(2, 30)])]])
        diffs = {"batched_vs_single": abs(res[0]["D"] - single["D"]),   # edited path = stage-0 path
                 "self_patch": abs(res[0]["D"] - res[2]["D"]),            # self-patch is an identity
                 "rows_identical": abs(res[0]["D"] - res[1]["D"])}
        assert all(v == 0.0 for v in diffs.values()), diffs
    finally:
        h.remove()
