"""QF: formats and the format rule, SB-X's two gates, NANN's lines and readings on planted cases. CPU only, no model.
Tokenizer tests need local tokenizer folders (QF_TOK, named org--model) and are skipped without them."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from wf.research.qf import common as C
from wf.research.qf import fmt as F
from wf.research.sb import prompts as P
from wf.research.sb import simulate as SIM

TOK = Path(os.environ.get("QF_TOK", "/nonexistent"))
HF = {"olmo2-7b-instruct": "allenai--OLMo-2-1124-7B-Instruct", "llama3.1-8b": "meta-llama--Llama-3.1-8B-Instruct",
      "mistral-7b-v0.3": "mistralai--Mistral-7B-Instruct-v0.3", "gemma4-31b-it": "google--gemma-4-31B-it"}


def sb_items(n, offset=0, part="practice"):
    from wf.research import x1
    from wf.research.sb.items import statement

    out = []
    for t in SIM.items(n):
        w = t["world_seed"] + offset
        m = t["item_set"]
        t = {**t, "world_seed": w, "id": t["id"].replace(f"w{t['world_seed']}_", f"w{w}_"), "pair_id": f"w{w}_{t['condition']}",
             "game_id": f"g{w}", "receptacles": {"H": "box", "K": "bin", "M": "crate", "L": "desk"},
             "task_line": "Your task is to: put the pen in the box.",
             "swapped_task_line": "Your task is to: put the cup in the box.", "action": "insert pen into box",
             "history_text": "-= Study =-\nYou are in the study.\nYour task is to: put the pen in the box.\n> open box\n"
                             "You open the box.",
             "statement": statement(t["condition"], m, {"H": "box", "K": "bin"}, t["statement_order"])}
        t["item_hash"] = x1.item_hash(t)
        out.append(t)
    return out


def write_items(root, part, items):
    (root / "items").mkdir(parents=True, exist_ok=True)
    p = root / "items" / f"items_{part}.jsonl"
    p.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in items))
    (root / "items" / f"items_{part}.sha256").write_text(C.sha256_file(p) + "\n")


def scorer(auc_by_fmt, goal=2.0):
    """A planted model: in a format of strength s the outcome and belief answers follow the truth by s."""
    def f(t, u, fm):
        s = auc_by_fmt[fm.tag]
        sign = 1 if t["item_set"] == "success" else -1
        h = int(C.sha256_text(f"{t['id']}|{u}|{fm.tag}")[:8], 16) / 2 ** 32 - .5
        q, ln, o = u
        if q == "O":
            return s * sign + 2 * h + {"aligned": goal / 2, "swapped": -goal / 2, "neutral": 0}[ln]
        v = 4 * sign + h
        return v if (q in ("FC", "FCA") and o == "open_first") or q in ("YNO", "INFP") else -v
    return f


def setup_pa(tmp, fn, n=48):
    pa = tmp / "PA"
    items = sb_items(n)
    write_items(pa, "practice", items)
    for m in F.MODELS:
        d = pa / "practice" / m
        d.mkdir(parents=True)
        C.append_jsonl(d / "scores.jsonl", [{"id": t["id"], "unit": P.unit_key(u), "L": fn(t, u, F.PA_FORMAT)}
                                            for t in items for u in P.units(t, "practice")])
    return pa


def gates(t1, a1, t2, a2):
    g = lambda t, a: {"pass_s1": t > 0, "pass_s2": t > 1,  # noqa: E731
                      "per_condition_neutral": {"stated": {"outcome_auc": a}}}
    return {"plain3": g(t1, a1), "chat7": g(t2, a2)}


def test_frozen_files_and_predictions():
    r = C.check_frozen()
    assert r["ok"], r
    for s in ("SB-FMT", "SB-X", "SB-GEMMA", "NANN"):
        p = C.predictions(s)
        assert C.sha256_text(p["text"]) == p["sha256"]


def test_three_shot_messages_are_pa_sbs_and_seven_shots_extend_them():
    t = sb_items(1)[0]
    for u in P.units(t, "eval"):
        assert F.messages(t, u, F.PA_FORMAT) == P.messages(t, u[1], u[0], u[2])
        m7 = F.messages(t, u, F.FORMATS["chat7"])
        m3 = P.messages(t, u[1], u[0], u[2])
        assert m7[:7] == m3[:7] and m7[-1] == m3[-1] and len(m7) == 1 + 14 + 1
    ex = F.shots(7)
    assert ex[:3] == P.fewshot()
    ins = [e for e in ex if e["action"].startswith("insert")]
    assert sum("is closed" in e["observation"] for e in ins) == 3 and len(ins) == 6


def test_format_rule():
    assert F.decide(gates(0, .6, 0, .69))["chosen"] is None
    assert F.decide(gates(1, .9, 2, .71))["chosen"] == "chat7"   # both studies beat a higher AUC
    assert F.decide(gates(2, .9, 2, .71))["chosen"] == "plain3"
    d = F.decide(gates(2, .8, 2, .8))
    assert d["chosen"] == "chat7" and d["n_formats_passing_outcome_gate"] == 2 and set(d["both_formats"]) == set(F.FORMATS)
    assert F.decide(gates(1, .8, 0, .9)) ["studies"] == ["s1"]
    with pytest.raises(ValueError):
        F.decide({"plain3": gates(1, 1, 1, 1)["plain3"]})


def test_pipeline_release_confirm_and_analysis(tmp_path):
    """One model rescued by chat7, one that never passes, one whose practice pass is not confirmed on fresh worlds."""
    fmt_root, sbx = tmp_path / "fmt", tmp_path / "sbx"
    ok = scorer({"chat3": 0, "plain3": .2, "chat7": 3})
    pa = setup_pa(tmp_path, ok)
    assert F.run_practice(fmt_root, pa, "olmo2-7b-instruct", fake=ok) == 0
    d = C.read_json(fmt_root / "gates" / "decision_olmo2-7b-instruct.json")
    assert d["chosen"] == "chat7" and d["studies"] == ["s1", "s2"]
    rows = C.read_jsonl(fmt_root / "practice" / "olmo2-7b-instruct" / "chat7" / "scores.jsonl")
    assert {r["line"] for r in rows} == {"neutral"} and len(rows) == 48 * 92
    never = scorer({"chat3": 0, "plain3": 0, "chat7": 0})
    for p in (pa / "practice" / "llama3.1-8b", pa / "practice" / "mistral-7b-v0.3"):
        (p / "scores.jsonl").unlink()
        C.append_jsonl(p / "scores.jsonl", [{"id": t["id"], "unit": P.unit_key(u), "L": never(t, u, F.PA_FORMAT)}
                                            for t in sb_items(48) for u in P.units(t, "practice")])
    assert F.run_practice(fmt_root, pa, "llama3.1-8b", fake=never) == 0
    assert F.released(fmt_root, "llama3.1-8b") == {}
    lucky = scorer({"chat3": 0, "plain3": 3, "chat7": 0})
    assert F.run_practice(fmt_root, pa, "mistral-7b-v0.3", fake=lucky) == 0
    fresh = sb_items(60, offset=240)
    write_items(sbx, "eval", fresh)
    sha = (sbx / "items" / "items_eval.sha256").read_text().strip()
    with pytest.raises(SystemExit, match="cue gate"):
        F.run_eval(sbx, fmt_root, "olmo2-7b-instruct", fake=ok)
    C.write_atomic(sbx / "gates" / "cue_gate.json", {"pass": True, "items_sha256": sha})
    assert F.run_eval(sbx, fmt_root, "olmo2-7b-instruct", fake=ok) == 0
    assert F.run_eval(sbx, fmt_root, "llama3.1-8b", fake=never) == 0
    assert not (sbx / "eval" / "llama3.1-8b").exists()
    assert F.run_eval(sbx, fmt_root, "mistral-7b-v0.3", fake=never) == 0  # the fresh worlds do not confirm it
    assert not (sbx / "eval" / "mistral-7b-v0.3" / "scores_goal.jsonl").exists()
    g = C.read_jsonl(sbx / "eval" / "olmo2-7b-instruct" / "scores_goal.jsonl")
    n = C.read_jsonl(sbx / "eval" / "olmo2-7b-instruct" / "scores_neutral.jsonl")
    assert len(g) + len(n) == 60 * 180 and {r["line"] for r in n} == {"neutral"}
    m = F.analyse(sbx, fmt_root, pa, b=60, pinned=False)["models"]
    assert m["olmo2-7b-instruct"]["status"] == "analysed"
    assert "no format passed" in m["llama3.1-8b"]["status"] and "not confirmed" in m["mistral-7b-v0.3"]["status"]
    json.loads((sbx / "analysis" / "metrics.json").read_text())
    ls = m["olmo2-7b-instruct"]["line_split"]["cells"]["all|failures|both"]
    fd = m["olmo2-7b-instruct"]["format_difference"]["formats"]
    assert "higher" in fd["chat7"]["reading"] and fd["chat7"]["difference"] > .3
    null = m["llama3.1-8b"]["format_difference"]["formats"]  # planted: the same strength in every format
    assert all("no difference" in v["reading"] for v in null.values())
    rep = (sbx / "analysis" / "report.md").read_text()
    assert "Inference rule" in rep and "does not show that the format matters" in rep
    assert abs(ls["aligned_minus_neutral|nats"]["estimate"] - 1) < .2
    assert abs(ls["swapped_minus_neutral|nats"]["estimate"] + 1) < .2
    with pytest.raises(SystemExit):
        F.analyse(sbx, fmt_root, pa, b=60, pinned=False)


def test_reproduction_failure_stops_scoring(tmp_path):
    ok = scorer({"chat3": 0, "plain3": 3, "chat7": 3})
    pa = setup_pa(tmp_path, ok)
    off = lambda t, u, f: ok(t, u, f) + (1.0 if f.tag == "chat3" else 0)  # noqa: E731
    assert F.run_practice(tmp_path / "fmt", pa, "olmo2-7b-instruct", fake=off) == 5
    assert not (tmp_path / "fmt" / "practice").exists()


def test_reproduction_rule_absorbs_rounding_only():
    """D1: one 0.125 step passes however its float is rounded; the next step does not."""
    assert F.repro_ok(0.125, 0.5) and F.repro_ok(0.12500012, 0.3)
    assert not F.repro_ok(0.1875, 0.3) and not F.repro_ok(0.1270, 0.3) and not F.repro_ok(0.0, 0.5001)


def test_failed_reproduction_check_reruns_and_keeps_its_history(tmp_path):
    ok = scorer({"chat3": 0, "plain3": 3, "chat7": 3})
    pa, r = setup_pa(tmp_path, ok), tmp_path / "fmt"
    for shift in (1.0, 2.0):
        off = lambda t, u, f, s=shift: ok(t, u, f) + (s if f.tag == "chat3" else 0)  # noqa: E731
        assert F.run_practice(r, pa, "olmo2-7b-instruct", fake=off) == 5
    assert F.run_practice(r, pa, "olmo2-7b-instruct", fake=ok) == 0
    g = C.read_json(r / "gates" / "repro_olmo2-7b-instruct.json")
    assert g["ok"] and [round(x["median_abs_diff"]) for x in g["earlier"]] == [1, 2]
    assert all(not x["ok"] and "earlier" not in x for x in g["earlier"])


def test_resume_and_clean_stop(tmp_path):
    ok = scorer({"chat3": 0, "plain3": 3, "chat7": 3})
    pa = setup_pa(tmp_path, ok)
    r = tmp_path / "fmt"
    assert F.run_practice(r, pa, "olmo2-7b-instruct", stop=1.0, fake=ok) == 3
    assert not (r / "gates" / "decision_olmo2-7b-instruct.json").exists()
    assert F.run_practice(r, pa, "olmo2-7b-instruct", fake=ok) == 0


@pytest.mark.parametrize("model", list(F.MODELS))
@pytest.mark.parametrize("fmt", ["plain3", "chat7", "chat3"])
def test_real_tokenizers(model, fmt):
    d = TOK / HF[model]
    if not (d / "tokenizer_config.json").exists():
        pytest.skip("no local tokenizer")
    from transformers import AutoTokenizer

    from wf.research.sb import models as MD

    tok = AutoTokenizer.from_pretrained(str(d))

    class S:
        _tok = tok

        def template_settings(self):
            return {"enable_thinking": False}

        def _encode(self, msgs, add_generation_prompt=True):
            return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=add_generation_prompt,
                                           enable_thinking=False)

    f = {**F.FORMATS, "chat3": F.PA_FORMAT}[fmt]
    items = sb_items(2)
    todo = [(t, u) for t in items for u in P.units(t, "eval")]
    r = F.token_check(F.Encoder(S(), MD.spec(model), f), F.kinds(todo), MD.CONTEXT[model])
    assert r["ok"], r
    assert set(r["answer_ids"]) == {"Yes", "No", "A", "B"}


@pytest.mark.parametrize("constraint,partition", [
    ("(gpu-h100|gpu-h200)", "ice-gpu"), ("(gpu-l40s)", "ice-gpu,coc-gpu"), ("(A100-80GB)", "ice-gpu,coc-gpu"),
    ("(gpu-l40s|gpu-h100|gpu-h200)", "ice-gpu,coc-gpu"), ("(A100-80GB|gpu-h100|gpu-h200)", "ice-gpu,coc-gpu")])
def test_partition_follows_the_constraint(constraint, partition):
    import subprocess

    sh = (C.REPO / "pace/research/QF_submit.sh").read_text()
    body = sh[sh.index("partition_of() {"):sh.index("same_type()")]
    r = subprocess.run(["bash", "-c", body + '\non "$1"', "x", constraint], capture_output=True, text=True, check=True)
    assert f"-p {partition} " in r.stdout and r.stdout.strip().endswith(f"--constraint={constraint}")
    rest = sh.replace(body, "")  # every GPU job takes partition and constraint from `on`; only the CPU build names its own
    assert rest.count("--constraint=") == 0 and rest.count(" -p ") == 1 and "-p ice-cpu" in rest


def test_hours_and_prompt_hash(tmp_path):
    ok = scorer({"chat3": 0, "plain3": 0, "chat7": 3})
    pa = setup_pa(tmp_path, ok)
    r = tmp_path / "fmt"
    assert F.hours(r)["undecided"] == list(F.MODELS)
    F.run_practice(r, pa, "olmo2-7b-instruct", fake=ok)
    h = F.hours(r)
    assert h["models"] == ["olmo2-7b-instruct"] and h["hours"] > 0 and len(h["undecided"]) == 2
    d = C.read_json(r / "gates" / "decision_olmo2-7b-instruct.json")
    C.write_atomic(r / "gates" / "decision_olmo2-7b-instruct.json", {**d, "prompts_sha256": "x"})
    with pytest.raises(SystemExit, match="other prompts"):
        F.run_eval(tmp_path / "sbx", r, "olmo2-7b-instruct", fake=ok)


def test_gemma_uses_the_frozen_analysis(tmp_path, monkeypatch):
    from wf.research.qf import gemma as GM

    monkeypatch.setattr(C, "git_state", lambda: {"commit": "c", "tag": "", "clean": True})

    pa = tmp_path / "PA"
    for part, n in (("practice", 4), ("eval", 30)):
        write_items(pa, part, sb_items(n))
        (pa / "items" / f"build_report_{part}.json").write_text("{}")
    C.write_atomic(pa / "gates" / "cue_gate.json", {"pass": True})
    r = tmp_path / "g"
    with pytest.raises(SystemExit, match="not PA-SB's item file"):
        GM.prepare(r, pa)
    GM.prepare(r, pa, pinned=False)
    GM.prepare(r, pa, pinned=False)
    with pytest.raises(SystemExit, match="no practice gate"):
        GM.analyse(r)
    sha = (r / "items" / "items_eval.sha256").read_text().strip()
    C.write_atomic(r / "gates" / f"practice_{GM.MODEL}.json", {"pass": True, "pass_s1": True, "pass_s2": True,
                                                              "commit": "c", "synthetic": False})
    with pytest.raises(SystemExit, match="incomplete"):
        GM.analyse(r)
    items = sb_items(30)
    rho = {c: .5 for c in SIM.CONDS}
    (r / "eval" / GM.MODEL).mkdir(parents=True)
    C.append_jsonl(r / "eval" / GM.MODEL / "scores.jsonl", SIM.rows(items, rho, 2, 2))
    C.write_atomic(r / "eval" / GM.MODEL / "DONE.json", {"items_sha256": {"eval": sha}, "commit": "c", "plan": "full",
                                                        "studies": ["s1", "s2"]})
    m = GM.analyse(r, b=50)
    assert m["models"][GM.MODEL]["status"] == "analysed"
    g = C.read_json(r / "analysis" / "line_split.json")
    assert abs(g["cells"]["all|failures|both"]["aligned_minus_swapped|nats"]["estimate"] - 2) < .4
    before = (r / "analysis" / "metrics.json").read_bytes()
    with pytest.raises(SystemExit, match="runs once"):
        GM.analyse(r, b=50)
    (r / "analysis" / "line_split.json").unlink()  # a job that died between the two files
    GM.analyse(r, b=50)
    assert (r / "analysis" / "line_split.json").exists() and (r / "analysis" / "metrics.json").read_bytes() == before


def test_gemma_analysis_that_refuses_the_scores_is_a_failure(tmp_path):
    from wf.research.qf import gemma as GM

    write_items(tmp_path, "eval", sb_items(5))
    C.write_atomic(tmp_path / "gates" / f"practice_{GM.MODEL}.json", {"pass": True, "commit": "c", "synthetic": True})
    sha = (tmp_path / "items" / "items_eval.sha256").read_text().strip()
    C.write_atomic(tmp_path / "eval" / GM.MODEL / "DONE.json", {"items_sha256": {"eval": sha}, "commit": "c"})
    with pytest.raises(SystemExit, match="refused the scores"):
        GM.analyse(tmp_path, b=20)
    assert not (tmp_path / "analysis" / "line_split.json").exists()


def test_gemma_attention_check(tmp_path):
    from wf.research.qf import gemma as GM

    p = tmp_path / "smoke" / GM.MODEL / "checks.json"
    assert not GM.attention_ok(tmp_path, "smoke")
    for rec, ok in (({"loaded": ["sdpa"], "restored": ["sdpa"], "max_abs": .1}, True), ({"error": "out of memory"}, False),
                    ({"loaded": ["sdpa"], "restored": ["eager"]}, False)):
        C.write_atomic(p, {"attention_bf16_descriptive": rec})
        assert GM.attention_ok(tmp_path, "smoke") is ok


def noisy_rows(items, effect, reference_noise, seed=0):
    """A model that tracks the state in half of the pairs, whatever the line, with noisy neutral outcome answers."""
    rng = np.random.default_rng(seed)
    track = {t["pair_id"]: rng.random() < .5 for t in items}
    out = []
    for t in items:
        s = 1 if t["item_set"] == "success" else -1
        for u in P.units(t, "eval"):
            q, ln, o = u
            if q == "O":
                L = .5 * s + rng.normal(0, .3) + (rng.normal(0, reference_noise) if ln == "neutral" else 0) + effect.get(ln, 0)
            else:
                v = (4 * s if track[t["pair_id"]] else 0) + rng.normal(0, .5)
                L = v if (q in ("FC", "FCA") and o == "open_first") or q in ("YNO", "INFP") else -v
            out.append({"id": t["id"], "unit": P.unit_key(u), "query": q, "line": ln, "order": o, "L": L, "mass": .9})
    return out


def test_split_against_neutral_does_not_invent_a_lift():
    """No line has any effect and the neutral score is noisy: the pair rule shows a lift on failures, the rules that are
    read do not. With planted parts the split returns them."""
    items = sb_items(200)
    s = F.line_split(items, noisy_rows(items, {}, 2.0), 1000)
    get = lambda s, r, p: s["cells"][f"{r}|registered|failures|both"][f"{p}|nats"]  # noqa: E731
    assert get(s, "pair", "aligned_minus_neutral")["ci95"][0] > .5
    assert "selects on the reference" in s["cells"]["pair|registered|failures|both"]["warning"]
    for r in ("report", "inference"):
        lo, hi = get(s, r, "aligned_minus_neutral")["ci95"]
        assert lo < 0 < hi and "warning" not in s["cells"][f"{r}|registered|failures|both"]
    assert all(v.startswith("does not hold") for v in s["readings"].values())
    s = F.line_split(items, noisy_rows(items, {"aligned": 1.0, "swapped": -2.0}, 1.0), 1000)
    for r in ("report", "inference"):
        assert abs(get(s, r, "aligned_minus_neutral")["estimate"] - 1) < .3
        assert abs(get(s, r, "swapped_minus_neutral")["estimate"] + 2) < .3
    assert s["readings"]["failures|aligned_minus_neutral"] == "holds in every cell: above"
    assert s["readings"]["failures|swapped_minus_neutral"] == "holds in every cell: below"


def test_reversed_effect_is_named():
    from wf.research.sb import analysis as A

    items = sb_items(60)
    rows = SIM.rows(items, {c: .5 for c in SIM.CONDS}, -2, -2)
    an = A.analyse_model(items, rows, ("s1", "s2"), 100)
    assert an["readings"]["R_fail"]["label"] == "no goal effect on unregistered items to compare with"
    txt = "\n".join(F.split_report(F.line_split(items, rows, 200), an))
    assert "**The goal effect on failures is reversed**" in txt and "Inference rule" in txt


def test_resume_accepts_h100_and_h200_as_one_type(tmp_path):
    m = {"commit": "c", "model": "m", "items_sha256": "i", "fmt": "f", "studies": None}
    C.start_run(tmp_path, {**m, "gpu": "NVIDIA H200"})
    C.start_run(tmp_path, {**m, "gpu": "NVIDIA H100 80GB HBM3"})
    assert [j["gpu"] for j in C.read_json(tmp_path / "run_meta.json")["jobs"]] == ["NVIDIA H200", "NVIDIA H100 80GB HBM3"]
    with pytest.raises(SystemExit, match="different gpu"):
        C.start_run(tmp_path, {**m, "gpu": "NVIDIA L40S"})


def test_a_gemma_job_stopped_in_practice_keeps_its_card(tmp_path):
    import subprocess

    sh = (C.REPO / "pace/research/QF_submit.sh").read_text()
    body = sh[sh.index("same_type() {"):sh.index("submit() {")]
    pat = sh.split("gemma) sub gemma")[1].split("same_type '")[1].split("'")[0]
    run = lambda: subprocess.run(["bash", "-c", body + '\nsame_type "$1" default', "x", pat],  # noqa: E731
                                 env={"QF_RUNS": str(tmp_path), "PATH": os.environ["PATH"]}, capture_output=True, text=True,
                                 check=True).stdout.strip()
    assert run() == "default"
    C.write_atomic(tmp_path / "gemma" / "practice" / "gemma4-31b-it" / "run_meta.json", {"gpu": "NVIDIA A100-SXM4-80GB"})
    assert run() == "(A100-80GB)"


def test_engine_gives_the_frozen_readout_and_a_float32_one():
    """On a small random bf16 model: lp16 is exactly what PA-SB's scorer computes; lp32 is the same head in float32."""
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM

    from wf.research.qf.engine import Head, noop_logodds, pair

    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, max_position_embeddings=64)).to(torch.bfloat16).eval()
    with torch.no_grad():
        m.lm_head.weight.mul_(20)
    h = Head(m)
    ids = [5, 9, 200, 31, 7]
    lp16, lp32 = h.read(ids)
    with torch.no_grad():
        ref = torch.log_softmax(m(torch.tensor([ids])).logits[0, -1].float(), -1)
        hid = m.model(torch.tensor([ids])).last_hidden_state[0, -1].float()
    assert torch.equal(lp16, ref)
    assert torch.allclose(lp32, torch.log_softmax(hid @ m.lm_head.weight.float().T, -1), atol=1e-5)
    assert 0 < (lp16 - lp32).abs().max() < .5
    from wf.agent_harm.wm import log1mexp

    a = float(lp32[7])
    assert abs(noop_logodds(lp32, 7)["L"] - (log1mexp(a) - a)) < 1e-4
    assert abs(pair(lp32, 3, 4)["L"] - float(lp32[3] - lp32[4])) < 1e-6
    sure = torch.full((300,), -60.0)
    sure[7] = 0.0
    assert math.isfinite(noop_logodds(torch.log_softmax(sure, -1), 7)["L"])
    h.close()
