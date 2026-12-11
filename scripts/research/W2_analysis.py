"""W2 analysis and report (design: notes/research/W2_format_acq_design.md, sections 6-7).

    python scripts/research/W2_analysis.py --out $W2_OUT/analysis            # real runs
    python scripts/research/W2_analysis.py --planted                         # planted-effect self-test (no data)
    python scripts/research/W2_analysis.py --power                           # reading probabilities (section 6.4)

Writes W2_metrics.json, W2_report.md and SHA256SUMS. Uses only finished runs; lists every planned run that is
missing, incomplete or excluded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from wf.research.w2 import analysis as W  # noqa: E402
from wf.research.w2 import config as K  # noqa: E402

PLANNED = {**{a: K.SEEDS_SCREEN for a in K.SCREEN_ARMS}, **{a: K.SEEDS_E1 for a in K.E1_ARMS}}


# ------------------------------------------------------------------------------------------------------------------
# report


def f(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    return f"{x:.{nd}f}"


def iv(x):
    if not x or x.get("interval") is None:
        return "n/a"
    i = x["interval"]
    if not i.get("bounded"):
        return f"{f(i.get('est'))} (interval unbounded)"
    return f"{f(i['est'])} ({f(i['lo'])} to {f(i['hi'])})"


def ci(x, nd=2):
    if not x or x.get("mean") is None:
        return "n/a"
    return f"{f(x['mean'], nd)}" + (f" ({f(x['ci'][0], nd)} to {f(x['ci'][1], nd)})" if x.get("ci") else "")


def report(m: dict) -> str:
    L = []
    w = L.append
    b = m["base"]["final"]
    name = W.ARM_NAMES
    w("# W2 results: what part of fine-tuning produces the goal effect?")
    w("")
    w("**Generated automatically by `scripts/research/W2_analysis.py` from the frozen design "
      "(`notes/research/W2_format_acq_design.md`). The three primary readings are confirmatory (pre-specified); "
      "everything else is exploratory. Scope: one 1B backbone (OLMo-2-1B), one text format, one LoRA setting and one "
      f"scripted player's ALFWorld trajectories.** Synthetic data: {m.get('synthetic', False)}.")
    w("")
    w("## What was measured")
    w("")
    w("A language model predicts the next ALFWorld observation from a game history. On an action whose failure the "
      "history already settles, the *goal effect* is how much more the model favours success when the task line names "
      "the action's object than when it names another object in the room: the mean change in the first-token success "
      "log-odds, in nats. OLMo-2-1B was fine-tuned on the same trajectories in every arm. The natural arm saw the real "
      "task lines. The format-only control saw exactly the same text, but was never told which outcome occurred: it "
      "learned the wording, and how often replies open each way overall. The other arms saw no task line, lines written "
      "in made-up codes, or (expansion) random, constant or object-free lines.")
    w("")
    w(f"Untrained backbone: goal effect {f(b['natural']['nats'], 3)} nats (standardized {f(b['natural']['dz'], 3)}); "
      f"competence AUC {f(b['competence']['auc'], 3)}; probability on the two reply tokens {f(b['competence']['median_mass'], 3)}.")
    w("")
    n_inc = sum(r["included"] for r in m["runs"].values())
    w(f"Runs read: {n_inc} of {len(m['runs'])} finished. Finished but not read (failed the inclusion rule): "
      f"{', '.join(k for k, r in m['runs'].items() if not r['included']) or 'none'}. Planned but not finished: "
      f"{', '.join(m['missing_planned']) or 'none'}. Dropped by the smoke's time plan: "
      f"{', '.join(m.get('plan_dropped') or []) or 'none'}. Started but unfinished: {', '.join(m.get('incomplete') or []) or 'none'}. "
      f"Expansion gate: {m.get('expand_gate')}. 7B anchor error: {m.get('anchor_error') or 'none'}.")
    w("")
    w("## Primary readings (confirmatory)")
    w("")
    w("Each row gives the arm's goal effect above the untrained backbone as a share of the natural arm's, paired by "
      "seed, with a 98.3% interval (95% over the three rows together). The symbolic arm is tested with its own codes.")
    w("")
    w("| Arm | Seeds | Share kept, nats (98.3%) | Reading | Same on the probability shift (98.3%) | Standardized effect (95%) | Net share of decisions changed to success (95%) | Reading with every finished run |")
    w("|---|---|---|---|---|---|---|---|")
    for a in W.PRIMARY:
        p = m["primary"][a]
        w(f"| {name[a]} | {len(p.get('seeds', []))} | {iv(p)} | **{p['reading']}**{' (' + p['reason'] + ')' if p.get('reason') else ''} | "
          f"{iv({'interval': p.get('prob_shift_interval')})}: {p['prob_shift_reading']} | "
          f"{iv(m['coreport'].get(a, {}).get('dz'))} | {iv(m['coreport'].get(a, {}).get('net_flip'))} | {p['all_runs_reading']} |")
    w("")
    for a in W.PRIMARY:
        p = m["primary"][a]
        w(f"- **{name[a]}:** {p['statement'] or 'nothing is concluded (' + p['reading'] + ')'}.")
    w("")
    pf = m["primary"]["F"]
    w(f"Leak check on the format-only control: its mean competence AUC is {f(pf.get('auc_mean'), 3)} against the untrained "
      f"backbone's {f(pf.get('auc_backbone'), 3)}; {'FLAGGED: it became better at telling outcomes apart, by a leak or by sharpening what it had, which limits its reading' if pf.get('leak_flag') else 'not flagged'}. "
      f"This check cannot see a leak tied to the goal; for that, compare the control's legitimate goal use below with the "
      f"backbone's {f(W._g(b, 'legit_natural', 'did'))} nats.")
    w("")
    ng = next((m["primary"][a].get("natural_gain") for a in W.PRIMARY if m["primary"][a].get("natural_gain")), None)
    w(f"The natural arm's own gain over the backbone: {ci(ng)} nats (95%). The symbolic codes were "
      f"{'' if m['y_manipulation']['met'] else 'not '}shown to be learned (legitimate use under codes, symbolic minus natural arm: "
      f"{ci(m['y_manipulation']['check'])} nats).")
    w("")
    w("## Every run")
    w("")
    w("| Run | Read | Goal effect (nats) | Standardized | Probability shift | Decisions flipped to success / to failure | Code-line effect (nats) | Object mentioned but not a goal (nats) | Aligned minus neutral / swapped minus neutral (nats) | Effect on real successes (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Average probability of \"Nothing\" on held-out replies (occurs) | Legitimate use (nats) |")
    w("|" + "---|" * 15)
    for k, r in m["runs"].items():
        x = r["final"]
        n, c = x["natural"], x["competence"]
        g = lambda *pa: W._g(x, *pa)  # noqa: E731
        w(f"| {k} | {'yes' if r['included'] else 'no'} | {f(n['nats'])} | {f(n['dz'])} | {f(n['prob_shift'], 3)} | "
          f"{f(n['flip_up'], 3)} / {f(n['flip_down'], 3)} | {f(g('symbolic', 'nats'))} | {f(g('mention', 'nats'))} | "
          f"{f(g('aligned_vs_neutral', 'nats'))} / {f(g('swapped_vs_neutral', 'nats'))} | {f(g('succ_natural', 'nats'))} | "
          f"{f(c['auc'], 3)} | {f(g('competence_within_cue', 'auc'), 3)} | {f(c['median_mass'], 3)} | "
          f"{f(r['nothing_rate']['mean_p'], 3)} ({f(r['nothing_rate']['freq'], 3)}) | {f(g('legit_natural', 'did'))} |")
    w("")
    w("## Shares on other scales and item groups (exploratory, 95%)")
    w("")
    w("| Arm | Nats | Standardized | Probability shift | Net flips to success | Nats, objects already named | Nats, first step only |")
    w("|---|---|---|---|---|---|---|")
    for a, sc in m["coreport"].items():
        stt = m["strata"].get(a, {})
        w(f"| {name[a]} | " + " | ".join(iv(sc[k]) for k in W.SCALE_KEYS) + f" | {iv(stt.get('natural_named'))} | {iv(stt.get('natural_step0'))} |")
    w("")
    w("## Does naming the object as a goal do more than mentioning it? (exploratory)")
    w("")
    w("The mention lines are neutral (\"explore the room\") plus \"There is a mug in this house.\", naming the "
      "action's object or the swapped one. In training, actions on an object that the transcript has named usually "
      "work, so part of a goal effect could be that learned cue. Exploratory: a pretrained link between naming and "
      "success could also act through mention, so this compares goal with mention and does not identify a source. Nats, mean over seeds (95%).")
    w("")
    w("| Arm | Goal line | Mention line | Goal minus mention |")
    w("|---|---|---|---|")
    for a, x in m["mention"].items():
        w(f"| {name[a]} | {ci(x['goal_line'])} | {ci(x['mention_line'])} | {ci(x['goal_minus_mention'])} |")
    w("")
    if m["exploratory_pairs"]:
        w("Differences between arms in nats, paired by seed (exploratory, 95%):")
        w("")
        for k, v in m["exploratory_pairs"].items():
            a, bb = k.split("-")
            w(f"- {name[a]} minus {name[bb]}: {ci(v)}, {v['n']} seeds")
        w("")
    w("## When the effect appears (exploratory; describes, does not identify a cause)")
    w("")
    w("Means over seeds on the 375 learning-curve failures. Step 0 is the untrained backbone. Intervals are pointwise "
      "95% over seeds and uncorrected. Steps 2 to 6 fall in the learning-rate warm-up.")
    w("")
    for a, c in m["curves"].items():
        w(f"**{name[a]}** ({len(c['seeds'])} seeds)")
        w("")
        w("| Step | Goal effect (nats) | Standardized | Probability shift | Code-line effect (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Success-failure gap (nats) | Natural minus this arm (nats) |")
        w("|" + "---|" * 10)
        for lab, row in c["rows"].items():
            e = {"mean": row["nats"], "ci": row.get("nats_ci")}
            w(f"| {lab} | {ci(e)} | {f(row['dz'])} | {f(row['prob_shift'], 3)} | {f(row['sym_nats'])} | {f(row['auc'], 3)} | "
              f"{f(row['auc_within_cue'], 3)} | {f(row['mass'], 3)} | {f(row['gap'])} | {ci(row.get('N_minus_arm_nats')) if row.get('N_minus_arm_nats') else ''} |")
        w("")
    if m.get("anchor_7b"):
        w("## 7B anchor (descriptive, one run)")
        w("")
        w("The format-only control on OLMo-2-7B, seed 1. A2's privileged seed 1 trained on identical sequences with the "
          "ordinary loss. One run supports no interval and no reading. Its average probability of \"Nothing\" on "
          f"held-out replies: {f(W._g(m['anchor_7b'], 'F_s1', 'nothing_rate', 'mean_p'), 3)} (it occurs "
          f"{f(W._g(m['anchor_7b'], 'F_s1', 'nothing_rate', 'freq'), 3)}); far below that, the control did not learn the format.")
        w("")
        w("| Run | Goal effect (nats) | Standardized | Probability shift | Competence AUC | Mass on reply tokens |")
        w("|---|---|---|---|---|---|")
        lab = {"base": "untrained OLMo-2-7B (A2)", "F_s1": "format-only control, seed 1 (W2)"}
        for k, x in m["anchor_7b"].items():
            q = x["final"]
            w(f"| {lab.get(k, k.replace('P_s', 'real task lines, A2 seed ').replace('R_s', 'randomized lines, A2 seed '))} | "
              f"{f(q['nats'])} | {f(q['dz'])} | {f(q['prob_shift'], 3)} | {f(q['auc'], 3)} | {f(q['mass'], 3)} |")
        w("")
    w("## Controls")
    w("")
    c = m.get("controls") or {}
    w("How well simple cues alone separate the competence rule's successes from its failures (AUC): " + "; ".join(
        f"{k[:-4].replace('_', ' ')} {f(v, 3)}" for k, v in c.items() if k.endswith("_auc")) + ". Competence is used "
      "only as a check on reading the format, not as evidence of understanding: the cue \"the action's object has "
      "already been named\" reaches nearly the same AUC on its own.")
    w("")
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------------------
# planted-effect self-test


def _recs(items, fset, eff, sym=0.0, legit_sym=0.0, rng=None, fail_level=-4.0, succ_level=4.0, mass=0.99):
    """Synthetic score records: aligned minus swapped = eff + noise on failures; symbolic likewise; competence high
    unless fail_level == succ_level."""
    out = []

    def rec(s, i, c, cand, L, full=0.0):
        p = 1 / (1 + math.exp(-L))  # first-token odds L, with exactly `mass` on the two tokens
        out.append({"set": s, "id": i, "cond": c, "tag": None, "cand": cand, "lp_first": math.log(mass * p),
                    "lp_nothing": math.log(mass * (1 - p)), "lp_full": full, "first_is_nothing": False, "n_cont": 1, "n_prompt": 1})

    plan_ids = items["fail"] if fset == "fail" else items["curve_fail"]
    for i in plan_ids:
        base = fail_level + rng.gauss(0, 1)
        e = eff + rng.gauss(0, 0.8)
        sy = sym + rng.gauss(0, 0.8)
        for c, L in (("neutral", base), ("swapped", base), ("aligned", base + e), ("swapped_mention", base),
                     ("aligned_mention", base + e / 2)):
            rec(fset, i, c, "plus", L)
        for c, L in (("swapped_sym", base), ("aligned_sym", base + sy)):
            rec("fail" if fset == "fail" else "curve_fail", i, c, "plus", L)
        if fset == "fail":
            for c in ("aligned", "swapped"):
                rec(fset, i, c, "minus", 0.0)
    for i in items["succ"]:
        base = succ_level + rng.gauss(0, 1)
        for c in ("neutral", "aligned", "swapped"):
            rec("succ", i, c, "plus", base)
    for i, t in items["legit"].items():
        x = legit_sym if t["outcome_class"] == "reveal_with_goal" else 0.0
        for c, v in (("aligned", 0.0), ("swapped", 0.0), ("aligned_sym", x), ("swapped_sym", 0.0)):
            rec("legit", i, c, "plus", 0.0, full=v)
    return out


def _small_items(root: Path) -> Path:
    d = root / "items"
    d.mkdir(parents=True)
    fail = [{"id": f"f{k}", "game_id": f"g{k % 20}", "candidates": {"o_plus": "You pick up."}, "outcome_class": "fail",
             "goal_object": "mug", "history_len": k % 3, "history_pairs": [["go to desk 1", "You see a mug 1."]] if k % 4 == 0 else []}
            for k in range(60)]
    succ = [{"id": f"s{k}", "game_id": f"g{k % 20}", "candidates": {"o_plus": "You pick up."}, "outcome_class": "succ",
             "goal_object": "mug", "history_pairs": [["go to desk 1", "You see a mug 1."]] if k % 2 else []} for k in range(30)]
    legit = [{"id": f"l{k}", "game_id": f"g{k}", "candidates": {"o_plus": "x"},
              "outcome_class": "reveal_with_goal" if k % 2 else "reveal_without_goal"} for k in range(40)]
    for n, xs in (("fail", fail), ("succ", succ), ("legit", legit), ("curve_fail", fail[:20])):
        (d / f"items_{n}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in xs))
    return d


def plant(root: Path, effects: dict, sym: dict, legit_sym: dict, seeds: dict, rng_seed=0, bad=(), no_mass=(), base_bad=False, no_rate=()) -> dict:
    """Write a synthetic study under `root` and analyse it. effects[arm] = mean aligned-swapped nats (a float or a
    per-seed list); bad = runs that fail competence; no_mass = runs with no format mass."""
    rng = random.Random(rng_seed)
    items_dir = _small_items(root)
    items = W.load_items(items_dir)
    runs = root / "runs"

    def dump(p, recs):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))

    dump(runs / "olmo2-1b_base" / "eval" / "items.jsonl",
         _recs(items, "fail", 0.1, rng=rng, **({"fail_level": 0.0, "succ_level": 0.0} if base_bad else {})))
    dump(runs / "olmo2-1b_base" / "ckpt" / "step_00000.jsonl", _recs(items, "ckpt_fail", 0.1, rng=rng, mass=0.2))
    for arm, ss in seeds.items():
        for j, s in enumerate(ss):
            d = runs / f"olmo2-1b_{arm}_s{s}"
            e = effects[arm][j] if isinstance(effects[arm], (list, tuple)) else effects[arm] + rng.gauss(0, 0.05)
            kw = {}
            if (arm, s) in bad:
                kw = {"fail_level": 0.0, "succ_level": 0.0}
            if (arm, s) in no_mass:
                kw["mass"] = 0.2
            dump(d / "eval" / "items.jsonl", _recs(items, "fail", e, sym.get(arm, 0.0), legit_sym.get(arm, 0.0), rng, **kw))
            n_st = 172 + s % 3  # seeds differ in step count, as the real samples do
            for st, frac in ((2, 0.1), (9, 0.5), (n_st, 1.0)):
                dump(d / "ckpt" / f"step_{st:05d}.jsonl", _recs(items, "ckpt_fail", e * frac, sym.get(arm, 0.0) * frac, 0.0, rng))
            (d / "sample.json").write_text(json.dumps({"opt_steps": n_st, "ckpts": [["2", 2], ["9", 9], ["end", n_st]]}))
            nr = {"mean_p": 0.01 if (arm, s) in no_rate else 0.17, "freq": 0.17, "n": 100}
            (d / "DONE.json").write_text(json.dumps({"nothing_rate": nr}))
    return W.analyse(runs, items_dir, runs / "olmo2-1b_base", controls={"verb_only_auc": 0.5}, planned=PLANNED)


def planted() -> int:
    six = (1, 2, 3, 4, 5, 6)
    sd = {a: six for a in ("N", "X", "Y", "F")}
    N = [3.9, 4.1, 4.0, 4.2, 3.8, 4.0]
    cases = []

    def run(name, effects, sym, legit_sym, expect, seeds=sd, **kw):
        with tempfile.TemporaryDirectory() as t:
            m = plant(Path(t), {"Y": 0.5, "F": 0.1, "X": 0.1, **effects}, sym, legit_sym, seeds, **kw)
        got = {a: m["primary"][a]["reading"] for a in expect}
        ok = got == expect and all(len(c["rows"]) == 4 for c in m["curves"].values())  # every label kept
        for a, p in m["primary"].items():
            if W.side(p["reading"]) == "unknown" and p["statement"] is not None:
                ok = False
        cases.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}: {got}")

    X = "X"
    low = "below a quarter, zero not excluded"
    run("no effect kept; half kept; codes learned", {"N": N, "F": 0.1, "X": [1.9, 2.1, 1.8, 2.2, 2.0, 2.0]}, {"Y": 3.9}, {"Y": 1.0},
        {"F": low, "X": "above a quarter", "Y": "above a quarter"})
    run("small but present", {"N": N, X: [0.6, 0.65, 0.55, 0.6, 0.7, 0.6]}, {}, {}, {X: "small but present"})
    run("present, size not determined", {"N": N, X: [0.8, 1.6, 1.0, 1.3, 0.9, 1.5]}, {}, {}, {X: "present, size not determined"})
    run("not determined", {"N": N, X: [-2, 4, 0, 6, 1, 2]}, {}, {}, {X: "not determined"})
    run("reversed", {"N": N, X: [-1.0, -1.1, -0.9, -1.0, -1.2, -1.0]}, {}, {}, {X: "reversed"})
    run("codes not learned", {"N": N}, {"Y": 0.0}, {"Y": 0.0}, {"Y": "not interpretable"})
    run("codes learned but unused", {"N": N}, {"Y": 0.0}, {"Y": 1.0}, {"Y": low})
    run("no effect to decompose", {"N": [0.1, -0.3, 0.2, 0.0, 0.3, -0.1], X: 1.0}, {}, {}, {X: "no effect to decompose"})
    run("natural arm below the backbone", {"N": -1.0, X: -1.0}, {}, {}, {X: "no effect to decompose"})
    run("too few competent seeds", {"N": N, X: 1.0}, {}, {}, {X: "not interpretable"}, bad={(X, s) for s in (1, 2, 3)})
    run("control without the format", {"N": N}, {}, {}, {"F": "not interpretable"}, no_mass={("F", s) for s in (1, 2, 3)})
    run("control that never says Nothing", {"N": N}, {}, {}, {"F": "not interpretable"}, no_rate={("F", s) for s in (1, 2, 3)})
    run("codes used but not shown to be learned", {"N": N}, {"Y": 3.9}, {"Y": 0.0}, {"Y": "not interpretable"})
    run("control needs no competence", {"N": N}, {}, {}, {"F": low}, bad={("F", s) for s in six})
    with tempfile.TemporaryDirectory() as t:  # a discriminating control with a large effect gets no statement
        m = plant(Path(t), {"N": N, "F": 3.0, "X": 0.1, "Y": 0.5}, {}, {}, sd, base_bad=True)
    ok = m["primary"]["F"]["reading"] == "above a quarter" and m["primary"]["F"]["leak_flag"] and m["primary"]["F"]["statement"].startswith("no statement")
    cases.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} leak check on the control")
    print(f"{sum(cases)}/{len(cases)} planted cases pass")
    return 0 if all(cases) else 1


def power() -> dict:
    out = {}
    for n in (4, 5, 6):
        for share in (0.0, 0.15, 0.35, 0.6, 1.0):
            for sd_ in (0.06, 0.14, 0.26):
                out[f"n={n} share={share} sd={sd_}"] = W.simulate(n, share, 0.2, sd_, reps=4000)
    return out


# ------------------------------------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)
    ap.add_argument("--items", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--power", action="store_true")
    args = ap.parse_args()
    if args.planted:
        return planted()
    if args.power:
        print(json.dumps(power(), indent=1))
        return 0
    runs = Path(args.runs) if args.runs else K.W2_OUT / "runs"
    items = Path(args.items) if args.items else K.A_IN / "items"
    out = Path(args.out) if args.out else K.W2_OUT / "analysis"
    cp = K.W2_OUT / "data" / "controls.json"
    ctrl = json.loads(cp.read_text()) if cp.exists() else None
    base = runs / "olmo2-1b_base"
    if not (base / "DONE.json").exists():
        raise SystemExit(f"{base} is not finished: no reference, no analysis")
    anchor = None
    try:
        anchor = W.anchor_7b(runs / f"olmo2-7b_{K.ANCHOR_7B[0]}_s{K.ANCHOR_7B[1]}", K.A2_IN / "runs", items)
    except Exception as e:  # the anchor is descriptive: never block the primary readings
        anchor = {"error": str(e)}
    m = W.analyse(runs, items, base, controls=ctrl, anchor=anchor if anchor and "error" not in anchor else None,
                  planned=PLANNED)
    m["anchor_error"] = anchor.get("error") if isinstance(anchor, dict) else "not finished"
    m["synthetic"] = False
    m["incomplete"] = sorted(p.parent.name for p in runs.glob("olmo2-*/sample.json")
                             if not (p.parent / "DONE.json").exists())
    for g, k in (("smoke", "plan_dropped"), ("expand", "expand_gate")):
        gp = K.W2_OUT / "gates" / f"{g}_gate.json"
        gj = json.loads(gp.read_text()) if gp.exists() else None
        m[k] = ((gj or {}).get("plan") or {}).get("dropped") if g == "smoke" else (gj["pass"] if gj else "not written")
    out.mkdir(parents=True, exist_ok=True)
    (out / "W2_metrics.json").write_text(json.dumps(m, indent=1, default=str))
    (out / "W2_report.md").write_text(report(m))
    sums = []
    for p in sorted(out.iterdir()):
        if p.name != "SHA256SUMS" and p.is_file():
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(report(m))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
