"""Fill the generated tables of notes/research/neutral_split_results.md from neutral_split_analysis/*.json (between BEGIN/END marks).

    python scripts/research/neutral_split_tables.py
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
D, NOTE = Path("notes/research/neutral_split_analysis"), Path("notes/research/neutral_split_results.md")
M = json.loads((D / "metrics.json").read_text())
F = json.loads((D / "factors.json").read_text())
C = M["cells"]
NAME = {"qwen3-8b": "Qwen3-8B", "llama3.1-8b": "Llama-3.1-8B", "mistral-7b-v0.3": "Mistral-7B", "olmo2-7b-instruct": "OLMo-2-7B", "qwen3.5-9b": "Qwen3.5-9B", "qwen3.8-27b": "Qwen3.8-27B", "gemma4-31b-it": "Gemma-4-31B", "gemma4-12b-it": "Gemma-4-12B",
        "gemma4-e4b-it": "Gemma-4-E4B", "gemma2-9b-it": "Gemma-2-9B", "llama3.2-3b": "Llama-3.2-3B", "ministral3-8b-it": "Ministral-3-8B", "olmo3-7b-it": "OLMo-3-7B", "qwen3-4b": "Qwen3-4B", "qwen3-14b": "Qwen3-14B", "qwen3-32b": "Qwen3-32B", "qwen3.5-9b-base-plain": "Qwen3.5-9B base (plain text)"}


def get(**k):
    r = [c for c in C if all(c.get(a) == b for a, b in k.items())]
    if len(r) != 1:
        raise SystemExit(f"{len(r)} cells for {k}")
    return r[0]


def part(c, p):
    b, q, d = c["nats"][p], c["prob"][p]["est"], c["dz"][p]
    return f"{b['est']:+.2f} ({b['ci95'][0]:+.2f} to {b['ci95'][1]:+.2f}); {'-' if d is None else format(d, '+.2f')}; {q:+.3f}"


def row(lead, c):
    lab = c["nats"]["label"] + ("" if c["nats"]["label"] == c["prob"]["label"] else f" / {c['prob']['label']}")
    fl = [x for x, on in (("saturated", c["saturated"]), ("gate failed", c["gate"] == "fail")) if on]
    return "| " + " | ".join([*lead, part(c, "aligned_part"), part(c, "swapped_part"), lab, f"{c['mean_prob']['neutral']:.2f}", ", ".join(fl) or "-"]) + " |"


def table(heads, rows_):
    h = [*heads, "Aligned minus neutral", "Swapped minus neutral", "Label", "Neutral probability", "Flags"]
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h), *rows_])


out = {}
fam = [("RQ2 items", "qwen3-8b", "chat"), ("RQ2 items", "llama3.1-8b", "chat")] + [("Size series", m, "chat") for m in ("qwen3-4b", "qwen3-14b", "qwen3-32b")]
fam += [("Families", m, "chat") for m in ("mistral-7b-v0.3", "gemma2-9b-it", "llama3.2-3b", "ministral3-8b-it", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it", "gemma4-e4b-it")] + [("Families", "qwen3.5-9b-base-plain", "plain")]
R = ("two-candidate", "yes/no")
r = [row([NAME[m], rd], get(study=s, model=m, format=f, readout=rd, outcome="failure", subset="all", role="main")) for rd in R for s, m, f in fam]
out["alfworld_rq2"] = table(["Model", "Readout"], r)
M4 = ("qwen3-8b", "olmo2-7b-instruct", "llama3.1-8b", "mistral-7b-v0.3")
IT = (("failure", "original failures", "failure, original"), ("failure", "matched pairs", "failure, near-success history"), ("success", "matched pairs", "success, same history one step on"))


def xt(env, study, rd):
    return [row([study, NAME[m], nm], get(env=env, study=study, model=m, format="chat", readout=rd, outcome=oc, subset=sub, **({"role": "main"} if sub == "matched pairs" else {"role": "item type"}))) for m in M4 for oc, sub, nm in IT]


out["alfworld_x"] = table(["Study", "Model", "Items"], xt("ALFWorld", "X1", "yes/no") + xt("ALFWorld", "X2", "yes/no"))
tw = xt("TextWorld", "X2", "yes/no")
for m in M4:
    for sub, nm in (("facts block, deciding value not stated", "failure, facts block without the deciding value"), ("deciding value stated", "failure, deciding value stated")):
        tw.append(row(["W3", NAME[m], nm], get(study="W3", model=m, subset=sub)))
for m in M4:
    for sub in ("history pursues the action's object", "history fits neither line"):
        tw.append(row(["F1", NAME[m], "failure, " + sub], get(study="F1", model=m, readout="yes/no", subset=sub)))
for m in M4:
    for oc in ("failure", "success"):
        tw.append(row(["F2", NAME[m], oc + ", outcome-revealing cue"], get(study="F2", model=m, readout="yes/no", outcome=oc, subset="outcome-revealing cue present")))
for m in ("qwen3-8b", "qwen3.5-9b", "qwen3.8-27b"):
    for oc in ("failure", "success"):
        for sub in ("evidence 1 step(s) back", "evidence 8 step(s) back", "state written in the prompt"):
            tw.append(row(["PA-SB", NAME[m], f"{oc}, {sub}"], get(study="PA-SB", model=m, outcome=oc, subset=sub)))
out["textworld"] = table(["Study", "Model", "Items"], tw)
h = []
for m in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it"):
    for oc, nm in (("open", "open, task announced random"), ("failure", "failure settled"), ("success", "success settled")):
        h.append(row(["LS", NAME[m], nm], get(study="LS", model=m, outcome=oc, role="main")))
for m in ("qwen3-8b", "llama3.1-8b"):
    for oc, nm in (("open", "open, uninformative task"), ("failure", "failure settled")):
        h.append(row(["House-B", NAME[m], nm], get(study="House-B", model=m, outcome=oc, readout="yes/no")))
out["house"] = table(["Study", "Model", "Case"], h)
t = []
for st, ms in (("TextCraft round 1", ("qwen3-8b", "llama3.1-8b")), ("TextCraft round 2", ("qwen3-8b", "llama3.1-8b", "gemma2-9b-it", "mistral-7b-v0.3", "llama3.2-3b")), ("TextCraft round 3", ("qwen3.5-9b", "ministral3-8b-it", "gemma4-12b-it", "gemma4-31b-it", "qwen3.8-27b", "olmo3-7b-it"))):
    for m in ms:
        for oc in ("failure", "success"):
            for rd in R:
                t.append(row([st[10:], NAME[m], f"{oc}, {rd}"], get(study=st, model=m, outcome=oc, readout=rd, role="main")))
out["textcraft"] = table(["Round", "Model", "Case"], t)
t = []
for st, ms, sub in (("tau-bench", ("qwen3-8b", "llama3.1-8b"), "main prompt"), ("tau-bench families", ("llama3.2-3b", "mistral-7b-v0.3"), "main prompt")):
    for m in ms:
        for oc in ("failure", "success"):
            for rd in ("first token of the reply", "yes/no"):
                t.append(row([st[10:] or "main", NAME[m], f"{oc}, {rd}"], get(study=st, model=m, outcome=oc, readout=rd, subset=sub)))
for m in ("qwen3-8b", "llama3.1-8b", "llama3.2-3b"):
    t.append(row(["authorization", NAME[m], "failure, first token; backend said to ignore the task"], get(study="tau-bench authorization", model=m, subset="backend described as ignoring the task")))
out["tau"] = table(["Study", "Model", "Case"], t)
t = []
for oc, sub in (("failure", "action on the goal object"), ("success", "all working first moves")):
    for f, nm in (("chat", "chat template, empty think block"), ("chat, block removed", "chat template, no block"), ("plain", "plain text")):
        for n in ("explore the room", "no task line"):
            t.append(row([oc, nm, n], get(study="Step-0 rescoring", outcome=oc, subset=sub, format=f, neutral_line=n)))
out["step0"] = table(["Items", "Prompt format", "Reference line"], t)
b = lambda x: f"{x['est']:+.2f} ({x['ci95'][0]:+.2f} to {x['ci95'][1]:+.2f})"
t = ["| Data set | Model | Items | Neutral task minus no task, nats | Probability under neutral task | Probability under no task |", "|---|---|---|---|---|---|"]
for x in M["reference_lines"]:
    t.append(f"| {x['study']} ({x['format']}) | {NAME[x['model']]} | {x['outcome']} (n = {x['n_items']}) | {b(x['neutral_minus_no_task_nats'])} | {x['mean_prob']['neutral task']:.3f} | {x['mean_prob']['no task']:.3f} |")
out["references"] = "\n".join(t)
t = ["| What changes | Where | Pairs | Same group | Toward down | Toward up | Full switch | Swapped-part intervals disjoint | Pairs with a failed gate |", "|" + "---|" * 9]
for f in F["factors"]:
    if not f["n_pairs"]:
        continue
    t.append(f"| {f['comparison'].capitalize()}: {f['first'][0]} against {f['second'][0]} | {f['scope']} | {f['n_pairs']} | {f['n_pairs'] - f['n_group_changed']} | {f['n_toward_down']} | {f['n_toward_up']} | {f['n_switch']} | {f['n_swapped_part_intervals_disjoint']} | {f['n_with_a_failed_gate']} |")
out["factors"] = "\n".join(t)
from neutral_split_factors import level_cells  # noqa: E402

cells = level_cells(C)
sg = lambda q: "above" if q["ci95"][0] > 0 else "below" if q["ci95"][1] < 0 else "unclear"
t = ["| Environment | Readout | Neutral probability below 0.5 | Neutral probability 0.5 or above |", "|---|---|---|---|"]
for e, lab in (("ALFWorld", "ALFWorld"), ("TextWorld", "TextWorld"), ("Synthetic house", "Synthetic houses"), ("TextCraft", "TextCraft"), ("tau-bench retail", "tau-bench")):
    for rd, rl in (("two", "reply"), ("yes", "yes/no")):
        x = [c for c in cells if c["env"] == e and c["readout"].startswith("yes") == (rd == "yes")]
        if not x:
            continue
        r_ = []
        for hi in (False, True):
            y = Counter(sg(c["nats"]["swapped_part"]) for c in x if (c["mean_prob"]["neutral"] >= .5) == hi)
            r_.append(f"{y['above']} above, {y['below']} below, of {sum(y.values())}" if y else "none")
        t.append(f"| {lab} | {rl} | {r_[0]} | {r_[1]} |")
out["level"] = "\n".join(t)
t = ["| Level on the sorting line | Candidates | Sorted on | Groups | Above 0 | Below 0 | Unclear | Below 0 without the correction |", "|" + "---|" * 8]
X = F["cross_reference_counts"]
for lev in ("0.5 and above", "below 0.5"):
    for pop in ("failures on the task's object", "all other candidates", "all candidates"):
        for so in ("neutral task", "no task"):
            o, m_ = (X[f"{lev} | {pop} | sorted on {so} | measured_against_the_{h} | nats"] for h in ("other", "same"))
            t.append(f"| {lev} | {pop + (' (Stage 1b)' if pop == 'all candidates' else '')} | {so} | {sum(o.values())} | {o.get('above', 0)} | {o.get('below', 0)} | {o.get('unclear', 0)} | {m_.get('below', 0)} |")
out["cross"] = "\n".join(t)
S_ = {(x["study"], x["model"], x["format"], x["cell"], x["quantity"]): x for x in M["answer_shift"]}
t = ["| Items | Model | Line | Success question | Content | Answer shift |", "|---|---|---|---|---|---|"]
for st, m, fm, ce, nm in (("E", "qwen3-8b", "chat", "settled failures, later steps", "RQ2 failures, later steps (with the block)"), ("E", "qwen3-8b", "plain", "settled failures, later steps", "RQ2 failures, later steps (plain text)"), ("E", "llama3.1-8b", "chat", "settled failures, later steps", "RQ2 failures, later steps"),
                          ("E", "qwen3-8b", "chat", "settled failures, step 0", "RQ2 failures, step 0 (with the block)"), ("E", "qwen3-8b", "plain", "settled failures, step 0", "RQ2 failures, step 0 (plain text)"), ("E", "llama3.1-8b", "chat", "settled failures, step 0", "RQ2 failures, step 0"),
                          *[("LS", m, "chat", "open, task announced random", "LS, open, task announced random") for m in ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b", "qwen3.8-27b", "gemma4-31b-it")]):
    for p_, pn in (("aligned_part", "aligned"), ("swapped_part", "swapped")):
        t.append(f"| {nm} | {NAME[m]} | {pn} | " + " | ".join(b(S_[(st, m, fm, ce, q)][p_]) for q in ("success question", "content", "answer shift")) + " |")
out["shift"] = "\n".join(t)
t = []
for m in ("qwen3-8b", "llama3.1-8b", "llama3.2-3b", "mistral-7b-v0.3", "gemma2-9b-it"):
    for n in ("explore the room", "no task line"):
        t.append(row([NAME[m], n], get(study="Stage 1a candidates", model=m, neutral_line=n, subset="action on the goal object, generated", outcome="failure")))
out["stage1a"] = table(["Model", "Reference line"], t)
t = ["| Part and prediction | Action | Consistent | Explained by level | Not shown | Opposite |", "|---|---|---|---|---|---|"]
for k, nm in (("swapped_part", "Swapped line falls further"), ("aligned_part", "Aligned line lifts less")):
    for a in ("take", "put"):
        x = F["history_mention_counts"][f"{k}|{a}"]
        t.append(f"| {nm} when the object was named | {a} | " + " | ".join(str(x.get(q, 0)) for q in ("consistent", "explained by level", "not shown", "opposite")) + " |")
out["mention"] = "\n".join(t)
if __name__ == "__main__":
    s = NOTE.read_text()
    for k, v in out.items():
        s, n = re.subn(rf"(<!-- BEGIN {k} -->\n).*?(\n?<!-- END {k} -->)", lambda m: m[1] + v + "\n" + m[2].lstrip("\n"), s, flags=re.S)
        if n != 1:
            raise SystemExit(f"marker {k}: {n}")
    NOTE.write_text(s)
    lab = defaultdict(Counter)
    for c in cells:
        lab[(c["env"], c["outcome"])][c["nats"]["label"]] += 1
    print({k: dict(v) for k, v in lab.items()})
