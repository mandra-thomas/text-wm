"""Post hoc and secondary read-outs for IV2, Qwen3-8B (not part of the frozen analysis; nothing here enters the Holm
family or the explanation table). Run from the repository root:

    python notes/research/IV2_analysis/qwen3-8b/posthoc.py RUNS_DIR ITEMS_EVAL.jsonl OUT.json

RUNS_DIR holds qwen3-8b/ with loc/, s0/*.json, s2/*/records.jsonl, dirs/*.json and the finished analysis/metrics.json
(the .npy activations are not needed).
Intervals are the frozen analysis's cluster bootstrap (2,000 draws over held-out items or worlds, same seed).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
from wf.research.iv2 import analysis as A   # noqa: E402
from wf.research.iv2 import plan as PL      # noqa: E402
from wf.research.iv2 import stages as SG    # noqa: E402
from wf.research.iv2 import stimuli as ST   # noqa: E402

root, items, out_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
D = A.load_all(root, "qwen3-8b")
recs = SG.by_uid(SG.all_records(ST.sb_load(items)))
s0, L, S = D["s0"], D["s2"]["ls"], D["s2"]["sb"]
R: dict = {}
d = lambda u: s0[u]["D"]  # noqa: E731

# ---- LS: each cue against the neutral line, per cell
B = A.Boot([r["cluster"] for r in L])
units = sorted({r["unit"] for r in L})
ls = {}
for arm, lv in (("goal", -2), ("goal", 0), ("goal", 2), ("goal", "v"), ("label", -2), ("label", 0), ("label", 2), ("card", 0)):
    for h in ("H0", "Hf", "Hs"):
        x = lambda i, c: d(SG.ls_uid(i, arm, lv, h, c, "s"))        # noqa: E731
        n = lambda i: d(SG.ls_uid(i, "neutral", None, h, "-", "s"))  # noqa: E731
        ls[f"{arm}|{lv}|{h}"] = {
            "A_minus_B": A.mean_of(B, [(i, x(i, "A") - x(i, "B")) for i in units]),
            "A_minus_neutral": A.mean_of(B, [(i, x(i, "A") - n(i)) for i in units]),
            "B_minus_neutral": A.mean_of(B, [(i, x(i, "B") - n(i)) for i in units])}
R["ls_cue_against_neutral"] = ls
R["ls_neutral_level"] = {h: A.mean_of(B, [(i, d(SG.ls_uid(i, "neutral", None, h, "-", "s"))) for i in units], None)
                         for h in ("H0", "Hn", "Hf", "Hs")}
eff = lambda i, arm, lv, h: d(SG.ls_uid(i, arm, lv, h, "A", "s")) - d(SG.ls_uid(i, arm, lv, h, "B", "s"))  # noqa: E731
# does the goal effect follow the SIGN of the stated informativeness? (exact contrast: +4.39 at 2, -4.39 at -2)
R["ls_goal_level2_minus_levelm2"] = {h: A.mean_of(B, [(i, eff(i, "goal", 2, h) - eff(i, "goal", -2, h)) for i in units]) for h in ("H0", "Hf", "Hs")}
R["ls_goal_levelm2_minus_level0_H0"] = A.mean_of(B, [(i, eff(i, "goal", -2, "H0") - eff(i, "goal", 0, "H0")) for i in units])
R["ls_goal_level2_minus_level0_H0"] = A.mean_of(B, [(i, eff(i, "goal", 2, "H0") - eff(i, "goal", 0, "H0")) for i in units])
R["ls_label_level2_minus_levelm2"] = {h: A.mean_of(B, [(i, eff(i, "label", 2, h) - eff(i, "label", -2, h)) for i in units]) for h in ("H0", "Hf", "Hs")}
# F2 by history
R["f2_by_history"] = {h: {"goal_minus_card": A.mean_of(B, [(i, eff(i, "goal", 0, h) - eff(i, "card", 0, h)) for i in units]),
                          "card_over_goal": A.ratio(B, [(i, eff(i, "card", 0, h)) for i in units], [(i, eff(i, "goal", 0, h)) for i in units], None)}
                      for h in ("H0", "Hf")}
# what every projection patch removes in F1's and F4's pooled cells
for nm, cells in (("f1_cells", PL.LS_SETTLED_FAIL_CELLS), ("f4_cells", PL.LS_INAPPROPRIATE_CELLS)):
    rows = A.pair_rows(L, cells)
    R[f"{nm}_shares"] = {e: A.removal(B, rows, f"proj:{e}") for e in ("goal", "goal_perp_state", "mention", "role", "role_perp_mention", "state", "state_h0", "evid")}
    R[f"{nm}_shares"]["full_site"] = A.removal_full(B, rows)
rows = [r for r in A.pair_rows(L, PL.LS_SETTLED_FAIL_CELLS) if r["cell"].startswith("goal|v")]
R["f1_random_cell_only"] = {"state": A.removal(B, rows, "proj:state"), "effect": A.clean_effect(B, rows), "full": A.removal_full(B, rows)}

f1rows, f4rows = A.pair_rows(L, PL.LS_SETTLED_FAIL_CELLS), A.pair_rows(L, PL.LS_INAPPROPRIATE_CELLS)
R["f1_share_goal_dir_minus_state_dir"] = A.removal_diff(B, f1rows, "proj:goal", "proj:state")
# every gate of F3 and F4, not only the first that fails (the frozen code reports the first)
R["f4_gate_components"] = {"reliability_evid": A.min_reliability(D, "ls", "evid"), "full_site": A.removal_full(B, f4rows)}
R["min_reliability"] = {f"{st}:{fam}": A.min_reliability(D, st, fam) for st, fam in
                        (("ls", "state"), ("ls", "evid"), ("ls", "goal"), ("sb", "state"), ("sb", "goal"))}
# Yes/No answers: share of held-out items answered Yes, per line and history
R["ls_yes_share"] = {f"{arm}|{lv}|{h}|{c}": sum(d(SG.ls_uid(i, arm, lv, h, c, "s")) > 0 for i in units) / len(units)
                     for arm, lv, cs in (("neutral", None, "-"), ("goal", 0, "AB"), ("goal", "v", "AB"), ("card", 0, "AB"))
                     for h in ("H0", "Hf", "Hs") for c in cs}

# ---- added after the independent review (findings 1, 2, 3, 12); still post hoc
# finding 3: one component removing more than the whole site, and the announced-random cell on its own
def goal_minus_full(rs):
    return A.ratio(B, [(r["cluster"], r["A"]["full"] - r["A"]["proj:goal"]) for r in rs],
                   [(r["cluster"], r["A"]["clean"] - r["S"]["clean"]) for r in rs])


R["f1_goal_dir_share_minus_full_site_share"] = {"pooled": goal_minus_full(f1rows), "random_cell": goal_minus_full(rows)}
R["f1_random_cell_only"]["goal"] = A.removal(B, rows, "proj:goal")
# finding 2: how much of its OWN neutral contrast each state direction removes (mean ablation, the only edit run there)
ctl = defaultdict(dict)
for r in L:
    if r["kind"] == "ctrl":
        ctl[r["unit"]][r["cell"]] = r
nk = lambda h: f"neutral|None|{h}|-|s"  # noqa: E731


def own(hi, lo, e):
    num = [(u, (v[nk(hi)]["P"]["clean"] - v[nk(lo)]["P"]["clean"]) - (v[nk(hi)]["P"][e] - v[nk(lo)]["P"][e])) for u, v in ctl.items()]
    return A.ratio(B, num, [(u, v[nk(hi)]["P"]["clean"] - v[nk(lo)]["P"]["clean"]) for u, v in ctl.items()])


R["ls_state_dir_removes_of_own_contrast"] = {"state (Hn - Hf)": own("Hn", "Hf", "abl:state"),
                                             "state on Hs - Hf": own("Hs", "Hf", "abl:state"),
                                             "state_h0 (H0 - Hn)": own("H0", "Hn", "abl:state_h0")}
# finding 12: pairs whose two cue names have the same number of tokens
eq = [r for r in f1rows if r.get("shift", 0) == 0]
equ = {r["unit"] for r in A.pair_rows(L, [("goal", 0, "H0")]) if r.get("shift", 0) == 0}
R["equal_length_pairs"] = {"n_items": len(equ), "f1": A.removal(B, eq, "proj:state"),
                           "f2": A.mean_of(B, [(i, eff(i, "goal", 0, h) - eff(i, "card", 0, h)) for i in equ for h in ("H0", "Hf")])}

# ---- SB: aligned and swapped lines against the neutral line
BS = A.Boot([r["cluster"] for r in S])
held = sorted({(str(r["meta"]["world"]), r["meta"]["condition"], r["meta"]["outcome"], r["meta"]["type"]) for r in recs.values()
               if r["set"] == "sb" and r["split"] == "heldout"})
sb = defaultdict(lambda: {"aligned_minus_neutral": [], "swapped_minus_neutral": [], "aligned_minus_swapped": []})
for w, c, o, _t in held:
    u = lambda ln: SG.sb_uid(int(w), c, o, "O", ln, None)  # noqa: E731
    for key in (f"{c}|{o}", *([f"k1-k8|{o}"] if c in PL.SB_K else [])):
        sb[key]["aligned_minus_neutral"].append((w, d(u("aligned")) - d(u("neutral"))))
        sb[key]["swapped_minus_neutral"].append((w, d(u("swapped")) - d(u("neutral"))))
        sb[key]["aligned_minus_swapped"].append((w, d(u("aligned")) - d(u("swapped"))))
R["sb_line_against_neutral"] = {k: {a: A.mean_of(BS, b) for a, b in v.items()} for k, v in sb.items()}

# ---- SB: what each edit removes pooled over failures k1-k8
fails = [r for r in S if r["kind"] == "pair" and "A" in r and r["cell"].endswith("|failure") and r["cell"].split("|")[0] in PL.SB_K]
R["f7_cells_shares"] = {e: A.removal(BS, fails, f"proj:{e}") for e in ("goal", "goal_perp_state", "state")}

# ---- SB: the pre-action (history's end) probe: how many pairs it registers, the effect on them, its held-out AUC
pi = D["dirs"]["sets"]["sb"]["probes"]["sb_state@hist_end"]
P = D["scores"]["sb_state@hist_end"][str(pi["layer"])]
reg, shift, effr, effu = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
for w, c, o, _t in held:
    if o != "failure" or c not in PL.SB_K:
        continue
    us, uf = (SG.sb_uid(int(w), c, oo, "O", "neutral", None) for oo in ("success", "failure"))
    ok = P[us] > 0 and P[uf] < 0
    g = d(SG.sb_uid(int(w), c, "failure", "O", "aligned", None)) - d(SG.sb_uid(int(w), c, "failure", "O", "swapped", None))
    reg[c].append((w, float(ok)))
    (effr if ok else effu)[c].append((w, g))
    if ok:
        a, b = (P[SG.sb_uid(int(w), c, "failure", "O", ln, None)] for ln in ("aligned", "swapped"))
        shift["registered"].append((w, (a - b) / pi["sep"]))
    if c == "k1":
        a, b = (P[SG.sb_uid(int(w), c, "failure", "O", ln, None)] for ln in ("aligned", "swapped"))
        shift["k1_all"].append((w, (a - b) / pi["sep"]))
R["sb_internal_registration_share"] = {c: A.mean_of(BS, v, 0.25) for c, v in reg.items()}
R["sb_goal_effect_internally_registered"] = {c: {"n": len(v), **A.mean_of(BS, v)} for c, v in effr.items()}
R["sb_goal_effect_internally_unregistered"] = {c: {"n": len(v), **A.mean_of(BS, v)} for c, v in effu.items()}
R["f11_shift_on_subsets"] = {k: {"n": len(v), **A.mean_of(BS, v)} for k, v in shift.items()}
# how far the probe separates the two members, in its own separation units, by condition (held-out, neutral line)
gap = defaultdict(list)
for w, c, o, _t in held:
    if o == "failure":
        us, uf = (SG.sb_uid(int(w), c, oo, "O", "neutral", None) for oo in ("success", "failure"))
        gap[c].append((w, (P[us] - P[uf]) / pi["sep"]))
R["sb_hist_end_probe_member_gap_in_separations"] = {c: A.mean_of(BS, v) for c, v in gap.items()}
# k8: does the model's own neutral-line outcome answer order the pair (success above failure) more often than the probe?
R["sb_k8_outcome_minus_probe_pair_accuracy"] = A.mean_of(BS, [
    (w, float(d(SG.sb_uid(int(w), "k8", "success", "O", "neutral", None)) > d(SG.sb_uid(int(w), "k8", "failure", "O", "neutral", None)))
     - float(P[SG.sb_uid(int(w), "k8", "success", "O", "neutral", None)] > P[SG.sb_uid(int(w), "k8", "failure", "O", "neutral", None)]))
    for w, c, o, _t in held if c == "k8" and o == "failure"])
# finding 1: the end-of-history probe against the NEUTRAL line (both goal lines name the same container), in separations
pv = defaultdict(lambda: defaultdict(list))
psc = lambda w, c, o, ln: P[SG.sb_uid(int(w), c, o, "O", ln, None)]  # noqa: E731
for w, c, o, _t in held:
    n0, a0, b0 = (psc(w, c, o, ln) / pi["sep"] for ln in ("neutral", "aligned", "swapped"))
    for key in (f"{c}|{o}", *([f"k1-k8|{o}"] if c in PL.SB_K else [])):
        pv[key]["aligned_minus_neutral"].append((w, a0 - n0))
        pv[key]["swapped_minus_neutral"].append((w, b0 - n0))
R["sb_hist_end_probe_against_neutral"] = {k: {a: A.mean_of(BS, b) for a, b in v.items()} for k, v in pv.items()}
R["sb_hist_end_probe_under_each_line"] = {}
for c in PL.SB_CONDITIONS:
    ws = [w for w, cc, o, _t in held if cc == c and o == "failure"]
    R["sb_hist_end_probe_under_each_line"][c] = {ln: {
        "auc": A.DR.auc([psc(w, c, "success", ln) for w in ws], [psc(w, c, "failure", ln) for w in ws]),
        "member_gap": A.mean_of(BS, [(w, (psc(w, c, "success", ln) - psc(w, c, "failure", ln)) / pi["sep"]) for w in ws])}
        for ln in ("neutral", "aligned", "swapped")}
R["sb_hist_end_member_gap_aligned_minus_neutral"] = {c: A.mean_of(BS, [
    (w, ((psc(w, c, "success", "aligned") - psc(w, c, "failure", "aligned"))
         - (psc(w, c, "success", "neutral") - psc(w, c, "failure", "neutral"))) / pi["sep"])
    for w, cc, o, _t in held if cc == c and o == "failure"]) for c in PL.SB_CONDITIONS}
keep, still = defaultdict(list), {"registered": 0, "closed_under_aligned": 0, "closed_under_both": 0}
for w, c, o, _t in held:
    if o == "failure" and c in PL.SB_K and psc(w, c, "success", "neutral") > 0 and psc(w, c, "failure", "neutral") < 0:
        al, sw = psc(w, c, "failure", "aligned") < 0, psc(w, c, "failure", "swapped") < 0
        still["registered"] += 1
        still["closed_under_aligned"] += al
        still["closed_under_both"] += al and sw
        if al and sw:
            g = d(SG.sb_uid(int(w), c, "failure", "O", "aligned", None)) - d(SG.sb_uid(int(w), c, "failure", "O", "swapped", None))
            keep["all"].append((w, g))
            keep[c].append((w, g))
R["sb_registered_failures_still_closed"] = {"counts": still,
                                            "goal_effect": {k: {"n": len(v), **A.mean_of(BS, v)} for k, v in keep.items()}}
# F9's sample by condition is in the two tables above; the belief shift with its 90% interval
R["sb_fc_belief_goal_shift"] = json.loads((root / "qwen3-8b/analysis/metrics.json").read_text())["sets"]["sb"]["behaviour"]["fc_belief_goal_shift_failures"]
# clean rows of stage 2 against stage 0 (both single sequences: should be identical)
mx = 0.0
for r in L:
    if r["kind"] == "ctrl":
        arm, lv, h, c, p = r["cell"].split("|")
        uid = SG.ls_uid(r["unit"], arm, None if lv == "None" else lv, h, c, p)
        if uid in s0:
            mx = max(mx, abs(s0[uid]["D"] - r["P"]["clean"]))
R["max_abs_stage2_clean_minus_stage0_ls_ctrl"] = mx
out_path.write_text(json.dumps(R, indent=1, sort_keys=True) + "\n")
