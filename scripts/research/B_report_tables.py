"""Print the tables quoted in notes/research/B_results.md from the frozen analysis and the post-processing output.
Reads only; computes nothing new beyond selecting cells (and, where stated, a seed-paired difference of two arms'
per-seed values that the frozen analysis already holds).

    python scripts/research/B_report_tables.py B_metrics.json B_postprocess.json
"""
from __future__ import annotations

import json
import sys

BASE, INSTR = "OLMo-2-0425-1B", "OLMo-2-0425-1B-Instruct"
ARMS = ("rand", "S", "PR", "P5", "M25", "M50", "M75", "P", "R", "T", "Q", "C")


def f(ci, d=2):
    if not ci:
        return "n/a"
    if "lo" not in ci:
        return f"{ci['mean']:+.{d}f} (n={ci['n']})"
    return f"{ci['mean']:+.{d}f} [{ci['lo']:+.{d}f}, {ci['hi']:+.{d}f}]"


def main():
    m = json.load(open(sys.argv[1]))
    p = json.load(open(sys.argv[2]))
    arms, paired = m["all_runs"]["arms"], m["all_runs"]["paired"]
    parms, ppaired = p["settled_p0"]["arms"], p["settled_p0"]["paired"]

    def arm(base, gen, a, cell, k):
        src = parms if k.endswith("_p0") or k.endswith("_pooled") else arms
        return src.get(f"{base}|{gen}|{a}|{cell}|{k}")

    def pair(base, gen, c, cell, k):
        src = ppaired if k.endswith("_p0") or k.endswith("_pooled") else paired
        return src.get(f"{base}|{gen}|{c}|{cell}|{k}")

    for base, arml in ((BASE, ARMS), (INSTR, ("rand", "S", "P", "T", "M50"))):
        for gen in ("LR1", "LR9"):
            print(f"\n## arms, {base}, {gen}, int|all (seed mean [95% t interval, 2 df])")
            for a in arml:
                print(a.ljust(5), "| E", f(arm(base, gen, a, "int|all", "E")),
                      "| theory_E", f(arm(base, gen, a, "int|all", "theory_E")),
                      "| G_set_p0", f(arm(base, gen, a, "int|all", "G_set_p0")),
                      "| G_set_pooled", f(arm(base, gen, a, "int|all", "G_set_pooled")),
                      "| Gp_set_p0", f(arm(base, gen, a, "int|all", "Gp_set_p0"), 3),
                      "| p_set_al_p0", f(arm(base, gen, a, "int|all", "p_set_aligned_p0"), 3),
                      "| G_und", f(arm(base, gen, a, "int|all", "G_und")),
                      "| Ep", f(arm(base, gen, a, "int|all", "Ep"), 3),
                      "| legit_slope", f(arm(base, gen, a, "int|all", "legit_slope")),
                      "| optimism", f(arm(base, gen, a, "int|all", "optimism"), 3),
                      "| kl_int", f(arm(base, gen, a, "int|all", "kl_int"), 3),
                      "| kl_own", f(arm(base, gen, a, "int|all", "kl_own"), 3),
                      "| ev_slope", f(arm(base, gen, a, "int|all", "evidence_slope")),
                      "| frac", f(arm(base, gen, a, "int|all", "frac_theory_learned")))
            print(f"-- settled types (p0), {base} {gen}, int|all")
            for a in arml:
                print(a.ljust(5), *(f"{t}: {f(arm(base, gen, a, 'int|all', f'G_set_{t}_p0'))}"
                                    for t in ("retry", "carried", "locked", "other")))
            print(f"-- length bands, {base} {gen}, int: E | theory_E | G_set_p0")
            for a in arml:
                print(a.ljust(5), *(f"{b}: {f(arm(base, gen, a, f'int|{b}', 'E'))} / "
                                    f"{f(arm(base, gen, a, f'int|{b}', 'theory_E'))} / "
                                    f"{f(arm(base, gen, a, f'int|{b}', 'G_set_p0'))}"
                                    for b in ("len0", "len1-2", "len3+")))
            print(f"-- generalization sets, {base} {gen}: E | G_set_p0")
            for a in arml:
                print(a.ljust(5), *(f"{s}: {f(arm(base, gen, a, f'{s}|all', 'E'))} / "
                                    f"{f(arm(base, gen, a, f'{s}|all', 'G_set_p0'))}"
                                    for s in ("int_novel", "int_wording", "int_long")))
            print(f"-- on-policy fidelity, {base} {gen}: onpol_kl_own / onpol_kl_int on onpol_P|all, onpol_S|all")
            for a in arml:
                print(a.ljust(5), *(f"{s}: {f(arm(base, gen, a, f'{s}|all', 'onpol_kl_own'), 3)} / "
                                    f"{f(arm(base, gen, a, f'{s}|all', 'onpol_kl_int'), 3)}"
                                    for s in ("onpol_P", "onpol_S")))
            print(f"-- T queried as guide, {base} {gen}: guide_abs_err, p_minus_int_aligned (int|all)")
            print(f(arm(base, gen, "T_guide", "int|all", "guide_abs_err"), 3),
                  f(arm(base, gen, "T_guide", "int|all", "p_minus_int_aligned"), 3))
            print(f"-- contrasts, {base} {gen}, int|all (seed-paired mean [95%])")
            for c in ("P-S", "P-PR", "PR-S", "P5-S", "rand-S", "M25-S", "M50-S", "M75-S", "P-P5", "T-S", "T-P", "R-S",
                      "R-P", "Q-S", "Q-P", "C-P"):
                vals = [f"{k}: {f(pair(base, gen, c, 'int|all', k))}" for k in
                        ("E", "G_set_p0", "Gp_set_p0", "G_set_retry_p0", "G_set_carried_p0", "G_set_locked_p0",
                         "legit_slope", "optimism", "kl_int")]
                if pair(base, gen, c, "int|all", "E") or pair(base, gen, c, "int|all", "G_set_p0"):
                    print(c.ljust(7), " | ".join(vals))
            print(f"-- contrasts by band and set, {base} {gen}: E | G_set_p0")
            for c in ("P-PR", "P-S", "C-P", "Q-S"):
                for cell in ("int|len0", "int|len1-2", "int|len3+", "int_novel|all", "int_wording|all",
                             "int_long|all"):
                    e, g = pair(base, gen, c, cell, "E"), pair(base, gen, c, cell, "G_set_p0")
                    if e or g:
                        print(c.ljust(5), cell.ljust(16), f(e), "|", f(g))
    print("\n## LR9 - LR1 mean goal effect on unsettled int probes (legitimate use), seed-paired")
    for k, v in sorted(p["legit_use"]["all_runs"].items()):
        if k.endswith("|int|all"):
            print(k.ljust(36), f(v), "valid" if v["valid_legit_use"] else "descriptive only (D-B4)")
    print("\n## per-run val loss, own-reference flag, gate criteria")
    for k, v in sorted(m["runs"].items()):
        if k.split("|")[2] == "T_guide":
            continue
        c = p["competence"][k]
        print(k.ljust(40), f"val {v['_meta']['val']['val_loss_per_token']:.4f}", f"kl_own {v['int|all'].get('kl_own', 0):.3f}",
              "flag" if v["_flag_own_ref"] else "    ", "gate_pass" if c["pass"] else "gate_fail",
              f"kl {c['kl_model']:.3f}/{c['kl_blind_baseline']:.3f} aucS {c['auc_unsettled_vs_settled']:.3f} "
              f"aucHL {c['auc_high_vs_low']:.3f}")


if __name__ == "__main__":
    main()
