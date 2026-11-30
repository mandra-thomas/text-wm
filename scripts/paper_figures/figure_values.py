"""Print the values plotted in the course report's Figures 3 and 4 and Table 1's main rows, read from the
committed aggregate metrics in notes/. This regenerates figure values from aggregate metrics only; it does not
recompute those metrics from per-item scores (only the headline test's scores are included; see the README).

Usage: python scripts/paper_figures/figure_values.py
"""
import gzip
import json
from pathlib import Path

NOTES = Path(__file__).resolve().parents[2] / "notes"


def est(d):
    return f"{d['estimate']:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"


def table1():
    m = json.loads((NOTES / "rq2_confirmatory_metrics.json").read_text())["per_model"]
    print("Table 1, preregistered two-candidate effect (nats):")
    for k, v in m.items():
        print(f"  {k}: {v['delta_L_nats']:.3f} [{v['delta_L_ci'][0]:.3f}, {v['delta_L_ci'][1]:.3f}]")


def figure3():
    m = json.loads(gzip.open(NOTES / "lexsem_metrics.json.gz").read())
    rows = ["name_ignore", "name_elsewhere", "desc_assert", "homonym", "name_use", "name_deny"]
    for arm, ro in (("qwen_plain", "first"), ("qwen_plain", "yn"), ("llama_chat", "yn")):
        c = m[arm][ro]["later"]
        print(f"Figure 3, {arm} / {ro} / later steps (nats):")
        print(f"  real task: {est(c['G'])};  assertion: {est(c['A']['numerator_nats'])}")
        for r in rows:
            if r in c["delta_nats"]:
                d = c["delta_nats"][r]
                print(f"  {r}: {est(d)} (n={d['n_items']})")


def figure4():
    wb = json.loads((NOTES / "families_waveb_metrics_2026-11-26.json").read_text())
    fa = json.loads((NOTES / "families_metrics.json").read_text())
    entries = {**{k: v for k, v in wb["reference"].items() if isinstance(v, dict)}, **wb["models"],
               "llama3.2-3b": fa["models"]["llama3.2-3b"]}
    print("Figure 4 (yes/no item share; two-candidate mean change / SD of swapped score):")
    for k, v in entries.items():
        if "primary_metrics" not in v:
            continue
        share = v["primary_metrics"]["item_share_toward_yes"]
        tc = v["standardised_effect"]["two_candidate"]
        print(f"  {k}: share {est(share)};  two-candidate {est(tc)}")
    print("  qwen3-4b and qwen3-14b: from the size table in notes/qwen_effect_audit_forensic.md (no intervals)")


if __name__ == "__main__":
    table1()
    figure3()
    figure4()
