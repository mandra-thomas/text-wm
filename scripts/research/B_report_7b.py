"""Descriptive tables for Workstream B's 7B expansion, beside the 1B runs of the same arms, generator and seeds.

    python scripts/research/B_report_7b.py B_7b_metrics.json B_7b_postprocess.json

Two seeds, LR9: every number is descriptive (D-B1). Seeds are printed individually; no interval, no pooled settled mean
(settled types have opposite signs), no reading."""
import json
import sys

met, post = json.load(open(sys.argv[1]))["runs"], json.load(open(sys.argv[2]))["per_run_settled"]
ARMS = ("S", "PR", "P", "M50", "Q", "T")
MODELS = ("OLMo-2-0425-1B", "OLMo-2-1124-7B")


def get(table, b, a, s, k):
    v = table.get(f"{b}|LR9|{a}|seed{s}", {})
    v = v.get("settled", v).get("int|all", {}).get(k)
    if v is None and k == "frac_theory_learned" and a in ("S", "PR", "Q", "T"):
        return "undefined"
    return "missing" if v is None else f"{v:+.3f}"


ROWS = [("Excess goal effect, unsettled (nats)", met, "E"), ("Fraction of theoretical excess learned", met, "frac_theory_learned"),
        ("Settled, retry type (nats)", post, "G_set_retry_p0"), ("Settled, locked type (nats, 15 probes)", post, "G_set_locked_p0"),
        ("Settled, carried type (nats, 32 probes)", post, "G_set_carried_p0"),
        ("KL from own reference, tester histories", met, "kl_own"), ("KL from exact interventional", met, "kl_int")]
print("# Workstream B, 7B expansion (auto-generated, descriptive)\n\nLR9 generator, `int` probes, all history lengths. "
      "Each cell lists seed 0, seed 1. Two seeds cannot support a difference or a no-difference statement.\n")
print("| Quantity | Arm | 1B | 7B |\n|---|---|---|---|")
for name, t, k in ROWS:
    for a in ARMS:
        print(f"| {name} | {a} | " + " | ".join(", ".join(get(t, b, a, s, k) for s in (0, 1)) for b in MODELS) + " |")
