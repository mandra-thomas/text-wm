"""Inventory released aggregates without promoting them to source reproductions."""
import argparse
import json
from pathlib import Path

import run
from run import FILES, GATES, gate, read
from supplemental import blob


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run.archive_root = a.archive
    xp = a.archive / "research_2026-12/X2/analysis"
    x = read(xp / "metrics.json")
    tx = read(xp / "metrics_tx.json")
    for env, models in x["competence_on_primary_population"].items():
        n = x["per_environment_reading"][env]["n_mention_matched"]
        for model, data in models.items():
            for readout, b in data.items():
                if not isinstance(b, dict) or "auc_neutral" not in b:
                    continue
                for name, cut, op in (("auc_neutral", .70, ">="), ("pos_on_failures", .95, "<="),
                                      ("pos_on_twins", .05, ">=")):
                    value = b[name]
                    passed = value >= cut if op == ">=" else value <= cut
                    gate("X2", model, readout, "neutral mention-matched", name,
                         "baseline discrimination / calibration", value, cut, op,
                         n*2 if name == "auc_neutral" else n, "pass" if passed else "fail",
                         xp / "metrics.json", "cross-environment qualification",
                         value="predicate checked on archived aggregate")
                    GATES[-1]["environment"] = env
    for env, d in tx["per_item_set"].items():
        for model, b in d["models"].items():
            for subset in ("competence_on_original_failures_descriptive",
                           "competence_on_primary_population"):
                if subset not in b:
                    continue
                for readout, v in b[subset].items():
                    if not isinstance(v, dict) or "auc_neutral" not in v:
                        continue
                    gate("X2-D1 transcript", model, readout, subset, "AUROC", "baseline discrimination",
                         v["auc_neutral"], .70, ">=", d["n_pairs"]*2,
                         "descriptive", xp / "metrics_tx.json", "transcript transport",
                         value="archived diagnostic; .70 displayed only as reference")
                    GATES[-1]["environment"] = env
    dpath = "notes/research/DS/dscl_llm_depdag/metrics.json"
    raw, src = blob(a.repo, "e48852869ac069f1db21fcbe0d76f530cdf970d9", dpath)
    ds = json.loads(raw)
    for m, v in ds["models"].items():
        gate("DS-CL learned proposer", m, "yes/no", "confirmation",
             "blind verifier beats no verifier", "policy benefit", None, None, ">=", v["n_paired"],
             "pass" if v["gate_blind_beats_none"] else "fail", src, "cost of degrading a useful verifier",
             timing="paired blind vs no verifier", value="historical gate artifact")
        GATES[-1]["environment"] = "TextCraft"
    pp = a.archive / "research_2026-12/X34v2/analysis/readout_7755708/metrics.json"
    baby = read(pp)
    study = a.archive / "research_2026-12/X34v2/gates/smoke_gate.json"
    for model, v in read(study)["models"].items():
        gate("BabyAI X34 v2", model, "frozen smoke", "neutral",
             "engineering smoke", "engineering integrity", None, None, ">=", v["n_rows"],
             "pass" if v["pass"] else "fail", study, "score availability")
        GATES[-1]["environment"] = "BabyAI"
    a.out.mkdir(parents=True, exist_ok=True)
    for name, value in (("gate_ledger", GATES), ("source_manifest", FILES),
                        ("coverage", {"x2": x["outcomes"], "x2_primary": x["primary_set_across_environments"],
                                      "x2_c2": x["c2_set_below_ceiling_in_both"],
                                      "babyai_cross_env": baby["partial_cross_environment"]})):
        (a.out / f"{name}.json").write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(len(GATES), "aggregate inventory rows")


if __name__ == "__main__":
    main()
