"""Combine specialist ledgers without conflating gate and coverage statuses."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = (
    "gate_audit/outputs/gate_ledger.json",
    "gate_audit/supplemental_outputs/gate_ledger.json",
    "gate_audit/inherited_outputs/gate_ledger.json",
    "pa67_audit/gates.csv",
    "evidence_audit/gates.csv",
    "paperb_audit/gate_ledger.tsv",
)
FIELDS = ("study", "model", "arm", "environment", "readout", "split", "gate", "gate_type",
          "metric_value", "predicate", "threshold", "numerator", "denominator", "margin",
          "frozen_status", "reproduction", "retrospective_status", "independent_validation",
          "timing", "affected_claim", "source", "component_file", "original_row")


def load(path):
    if path.suffix == ".json":
        return json.loads(path.read_text())
    with path.open() as f:
        return list(csv.DictReader(f, delimiter="\t" if path.suffix == ".tsv" else ","))


def normalize(r, path):
    mark = r.get("frozen_status", r.get("status", r.get("decision", r.get("pass_frozen", ""))))
    mark = {"True": "pass", "False": "fail"}.get(mark, mark)
    data = dict(study=r.get("study"), model=r.get("model"), arm=r.get("arm"),
                environment=r.get("environment", {"BG": "controlled house", "CSA": "controlled house"}.get(r.get("study"))),
                readout=r.get("readout"), split=r.get("split"), gate=r.get("gate", r.get("metric")),
                gate_type=r.get("gate_type", r.get("role")),
                metric_value=r.get("value", r.get("share", r.get("metric") if "gate" in r else None)),
                predicate=r.get("predicate", r.get("direction")), threshold=r.get("threshold", r.get("threshold_share")),
                numerator=r.get("numerator", r.get("passed")), denominator=r.get("denominator", r.get("n", r.get("observed"))),
                margin=r.get("margin", r.get("margin_share")), frozen_status=mark,
                reproduction=r.get("reproduction", "component decision checked" if "pass_reproduced" in r else "see component checks"),
                retrospective_status=r.get("retrospective_status", "see component analysis"),
                independent_validation=r.get("independently_validated_status", r.get("independent_validation", "not assessed by this audit")),
                timing=r.get("timing"), affected_claim=r.get("affects", r.get("claim", r.get("block"))),
                source=r.get("source"), component_file=path, original_row=r)
    if data["predicate"] == "<" and isinstance(data["metric_value"], (int, float)):
        data["margin"] = data["threshold"] - data["metric_value"]
    return data


def main():
    rows = [normalize(row, p) for p in INPUTS for row in load(ROOT / p)]
    (ROOT / "GATE_LEDGER.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    with (ROOT / "GATE_LEDGER.tsv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=FIELDS[:-1], delimiter="\t", extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    checks = []
    for p in sorted(ROOT.glob("gate_audit/*/frozen_checks.json")):
        checks.extend(json.loads(p.read_text()))
    mismatches = [x for x in checks if not x["matches"]]
    with (ROOT / "DISCREPANCIES.json").open("w") as out:
        json.dump({"checks_passed": len(checks) - len(mismatches), "numeric_discrepancies": mismatches,
                   "specialist_check_files": ["pa67_audit/reproductions.json", "evidence_audit/verification.json",
                                              "paperb_audit/checks.tsv", "paperb_audit/synthesis_checks.tsv"],
                   "interpretive_discrepancies": [
                       "Option C opening action type separates all replay labels; within-menu AUROC does not control for action type.",
                       "PA67 separate forwards produce some impossible first-token mass sums.",
                       "PB-SC forecast adequacy is sensitive to joint eligibility."]}, out, indent=2)
        out.write("\n")
    print(f"{len(rows)} integrated rows. {len(checks)} local checks, {len(mismatches)} mismatches.")


if __name__ == "__main__":
    main()
