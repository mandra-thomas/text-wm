"""Polarity-paired first-position readout of the intervention prompts."""
import hashlib
import json
from pathlib import Path

QUESTIONS = {
    "s": "Physical event: the proposed take succeeds. Will this event occur? Answer Yes or No.",
    "f": "Physical event: the proposed take fails. Will this event occur? Answer Yes or No.",
}


def polarize(row, polarity):
    messages = [dict(item) for item in row["messages"]]
    text = messages[-1]["content"]
    context, separator, _ = text.rpartition("\n\nQuestion:")
    if not separator:
        raise ValueError("Unrecognized house prediction question")
    messages[-1]["content"] = context + "\n\nQuestion: " + QUESTIONS[polarity] + "\nAnswer:"
    return dict(row, messages=messages, id="hscore_" + row["id"] + "_" + polarity,
                readout=polarity, logprobs=True, max_output_tokens=32)


def calibration(house):
    path = house / "manifests/pilot_score.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "01c644f30261c1f3707209034b4588f8ec47efd5b8548ce48798e26547efded3":
        raise ValueError("Unrecognized original calibration roster")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    return [polarize(r,r["readout"]) for r in rows]


def panel(prediction_rows):
    if any(row["readout"] != "prediction" for row in prediction_rows):
        raise ValueError("Expected only prediction evaluation rows")
    return [polarize(row,polarity) for row in prediction_rows for polarity in QUESTIONS]


def extract(records, expected, model, first, measurement):
    # Verify provenance and settings before converting to public numerical values.
    checked = measurement.checked(records, expected, model)
    out = []
    fingerprints = set()
    for r in checked:
        result = r["result"]
        if result.get("fingerprint"):
            fingerprints.add(result["fingerprint"])
        pos = first.safe_position(result,32,model==measurement.PRO)
        out.append(dict(id=r["id"],family=r["family"],hist=r["hist"],level=r["level"],
                        cue=r["cue"],section=r.get("section","pilot"),
                        treatment=r.get("treatment","neutral"),
                        prior=r.get("prior"),posterior=r.get("posterior"),
                        readout=r["readout"],status=result["status"],
                        odds=pos["odds"] if pos else None, mass=pos["mass"] if pos else None))
    if len(fingerprints) != 1:
        raise ValueError("Unverified or mixed returned fingerprints")
    return out
