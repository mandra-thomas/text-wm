"""F3 (post hoc, descriptive): how each model answers each state question under the neutral line, by wording.
Counts of "Yes" (log p(Yes) > log p(No)); no task-line effect is computed.

    python scripts/research/f3_answer_counts.py F3_ROOT > notes/research/F3_answer_counts.json
"""
import json
import sys
from pathlib import Path

out = {}
for env in ("textworld", "alfworld"):
    for arm in ("qwen_block", "qwen_plain", "olmo"):
        y, kind = {}, {}
        for line in (Path(sys.argv[1]) / "runs" / env / arm / "scores.jsonl").open():
            r = json.loads(line)
            if r["line"] == "absent":
                y[(r["id"], r["probe"], r["pol"])], kind[r["id"]] = r["L"], r["item_set"]
        for probe in ("succ", "loc", "here", "in", "foil"):
            for k, name in (("mfail", "failures"), ("twin", "twins")):
                pairs = [(y[(i, probe, "pos")], y[(i, probe, "neg")]) for i in sorted(kind)
                         if kind[i] == k and (i, probe, "pos") in y]
                if pairs:
                    out.setdefault(f"{arm}|{env}", {}).setdefault(probe, {})[name] = {
                        "n": len(pairs), "yes_positive": sum(p > 0 for p, _ in pairs),
                        "yes_reversed": sum(q > 0 for _, q in pairs),
                        "holds_when_averaged": sum(p > q for p, q in pairs)}
print(json.dumps(out, indent=1))
