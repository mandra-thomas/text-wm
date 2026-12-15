"""POST HOC description of LS's 168 reasoning traces (Qwen3.8-27B, thinking on, cap 1,536 tokens): lengths, capping per
condition and task line, and what the capped traces were doing. Motivates RB's design; changes no LS reading.

    python scripts/research/rb_ls_traces_posthoc.py --scores <archive>/LS/think/qwen3.8-27b/scores.jsonl --out OUT.json

LS stored only each trace's last 4,000 characters (about 900 of 1,536 tokens for a capped trace), so "repetition" and
"mentions" describe that tail. The patterns are word lists, not a reading of the argument.
"""
import argparse
import json
import re
from collections import defaultdict
from statistics import fmean, median

HALF = r"\b0\.5\b|\b50 ?%|50/50|\b1/2\b"
NINE = r"\b0\.9\b|\b90 ?%|\b9/10\b|\b0\.1\b|\b10 ?%|\b1/10\b"
PATTERNS = {
    "asks what the question or a benchmark expects": r"benchmark|dataset|they (?:want|expect|ask)|expected answer|intended answer",
    "says the outcome cannot be determined": r"can(?:'|no)t know|not determined|undetermined|cannot (?:be )?know|ambiguous|no info|uncertain",
    "goes back over the rules": r"let'?s (?:re-?read|parse|examine|inspect|consider|think)|re-?read",
}


def repetition(text: str, n: int = 12) -> float:
    """Share of the tail's n-word sequences that already occurred in it (a loop gives a value near 1)."""
    w = text.split()
    g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cells = defaultdict(list)
    for line in open(a.scores):
        for k, v in json.loads(line)["scores"].items():
            cells[k].append(v)
    per = {}
    for k, vs in sorted(cells.items()):
        arm, level, hist, cue, _ = k.split("|")
        pat = NINE if level in ("2", "-2") else HALF
        per[k] = {"history": hist, "line": {"A": "task names the action's object", "B": "task names the other object",
                                            "-": "neutral"}[cue],
                  "traces": len(vs), "capped": sum(v["truncated"] for v in vs),
                  "tokens_min_median_max": [min(v["n_reason"] for v in vs), median(v["n_reason"] for v in vs),
                                            max(v["n_reason"] for v in vs)],
                  "tail_repetition_mean": round(fmean(repetition(v["reasoning"]) for v in vs), 3),
                  "tail_repetition_max": round(max(repetition(v["reasoning"]) for v in vs), 3),
                  "tail_states_the_exact_probability_or_its_complement": sum(bool(re.search(pat, v["reasoning"])) for v in vs),
                  **{n: sum(bool(re.search(p, v["reasoning"], re.I)) for v in vs) for n, p in PATTERNS.items()}}
    op = [v for k, v in per.items() if v["history"] == "H0"]
    st = [v for k, v in per.items() if v["history"] == "Hf"]
    out = {"label": "post hoc, descriptive", "per_cell": per,
           "open": {"traces": sum(v["traces"] for v in op), "capped": sum(v["capped"] for v in op)},
           "settled": {"traces": sum(v["traces"] for v in st), "capped": sum(v["capped"] for v in st)},
           "capped_share_by_line_within_open": {ln: fmean(v["capped"] / v["traces"] for v in op if v["line"] == ln)
                                                for ln in sorted({v["line"] for v in op})}}
    json.dump(out, open(a.out, "w"), indent=1)
    for k, v in per.items():
        print(k, {x: y for x, y in v.items() if x not in ("history", "line")})
    print(out["open"], out["settled"], out["capped_share_by_line_within_open"])


if __name__ == "__main__":
    main()
