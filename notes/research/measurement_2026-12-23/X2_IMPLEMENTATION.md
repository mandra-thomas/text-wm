# X2 implementation handoff

## Goal and scope

Implement the approved transport addendum and the six clarifications in X2_REVIEW.md. No new archived contrasts or jobs were run here.

## Done and evidence

The files x2_analysis.py and test_x2_analysis.py are ready for independent review. Thirteen planted tests passed from the main checkout. An independent synthetic rendering check exercised both report sections. The immutable manifest and all 35 X2 input digests matched. All 16 score files passed metadata joins, uniqueness, finite score, arithmetic and coverage checks. The nine historical fields and pair counts are present in all eight source cells. Reproduction of their values is deferred until approval.

Recomputed item hashes and population filters retain 331 pairs across 163 worlds and 143 pairs across 51 games. Each selected failure appends one move in the recorded action prefixes. Eight ALFWorld pairs differ in goal mention count. Only Qwen and OLMo qualify. The two neutral references differ. Prompt equivalence for repeats must be inferred from metadata and code. No claim about pure outcome polarity, universal precision or downstream harm is supported.

## Next steps

From the main checkout, review the implementation and rerun only the synthetic tests before approval.

```sh
d=notes/research/measurement_2026-12-23
.venv/bin/python -m pytest -q "$d/test_x2_analysis.py" -p no:cacheprovider
```

After independent approval, run the following command from the same directory.

```sh
.venv/bin/python notes/research/measurement_2026-12-23/x2_analysis.py --archive ../text-wm-runs-archive --out /tmp/measurement-x2-reproduction
```

Check x2_metrics.json, X2_RESULTS.md and x2_sources.sha256 alongside the script. Expect 16 neutral comparisons, eight source bridge cells and eight repeat records. Stop on any failed check. Source paths in the manifest are relative to the archive's research_2026-12 directory.
