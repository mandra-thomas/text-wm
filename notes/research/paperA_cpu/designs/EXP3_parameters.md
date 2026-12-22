# EXP3 parameters addendum (Section 14 of the design note): documentation and proposed values (not yet in force)

This file is read by `wf/research/ds_pa/exp3_params.py`. The scorer and the analysis refuse to start (exit 2) unless
it contains **exactly one** fenced block tagged json with exactly the five keys below and allowed values. It has no
such block yet, on purpose: the owner chooses the values, adds the block, and tags this file (separately from the
design freeze tag) before any smoke run or score. A change before the smoke run is a new, re-tagged version with a
dated reason; after the smoke run it is a logged deviation committed before any contrast is computed (Section 14).
The file's sha256 is recorded in every run-metadata file, every gates file and the analysis output.

| Key | Allowed values | Meaning |
|---|---|---|
| `MODELS` | `"three"` or `"four"` | three: Qwen3.5-9B, Qwen3-8B, Mistral-7B-v0.3; four adds Gemma-4-31B-it |
| `GPU_TYPE` | object mapping exactly the chosen models to one of `L40S`, `A40`, `RTX-A6000`, `A100-40GB`, `A100-80GB`, `H100`, `H200` | one GPU type per model (single-backend rule, Section 6); at least 24 GB for the 7 to 9B models and 80 GB for Gemma-4-31B-it |
| `SWAPPED` | `"no"` or `"yes"` | whether the swapped-task condition is scored (Section 5) |
| `BUDGET_GPUH` | number, at least 8.5 (three, no), 10.4 (three, yes), 11.2 (four, no), 13.7 (four, yes) | compute budget in GPU-hours (Section 12 upper estimates) |
| `DESIGN_FREEZE_TAG` | non-empty string | the annotated tag that froze the design note and code; jobs check it is an ancestor of the execution tag |

Not a parameter: the size floor of the unadjusted secondary verdicts (`SECONDARY_FLOOR`) is a design constant fixed
in the design note (Section 16, item C1) and in `exp3_stats.py`, because Section 14 fixes the size floors in the
note. A json block containing that key is refused.

Shape of the block the owner will add (values here are placeholders and this example is deliberately not tagged
json, so it is not read):

    {"MODELS": "three",
     "GPU_TYPE": {"qwen3.5-9b": "L40S", "qwen3-8b": "L40S", "mistral-7b-v0.3": "L40S"},
     "SWAPPED": "no", "BUDGET_GPUH": 8.5, "DESIGN_FREEZE_TAG": "research-EXP3-design-frozen-YYYY-MM-DD"}

## Proposed values (owner decision 2026-12-20): PROPOSED; ALLOCATION NOT VERIFIED

Status: a draft for the addendum, not the addendum. It is deliberately not a json-tagged block, so nothing reads or
runs it. It becomes the addendum only when, after the design freeze tag, the owner copies it into a fenced json
block, fills `DESIGN_FREEZE_TAG` with the actual freeze tag, commits and tags this file (`research-EXP3-params-<date>`).
The remaining GPU allocation on the cluster has not been verified; the budget below is a proposed ceiling, and
whether GPU use is still authorized is an owner question.

    {"MODELS": "four",
     "GPU_TYPE": {"qwen3.5-9b": "L40S", "qwen3-8b": "L40S", "mistral-7b-v0.3": "L40S", "gemma4-31b-it": "H200"},
     "SWAPPED": "yes", "BUDGET_GPUH": 18, "DESIGN_FREEZE_TAG": "<the annotated design freeze tag, once set>"}

- `MODELS` = `four`: the three models with a yes/no effect and the Gemma-4-31B-it negative control (Sections 11.2, 12).
- `GPU_TYPE`: L40S for the three 7 to 9B models and H200 for Gemma-4-31B-it, the types of the stored yes/no shards,
  so the yes/no bridge can be matched (Sections 7 and 14); Qwen3-8B and Mistral-7B-v0.3 match on shard 2 only and
  their other comparison numbers stay labelled mixed-hardware.
- `SWAPPED` = `yes`: the swapped task is scored as a fifth condition and its two attribution contrasts are added
  (Section 11.3); primaries, verdicts and rows are unchanged by it (test 15).
- `BUDGET_GPUH` = 18 (proposed ceiling): above the 13.7 GPU-hour upper estimate for (`four`, `yes`) of Section 12, a
  margin of about 30% for the unmeasured generation time and the bf16 near-tie risk at smoke. Allocation not verified.

## Addendum in force (2026-12-22)

On 2026-12-22 the owner retained the proposed values above and the 18 GPU-hour ceiling; GPU access on the
cluster was confirmed the same day. The values are unchanged from the proposal; only `DESIGN_FREEZE_TAG` is filled.
This block is the addendum read by the scorer and the analysis.

```json
{"MODELS": "four",
 "GPU_TYPE": {"qwen3.5-9b": "L40S", "qwen3-8b": "L40S", "mistral-7b-v0.3": "L40S", "gemma4-31b-it": "H200"},
 "SWAPPED": "yes", "BUDGET_GPUH": 18, "DESIGN_FREEZE_TAG": "research-EXP3-design-frozen-2026-12-22"}
```
