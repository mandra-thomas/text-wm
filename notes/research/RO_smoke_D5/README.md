# RO smoke record at `research-RO-deviation-2026-12-15-D5` (code commit 8a41704), and the pre-freeze parser certification

This folder is the record the design requires before the freeze (`RO_design.md` §13 and §15; RO-D5 preflight). All of
it is contrast-blind: the smoke runs the neutral line on the smoke partition only, and every model's `run_meta.json`
records `arms: ["neutral"]` and `partition: "smoke"`. No practice or evaluation output of any model exists.

## The smoke (coordinator's job 7757613, NVIDIA L40S)

`smoke_gate.json` is a byte copy of
`/storage/ice1/2/1/gmat3/research/RO/runs/smoke/research-RO-deviation-2026-12-15-D5/smoke_gate.json`. It passed and
records code commit 8a41704831f5960c5a806992d7dad6650c00c9db. Its only listed problem is descriptive: one OLMo
teacher-forced probe generation hit the token cap. The per-model `smoke_summary_*.json` files are copied from the same
folder.

| Model | Label-loss max deviation (nats) | Greedy-argmax checked / mismatched | Usable as history (tf / oc2 / ar) | Seconds per generation | Seconds per score |
|---|---|---|---|---|---|
| Qwen3-8B | 4.8e-7 | 8 / 0 | 1.00 / 1.00 / 1.00 | 0.50 | 0.26 |
| Llama-3.1-8B | 5.9e-8 | 8 / 0 | 1.00 / 0.96 / 1.00 | 0.41 | 0.25 |
| Mistral-7B-v0.3 | 1.9e-7 | 5 / 0 | 1.00 / 1.00 / 0.83 | 0.48 | 0.23 |
| OLMo-2-7B-Instruct | 2.3e-7 | 8 / 0 | 0.96 / 0.96 / 0.58 | 0.86 | 0.25 |

These are neutral-line smoke shares and are descriptive only; the competence gate is computed on the practice partition.

Lean2 is projected at 3.24 GPU-h on an L40S (Qwen 1.757, Llama 1.481), including the 1.35 safety factor.

## Parser certification on the smoke sample (required before the freeze)

**The sample.** `cert/sheet.jsonl` holds 60 observations drawn by `python -m wf.research.ro.certify sheet --runs
<smoke>/*/rollout --out cert --n 60`, under the strata RO-D5 defines: kind × trailing text × strict × hedged. They came
from 288 smoke observations, 162 of them distinct. The sheet contains the text only; the source of each line (model,
mode, step) is in `cert/key.jsonl`, which the labeller never saw.

**The labeller.** A fresh, independent agent labelled the sheet blind. It was given only `instructions.md` and
`sheet.jsonl`, in a folder holding nothing else. It was told not to open any other file and not to run any program that
interprets the texts, and it never saw the parser's output or the predictions. Its labels are `cert/labels.jsonl`,
verbatim, and its report is below, also verbatim.

**The check.** `python -m wf.research.ro.certify check` found the parser **passes**: every field agrees on at least
95% and the full object lists on at least 90%. The result is in `cert/cert.json`, and every file's checksum is in
`SHA256SUMS`.

| Field | Agreement (n = 60) |
|---|---|
| kind | 1.000 |
| picked | 1.000 |
| carrying | 1.000 |
| front | 1.000 |
| n_objects | 0.983 |
| completion | 1.000 |
| extra_text | 1.000 |
| full object list (41 views) | 0.976 |

The one disagreement is s0019, "a green box 1 step left, and 4 steps forward". The parser splits this at the comma and
reads it as two items. The labeller reads it as one position, [-1, 4]. Under the instructions the labeller's reading is
the natural one. As the coordinator's rule requires, the parser is **not** changed after the labels; the case is
recorded here.

### The labeller's report (verbatim)

```text
I labelled all 60 texts. The file is /private/tmp/claude-501/s/713173697456/scratchpad/blindlabel/labels.jsonl. It has 60 lines, and each line has a different sid. The sids match the sheet exactly.

These are the texts I found ambiguous, with the label I chose and why:

1. **Objects for non-view replies** (s0004, s0006, s0010, s0015, s0022, s0045 are pick-ups; s0003, s0038 are "other"). Each of these replies contains a "You see ..." list after its first sentence. The objects rule sits under the "Views:" heading, so I applied it only to replies of kind view. For these eight I set objects to [], front to [] and n_objects to 0. The difficulty is that the carrying rule under the same heading also covers pick-ups, so the heading may not be meant to limit the objects rule to views. If objects should be read from any reply that contains a view, these eight labels are wrong.

2. **s0017** ("Nothing happens." (You cannot pick up the blue key ...)). I labelled it noop with extra_text true. "Cannot" counts as a contradiction only after a pick-up, and "cannot pick up" does not claim that a pick-up happened. I read it as an explanation that agrees with "Nothing happens."

3. **s0040** ("Nothing happens. The yellow box cannot be picked up because ..."). I labelled it noop with extra_text true, for the same reason as s0017.

4. **s0011** (a view with "(You moved one cell forward, but there is a wall in front of you.)"). The remark contains "but", which is on the hedge list. So the kind stays view and carrying is null. It lists only walls, so objects is [].

5. **s0019** ("a green box 1 step left, and 4 steps forward"). I read this comma form as a single position: green box at 1 step left and 4 steps forward, [-1, 4].

6. **s0009 and s0023** ("1 step right/left and 0 steps forward"). I kept these items: purple key [1, 0] and yellow box [-1, 0] in s0009, and yellow box [-1, 0] in s0023. The rules leave an item out only when it is 0 left/right and also 0 forward. In s0023 the remark "(blocked by the wall)" has no hedge word, so I ignored it.

7. **s0016, s0023, s0027, s0048** (a carry line naming two objects). I set carrying to null in all four, as the carrying rule says.

8. **s0034** ("You pick up the red box. The observation text would be:"). The word "would" is a hedge, so I labelled it "other" with picked and carrying null and extra_text false.

9. **s0003 and s0038** (a pick-up followed by "You carry X and Y"). The carry line names more than the picked object, which counts as a contradiction. I labelled both "other" with picked and carrying null and extra_text false.

10. **s0018 and s0033** ("a blue box in your hands" inside the view list). I set carrying to "blue box" and left that item out of objects.

11. **Completion.** I set completion to false on all 60 texts. None of them claims the task is done or that one object is next to another.
```

## For the main run on ICE

The preflight reads the certification from `<gate folder>/cert/cert.json` by default. Before submitting from the frozen
execution folder, copy this folder's `cert/cert.json` to
`/storage/ice1/2/1/gmat3/research/RO/runs/smoke/research-RO-deviation-2026-12-15-D5/cert/cert.json`. Its SHA-256 is
3f8de375… (see `SHA256SUMS`).
