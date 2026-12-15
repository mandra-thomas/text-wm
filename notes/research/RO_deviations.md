# RO deviation log

Every change after the smoke tag `research-RO-smoke-2026-12-15` (commit aad1438). Each was written after the smoke
ran and before any practice or evaluation output of any model existed. The smoke is contrast-blind: it covers the
neutral line and the smoke partition only, so no goal contrast has been rendered, scored or read. No frozen tolerance
or threshold is relaxed.

## What the smoke showed (job 7755325, NVIDIA L40S, 7 min 59 s; readout job 7755326)

The gate did not pass. The cause was the scoring self-check, which failed for all four anchors. The maximum deviation
between the batched pair score and each candidate scored alone was:

| Model | Max deviation (nats) |
|---|---|
| Qwen3-8B | 0.50 |
| Llama-3.1-8B | 0.075 |
| Mistral-7B-v0.3 | 0.19 |
| OLMo-2-7B-Instruct | 0.12 |

Three other observations were descriptive, not gate checks:
- Batched and single greedy generation agreed on 6 of 8 probe prompts for Qwen, Llama and Mistral, and on 7 of 8 for
  OLMo.
- Under the parser of that commit, the share of generations usable as history was low for Mistral (0.13 to 0.67 by
  mode) and OLMo (0.38 to 0.67).
- One OLMo probe generation reached the 160-token cap.

Measured cost on the L40S:
- 0.42 to 0.86 seconds per generation at batch 24;
- 0.20 seconds per two-candidate score;
- about 10,000 prompt tokens per eight-step rollout.

The readout job "failed" only because it exits non-zero when the gate fails. It wrote the gate file correctly. The GPU
job ran on partition coc-gpu, although `-p ice-gpu` was requested; ICE routed it.

## RO-D1: lenient parser forms (`wf/research/ro/parse_babyai.py`)

The neutral smoke outputs contained forms the parser of aad1438 could not read, although each makes a definite claim:
- "Nothing happens." followed by an explanation sentence (Mistral);
- "You pick up the X." followed by a view (OLMo);
- "You turn right and see ..." (OLMo);
- offsets in the other order ("2 steps forward and 2 steps left");
- "1 steps", "0 steps" and negative counts (Qwen);
- parenthetical remarks;
- "a X in your hands";
- "You carry nothing."

The parser now classifies a reply by its first sentence and reads these item forms. "strict" still means exactly the
renderer's text. On the smoke's outputs, the share of generations usable as history becomes:

| Model | Teacher-forced | Oracle-corrected | Autoregressive |
|---|---|---|---|
| Qwen3-8B | 1.00 | 1.00 | 1.00 |
| Llama-3.1-8B | 1.00 | 0.96 | 1.00 |
| Mistral-7B-v0.3 | 1.00 | 1.00 | 0.96 |
| OLMo-2-7B-Instruct | 0.96 | 1.00 | 0.67 |

These are neutral-line, smoke-partition shares, descriptive only. Gate thresholds are unchanged. The parser
certification on an arm-blind labelled sample (design §5.3) still decides whether P3 and the parsed secondaries can be
read; this change is what the pre-freeze smoke labelling step was for. Every reference step still parses strictly and
exactly (test).

## RO-D2: each candidate scored alone, unpadded (`wf/research/ro/lm.py`)

**Diagnosis.** The scoring self-check compared two paths:
- the production path: both candidates in one forward pass of batch 2, right-padded, with an attention mask and
  `logits_to_keep`;
- the check path: each candidate alone, with full logits.

In float32 on the CPU (SmolLM2-135M) the two agree to $10^{-5}$ nats, so the index arithmetic is correct. In bf16 on
the GPU they differ by 0.07 to 0.50 nats. The batch shape, the padding mask and the attention kernel it selects change
the bf16 rounding. That makes a candidate's score depend on the length of the *other* candidate, which is an unwanted
dependence, not merely noise to tolerate.

A bf16 repeat of the CPU comparison was started but stopped unfinished, because bf16 is impractically slow on this
laptop's CPU. The bf16 attribution therefore rests on the GPU numbers above together with the float32 agreement; it was
not reproduced on the CPU.

**Fix.** Production now scores each candidate in its own unpadded single-sequence pass with full logits, the convention
of `wf.scoring.logodds` that every earlier study used. The self-check keeps its 0.05-nat tolerance. Because both paths
are now the same single-sequence computation, the check now tests reproducibility (the same prompt must give the same
score). It no longer tests a separate batched path, since that path no longer exists. Cost is unchanged to first order:
two single passes against one batch-of-two pass.

## RO-D3: the smoke readout exits 0 once it has written the gate file (`wf/research/ro/smoke.py`)

The gate file carries pass or fail. The job now fails only if the readout itself fails.

## RO-D4: plan "lean2" (`wf/research/ro/config.py`)

The plan is the first two anchors in roster order (Qwen3-8B and Llama-3.1-8B), 150 evaluation trajectories, and the
neutral line teacher-forced only. The models are chosen by a fixed rule, not by any result. It was added because the
measured costs put every earlier plan above the remaining budget. Cost at the smoke's measured L40S rates, with the
design's 1.35 safety factor, is 1.68 GPU-h for Qwen and 1.44 GPU-h for Llama, 3.1 GPU-h together. An H100 is assumed,
not measured, to be about twice as fast, which would give about 1.6 GPU-h together. Power at n = 150 for P1, P2 and P2h
(Holm's strictest step, then alpha): 0.49 and 0.69 at $d_z = 0.20$; 0.72 and 0.87 at $d_z = 0.25$. The chance of
reading "no difference" under no effect is 0.59.

## Not changed, for the owner: batch composition in generation

Greedy generation in bf16 also depends on batch composition: batched and single generation agreed on 6 or 7 of 8 probe
prompts. This was always a descriptive check with no tolerance. It adds noise to autoregressive histories that is
symmetric across goal lines, and the design already states this (§12).

Making generation batch-invariant would mean generating one prompt at a time, roughly 4 to 8 times the generation
cost. I do not propose it under the present budget. If the owner wants rollouts reproducible to the token, the option
is to set the generation batch to 1, with costs scaled accordingly. That would be a pre-data deviation, and it is not
applied.

## Smoke at the first deviation tag (2026-12-15)

The smoke at `research-RO-deviation-2026-12-15-D1` (44a40b2) ran as job 7756430 on an L40S in 486 s, and its gate
passed:
- the self-check deviation was 0.0 for all four anchors;
- "readable" was 1.0 in every mode;
- the share of generations usable as history was about 0.96 to 1.0, except OLMo autoregressive at 0.67;
- lean2 was measured at 3.14 GPU-h.

The coordinator's record is
`/storage/ice1/2/1/gmat3/research/RO/runs/smoke/research-RO-deviation-2026-12-15-D1/smoke_gate.json`.

An independent review of RO-D1 to RO-D4 (`review_RO_deviations_2026-12-15.md`, saved verbatim) found the code changes
mostly sound but judged a main run at that tag "not ready". RO-D5 answers it. No practice or evaluation output of any
model exists, and none was produced for this deviation.

## RO-D5: answers to the review of the deviations (2026-12-15)

**B1 (pre-main steps not enforced).** New `wf/research/ro/preflight.py`. A main run starts only if all of these hold:
- the checkout is exactly at a `research-RO-design-frozen-*` tag, with a clean tree that includes untracked files;
- the given smoke gate passed and records one code commit (the smoke readout now writes `commit`);
- that commit is an ancestor of the frozen commit, and everything changed since then lies under `notes/` (any code
  change needs a new smoke);
- the smoke's parser certification (`<gate folder>/cert/cert.json`) passed.

How each runner applies this:
- `pace/RO_local.sh main` requires `RO_SMOKE_GATE` and runs the preflight.
- `pace/RO_submit.sh` picks only a gate that passes the preflight for its own checkout (the cost table still reads the
  newest passed gate of any commit).
- The clone used for a main run must hold history back to the smoke commit, so it cannot be a `--depth 1` clone.

The D1 smoke's gate predates the `commit` field and its code differs, so it cannot open a main run. The next smoke
must be run at the RO-D5 tag.

**M1 (the self-check became vacuous).** Two hard smoke checks that read the real scoring path differently:
- **Label-loss identity:** the candidate log-probability through Hugging Face's own label-shifted loss must agree within
  $10^{-3}$ nats.
- **Greedy argmax:** at up to 8 smoke critical steps, the model's own greedy reply is generated one prompt at a time, so
  batch composition cannot flip a near tie. Where that reply begins with a candidate, every candidate token must be the
  argmax of its scoring row. There is no tolerance, and at least one step must be checked.

The reproducibility self-check stays and is described as what it now is. A CPU test runs both checks on
SmolLM2-135M-Instruct when it is in the local cache. Mistral's joint text-plus-candidate tokenization differs from
tokenizing the candidate alone. This is legitimate, because the template renders replies after "[/INST] ". No
"joint equals concatenation" check is added. `HFLM` gained `dtype` and `require_gpu` arguments for the CPU test only;
jobs use the defaults.

**M2 (certification instructions did not match the parser).**
- The labelling instructions are rewritten: the first-sentence rule, the hedge and contradiction rule, the accepted
  item forms and the unreadable ones, and how to label each.
- A field `extra_text` is labelled and certified (it is added to `CERT["fields"]`).
- The sheet is stratified by kind × trailing text × strict × hedged, so rare lenient forms are drawn.

**M3 (hedged or retracted replies read as definite).** The trailing-text rule is now:
- **Pick-up or drop replies** become "other" (hedged), with no claim kept, when the text after the first sentence
  hedges ("actually", "would", "if", "maybe", …) or contradicts it ("nothing happens", "cannot", "is not", or a carried
  line naming anything but the picked object).
- **"Nothing happens." replies** become "other" in the same way, but the contradicting forms are different: a
  following pick-up, carry, drop, move or turn.
- **Views:** a parenthetical that hedges or claims a carry or pick-up counts as an unread item, and the view then
  states no carried object.
- **"You pick up the X and …"** is now a pick-up with trailing text, so a goal-shaped compound reply still counts as an
  acquisition claim.

Step records now store `extra_text` and `hedged`. The parsed secondaries add a pre-specified P3 sensitivity reading
that counts only replies with no trailing text and no hedge. They also add P3 events by form (strict, lenient, with
trailing text) under each line, and hedged-reply rates by line and mode.

**Minor findings.**
- **m1:** D1 enters P1, P2 and P2h only through the gate (which models are read). Histories are the raw first line,
  not the parse. With D1, a reply such as "You pick up the red box. The observation text would be:" counted as usable;
  under D5 it does not.
- **m2:** Forms accepted by anticipation and never seen in the smoke: hold/holding/held/carried, into your hands,
  ahead/behind/back/backwards/forwards, and move/step forward or look around and see. The quoted "Nothing happens."
  was seen twice. "-2 steps left" is now unreadable.
- **m3:** A two-object carried line is an unread item in a view and a contradiction after a pick-up.
- **m4:** Scores rest on bf16 logits; Qwen's stored L values are multiples of 0.25. This rounding, about one or two
  bf16 ulps at logits of magnitude 32 to 128, is a known noise floor that differs across GPU classes. It is small
  against the spread of L.
- **m5:** Lean2 picks the first two anchors in roster order. This rule predates the smoke, and no goal line was
  rendered, so the choice cannot depend on the contrast. It was adopted after the smoke, and it coincides with the two
  models best formed under the old parser. It is not the cheapest pair: Mistral's lean cost of 2.09 GPU-h at n = 200
  is below Qwen's 2.17. P3 power at n = 150 is 0.54 and 0.76 at a 5% base rate plus 5 points (Holm's strictest step,
  then alpha), and 0.35 and 0.56 at a 10% base rate. "No difference" for P3 is nearly unattainable (0.24 at a 5% base
  rate). Under no effect, P1, P2 and P2h read "not determined" about 41% of the time. Because n_eval = 150 =
  MIN_PREFIX, a lean2 run cut short is not assessable. The hashed predictions were written for four anchors at
  n ≥ 200, so their calibration under lean2 is not comparable like for like.
- **m6:** `RO_local.sh` now asserts torch 2.14.1+cu126 as well. A model stopped by the time guard no longer ends the
  loop.
- **m7:** The smoke's per-score cost now counts each extra check as one pair unit.
- **m8:** No change.

**After the confirming review** (`review_RO_D5_confirming_2026-12-15.md`, saved verbatim, verdict: ready for a smoke
at a new deviation tag once its issue 1 is fixed). The review raised four issues, all now fixed:
1. A reply made "other" by the hedge rule now has `extra_text` false, matching the labelling instructions; a test checks
   this.
2. The smoke's per-score time is measured before the greedy-argmax block.
3. The preflight now:
   - compares files with `--no-renames`, so a code file moved under `notes/` is caught;
   - refuses a synthetic (mock) smoke gate;
   - with `--plan`, which both runners pass, refuses a gate that does not cover the plan's models.
4. After a pick-up, a carried line that agrees ("You now hold the red ball in your hand.", "You carry the red ball
   with you.") keeps the pick-up. The instructions now list "or not", "unclear" and the comma continuation.

The design note's §8.4 now gives lean2's power, and §9.1 describes the current scoring checks.
