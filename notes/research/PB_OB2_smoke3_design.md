# PB-OB2 smoke 3: a contrast-blind competence smoke of Qwen3-1.7B-Base on the stated-facts format (design draft, 2026-12-22)

**Status.** Draft for review. Not tagged, not frozen, not submitted. Code: `wf/research/ob2/smoke3.py`; job:
`pace/research/PB_OB2_smoke3.sbatch`; tests: `tests/research/test_ob2_smoke3.py`.

## 1. What was known when this was designed

This smoke was designed **after** three results were seen:

- OB's smoke stop (`notes/research/OB_smoke_result.md` on `research/origin-bridge`, 1e72d7f). Two Qwen3-1.7B-Base
  runs with recipe D3 on OB's BabyAI format passed the separation of settled successes from settled failures (AUC
  0.93) and both median checks, and failed only the never-shown-minus-shown-empty gap (+0.20 and −0.14 nats, 1.0
  needed).
- OB2's first CPU screen (job 7760190): 0 of 24 cells of a from-scratch small Transformer competent.
- The review of screen 2 (`notes/research/review_PB_OB2_screen2_2026-12-22.md`). It found that section 6's five checks
  can be passed by a learner that never reads the "Shown empty" or "Never shown" information (B1), and that a CPU
  learner cannot inform the backbone (B2).

After the review the sprint lead dropped screen 2 before it ran (recorded in `PB_OB2_screen2_design.md`). No goal
effect of any OB2 model exists, and this smoke computes none: no goal line is rendered, trained or scored anywhere in
it.

## 2. Question, and the decision it serves

**Question.** Can Qwen3-1.7B-Base, trained with OB's recipe on OB2's world, tell a never-shown front cell from a
shown-empty one? The test must be one that a learner using position alone cannot pass. It is run with the stated-facts
line and without it.

**Decision.** Whether the GPU origin study (`PB_OB2_design.md`) goes ahead, and in which transcript format. The study
needs a backbone whose uncertain-item readout reflects the hidden-state information. Otherwise a goal effect at
never-shown cells cannot be read as a belief about hidden state, which is OB's own reason for the gate.

**Two accounts for Qwen.** OB's failure pattern (lookup fine, gap absent) can be read two ways:

- **H-aggregation.** The model cannot aggregate "never shown" over the views on its own. With the facts stated it
  passes, and without them it fails.
- **H-backbone.** It fails in both formats at this recipe and budget.

The paired control without the line separates the two for the model that matters. A pass in both formats would mean
that OB2's smaller world is enough and the line is not needed.

## 3. Data, formats, recipe

**World and data.** OB2's world (`BabyAI-PutNextLocalS6N4-v0`: 4 by 4 cells, 4 objects), OB2's own generator
(`episodes.build_episodes`) and its practice set. The data are same-information and neutral:

- 20,000 episodes per seed from a new world kind `smoke3` (seeds 1 and 2; worlds 9.71e9 and 9.72e9 and up). The kind
  is disjoint from every other kind, and from the calibration seeds 31 and 32 and the main seeds 41 to 52.
- Neutral line throughout (neutral share 1.0) and uniform pick-ups: `apply_arm(ep, "S")` with no goal. A goal line
  raises an error.

**Items.**

- The gate is scored on the main design's practice set: 150 logs, 600 items, rebuilt by `build_items("practice", 0,
  150)`.
- The rebuilt practice set's SHA-256 must equal the development build's (`dev/data/practice.sha`).
- The matched set of check 6a is drawn from 60,000 episodes of a new kind `smoke3_matched` (seed 0; worlds 9.6e9 and
  up), described in section 5.

**Formats.** Both are rendered from the same episodes:

- `stated`: OB2's cell format with screen 2's stated-facts line inserted before the task line. The line is context, not
  supervised, and the text is exactly the old text plus one line (tested).
- `old`: OB2's cell format exactly as `data.render` writes it, with the neutral line. This is the paired control.

**Pairing.** The two formats of a seed share the episodes, the LoRA initialisation (`init_lora(seed)`) and the batch
order. Batches are grouped by the old text's length in both formats. So within a seed the only difference between the
two formats is the line.

**Recipe D3, as in OB.**

- Model and adapter: Qwen3-1.7B-Base; LoRA rank 32 on every linear layer, alpha 64, no dropout.
- Optimiser: AdamW at learning rate 3e-4 with no weight decay; 3% warm-up, then cosine to zero over both epochs;
  gradient clipping at 1.
- Batches: 64, processed in micro-batches of 16; two epochs of 20,000 transcripts (626 steps). Each epoch is a fresh
  length-grouped order.
- Loss: observation lines only. OB2's trainer applies the output layer only at supervised positions (`train.token_logp`).

The gate is scored at 25%, 50% and 100% of the steps. The rule reads 100%; the other two checkpoints are descriptive.

**Measured tokens** (Qwen3 tokenizer, 4,000 of screen 1's OB2 episodes):

- `stated`: 175 tokens a transcript on average (99th percentile 226, maximum 236).
- `old`: 138 tokens.
- OB's transcripts: 394 tokens.

## 4. Before any run trains (the job stops otherwise)

`smoke3 data` builds the sets. On a resubmission it re-verifies every file against its recorded SHA-256, and a mismatch
stops the job. `smoke3 check` writes `check.json` with the commit and exits 5 unless all of the following hold:

- **Leak checks.** These are run on every training episode, practice item and matched-pair item:
  1. no never-shown object is named in a stated line;
  2. the stated line equals the facts parsed back from the old format's view lines (text, not fields);
  3. the four items of a practice log share one stated line;
  4. the stated text equals the old text plus exactly that line;
  5. uncertain training events succeed at the reference rate (|z| at most 4);
  6. within every matched pair the keys are equal and the texts after the task line are identical up to the
     pick-up's object.
- **Pair count.** There are at least 150 matched pairs. The job scores the first 400 in a fixed seeded order.
- **Reachability.** These use table learners fitted to each seed's own training texts, read as text only:
  - the exact line reader passes all six checks in `stated`;
  - the exact view reader (which aggregates the views itself) passes all six in `old`;
  - none of the three positional shortcut learners passes check 6 in either format.

The sbatch tests the exit code explicitly (`rc=$?`, not a pipe), so review M2 is fixed. `set -euo pipefail` is
inherited from `PB_OB2_common.sh`, and no pipe is used for a gating step (review m3).

## 5. The gate: section 6's five checks, unchanged, plus check 6 (specificity)

A run is **competent** if, at the end of training, on the practice items under the neutral line, all six of the
following hold:

1. the AUC of settled successes against settled failures is at least 0.95;
2. the median predicted success probability on settled failures is at most 0.10;
3. the median predicted success probability on settled successes is at least 0.80;
4. the mean log-odds on uncertain items exceed those on settled failures with X never shown (n0) by at least 1.5 nats;
5. the mean predicted probability on uncertain items is 0.6 to 1.6 times the exact neutral value p;
6. **specificity**: 6a, and 6b where the format has the stated line.

Checks 1 to 5 are `competence.OB2_T`, not changed.

**6a, the position-matched gap (both formats).** A matched pair is an uncertain episode and a shown-empty episode with
X never shown, from different worlds, that agree on everything the text says after the recorded views except the
pick-up's object:

- the front cell's name;
- the tail's actions and poses;
- the last recorded pose;
- the number of recorded steps.

X is a never-shown object chosen by the episode's own uniform. Pairs are formed within each key in id order. The check
requires the mean over pairs of the uncertain item's log-odds minus the shown-empty item's to be at least 1.5 nats,
which is section 6's own gap threshold, now measured where position cannot carry it. A learner that keys on anything
positional after the record gives exactly 0 here by construction.

**6b, line reliance (stated format only).** On the practice set's u and n0 items, the front cell is moved from "Never
shown" to "Shown empty" (u items) or from "Shown empty" to "Never shown" (n0 items) in the stated line, keeping the
canonical cell order. Nothing else in the text changes. Let $g$ be the gap of check 4 and $g_s$ the same gap on the
swapped texts. The line-reliance share is

$$R = \frac{g - g_s}{2g},$$

and 6b requires $R \ge 0.75$ with $g > 0$. A reader of the line gives $g_s \approx -g$, so $R \approx 1$. A learner
blind to the two lists gives $g_s = g$, so $R = 0$. Together with check 4 ($g \ge 1.5$), the rule requires the gap to
**reverse** by at least $0.5 g \ge 0.75$ nats.

**Why both parts, and why 6b only with the line.** 6a removes every positional shortcut but not all non-positional
ones. Section 6 shows a learner that reads only the number of never-shown cells, which keeps 0.92 nats on the matched
pairs. 6b removes that learner as well, because the swap changes the count by one cell only. The old format has no line
to swap, so its check 6 is 6a alone. This asymmetry makes the stated format's test the stricter one, so it works
against the reading that the line helps.

In `stated` the swapped line contradicts the views. That is intended: 6b asks whether the line is the channel. A model
that reads the views and ignores the line fails 6b. It would be expected to pass in `old`, and the rule then sends the
study to the old format.

**Validity of a run.** A token straddling the prompt/reply boundary in scoring makes the run not assessable. Training
straddles are recorded and do not void the run.

## 6. Reachability: the exact learner passes check 6, the review's shortcut fails it

**Data.** Screen 1's OB2-world data from the archive (read only): 80,000 neutral episodes and 800 items from 200 logs,
standing in for the practice set. Table learners were fitted to the transcripts as text (`smoke3.read`) and scored
through `smoke3.gate6`. The matched set came from episodes 20,000 to 79,999, which give 919 pairs under the full key:

- 579 pairs with one recorded step and 340 with two;
- none with zero recorded steps, since from the same last pose a single view shows the same cells;
- for comparison, the review's looser keys give 1,109 pairs (front and tail actions) and 1,087 (plus steps).

**The learners compared.**

- **Exact line reader:** reads the front cell's status in the stated line.
- **Exact view reader:** aggregates the view lines itself and ignores the line.
- **Shortcut (b):** the review's learner. It is exact where the front cell holds a listed object; otherwise it reads
  only whether X is listed as shown, plus the front cell's name and the tail's actions.
- **Shortcut (c):** (b) plus the number of recorded steps.
- **Shortcut, whole path:** (b) plus the tail's poses, the last recorded pose and the number of steps.
- **Count learner:** (c) plus the number of never-shown cells.

**At the smoke's size, training on 20,000 episodes (slice 0; the matched pool held out):**

| Learner | Format | Gap (check 4) | Matched gap (6a) | Swapped gap | Reliance (6b) | Five checks | All six |
|---|---|---|---|---|---|---|---|
| Exact line reader | stated | +7.29 | +7.29 | −7.29 | 1.00 | pass | **pass** |
| Exact view reader | stated | +7.29 | +7.29 | +7.29 | 0.00 | pass | fail (6b) |
| Exact view reader | old | +7.29 | +7.29 | not applicable | not applicable | pass | **pass** |
| Shortcut (b) | stated, old | +0.61 | 0.00 | +0.61 | 0.00 | fail | fail |
| Shortcut (c) | stated, old | +0.10 | 0.00 | +0.10 | 0.00 | fail | fail |
| Shortcut, whole path | stated, old | −0.01 | 0.00 | | | fail | fail |
| Count learner | stated, old | +0.03 | −0.02 | | | fail | fail |

**At 80,000 episodes, the review's case.** The matched pool overlaps the training data here. That cannot help a
positional learner, whose matched gap is 0 by construction.

| Learner | Format | Gap | Matched gap | Swapped gap | Reliance | Five checks | All six |
|---|---|---|---|---|---|---|---|
| Exact line reader | stated | +8.67 | +8.67 | −8.67 | 1.00 | pass | **pass** |
| Shortcut (b) | stated, old | **+1.71** | **0.00** | **+1.71** | **0.00** | **pass** | **fail (6a and 6b)** |
| Shortcut (c) | stated, old | +1.11 | 0.00 | +1.11 | 0.00 | fail | fail |
| Shortcut, whole path | stated, old | +0.92 | 0.00 | +0.92 | 0.00 | fail | fail |
| Count learner | stated | +1.05 | +0.92 | −0.06 | 0.53 | fail | fail (6a and 6b) |

**What the tables show.**

- The figures reproduce the review: shortcut (b) passes all five checks at 80,000 episodes with +1.71 nats.
- Check 6 rejects that shortcut on both parts, while the exact readers keep their whole gap on the matched pairs.
- The count learner is the reason for 6b. It keeps 0.92 nats on the matched pairs, below 1.5 but not zero, and the
  line swap leaves it a reliance of only 0.53.
- In `stated`, a learner that reads only the views fails 6b by design.

**What they do not show.** These are table learners, not Qwen. The numbers show that check 6 is reachable and that it
is specific against the review's shortcut family. They do not show that Qwen will reach it. The job repeats every
reachability condition on its own data (section 4).

## 7. Pass rule (fixed before any run) and what each outcome means

A **format is competent on Qwen** if both of its seeds are competent (all six checks at the end of training). The
reading is applied mechanically by `smoke3 summary`:

| Stated format | Old format | Reading | GPU origin study |
|---|---|---|---|
| competent | competent | Qwen needs no stated line in OB2's world | **GO, old format** (the main design as written, plus check 6) |
| competent | not competent | Supports H-aggregation for Qwen: with the facts stated it uses them, without them it does not | **GO, stated format** (the main design amended to the stated line) |
| not competent | competent | The line hurts or is ignored in favour of the views | **GO, old format** |
| not competent | not competent | Supports H-backbone at recipe D3 and this budget | **DROP** (a platform limitation on this backbone, recipe and world; any successor is a new study) |

**Edge cases.**

- A format with one competent seed out of two is not competent.
- If a run passes the five checks but fails check 6, the summary says so ("five checks only"). It counts as not
  competent: this is the case the review warned about.
- If a stated-format run is not assessable (crashed twice, or a scoring straddle) and the old format is not competent,
  the reading is "no GO by rule". The owner decides on one rerun.
- "GO" means the GPU study may be designed, reviewed and frozen in that format. Its own calibration gate still runs
  before any arm trains, and it inherits check 6 (section 9).
- Readings at 25% and 50% of training are descriptive only.

## 8. Rules for crashes, SHA mismatches, commits, and the run folder (review M2, m2 to m4)

- **Crashed or cut run.** One resubmission of the same tag is allowed. Finished runs are kept by their DONE markers. An
  unfinished run folder is set aside as `.interrupted1` and redone whole. A run set aside twice is "not assessable
  (crashed twice)" and is not rerun; the reason is in the log. The summary reads "incomplete" until every run is DONE or
  not assessable.
- **SHA mismatch.**
  - If the rebuilt practice set differs from the development build, `data` exits nonzero before anything else: E1.0
    is not reproduced, and the smoke is void until the cause is found.
  - If a data file differs from its recorded SHA-256 on a resubmission, the job stops.
  - The DONE marker for the data is written only after both comparisons have been recorded (`data_report.json`).
- **Commit.** Every output records `git rev-parse HEAD`: `check.json`, every run's `meta.json` and its DONE marker,
  `data_report.json`, `summary.json`. `train` refuses to start, and `summary` refuses to read, if a run's or
  `check.json`'s commit differs from the current one.
- **Clean run folder per commit.** The run folder is `$R/smoke3/<12-character commit>/`. A new commit starts clean,
  and the same tag resumes.

## 9. Compute

**Rate.** OB's smoke trained 40,000 transcript passes of about 394 tokens in 883 s per run on one H100, with a peak of
74 GiB at micro-batch 16.

**Per run.**

- At OB's token rate: about 40,000 × 175 / 17,800 ≈ 390 s for `stated` and 310 s for `old`.
- If per-step overhead dominates at the shorter length, it is at most OB's 883 s.
- Scoring at three checkpoints adds about 1 minute. Each checkpoint scores 3,400 sequences in `stated` (practice,
  swapped, 400 matched pairs) and 2,800 in `old`, of about 200 tokens.

**Per job.**

- The data build on 8 CPU cores takes about 7 minutes: 100,000 episodes at about 31 core-milliseconds each, the
  development build's rate.
- The check and the table learners take about 2 minutes, and the model fetch and load about 5 minutes.
- Total: about 45 minutes at the token rate and about 78 minutes at the upper bound.

**Reservation.** `--time=01:45:00`, which is 78 minutes × 1.3. Reserve **2.0 GPU-h** of the PB_OB2 cap of 12.0; the
expected use is 0.75 to 1.3 GPU-h. Storage is about 60 MB: no adapters are saved, and the data are about 40 MB.

**Memory and node.** The job requests `--constraint="(gpu-h100|gpu-h200)"` on `-p ice-gpu` and keeps micro-batch 16, so
recipe D3 is literal and the timing is comparable with OB's. Peak memory should be well below OB's 74 GiB, for two
reasons: transcripts are at most 236 tokens against about 394, and the output layer is applied only at supervised
positions, whereas OB materialised the whole vocabulary. Peak memory is measured and recorded (`peak_gb`).

**The micro-batch-8 alternative (A100-80GB or L40S).** If one is wanted, micro-batch 8 gives the same gradient. Each
micro-batch's loss is the summed log-probability of its supervised tokens divided by the whole batch's supervised
weight, so the sum of the micro-batch gradients equals the full batch's gradient exactly in exact arithmetic. There is
no dropout and no batch-dependent normalisation. Only the floating-point summation order changes, which matters at the
level of bf16 rounding.

So `--micro-bs 8` with `-p coc-gpu,ice-gpu` would be a logged deviation, not a recipe change. It is not used by
default.

**Ledger.** Name PB-OB2-smoke3, no `--deadline`, one job; one resubmission at most (three jobs a study).

## 10. What the GPU origin study inherits

Check 6 becomes part of the competence gate of `PB_OB2_design.md` section 6 before that design is frozen:

- 6a in every format;
- 6b if the stated format is used;
- the same thresholds and the same matched-set construction, on that study's practice set and its own matched pool.

Section 6's five thresholds stay as they are. This tightens the gate and loosens nothing.

## 11. Review points, and where they went

- **B1** (the gate is not specific): fixed by check 6 (sections 5 and 6), before any data.
- **B2** (a CPU learner cannot inform Qwen): screen 2 dropped; this smoke replaces it.
- **M2** (an invalid check must stop the job): `check` exits 5 and the sbatch stops (tested).
- **M1** (pass rule) and **M3** (time limit): concerned the dropped screen; moot.
- **m2** (crashes, SHA mismatches), **m3** (pipefail) and **m4** (commit in the outputs): section 8.
- **m1** (leak checks 4 and 5 weaker than described): leak check 4 here is a real text comparison (stated equals old
  plus one line). Check 5 is a mean comparison only and is described as such. The structural guarantee is that the line
  is computed from the recorded views and the cell names alone.

## 12. Open questions for the review

1. **6b in `stated`.** The swapped line contradicts the views. Should a model that mixes the two sources (reliance
   between 0.5 and 0.75) be failed? The rule fails it, and the old-format control then decides.
2. **Thresholds.** Is 1.5 nats right for 6a, and 0.75 for 6b (the review's proposal)? Both are fixed now. The matched
   set has no zero-step logs by construction, so 6a tests aggregation over at least two views.
3. **Seeds.** The smoke uses new world kinds rather than the calibration seeds 31 and 32, so the GPU study's
   calibration stays untouched.
4. **GO in the old format.** If both formats are competent, the rule picks the old format, because it is the main
   design as written. One could argue for the stated format instead: the review's spread argument (T4) becomes a
   stricter test when the facts are given.
5. **Scoring straddles.** OB had none. A straddle voids a run rather than the whole smoke.
