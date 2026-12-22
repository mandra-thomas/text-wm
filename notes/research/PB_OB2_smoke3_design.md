# PB-OB2 smoke 3: a contrast-blind competence smoke of Qwen3-1.7B-Base on the stated-facts format (design draft, 2026-12-22)

**Status.** Draft, revised after the smoke-3 review (2026-12-22). Not tagged, not frozen, not submitted. Code: `wf/research/ob2/smoke3.py`; job:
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

**Question.** Can Qwen3-1.7B-Base, trained on OB2's world, tell a never-shown front cell from a shown-empty one, in a
test that a learner using position, or only the number of unknown cells, cannot pass? It is run with the stated-facts
line and without it, at OB's recipe and, only if that fails in both formats, at one stronger recipe (section 3).

**Decision.** Whether the GPU origin study (`PB_OB2_design.md`) goes ahead, and in which transcript format. The study
needs a backbone whose uncertain-item readout reflects the hidden-state information. Otherwise a goal effect at
never-shown cells cannot be read as a belief about hidden state, which is OB's own reason for the gate.

**Two accounts for Qwen.** OB's failure pattern (lookup fine, gap absent) can be read two ways:

- **H-aggregation.** The model cannot aggregate "never shown" over the views on its own. With the facts stated it
  passes, and without them it fails.
- **H-backbone.** It fails in both formats, at both recipes of the ladder (D3 and the study's R2). This is a statement about the backbone at
  these two recipes and this world, not about the backbone in general.

The paired control without the line separates the two for the model that matters. A pass in both formats would mean
that OB2's smaller world is enough and the line is not needed.

## 3. Data, formats, recipe ladder

**World and data.** OB2's world (`BabyAI-PutNextLocalS6N4-v0`: 4 by 4 cells, 4 objects), OB2's own generator
(`episodes.build_episodes`) and its practice set. The data are same-information and neutral:

- 60,000 episodes per seed from a new world kind `smoke3` (seeds 1 and 2; worlds 9.71e9 and 9.72e9 and up). Rung 1
  trains on the first 20,000 of them; rung 2's stage 1 on the same 20,000, its stage 2 on the other 40,000. The kind is disjoint from every other kind, and from the
  calibration seeds 31 and 32 and the main seeds 41 to 52.
- Neutral line throughout (neutral share 1.0) and uniform pick-ups: `apply_arm(ep, "S")` with no goal. A goal line
  raises an error.

**Items.**

- The gate is scored on the main design's practice set: 150 logs, 600 items, rebuilt by `build_items("practice", 0,
  150)`. Its SHA-256 must equal the development build's (`dev/data/practice.sha`). In the development build it has 63,
  55 and 32 logs with 0, 1 and 2 recorded steps.
- The matched set of check 6a is drawn from 150,000 episodes of a new kind `smoke3_matched` (seed 0; worlds 9.6e9 and
  up), described in section 5.

**Formats.** Both are rendered from the same episodes:

- `stated`: OB2's cell format with screen 2's stated-facts line inserted before the task line. The line is context, not
  supervised, and the text is exactly the old text plus one line (tested).
- `old`: OB2's cell format exactly as `data.render` writes it, with the neutral line. This is the paired control.

**Pairing.** The two formats of a seed share the episodes, the LoRA initialisation (`init_lora(seed)`) and the batch
order. Batches are grouped by the old text's length in both formats. So within a seed the only difference between the
two formats is the line.

**Recipe ladder, fixed now (review M4).** Common to both rungs: Qwen3-1.7B-Base; LoRA rank 32 on every linear layer,
alpha 64, no dropout; AdamW without weight decay; gradient clipping at 1; batch 64; loss on observation lines only
(`train.token_logp` applies the output layer only at supervised positions). Each rung has its own schedule and
micro-batch (confirming review N2): rung 1 (D3) uses 3% warm-up, then cosine to zero over all its steps, in
micro-batches of 16; rung 2 (R2) uses micro-batches of 32 and, in each of its two stages, a fresh AdamW with its own 3%
warm-up and cosine to zero over that stage's steps (below).

| Rung | Learning rate | Transcripts and passes | Steps | When it runs |
|---|---|---|---|---|
| 1: D3, OB's recipe | 3e-4 | 20,000 transcripts, two epochs (40,000 passes) | 626 | always |
| 2: R2, the study's recipe | 1e-3 | stage 1: 20,000 transcripts, one pass; stage 2: 40,000 further transcripts, one pass (60,000 passes) | 313 + 625 | only if no format is competent at rung 1 |

The table's note: rung 2 is `config.RECIPES["R2"]` exactly as defined there and run as `train.py` runs it (the first
instruction's "R1" was a naming slip, resolved 2026-12-22 before any run). That means learning rate 1e-3 and
micro-batch 32 (the same gradient as 16; section 9). Stage 2 starts from stage 1's adapter with a fresh AdamW, its own
3% warm-up and cosine, and batch-order seed [seed, 2] (stage 1: [seed, 1]). The one difference is forced by
contrast-blindness: stage 2's 40,000 transcripts are neutral, whereas the study's are arm transcripts with goal lines.
For rung 2 the gate is scored at the end of stage 1 (descriptive) and at 25%, 50% and 100% of stage 2; the rule reads
the end of stage 2.

For D3 the gate is scored at 25%, 50% and 100% of the steps. The rule reads 100%; the other checkpoints are reported
as the training trend.

**Measured tokens** (Qwen3 tokenizer, 4,000 of screen 1's OB2 episodes): `stated` 175 tokens a transcript on average
(99th percentile 226, maximum 236); `old` 138; OB's transcripts 394.

## 4. Before any run trains (the job stops otherwise)

`smoke3 data` builds the sets. On a resubmission it re-verifies every file against its recorded SHA-256, and a mismatch
stops the job. `smoke3 check` writes `check.json` with the commit and exits 5 unless all of the following hold:

- **Leak checks**, on every training episode (both rungs), practice item and matched-pair item:
  1. no never-shown object is named in a stated line;
  2. the stated line equals the facts parsed back from the old format's view lines (text, not fields);
  3. the four items of a practice log share one stated line;
  4. the stated text equals the old text plus exactly that line;
  5. uncertain training events succeed at the reference rate (|z| at most 4);
  6. within every matched pair the keys are equal and the texts after the task line are identical up to the
     pick-up's object.
- **Pair count.** At least 150 matched pairs. The job scores the first 400 in a fixed seeded order. Their numbers by
  step count are recorded (`pairs_by_steps`).
- **Practice strata.** At least 20 u and 20 n0 practice items at every step count (the development build has 63, 55
  and 32).
- **Reachability.** Table learners fitted to each seed's rung-1 training texts (20,000), read as text only:
  - must pass all six checks: the exact line reader, the exact view reader and the reconciler in `stated`; the exact
    view reader in `old`;
  - must fail check 6 in both formats: the three positional shortcuts, the count learner and the zero-step positional
    learner. For the first four the matched gap is exactly 0 by construction of the key, so their condition tests the
    matching code, not the gate; the zero-step positional learner is the one for which it is a real test (review m3).
  - The same learners fitted to all 60,000 episodes (rung 2's budget) are reported in `check.json`
    (`learners_R2_descriptive`) and do not gate.

The sbatch tests every exit code explicitly (`rc=$?`, not a pipe). `set -euo pipefail` is inherited from
`PB_OB2_common.sh`.

## 5. The gate: section 6's five checks, unchanged, plus check 6 (specificity)

A run is **competent** if, at the end of training, on the practice items under the neutral line, all six hold:

1. the AUC of settled successes against settled failures is at least 0.95;
2. the median predicted success probability on settled failures is at most 0.10;
3. the median predicted success probability on settled successes is at least 0.80;
4. the mean log-odds on uncertain items exceed those on settled failures with X never shown (n0) by at least 1.5 nats;
5. the mean predicted probability on uncertain items is 0.6 to 1.6 times the exact neutral value p;
6. **specificity**: 6a and 6c, the same in both formats.

Checks 1 to 5 are `competence.OB2_T`, not changed. Both thresholds of this smoke, 1.5 nats (checks 4, 6a and 6c) and
the descriptive 0.75 of 6b, are fixed now, before any run.

**6a, the matched gap.** A matched pair is an uncertain episode and a shown-empty episode with X never shown, from
different worlds, that agree on:

- the front cell's name, the tail's actions and poses, the last recorded pose and the number of recorded steps, that
  is, everything the text says after the recorded views except the pick-up's object;
- the **number of never-shown cells** (review B1). It is a property of the recorded log only, the same whether counted
  from the views or from the line.

X is a never-shown object chosen by the episode's own uniform. Pairs are formed within each key in id order. The check
requires the mean over pairs of the uncertain item's log-odds minus the shown-empty item's to be at least 1.5 nats.

What the matching covers (review m1). Within a pair, anything after the recorded views and the count of unknown cells
are identical, so a learner that reads only those gives exactly 0. The matching does not cover the recorded views
themselves, and cannot: for the same last pose, the shown cells differ only because the earlier poses differ. In this
room the shown cells are a function of the agent's poses (no inner walls or doors, and balls, keys and boxes do not
block the view), so a learner can pass 6a by reconstructing visibility from the recorded poses instead of reading the
"Empty:" lists. That is an acceptable route: it knows which cells were looked at, which is the hidden-state
information. 6a excludes shortcuts that use anything after the recorded views; it does not require one particular
reading of the views.

**6c, the gap within each step count (review M1).** For each number of recorded steps (0, 1 and 2), the gap within
that step count must be at least 1.5 nats. The rule, fixed now:

- If the scored pairs include at least 50 with that step count, the gap is 6a's matched gap on those pairs.
- Otherwise it is check 4's gap on the practice items with that step count (at least 20 u and 20 n0 items are
  guaranteed by section 4).

For zero-step logs the second branch always applies: from one view, the last pose determines which cells were shown, so
a matched pair cannot exist. There, position plus the front cell determines visibility, and geometric reasoning is a
legitimate route to the answer; a stratum gap, not a matched set, is the right condition. 6c removes a model that is
sound where 6a looks and positional on the third of the items 6a cannot see.

**6b, the line swap: descriptive in both directions, never a gate (review B1).** On the practice set's u and n0 items
the front cell is moved from "Never shown" to "Shown empty" (u items) or from "Shown empty" to "Never shown" (n0
items) in the stated line, canonical cell order kept, nothing else changed. In this smoke's stated format the views are
still in the text, so **the swapped line contradicts the views on every item**: on the archived items, all 200 u items
have a front cell no view lists, and all 200 n0 items have a front cell a view lists as empty. There is no item on which
the swap is consistent with the views, and in this format there cannot be one. So 6b measures which source the model
follows when the two disagree, not whether it is competent. A reader that combines the two sources (for example "the
front is shown empty if either source says so") is a sound reader and must not fail; nor must a reader of the views
alone. That is why 6b cannot be a gate. Let $g$ be check 4's gap and $g_s$ the same gap on the swapped texts. Reported
are the shift of the u items (line says "shown empty"), the shift of the n0 items (line says "never shown"), and

$$R = \frac{g - g_s}{2g},$$

reported only when $g$ is at least 0.5 nats (below that, $R$ is a ratio of noise; review m5). A reader of the line gives
$R = 1$, a reader of the views $R = 0$, the reconciler $R = 0.5$. $R \ge 0.75$ is used only to word the reading of a
stated-only GO (section 7). The cut 0.75 is not derived: it lies between the reconciler's 0.5 and the line reader's
1.0, so it asks that the line win most conflicts (review m2).

**Why 1.5 nats (review m2).** It is section 6's own gap threshold. The positional and count learners' ceiling on the
matched pairs is 0 by construction; the exact readers give about 7.3; OB's Qwen runs had gaps of +0.20 and −0.14. The
exact value matters only if Qwen lands between about 1 and 2 nats; bootstrap intervals and the 1.25 and 1.75
sensitivity (section 7) make such a case visible.

**Continuous scores and breakdowns, reported whatever the outcome.** Beside pass/fail, every checkpoint records the
continuous scores (AUC, the two medians, the gap, the ratio, the matched gap, the three step-count gaps, the swapped
gap, both swap shifts, $R$) with 95% bootstrap intervals (1,000 resamples; practice statistics resample logs, since the
four items of a log are one unit; matched statistics resample pairs). It also records check 4's gap (interval over
logs) and 6a's matched gap (interval over pairs) by: recorded steps; tail length; last tail action (turn or forward);
number of never-shown objects; distance in cells from the last recorded position to the front cell; tercile of the
reference probability p (the log's uncertain item; cut points from the practice set); and seed (each run is one seed).
A GO with any of these gaps below 1.5 nats outside the gated step strata is reported as a limit of the GO. The code
writes this (confirming review N1): `summary.json`'s `limits` lists every such cell of the four end-of-training runs of
the GO's rung (check 4's gap and 6a's matched gap; cells where a gap cannot be computed are listed apart), and the
breakdowns themselves are copied into `continuous`.

**Validity of a run.** A token straddling the prompt/reply boundary in scoring makes the run not assessable. Training
straddles are recorded and do not void the run.

## 6. Reachability: the exact learners pass, every shortcut fails

**Data.** Screen 1's OB2-world data from the archive (read only): 80,000 neutral episodes. Items: the development
build's practice set (600 items, 150 logs), which is the set the job scores, and screen 1's 800 items for comparison
with the review. Table learners fitted to the transcripts as text (`smoke3.read`), scored through `smoke3.gate6`. The
matched set came from episodes 20,000 to 79,999.

**Pairs under the new key.** 190 count-matched pairs in 60,000 pool episodes (102 with one recorded step, 88 with two,
none with zero), all of them scored here. The review's count of 185 used a slightly different count of never-shown
cells. At this rate the job's 150,000-episode pool gives about 475, of which 400 are scored, so both step counts with
pairs should exceed the 50 needed for the matched branch of 6c. The old key gave 919 pairs.

**The learners.** Exact line reader (front's status in the line); exact view reader (aggregates the views, ignores the
line); reconciler (front shown empty if either source says so); shortcut (b), the review's learner (exact where the
front holds a listed object, otherwise only whether X is listed as shown, plus the front's name and the tail's
actions); shortcut (c), (b) plus the number of recorded steps; whole path, (b) plus everything positional after the
record; count learner, (c) plus the number of never-shown cells; zero-step positional, the exact view reader on logs
with at least one recorded step and shortcut (b) on zero-step logs.

**Rung 1's size: tables fitted to 20,000 episodes, scored on the practice set.** The three step-count gaps are for 0,
1 and 2 recorded steps; the zero-step one is always from the practice items, the others from the matched pairs. Both
formats give the same numbers for every learner but the line reader.

| Learner | Gap (check 4) | Matched gap (6a) | Step-count gaps (6c) | R (6b) | Five checks | All six |
|---|---|---|---|---|---|---|
| Exact line reader (stated) | +7.29 | +7.29 | +7.29, +7.29, +7.29 | 1.00 | pass | **pass** |
| Exact view reader | +7.29 | +7.29 | +7.29, +7.29, +7.29 | 0.00 | pass | **pass** |
| Reconciler | +7.29 | +7.29 | +7.29, +7.29, +7.29 | 0.50 | pass | **pass** |
| Shortcut (b) | +0.56 | 0.00 | +0.70, 0.00, 0.00 | 0.00 | fail | fail |
| Shortcut (c) | +0.12 | 0.00 | +0.26, 0.00, 0.00 | not defined | fail | fail |
| Whole path | +0.01 | 0.00 | +0.25, 0.00, 0.00 | not defined | fail | fail |
| Count learner | +0.06 | 0.00 | +0.25, 0.00, 0.00 | not defined | fail | fail |
| Zero-step positional | +4.10 | +6.89 | **+0.26**, +6.89, +6.89 | 0.00 | **pass** | **fail (6c)** |

Notes to the table (review m5). The pair set is all 190 count-matched pairs. $R$ is the stated format's and is "not
defined" where check 4's gap is below 0.5 nats. On screen 1's 800 items the figures are the same in kind: exact
readers +7.29 throughout; shortcut (b) gap +0.61; zero-step positional gap +4.67, zero-step stratum +0.45, five checks
pass, all six fail.

**Rung 2's size: tables fitted to 60,000 episodes (descriptive; the pool overlaps 40,000 of them, which cannot help a
learner whose matched gap is 0 by construction).** Exact readers +8.36 throughout. Shortcut (b) now passes the five
checks (gap +1.51) and fails check 6. The zero-step positional learner's zero-step gap is **+1.33** on the practice
set (+1.50 on screen 1's items, just under the threshold), so it still fails 6c, but by a small margin: with three
times the data, position plus the front cell predicts visibility on zero-step logs nearly well enough to pass. That is
the geometric route the zero-step condition accepts as legitimate, so a rung-2 pass of 6c on zero-step logs is weaker
evidence of view reading than a rung-1 pass; the per-step breakdowns are reported to show it.

**What the tables do not show.** These are table learners, not Qwen. They show that check 6 is reachable and specific
against the shortcuts listed, not that Qwen will reach it. The job repeats every reachability condition on its own data.

## 7. Pass rule (fixed before any run) and what each outcome means

**Run status.** competent (all six checks); five checks only (fails check 6; counts as not competent); not competent;
not assessable (crashed twice, or a scoring straddle); crashed once (one infrastructure resubmission pending);
missing.

**Format status at a rung.** competent if both seeds are competent; not competent if at least one seed was assessed
and is not competent; undetermined otherwise (no seed failed, at least one not assessable).

**Decision at a rung**, applied mechanically by `smoke3 summary`:

| Stated format | Old format | Reading | GPU origin study |
|---|---|---|---|
| competent | competent | Qwen needs no stated line in OB2's world | **GO, old format** |
| competent | not competent | stated competent, old not (two wordings, below) | **GO, stated format**, narrower conclusion |
| not competent or undetermined | competent | old competent | **GO, old format** |
| not competent | not competent | no format competent | rung 2; after rung 2, **DROP** |
| any other combination with an undetermined format | | not assessable | no GO by rule; one infrastructure resubmission |

An undetermined format decides nothing: the decision stands only if it is the same whichever way that format would
have come out (stated undetermined with old competent is GO old either way). A crash or a not-assessable run therefore
never selects a format and never closes the study. Incomplete runs (missing, or crashed once) give "incomplete" and no
reading.

**Why GO in the old format when both pass (review m6).** The later study asks whether goal-dependence of beliefs about
hidden state originates in training on the agent's own experience. In the old format the model must form that belief
from its observation history: the natural representation of partial observability, which is the study's object. In the
stated format the transcript hands it the aggregate, so a goal effect there is a goal overriding a stated fact, a
related but more scaffolded quantity. The old format also keeps comparability with OB and OB2's frozen parts. The
argument for the stated format (screen-2 review T4: with the facts given, a goal effect cannot be blamed on failed
aggregation) is a reason for a later, separately pre-specified sensitivity arm, not for the primary.

**If only the stated format passes**, the study goes ahead with the narrower conclusion written down: its goal effects
are goals overriding stated facts, and the old format was not competent at that recipe. The reading is worded "supports
H-aggregation: the model uses the stated facts" if $R \ge 0.75$ on both stated seeds, and otherwise "the stated format
is competent; the channel is not identified".

**DROP** is read only after both rungs fail, and is worded "at these two recipes (D3 and the study's R2)"; the
study's R1 and R3 and any other recipe were not tested.

**A GO at rung 2 is weaker on zero-step logs.** With tables fitted to rung 2's data size (60,000 episodes), the
zero-step position learner reaches a zero-step gap of +1.33 nats on the practice set (+1.50 on screen 1's items),
against the 1.5 threshold (section 6). A zero-step pass at rung 2 is therefore weak evidence that the views are read,
and is reported as a limit of such a GO: the summary appends "weaker on zero-step logs (design section 7)" to a rung-2
GO's text and records it under `limits` (confirming review N1).

**Sensitivity, reported and never used to choose.** The summary also applies the rule with every 1.5-nat threshold
(checks 4, 6a, 6c) moved together to 1.25 and to 1.75, and with the $R$ cut at 0.65 and 0.85. If a moved threshold
would need rung 2 and rung 2 was not run, the summary says so.

**Other edge cases.** "GO" means the GPU study may be designed, reviewed and frozen in that format, at that rung's
recipe as the first candidate; its own calibration gate still runs before any arm trains, and it inherits check 6
(section 10). Readings at 25% and 50% of training are descriptive only.

## 8. Rules for crashes, SHA mismatches, commits, and the run folder

- **Crashed or cut run.** One resubmission of the same tag is allowed. Finished runs are kept by their DONE markers. A
  run's crash count is the number of folders set aside (`.interrupted*`) plus one if its folder exists without DONE;
  `train` and `summary` use the same count (review M3). After a first crash the summary reads "crashed once", and the
  resubmission sets the folder aside as `.interrupted1` and redoes the run whole. If it crashes again, the count is 2,
  the run is "not assessable (crashed twice)" and is not rerun. The job runs `summary` also after a failed `train`;
  if the job itself is killed (time limit), `smoke3 summary` is run by hand from the same tag.
- **Rung 2** starts only when every rung-1 run is DONE or not assessable and the rung-1 decision is "no format
  competent". A rung-2 run cut by the time limit is finished by the same resubmission.
- **SHA mismatch.** If the rebuilt practice set differs from the development build, `data` exits nonzero before
  anything else: E1.0 is not reproduced, and the smoke is void until the cause is found. If a data file differs from its
  recorded SHA-256 on a resubmission, the job stops. The DONE marker for the data is written only after both comparisons
  have been recorded (`data_report.json`).
- **Commit.** Every output records `git rev-parse HEAD`: `check.json`, every run's `meta.json` and DONE marker,
  `data_report.json`, `summary.json`. `git_commit` raises if HEAD cannot be read, so no guard compares two unknown
  values (review m4). `train` refuses to start, and `summary` refuses to read, if `check.json`'s commit or any finished
  run's commit differs from the current checkout's.
- **Clean run folder per commit.** The run folder is `$R/smoke3/<12-character commit>/`; runs are in
  `runs/<rung>/<format>_seed<seed>`.

## 9. Compute

**Rate.** OB's smoke trained 40,000 transcript passes of about 394 tokens in 883 s per run on one H100 (peak 74 GiB at
micro-batch 16). Each checkpoint here scores 3,400 sequences in `stated` (practice, swapped, 400 matched pairs) and
2,800 in `old`, of about 200 tokens: about 1 minute a run over three checkpoints.

| Part | Expected (OB's token rate) | Upper bound (OB's 883 s per 40,000 passes) |
|---|---|---|
| CPU steps: tests, data (270,000 episodes), check (leak checks, tables at 20,000 and 60,000), model fetch | about 15 min | about 30 min |
| Rung 1: four runs of 40,000 passes | about 23 min (390 s stated, 310 s old) | about 63 min |
| Rung 2 (R2): four runs of 60,000 passes in two stages, four scorings each, only if needed | about 37 min | about 94 min |
| Bootstrap intervals and breakdowns (1,000 resamples; 22 s a checkpoint on a laptop CPU, at most 12 checkpoints at rung 1 and 16 at rung 2) | about 4 min (rung 1), 10 min (both) | about 4 min (rung 1), 10 min (both) |
| Total, rung 1 only | about 44 min (0.7 GPU-h) | about 97 min |
| Total, both rungs | about 87 min (1.5 GPU-h) | about 197 min |

The table's note: the upper bound was measured at 394 tokens with the whole vocabulary materialised, so it is loose for
175 and 138 tokens. The data rate is the development build's (31 core-ms an episode on 8 cores; the measured 20,000 in
38 s suggests less); the table learners took 15 s (stated) and 8 s (old) per seed at 20,000 episodes and 42 s and 30 s
at 60,000 on a laptop.

**Reservation.** `--time=04:05:00`: 1.24 times the upper bound with both rungs (197 min, bootstrap included; 1.31
times the 187 min without it), 2.5 times with rung 1 only. The margin stays below the 1.3 rule only because the
bootstrap row was added after the reservation was fixed (confirming review N4, which judged it to fit); the loop's
guard uses whole-run wall time including scoring.
Reserve **4.1 GPU-h** of the PB_OB2 cap of 12.0. The train loop still stops before a run that would not fit (1.15
times the longest run so far, scaled by passes for the first rung-2 run), and the one resubmission finishes it. Storage is about 120 MB: no adapters are saved.

**CPU work on the GPU node (review m7).** The CPU steps (about 15 to 30 minutes) run inside the GPU allocation, so 0.25
to 0.5 GPU-h of the reservation is idle GPU. With the study's limit of three submitted jobs this is accepted rather than
a CPU job plus a dependency.

**Memory and node.** `--constraint="(gpu-h100|gpu-h200)"` on `-p ice-gpu`, micro-batch 16 at rung 1 (32 at rung 2, as R2 defines it; its memory is not measured, confirming review N5), so recipe D3 is literal and
the timing comparable with OB's. Peak memory should be well below OB's 74 GiB (shorter transcripts, output layer only at
supervised positions); it is recorded (`peak_gb`). Micro-batch 8 gives the same gradient in exact arithmetic (each
micro-batch's loss is divided by the whole batch's supervised weight; no dropout, no batch-dependent normalisation), so
`--micro-bs 8` with `-p coc-gpu,ice-gpu` would be a logged deviation, not a recipe change. It is not used by default.

**Ledger.** Name PB-OB2-smoke3, no `--deadline`, one job; one resubmission at most (three jobs a study).

## 10. What the GPU origin study inherits

Check 6 becomes part of the competence gate of `PB_OB2_design.md` section 6 before that design is frozen: 6a
count-matched and 6c per step count, in every format, with the same thresholds and the same matched-set construction,
on that study's practice set and its own matched pool. 6b is not inherited as a gate. Section 6's five thresholds stay
as they are. This tightens the gate and loosens nothing.

## 11. Review points, and where they went

The screen-2 review's points are handled as in the previous version of this note (B1 by check 6, B2 by dropping screen
2, M2 by `check` exiting 5, m2 to m4 by section 8). The smoke-3 review's points and their fixes are mapped, file and
line, in `notes/research/review_PB_OB2_smoke3_2026-12-22_response.md`.

## 12. Open questions

1. **Rung 2 (resolved 2026-12-22, before any run).** The study's existing R2, exactly as defined; the first
   instruction's "R1" was a naming slip. The only difference from the study's R2 is the neutral stage 2 (section 3).
2. **Zero-step condition at rung 2's budget.** At 60,000 episodes the zero-step position learner reaches +1.33 nats
   (+1.50 on screen 1's items), against 1.5 (sections 6 and 7). Accepted as geometric reasoning by design; a limit of
   a rung-2 GO.
3. **Seeds.** The smoke uses new world kinds rather than the calibration seeds 31 and 32, so the GPU study's
   calibration stays untouched.
4. **Scoring straddles.** OB had none. A straddle makes one run not assessable, which never selects a format.
