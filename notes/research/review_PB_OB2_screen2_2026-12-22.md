# Review of PB-OB2 screen 2 (stated-facts transcript, CPU), 2026-12-22

**Object.** Branch `research/PB-OB2` at `33e1424`: `notes/research/PB_OB2_screen2_design.md` (the design),
`wf/research/ob2/screen2.py`, the change to `wf/research/ob2/screen.py` since `6c624bf`,
`tests/research/test_ob2_screen2.py`, `pace/research/PB_OB2_screen2.sbatch`, and section 6 of
`notes/research/PB_OB2_design.md` (the competence checks). Earlier screen outputs were read from the archive, read only.
Nothing was submitted to the cluster and no file of the branch other than this one was changed.

**What I ran (laptop, CPU, light).**

1. The screen-2 unit tests: 11 passed, 1 skipped (the MiniGrid test; MiniGrid is not installed locally).
2. The refactor of `screen.py`: the old `tiny_run` (from `6c624bf`) and the new one, run side by side on 256 of screen
   1's OB2-world episodes and 40 items, 20 training steps with checkpoints at steps 10 and 20, the OB2-world `cell`
   format (torch 2.2.2). Results in finding m9 below.
3. The table learners of design section 6 on screen 1's OB2-world data (archive `screen/small.jsonl.gz`, 80,000
   episodes, and `screen/small_items.jsonl.gz`, 800 items), rendered by `screen2.render2` and scored by
   `screen2.table_learners` with `OB2_T`, plus three learners of my own (below), plus a bootstrap over logs for the
   gaps. OB's world was not reproduced: it needs MiniGrid for the engine replay.

The reproduced numbers agree with design section 6 to two decimals: the exact learner gives +7.29 nats (20,000
episodes) and +8.67 (80,000), competent in every format; the line-blind learner keyed on "X named in a view" gives
0.00; the richer line-blind learner gives +0.43 (`stated` −0.76) and +1.49 (`stated` −0.37), AUC 0.79 at 80,000.

## Summary

The stated line itself is clean: I found no route by which it can carry the hidden cell's content (finding m1 lists
what I checked). The competence thresholds in the pass path are exactly section 6's. The refactor reproduces the old
records bit for bit where I could test it. The sbatch has the right partition and account, no `--deadline`, and is
resumable per unit.

Two problems block the screen as written. First, **section 6's five checks can be passed without telling a
never-shown cell from a shown-empty one.** A table learner that reads only the "Shown holding an object" part of the
line, plus the front cell's name and the tail's actions, passes all five checks at 80,000 episodes in every format.
The design's own guard (no line-blind learner may be competent) does not include such a learner. Second, **a pass of
this from-scratch learner cannot license a study on Qwen3-1.7B-Base**, and the screen would most likely fail for a
reason (the lookup) that the stated line does not remove. A short competence smoke of Qwen3-1.7B on the stated-facts
format, with no contrast in it, would decide the actual question for about 1 to 2 GPU-hours.

## Blocking

### B1. The gate is not specific: a learner blind to "never shown" against "shown empty" passes all five checks

**Where.** Design section 6 (lines 144 to 166, in particular "which is why the rule uses all five checks", lines 163
to 164) and open question 4 (lines 240 to 243); `screen2.py` lines 240 to 252 (`LEARNERS`) and 393 to 396 (the validity
condition `res["valid"]`).

**What I did.** I added three learners to `screen2.LEARNERS` and ran `table_learners` on screen 1's data exactly as the
design describes. Each is exact on items whose front cell is listed in the line's "Shown holding an object" part: it
knows the object there and whether it is X. For every other front cell it reads only whether X is listed as shown, plus
a positional key. So it **never reads the "Shown empty" or "Never shown" lists**, and it never reads a view. It cannot
tell a never-shown front from a shown-empty front except through positional regularities. The three positional keys
are (a) the front cell's name, (b) the front cell's name and the tail's actions, (c) the front cell's name, the number
of recorded steps and the tail's actions.

**Result** (OB2's world, screen 1's data; the item set is the same in every format, and so are these learners'
predictions):

| Learner (blind to the empty and never-shown lists) | Episodes | Gap (nats) | AUC | Median prob., failures | Median prob., successes | Ratio | Competent under section 6 |
|---|---|---|---|---|---|---|---|
| (a) front's name | 80,000 | −0.09 | 1.00 | 0.072 | 1.00 | 0.71 | no (gap only) |
| (b) front's name and tail | 20,000 | +0.61 | 1.00 | 0.125 | 1.00 | 0.93 | no (gap, failure median) |
| (b) front's name and tail | 80,000 | **+1.71** | 1.00 | 0.038 | 1.00 | 0.93 | **yes, all five** |
| (c) front's name, steps and tail | 80,000 | +1.11 | 1.00 | 0.062 | 1.00 | 0.94 | no (gap only); competent under OB's thresholds |

A bootstrap over the 200 OB2 item logs gives learner (b) at 80,000 episodes a gap of 1.71 with a 95% interval of 1.56
to 1.86. The design's richer line-blind learner gets 1.49 with an interval of 1.33 to 1.66, so on a fresh item set it
crosses 1.5 nats about as often as not. At 20,000 episodes learner (b) gets 0.61 (0.48 to 0.73) on slice 0 and 0.52
on slice 2.

**What this shows.** Four of the five checks (AUC, both medians, and the ratio) are met by any learner that reads the
objects part of the line. The failure median is weak by construction: section 6 pools the two kinds of settled
failure, and the half whose X is shown elsewhere are certain failures for any reader of the objects list, so the median
sits at the boundary between the two halves. **The whole burden of specificity therefore falls on the gap check, and
the gap check can be met from where the agent ends up and how it got there.** The design's statement that "the five
checks together are" specific is refuted. A from-scratch Transformer generalises across keys better than an
exact-match table, so 80,000 episodes is an upper bound on the data such a shortcut needs, not a lower one. The
80,000-episode cells are exactly where a pass is most likely, and a pass there could come from this shortcut alone.

**What it does not show.** It does not show that the trained Transformers will use the shortcut. It shows that the
rule cannot tell whether they did.

**The failure it causes.** A "pass" reading ("the stated facts make these learners competent") can be produced by a
learner that does not use the facts the screen is about. The validity guard in `cmd_check` misses it. With this learner
added to the guard as the guard is written now, the screen would read "not assessable" on any data that resemble
screen 1's.

**Fix (before freezing).**

1. Add a pre-specified line-reliance check that every cell must also pass, scored at the read step on the same items.
   For each uncertain item, move the front cell from "Never shown" to "Shown empty" in the stated line, keeping the
   canonical cell order. For each shown-empty, X-never-shown item (`n0`), move it the other way. Nothing else in the
   text changes. Call the gap on the swapped items the swapped gap. A learner that reads the line gives a swapped gap of
   about minus the gap; a positional learner gives about plus the gap. Proposed condition: the line-reliance share,
   (gap − swapped gap) / (2 × gap), is at least 0.75. In `stated` this measures the only source of the facts. In `cell`
   and `ego` the swapped line contradicts the views, which is acceptable: the claim being tested is that the line is
   used. This adds scoring only (1,600 more item texts per checkpoint), no training.
2. Alternatively, or as well, build a position-matched item set: pairs of `u` and `n0` items from different logs with
   the same front cell name and the same tail actions. Compute the gap within those pairs; positional keys give 0 there
   by construction. This needs a larger pool of item logs (CPU only).
3. Add learners (a) to (c) to `LEARNERS` and report them in `check.json`. They should not enter the validity rule as
   "must fail" without item 1 or 2, because (b) passes by design at 80,000.
4. Raise the same problem against `PB_OB2_design.md` section 6 itself. The GPU study's gate uses the same five checks,
   and its training set is of the same order (20,000 stage-1 plus 40,000 arm episodes per run). Its thresholds are fixed
   and should stay fixed. But a line-reliance or position-matched condition has to be added to the GPU design before
   its freeze, or its competence gate will certify the same shortcut.

### B2. A pass of this learner cannot license or predict Qwen3-1.7B-Base's competence, and the screen tests the wrong bottleneck

**Where.** Design section 5, line 127 ("the format qualifies for a GPU design"), section 9 (lines 203 to 214), and
section 1 point 3 (lines 22 to 28).

**Argument.** The learner is a 4-layer Transformer of width 128 trained from scratch for 5,000 steps. The backbone of
the later study is a pretrained 1.7-billion-parameter model with LoRA. The two failed in different places:

1. In screen 1, the tiny learner failed the AUC check, settled successes against settled failures (0.56 to 0.85
   against 0.95 needed; I re-read all 24 records: every cell fails at least two of the four checks it was graded
   on, always including the gap).
2. In OB's smoke, Qwen3-1.7B passed AUC (0.93 against OB's 0.80) and failed only the gap (+0.20 and −0.14 nats).

So the tiny learner cannot do even the lookup that Qwen already does, while Qwen's failure is exactly the
never-shown-against-shown-empty distinction that the stated line targets. Neither outcome of this screen transfers:

- A **fail** says these tiny learners cannot use the line. It says nothing about Qwen, which reads lists in context out
  of the box.
- A **pass** says nothing about Qwen's competence either, and (B1) may not even mean the tiny learner reads the line.

The design already plans to rerun the competence gate on Qwen before any arm trains (section 9, line 214). That rerun,
not this screen, is what decides whether the GPU study can proceed.

The screen also does not separate its two accounts cleanly. The stated line removes aggregation over views, but every
item still needs a two-hop lookup: the front cell from the last pose line, then that cell's status in the stated line.
That lookup is exactly what screen 1's tiny learner already failed (the AUC). Under H-aggregation the learner should
still fail the AUC check here unless the lookup became easier, so the prediction "it should pass in most cells"
(lines 40 to 42) does not follow from H-aggregation for this learner. Section 1 point 3 also overstates when it calls
screen 1's single-view logs "already a stated-facts format". Their view line had no explicit never-shown list and did
not list the agent's own cell as empty, so the learner had to infer "never shown" from absence. That absence is the
very thing the new line removes.

**The failure it causes.** The screen's only stated consequence, licensing a Qwen study, rests on an inference that
fails in both directions. Its most likely outcome (fail; the design itself rates H-learner more likely) is
uninformative about the study it is meant to gate.

**Fix.** Rewrite section 5's consequence. The screen's reading concerns this learner only. The GPU design is gated by
a pre-specified, contrast-blind competence smoke of Qwen3-1.7B-Base on the stated-facts format (see the last section),
whatever this screen reads. Reword section 1 point 3 and the H-aggregation prediction as above. If the CPU screen is
kept, keep it as a descriptive study of the tiny learner.

## Major

### M1. The pass rule contradicts the predictions, pools two worlds, and does not require the format it licenses

**Where.** Design lines 40 to 45 against lines 125 to 139; `screen2.py` lines 443 to 458 (`apply_rule`).

The predictions section says that a pattern in which some formats or one world pass and others do not "is predicted
by neither account" and that section 5 calls it "not determined" (lines 43 to 45). Section 5 and `apply_rule` call it a
pass whenever 12 or more of the 24 cells pass, whatever the pattern. For example, all 12 OB2-world cells passing with
OB's world at 0 reads "pass", against line 45.

Worse for the stated consequence, a pass does not require that the world and format the GPU study would use (OB2's
world, stated-facts `cell`; section 9, line 207) pass at all. Two cases show it:

- OB2's world passing in `stated` and `ego` (8 cells) plus 4 OB-world cells reads "pass" with OB2-world `cell` at 0 of 4.
- OB's world passing in all 12 cells reads "pass" with OB2's world at 0.

The 24 cells are also not exchangeable replicates. They form a 2 × 3 × 2 × 2 factorial; the 20,000-episode slices are
subsets of the 80,000-episode data; all cells of a world share one item set. Counting them pools factor effects.

**Overall or per world?** Per world is better, and OB2's world should decide:

- The inference is about the world the GPU study runs in. Pooling lets OB's world stand in for it in either direction.
- The predictions are stated per pattern, which only per-world (and per-format) counts can operationalise.
- OB's world differs in more than size: its geometry is replayed and named absolutely, and its reference p is near
  0.07. These are the cells most likely to fail for reasons unrelated to the question.

**Fix (fix it before data).**

- **Pass:** at least 3 of 4 cells in each of the three formats of OB2's world (so at least 9 of 12), and at least 3 of
  4 in OB2-world `cell`, every passing cell also meeting the line-reliance condition of B1.
- **H-learner:** at most 2 of 12 OB2-world cells and a median OB2-world gap below 0.5 nats.
- **Not determined:** anything else, with the per-format pattern reported.
- **OB's world:** report it under the same rule as a replication. It cannot turn a fail into a pass. If OB2 passes and
  OB fails, the reading is "pass in OB2's world only".

The design's own alternative, "at least 8 of 12 in each world", requires OB's world, which the GPU study does not use.
I would not adopt it as the deciding rule.

### M2. A failed leak or reachability check does not stop the job

**Where.** `screen2.py` lines 381 to 401 (`cmd_check` computes `res["valid"]` and returns normally); sbatch line 31
(`|| exit 5` fires only on an exception). The design says "the job stops if it fails" (line 101).

**The failure it causes.** With `valid: false` the 24 cells still train, about 75 core-hours, on a screen that is
already "not assessable".

**Fix.** End `cmd_check` with `sys.exit(5)` when `res["valid"]` is false, after writing `check.json`. Add a unit test
that an invalid check exits nonzero.

### M3. The time limit is computed from the wrong quantity and is very likely too short; a cut job loses the four longest cells

**Where.** Sbatch line 11 and comment lines 13 to 14; design section 8, lines 181 to 201.

The rule "measured × 1.3" is applied to screen 1's whole job (3 h 51 min), not to screen 2's own estimate: 4 h 35 min
× 1.3 = 5 h 58 min. The cell estimate also uses screen 1's mean OB-ego cell (3 h 25 min). I re-read the 24 records;
the four OB-ego cells took 12,207 to 12,724 s. The slowest, 12,724 s scaled by the design's own word ratio
(434 / 401 = 1.082), gives 13,770 s, about 3 h 50 min. Attention cost grows faster than linearly in length, so this
is if anything low. Before the cells come:

- E1.0, about 25 minutes;
- the data, about 17 minutes in screen 1 (00:44:40 to 01:01:16) plus the engine replay of 80,000 OB records;
- the check, which renders and parses up to 80,000 transcripts per cell, and runs `leak_check` single-threaded over
  both worlds.

The realistic total is about 4 h 50 min to 5 h 05 min against a limit of 5 h 01 min. If the job is cut, the four
OB-ego cells restart from step 0, so a resubmission costs another 4 hours of wall time.

**Fix.** Split into two jobs:

- **Job A:** E1.0, `screen2 data` and `screen2 check`, `--time` about 1 h 15 min.
- **Job B:** the 24 cells and the summary, submitted with `--dependency=afterok:A` and
  `--time=05:00:00` (13,770 s × 1.3 = 4 h 58 min), or a little more.

This also makes M2's stop free: job B never starts if A exits 5. It keeps within 3 jobs per study. Alternatively, keep
one job at 6 h 00 min if `ice-cpu`'s maximum allows it (not checked here). Per-cell checkpointing would also work but
is more apparatus than this needs.

## Minor

### m1. Leak checks: no leak found, but checks 4 and 5 do not test what the design says

**No leak found.** I checked the following:

- `stated_sets` reads only `steps` and `cells` (`screen2.py` 148 to 158).
- Cell order is canonical, and objects are ordered by cell, so neither order carries the drawn class.
- The counts in the line are derivable from the views and the header.
- In OB2's generator the tail moves forward only into cells the recorded log shows empty (`episodes.py` 42 to 63), so
  tail poses reveal nothing about never-shown cells.
- The reference p is the exact posterior given the shown map, which includes the stood-on cells the line calls
  "shown empty" (`episodes.py` 98 to 99 and 132 to 133).
- No record has an empty tail (0 of 80,000), so `read_text` always finds the front cell in the last pose line.
- The four items of a log share the line (check 3).

**But:**

- **Check 4** (`screen2.py` 304 to 307) alters `cls`, `front_obj`, `unseen`, `p` and `front`. `render2` reads none of
  these (the front cell is written from `tail`), so the check cannot fail. It also runs only on `cell`, while the design
  says "in every format" (lines 106 to 107).
- **Check 5** (lines 317 to 324) compares mean uncertain success with mean p. A match of means cannot show that "the
  line carries nothing beyond p" (line 109). That would need calibration conditional on features of the line.

**Fix.** Describe check 4 honestly as a code-path guard, or make it real: re-render with the hidden placement
resampled. Replace check 5's claim with a stratified calibration (success against p in bins of the never-shown count,
the front cell, and the tail length; report the largest |z|). Also state the structural argument above, which is the
real guarantee.

### m2. No rule for a cell that crashes, a SHA mismatch, or an E1.0 failure

**Where.** `apply_rule` 443 to 448 and sbatch 22 to 29.

A cell that raises leaves no DONE marker, so the reading stays "incomplete" forever. The SHA comparison only prints a
line (a missing file prints a traceback inside `$()` and continues), and `DONE_gate` is written whatever the gate or the
comparison says.

**Fix.** Pre-specify: one resubmission for a crashed cell; a second crash is "not assessable" with the reason logged. A
SHA mismatch means "E1.0 not reproduced", and the gate reading is void. Write `DONE_gate` only after both have been
recorded.

### m3. The first `pytest` line can kill the job without the intended message

**Where.** Sbatch line 19.

`set -o pipefail` (from `PB_OB2_common.sh`) makes `pytest … | tail -3` fail if any test in `test_ob2.py` fails, and
`set -e` then exits with code 1 before line 20's message. On the cluster this also runs the model test, which needs
torch.

**Fix.** Append `|| true` to line 19, or drop `test_ob2.py` from it if the intent is to gate on screen 2's tests only.

### m4. Outputs carry no commit, so runs from two tags can be mixed

**Where.** `tiny2` line 419, `cmd_check` line 397, the DONE markers; sbatch comment line 14.

The cluster rule is that run identity includes `git_commit`.

**Fix.** Write `git rev-parse HEAD` into `check.json`, every cell's JSON and the DONE markers. Have `summary` refuse to
read a cell whose commit differs from `check.json`'s.

### m5. "Half is also the smallest count that H-learner … cannot reach by chance near the threshold"

**Where.** Design lines 137 to 138.

This is asserted with no noise model. The cells are not independent (M1), and B1 shows that the threshold can be
crossed systematically, not only by chance.

**Fix.** Drop the sentence or give a calculation.

### m6. Cross-reference and item-set wording

- Line 128 sends the reader to "section 8" for the GPU design; it is section 9.
- Section 6 of the main design defines the checks on its own 150 practice logs. The screen applies them to its own 800
  OB2 items (200 logs) and to OB's 750 practice items.

That is legitimate for a screen, but the design should say "section 6's checks and thresholds, on the screen's item
sets" rather than suggest it uses section 6's practice set.

### m7. Unit-test coverage is described more strongly than it is

**Where.** Design line 111; tests lines 30 to 36 and 101 to 102.

`test_hidden_fields_do_not_change_the_text` cannot fail, for the same reason as check 4. The built-episode test
tolerates failures of check 5, and line 111 says the tests check "1 to 5".

**Fix.** Reword line 111.

### m8. Storage is well inside 0.8 GB

Screen 1's whole data were 17 MB, and the development build of three gate seeds was 12 MB. Screen 2's normalised
records add cell lists and step dictionaries; I estimate under 0.2 GB in total, including twelve gate seeds. No action.

### m9. The refactor of `screen.py` keeps old behaviour

Byte-identity was checked, and the code also reads as the same:

- Vocabulary order is unchanged: training transcripts first, then each item's success text and failure text.
- The prompt offsets are computed the same way.
- The seeds, the model call and the gate are the same; `t=OB_T` is passed explicitly and `t2` is unset, so no new
  keys are added.
- The output path and file contents are unchanged.

The only difference is that `OMP_NUM_THREADS` and `import torch` now come after the data load. The environment variable
is also exported by `PB_OB2_common.sh`, so this is immaterial.

On the test run the old and new records are bit-identical, losses included, apart from the wall-clock field `sec`. That
held in `cell`. The `ego` and `nopose` comparisons were stopped unfinished, to keep laptop load light; they go through
every changed line that `cell` does. OB's world (`ob_text`) was not run; its text code is unchanged and it goes through the
same `train_and_gate`. No action.

## The competence checks: unchanged, and nothing looser in the pass path

`competence.OB2_T` holds section 6's values exactly: AUC 0.95, failure median 0.10, success median 0.80, gap 1.5
nats, ratio 0.6 to 1.6. `competence()` implements the five checks as section 6 states them:

- the failures pooled over both settled-failure sets;
- the gap taken against the never-shown-X settled failures (`n0`);
- the ratio taken against the items' reference p, which for the same-information arm under the neutral line is the
  arm's exact neutral value.

`tiny2` passes `t=OB2_T` (line 416). `apply_rule` reads only that record's `competent` (line 440). `table_learners` and
the validity condition use `OB2_T`. OB's looser thresholds appear only under `secondary_thresholds_*` and
`ob_thresholds_competent`, which no rule reads.

The weakness is in section 6 itself, not in the code: the pooled failure median (B1).

## Is this screen worth running, and what is the more decisive alternative

As written, the screen spends about 75 core-hours and about 5 hours of wall time (no GPU) to answer a question about a
from-scratch learner whose answer cannot move the decision it is meant to gate (B2):

- The most likely outcome, by the design's own reading, is a fail, which says nothing about Qwen.
- A pass would not establish Qwen's competence.
- Without the B1 fix, a pass would not even establish that the tiny learner reads the line.

The CPU cost is small, so it is not harmful to run it once fixed, as a descriptive study of the tiny learner. It should
not be on the critical path.

**The decisive alternative is a contrast-blind competence smoke of Qwen3-1.7B-Base on the stated-facts format.**
"Contrast-blind" means it contains no goal contrast at all: same-information transcripts and the neutral task line
only, no privileged player, no informed or anti-informed arm. It can therefore reveal nothing about training origin, and
it leaves the later confirmatory study's data and hypotheses untouched. The design:

- **Training:** OB2's world, the stated-facts `cell` format, the main design's LoRA recipe (rank 32), and OB's smoke
  budget (20,000 transcripts, two passes).
- **Scoring:** section 6's five checks, unchanged, on the 150 practice logs, plus the line-reliance check of B1.
- **Paired control:** the same run on OB2's old `cell` format without the line. This is what separates H-aggregation
  from H-learner for the model that matters: Qwen already reads lists (it passed the AUC) and failed only the gap.
- **Size:** two seeds per format, four runs.
- **Rule, fixed before the runs:** the GPU origin study goes ahead in this format only if both stated-format seeds pass
  all five checks and the line-reliance check. A pass with the line and a fail without it supports H-aggregation for
  Qwen.

**Cost**, from the rate measured in OB's smoke (40,000 transcript passes of about 394 tokens in 883 s on one H100,
about 17,800 tokens a second). The stated OB2 transcripts are about 180 tokens, so training takes about 400 s per run if
the token rate holds. It could take up to about 900 s if per-step overhead dominates at the shorter length. Model fetch
and load and scoring 600 items with two replies each add about 5 to 10 minutes. That makes about 0.25 to 0.4 GPU-hours
a run:

- four runs: about 1.0 to 1.6 GPU-hours, so reserve 2.0 (× 1.3);
- a minimal version (stated format only, two seeds): about 0.5 to 0.8 GPU-hours.

This is the calibration that design section 9 already requires (line 214, "at most 1.0" GPU-hours), brought forward and
made decisive. It falls within the 11.0 GPU-hour cap the design cites. It needs its own short design note with the
rule written before submission.

## Verdict

**Not ready to freeze.** Two blocking findings:

- **B1:** the gate is not specific to telling never-shown from shown-empty.
- **B2:** a pass cannot license the Qwen study, and the screen targets a bottleneck the line does not remove.

There are also three major ones:

- **M1:** the pass rule contradicts the predictions and does not require the licensed world and format.
- **M2:** a failed check does not stop the job.
- **M3:** the time limit is likely too short, and a cut loses the longest cells.

The screen could be frozen as a descriptive CPU study once these are fixed: the B1 line-reliance condition, the B2 and
M1 rewrites of the rule and of its consequence, the M2 exit and the M3 split. The decision about the GPU study should
instead rest on the Qwen3-1.7B-Base contrast-blind smoke described above. Section 6 of the main design needs the B1
specificity addition before the GPU design is frozen.
