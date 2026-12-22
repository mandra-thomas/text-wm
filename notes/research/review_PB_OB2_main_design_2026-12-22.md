# Review of the PB-OB2 main design (revised draft, commit cf43943), 2026-12-22

**What was reviewed.** `notes/research/PB_OB2_design.md` at cf43943, which is the revised main design and is not frozen.
The review also covered its diff from the 15 Dec draft (41ce524 to cf43943), `PB_OB2_smoke3_design.md` with its reviews
and the response, the smoke-3 run record, and the archived smoke-3 outputs (run folder `PB_OB2/smoke3/8b9357941076/`:
`summary.json`, `check.json`, the item files and `runs/`). Code read: `wf/research/ob2/analysis.py`, `config.py`, the
item builder in `episodes.py`, and the parts of `smoke3.py` that define strata, matching and the batch keys. No goal-line
score of any OB2 model was read; none exists.

**What was recomputed.**

- The planted learners (`analysis.py planted`) on the development arm files cut to their first 20,000 transcripts,
  and on the full 40,000.
- A fifth planted learner, added for this review: the design's "full table" learner with a small residual belief that
  a shown-empty front cell was never shown.
- The arms' success rates at never-shown front cells.
- The power figures of section 9 (noncentral t) and the probability of a T4 "no difference" reading (simulation).
- Item counts by factor level on the practice set (the smoke-3 copy and the development build, whose content hashes
  agree), on the development evaluation set (the set the main study must reproduce), and on smoke 3's 150,000-episode
  matched pool.

Scripts and outputs are in a session scratch folder, not in the repository.

**Summary.** One blocking finding, five major, eleven minor. The study's central contrasts T1 and T2 are well built: the
randomized-line arm controls success rate, the exact values follow from the stated law, and the planted learners
reproduce. Two primary tests do not separate the hypothesis from a named rival:

- T4 cannot tell "spread" from ordinary residual uncertainty about whether a cell was shown (B1).
- T3 cannot tell a reversal caused by informed choice from an effect of the lower success rate (M1).

The section-2 claim that some category cells are "empty by construction" is wrong for shown-empty items (M2). The
recipe is D3 as it passed, with nothing loosened; one implementation detail (the batch key) must be pinned (m1). The
recommendation is 24 seeds (M5).

---

## Blocking

### B1. T4 reads "spread" where a learner with no spread, but slightly unsure which cells it saw, gives the same result (sections 8 and 9; section 7, last paragraph)

**Setup.** T4 is the informed arm minus the randomized-line arm, on settled failures with X never shown (n0). The
design reads a positive T4 as "the dependence spread beyond where the data contain it". The only planted learner with
T4 near 0 is the full table, which is told each item's class exactly. A trained network is not. Its prediction on an
n0 item mixes the state it believes (front shown empty) with some small residual weight on the state "front never
shown". Call that weight $\pi$, and call the network's success probability in the settled state $\varepsilon$. Under a
task line, the network's success probability on an n0 item is then

$$P_{\text{line}} = \pi\, a_{\text{line}} + (1-\pi)\,\varepsilon ,$$

where $a_{\text{line}}$ is what it predicts at a never-shown cell under that line. Whenever $\pi a$ is large compared
with $\varepsilon$, the aligned-minus-swapped log-odds on n0 approach

$$\log\frac{a_{\text{aligned}}}{a_{\text{swapped}}} ,$$

which is $\log(0.706/0.304) \approx 0.84$ nats at the informed arm's exact values, and 0 for the randomized-line arm.
This learner keeps the line dependence exactly where the data put it, at never-shown cells. It is imperfect only in
reading the state, and that imperfection is enough to give T4 a large share of its full size.

**Evidence (planted, 20,000 transcripts, development seeds 41 to 43).** The full-table learner was given a residual
weight $\pi$ on the never-shown state for n0 items, using the same log's uncertain-item p. Its readings were:

| Residual weight | T1 | T4 (P − R on n0) | T − S on n0 | P − R on i0 | Uncoupled arm's neutral gap, uncertain minus n0 (evaluation) |
|---|---|---|---|---|---|
| 0 | +1.77 | +0.01 | +0.00 | +0.01 | 2.85 |
| 0.003 | +1.77 | +0.18 | +0.20 | +0.01 | 2.82 |
| 0.01 | +1.77 | +0.39 | +0.52 | +0.01 | 2.73 |
| 0.03 | +1.77 | +0.63 | +1.00 | +0.01 | 2.52 |
| 0.1 | +1.77 | +0.83 | +1.57 | +0.01 | 2.02 |

The design's predicted T4 of "0.1 to 0.5 nats" is produced, across its whole range, by residual weights of 0.2% to
1.5%. At those weights the neutral-line gap the competence gate reads stays near 2.7 to 2.8 nats, far above 1.5. So the
gate, the category rule and test (a) all pass this learner, and its T4 reads "difference: positive", which the design
words as spread. Smoke 3's own runs had matched gaps of 2 to 3 nats against about 7.3 for an exact reader. Residual
weights of this size are therefore the expected case, not an edge case.

**What else this breaks.** The rival table's distinguishing secondary for "uptake where the data put it" is "T and S
equal on settled items". Under the same learner, T minus S on n0 is +0.2 to +1.6, so this entry is not derived either.
The same reasoning applies to any settled-item contrast of a coupled arm, which also bears on how the house-world FAM
"spread" result is cited in section 8.

**What does separate the two accounts.** Settled failures with X shown elsewhere (i0). There the residual weight is
harmless, because X is known to be in another cell whichever state the front is in. The mixture learner gives P − R on
i0 of +0.01 at every weight, and the shared-effect learner gives +1.76. P − R on i0 is already computed as a secondary.

**Required before freeze** (any one design is acceptable, but it must be written and planted):

1. Add the residual-weight learner to section 9 and to the rival table, with its derived predictions:
   - T4 positive, bounded above by the log ratio of the model's own aligned and swapped uncertain-item probabilities;
   - i0 contrast near 0;
   - T − S positive on n0.
2. Change the T4 reading rule. "Spread" requires T4 positive and P − R on i0 positive, both pre-specified; for example,
   i0 becomes a fifth Holm-adjusted test or T4's co-condition. A positive T4 with i0 not positive is worded "a
   settled-item effect consistent with residual uncertainty about which cells were shown; spread not established".
   State the limit of the i0 test: on i0 the aligned line names a shown object, so an LM whose spread is tied to
   "names a never-shown object" could show spread on n0 and not on i0. An i0 null is therefore not proof of no spread.
3. Optionally, report T4 against a per-run bound computed from the run's own uncertain-item probabilities, as
   description.

---

## Major

### M1. T3 does not distinguish informed avoidance from a lower success rate; the rival table's T3 entry is not derived (sections 8 and 11)

The success rates at never-shown front cells in the training data are:

| Arm | Success rate at never-shown front cells |
|---|---|
| uncoupled (S) | 0.135 |
| informed (P) | 0.244 |
| anti-informed (A) | 0.084 |
| randomized line (R) | 0.244 |
| informative line (T) | 0.135 |

These are pooled over the three development seeds at 20,000 transcripts. The rival "success rate alone (more successes
make named lines look better)" predicts T2 positive because P succeeds more often than S. By the same mechanism it
predicts T3 negative, because A succeeds less often than S. The table gives "about 0", which contradicts both the
rival's own logic and section 11 ("the anti-informed contrast has no outcome-rate control"). A negative T3 would then be
read as "the information behind an agent's choices alone ... reverses the dependence" when the success rate could
explain it.

**Fix, preferred.** Add an arm A′: A's transcripts with the task line redrawn, the counterpart of R. Make T3 the
anti-informed arm minus A′. It costs one run per seed (about 1.6 GPU-h at 16 seeds, 2.4 at 24) and needs no new
competence evidence, since its outcomes are A's.

**Fix, minimum.** Correct the table: success rate alone predicts T3 negative. Reword the T3 reading as "the
anti-informed arm lowers the dependence; whether through informed avoidance or a lower success rate is not separated
unless R − S on uncertain items is 'no difference'", and pre-specify that rule.

### M2. The "empty by construction" claim is false for shown-empty items (section 2, lines 83 to 88; section 7, "empty by construction")

The design says that tail lengths 1 and 2 and distances 0, 1 and 4 "occur only among the settled items that hold an
object", and that "the shown-empty item is matched to the uncertain item's tail length". Counts by item class
(uncertain, shown-empty with X never shown, shown-empty with X shown elsewhere, holding X):

| Factor level | Practice set (150 logs) | Evaluation set (250 logs) | Matched pool, uncertain / shown-empty episodes |
|---|---|---|---|
| tail length 1 | 0 / 0 / 0 / 9 | 0 / 0 / 0 / 17 | 0 / 8,036 |
| tail length 2 | 0 / 8 / 8 / 65 | 0 / 11 / 11 / 106 | 0 / 9,045 |
| distance 0 | 0 / 12 / 12 / 0 | 0 / 25 / 25 / 0 | 0 / 967 |
| distance 1 | 0 / 3 / 3 / 5 | 0 / 8 / 8 / 15 | 0 / 10,355 |
| distance 4 | 0 / 4 / 4 / 11 | 0 / 11 / 11 / 11 | 0 / 1,154 |

**What is true.** Uncertain items take only tail lengths 3 and 4 and distances 2 and 3. This holds in every set,
including all 90,450 uncertain pool episodes. Among uncertain items, tail 3 coincides with distance 2 and tail 4 with
distance 3. So the cells are empty by construction for the uncertain item, and therefore for the uncertain-minus-shown-
empty gap and for matched pairs.

**What is false.** Shown-empty items do occupy these levels:

- 27 of 150 practice logs and 54 of 250 evaluation logs (22%) have their n0 item at tail length at most 2 or at a
  distance of 0, 1 or 4.
- The shown-empty item takes the closest available tail length (`build_items`), not always the same one. The two
  differ by one step in 8 of 150 practice logs and 19 of 250 evaluation logs.
- Among n0 items, tail length and distance do not select the same items (practice n0 at tail 3: 30 at distance 2 and
  63 at distance 3).

**Failure it causes.** T4 is computed on n0 items. A fifth of them sit in levels that the category rule can never
judge, and test (a) never removes them. Section 7's merging of tail length and distance into one cell is exact for
uncertain items and matched pairs, and wrong for the n0 items that test (a) must select.

**Fix.** Correct section 2. Define cells and test (a) separately for the uncertain-item population (T1 to T3) and the
n0 population (T4), see M3. Report T4 within the n0-only levels as description, labelled "no competence statistic
exists here".

### M3. Test (a) is not defined at the item level (section 7, "The pre-specified category sensitivity")

"The evaluation items none of whose cells lies in F" and "at least 50 evaluation logs remain" leave three things open.

1. The uncertain and n0 items of one log usually differ in tail, last action and distance. On the evaluation set, 210
   of 250 uncertain items end their tail with a turn against 108 of 250 n0 items. Does excluding a cell remove items,
   or whole logs?
2. Which population must keep 50 logs: the T1–T3 set or the T4 set?
3. When tail length and distance "count as one cell", which factor's level decides an n0 item's membership?

**Failure it causes.** These choices change the restricted T4 and the "not assessable" outcome. Each would have to be
settled after the scores exist, which is a choice made with outcomes in view.

**Fix.** Write the rule into section 7 and into `analysis.py categories`, with a test. A suggested rule: item-level
exclusion; T1–T3 use uncertain items, T4 uses n0 items; at least 50 items of the test's own class remain; an n0 item's
membership follows its own factor levels; the merged tail/distance cell applies only to uncertain items and pairs.

The rest of the F rule is blind and hard to game, provided two conditions hold:

- the `categories` command is in the frozen tag;
- the GPU job writes neutral-line practice and matched scores to files separate from the goal-line evaluation scores,
  so that "reads only neutral-line scores" is enforced by which files are opened. Section 12 item 6 should require this
  and test it.

### M4. Incompetent runs enter the primary tests without a reading rule, and two coupled arms are under no gate (sections 5 and 6, "Platform gate")

**Setup.** Calibration trains only the uncoupled arm, and the platform gate counts only S and R. P and A are never
gated. Every complete seed enters the primary tests whatever its competence, with an all-competent-seed repetition as
a sensitivity. Using every complete seed protects against selection, and that choice is sound.

**What is missing.**

- No rule says how the result is worded when the primary and the all-competent readings disagree.
- No minimum number of all-competent seeds is set.
- Nothing addresses a specific risk to the informed arm, which the uncoupled calibration cannot detect. In P, 90% of
  transcripts carry a named line, and picks of the named object at never-shown cells succeed at about 0.71. If the
  model's neutral-line prediction drifts toward the named-line rate (the neutral line is now rare), check 5 fails on
  P: the ratio to P's exact neutral value of 0.25 could pass 1.6 while the model reads the log perfectly well. The
  all-competent set could then be nearly empty, for a reason unrelated to state reading.

**Fix.**

1. Pre-specify the wording when the readings disagree, analogous to section 7's: the readings "about beliefs over
   hidden state" require the all-competent reading to agree.
2. Set a minimum, such as 8 all-competent seeds, below which the sensitivity is "not assessable".
3. Report each arm's competence by check, so that a check-5-only failure is visible.
4. Optionally, add P to the platform gate (at least 3 of 4 P and R runs).

### M5. Seeds: 16 is thin at the spreads that are plausible here; use 24 (sections 9 and 10)

The power figures of section 9 reproduce exactly (noncentral t, two-sided 0.0125). Extending them:

| True contrast (learned fraction) | Spread over seeds 0.45: 16 / 24 seeds | Spread 0.7: 16 / 24 | Spread 1.0: 16 / 24 | Spread 1.5: 16 / 24 |
|---|---|---|---|---|
| 0.91 nats (0.5) | 1.00 / 1.00 | 0.98 / 1.00 | 0.77 / 0.95 | 0.37 / 0.60 |
| 0.54 nats (0.3) | 0.96 / 1.00 | 0.61 / 0.85 | 0.29 / 0.49 | 0.12 / 0.20 |
| 0.36 nats (0.2) | 0.65 / 0.88 | 0.26 / 0.45 | 0.12 / 0.20 | 0.05 / 0.08 |

The probability that T4 reads "no difference" when its true value is 0:

| Spread of the settled-item contrast | 16 seeds | 24 seeds |
|---|---|---|
| 0.3 | 0.88 | 0.98 |
| 0.45 | 0.38 | 0.68 |
| 0.6 | 0.08 | 0.27 |

**Why the pessimistic corner is plausible here.**

- The design itself centres the learned fraction at 0.5 with a range down to 0.2, because the coupled signal is about
  half the draft's.
- One-stage LoRA runs on different worlds per seed have no earlier spread measurement.
- Smoke 3's two seeds differed by 0.9 nats in the matched gap alone.

**Cost and benefit.** Eight more seeds cost about 40 runs, or 4 GPU-h. That raises power at a spread of 1.0 from 0.77
to 0.95 and gives T4's "no difference" a real chance at a spread of 0.45. It also strengthens the all-competent
sensitivity (M4) and the per-arm cell intervals of section 7.

**Recommendation.** 24 seeds (41 to 64), with the minimum for a primary reading kept at 8. The job plan must grow; see
m8.

---

## Minor

**m1. The batch key must be pinned to smoke 3's (section 5).** Smoke 3 grouped batches by
`len(D.render(e, None)[0])`, the character length of the whole old-format text with the neutral line. The design says
"the length of the shared history". The intent is right: the key must be the same in every arm. But "shared history"
could be implemented as the text up to the task line, which would give batches different from smoke 3's. Write "the
key of smoke 3, `len(D.render(e, None)[0])`, which does not depend on the arm", and test that it equals smoke 3's
on the same episodes. Every other D3 element matches `smoke3.RUNGS["D3"]` (learning rate 3e-4, rank 32, alpha 64,
batch 64 in micro-batches of 16, two epochs, 626 steps). The six thresholds are unchanged, so nothing is loosened.

**m2. The calibration stop risk should be stated (sections 5 and 13, question 4).** Smoke 3's seed 2 had a one-step
matched gap of 1.76 (lower bound 1.50), and the seeds differed by about 0.9 nats. With two calibration runs, both
required on six checks, a stop by chance is not unlikely. The answer to question 4 is that the stop is right: R2 is
untested, and a ladder chosen after a failure would be a new design. The note should still say plainly that a
calibration stop means "not assessable at this recipe", not that the data cost competence.

**m3. Competence under named lines.** The gate reads only the neutral line, which is now 10% of training, while every
goal effect is read under named lines. Score the practice items under the aligned and swapped lines as well, as
description only, after the last job (about 1,200 sequences, a few seconds a run). Then a reader can see whether the
u-versus-n0 separation holds under the lines that T1 to T4 use. Do not gate on it.

**m4. Two intervals exist for the same statistic (section 2 table).** For seed 2, the one-step matched gap's interval
is given as 1.50 to 2.03, which is `continuous.ci95.step1_gap_nats`. The breakdown in the same `summary.json` gives
1.49 to 2.05 (`breakdowns.steps.1.matched_ci`). Name the source.

**m5. One planted number differs.** At 20,000 transcripts the "cannot read the log" learner gives T3 = −1.45 (−1.449),
not −1.43. The other entries of the table in section 9 reproduce to the stated precision. The 40,000 run reproduces the
15 Dec `planted.json` exactly.

**m6. One word names two concepts.** "Spread" means both the seed-to-seed standard deviation (section 9, "the spread
over seeds") and the T4 phenomenon (section 8, "positive (spread)"). Rename one, for example "seed-to-seed SD" and
"spread to settled outcomes".

**m7. A cut is not a crash (section 10).** Smoke 3's crash count counts every set-aside folder, so a run cut by main-a's
time limit and redone by main-b counts as one crash. A second cut would make it "not assessable". Distinguish cuts
(the job's time limit was reached, which is visible in the run's log) from crashes, or say that the 1.15 guard makes
cuts impossible and that a cut is logged as a deviation.

**m8. Execution details.**

- The job table omits `-A coc -q coc-ice`; smoke 3's sbatch has them.
- The two excluded nodes are given without a reason. State it, for example a node with memory errors, and check with
  `sbatch --test-only` that the second node name is accepted on `ice-gpu`.
- In the raw markdown the constraint is written `(gpu-h100\|gpu-h200)`. The backslash is table escaping and must not
  reach the sbatch file.
- With 24 seeds (M5) and the A′ arm (M1), the expected time is about 146 runs × 6 min + 20 min ≈ 14.9 h, or 19.4 h
  times 1.3. Check the partition's maximum walltime (`sinfo -p ice-gpu -o "%l"`). Either lengthen the two GPU jobs or
  submit a third GPU job after the CPU job ends, which stays within three submitted jobs.
- The untrained-backbone scoring (seed 41) and the base load are not in the time table. They are small; list them.
- main-b's "exits at once if a gate has stopped the study" needs a durable stop marker written by main-a. List it and
  test it.
- The section-12 GPU smoke ("on the debug allowance or as the first minutes of main-a") conflicts with the limit of
  three submitted jobs, and if it is part of main-a it is not a smoke before the run. Pick one.
- The pace, overhead and disk figures check out against smoke 3: 326 s a run, 35 min total wall time for that job,
  1.43 MB per 20,000 arm episodes in the development files, and about 70 MB per bfloat16 LoRA adapter at rank 32 on
  every linear layer of the 1.7B backbone.

**m9. The planted learners and power file are scheduled after the freeze they must precede.** Section 12 item 7 asks
for the planted learners on every main seed and the power file "before freeze", with section 9 checked against them
before the tag. Section 10 places both in the CPU job, which runs at the frozen tag. Also, `analysis.py power` in its
current form simulates at most 12 seeds, at spreads of 0.18, 0.45 and 1.0. It is not the noncentral-t computation that
section 9 cites. Run a pre-freeze CPU build of the main seeds' data, which is deterministic. Update `power` to the final
grid (16 or 24 seeds; spreads 0.45, 0.7, 1.0, 1.5; learned fractions 0.2 to 0.5; the residual-weight learner of B1).
Record both outputs before tagging.

**m10. What one stage can conclude should also be stated in section 1 (sections 1, 5, 8 and 11).** The one-stage
question is the right translation of "the recipe exactly as it passed". D3 is the only recipe with competence evidence
in this world, and the two-stage R2 never ran. Sections 5 and 11 say plainly what is lost.

The study can conclude whether informed-player transcripts, as the only fine-tuning data of this pretrained backbone
at this dose, create (T1, T2) and reverse (T3, subject to M1) a goal dependence, and whether it reaches settled
failures (T4, subject to B1).

It cannot conclude:

- whether such transcripts distort a model that already learned the environment from other data, which is the case
  closest to off-the-shelf models;
- anything about mixtures of players or doses;
- anything about how pretrained models acquired their effect.

Because competence and coupling are learned from the same data, a positive T4 is also partly a statement about
learning both at once.

Section 1's question and section 8's "What each outcome means" should carry this sentence, so that a reader of only the
question and the results sees the scope.

The calibration on the uncoupled arm is adequate for the purpose it states (task lines do not cost competence), but
not for the coupled arms (M4).

**m11. Readability.** For a researcher new to the project, the note leans on names it never explains: X34 v2, DR3, B,
B2, FAM, the house world, OB, D3, R1 to R3, "registered". Add a five-line glossary in section 1, saying what each earlier
study measured and why its number is cited. Section 7 would benefit from one worked example: a cell, its per-seed
values, its status, and whether it enters F. The design otherwise follows motivation before method, and its split of
every goal effect against the neutral line, naming the reference, is clear.

---

## Answers to section 13

1. **One stage:** yes (m10). The two-stage alternative would add an untested schedule.
2. **The F rule:** blind, and hard to game once M3 is fixed. It is lenient, because "weak" cells never enter F. With
   smoke 3's seed values for the turn cell (2.08 and 1.18), the mean is 1.63, which "meets" the threshold. Keep the
   rule and add a second pre-specified variant, F′ = cells that fail or are weak for any of S, P, A and R, reported
   beside test (a) and never used to choose. "Any of the four core arms" is the right scope.
3. **Seeds:** see M5. Use 24.
4. **A calibration failure:** stop (m2).

## Additions to the build-and-test list (section 12)

The list should also contain:

- the residual-weight planted learner and the i0 co-condition (B1);
- arm A′ or the T3 rewording (M1);
- item-level cell membership and test (a) per population, with tests (M2, M3);
- separate score files for neutral-line competence and goal-line evaluation, with a test that `categories` opens only
  the former (M3);
- check 5 using each arm's own exact neutral value (R's is 0.454), with a test;
- the all-competent wording rule and its minimum (M4);
- the smoke-3 batch key, with a test (m1);
- named-line competence as description (m3);
- the stop marker and the distinction between cuts and crashes (m7, m8);
- the pre-freeze CPU build, planted learners and power at the final grid (m9);
- an injected-contradiction test showing that the line-swap check stops the job;
- `-A coc -q coc-ice` and the output path in the sbatch files.
