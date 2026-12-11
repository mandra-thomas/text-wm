# W6 confirming methodological review

Reviewed: version 3 at commit 142ead2, with the code as it stands there. Nothing was edited, submitted or trained. I ran two light checks:
- Settled-type composition of the probe file.
- Logged takes in 20,000 trajectories at seed 0, for P, PR and S, plus the goal-free tester.

The redesign is substantially sound. Two findings would let the report state something false or unverified. Both need only text and analysis code: no new arm and no extra compute.

## Findings

### BLOCKING

**1. "No settled spillover" can be printed while one settled type spills over almost completely. Earlier finding M2 is only half addressed.**
- **Problem.** `settled_verdict` prints "no settled spillover (90% interval within +-0.05)" from the pooled mean. The report's type check (`W6_analysis.py`, the `opp` list) names only types with the *opposite* sign. That catches cancellation but not dilution.
- **Probe counts (checked).**
  - LR1: 235 retry, 28 locked, 26 carried, 9 other.
  - LR9: 237 retry, 15 locked, 32 carried, 13 other.
- **Example.** Suppose retries show 0. A lock shift of +0.5 at LR1 gives a pooled 0.047. A lock shift of +0.9 at LR9 gives 0.045. If the 90% interval fits inside the margin, the verdict is "no settled spillover", and the locked type is not flagged because its sign matches. This is not far-fetched: B's largest settled effect was on locks (+2.35 and +3.19 nats), and W7's prediction W6-1 is that locks exceed retries.
- **Smallest fix.**
  - Word the verdict "no pooled settled shift of 0.05 or more".
  - Name beside the verdict *every* type whose interval excludes 0, whatever its sign.
  - Let row 2 of section 7 say "no settled spillover" only if every type's 90% interval is inside the margin. Otherwise say "pooled only; not established for …".
  - Update 6.1 and the M2 response.

**2. Row 1's premise (a learner that "started with no goal dependence and reading settled histories correctly") is never checked on the 60 study seeds.**
- **Problem.** Section 1 says what the second stage adds and what the first stage would have had anyway "are separated exactly". But `collect` reads only the `ft` and `scr` stages, so the 60 `pre` runs are never analysed, although they are already scored on the LR1 probes. The only check is one fresh seed (901) in the gate. The report prints neither its readout nor its competence values.
- **Why it matters.** From random weights, settled AUC was 0.62–0.73. After pretraining it was 0.96, with the gate at 0.90. If some seeds' pretraining fails to learn history reading, their spillover means "it cannot read", which section 1 itself calls uninformative. Those seeds could drive tests 3–4. The gate's AUC is also about 79% retries, so a start that never learned locks passes unnoticed.
- **Smallest fix.**
  - Read the `pre` stage in the analysis.
  - Print, over the 60 starts: how many meet the four criteria; the mean goal effect on both scales; and the chance given to settled failures by type, under the naming and the other task lines.
  - Print the same levels for P and PR.
  - Pre-specify that tests 3–4 are also shown on seeds whose start is competent. This selects on a pre-treatment quantity, so it is not outcome selection.
  - If fewer than 54 starts are competent, row 1's wording may not be used.

### SHOULD-FIX

**3. Tests 3–4 partly measure the chosen strength of stage 1. The "no difference" reading and "from the training distribution alone" must say so.**
- **The margin in plain terms.** Suppose P's model misreads a settled history with probability η and falls back on its naming-task success rate. At LR1 that is about 0.59 for naming-task takes against 0.07 for the other (my counts). A 0.05 shift then needs η ≈ 0.10. At LR9 it needs about 0.08.
- **Stage 1 sets η.** Its size was chosen by raising settled competence, and 42% of its naming-task takes are retries. W7's own note says any better-fitted model shows a smaller probability shift. Pretraining does not make spillover impossible or inevitable, but its budget pushes tests 3–4 toward "no difference".
- **In the other direction,** stage 2 hardly rehearses settled failures under P: 49 naming-task retries and 15 locked takes, against 7,965 unsettled takes. A positive result may therefore be forgetting combined with the learned excess.
- **Smallest fix.** Row 2: "does not push this learner, after this much goal-free pretraining, by 0.05 or more". Row 1: add "when history reading was learned first and rarely rehearsed afterwards". Add a sentence to section 4 or 6 saying that stage-1 and stage-2 budgets help determine the size. Say why the margin is 0.05.

**4. The promised gate retry is dead code.**
- **Problem.** `W6_pipeline.sh` runs the final analysis even when the gate fails or `gate.json` is missing, then touches `PIPELINE_COMPLETE`. The second job sees that file and exits "already complete". A gate killed by one crashed worker therefore ends the study, contrary to section 9. A screen left incomplete by broken pools is also never resumed.
- **Smallest fix.** Touch `PIPELINE_COMPLETE` only if the gate failed *without* run errors (or was already retried), or if the gate passed and every run-list line is DONE or skipped by its gate.

**5. Section 7 over-claims in one row and misses outcomes.**
- **Row 5** ("no difference" on the excess): "tests 3-4 … have no training-side cause to explain" is wrong. P against PR is an assigned training difference, so any settled difference *is* caused by training. Say "not explained by an absorbed excess".
- **No row** for the machine verdict "difference, but smaller than the margin", which must not be read as row 1.
- **"The intervals bound the size"** does not apply to "not read".
- **"Different across generators"** gives no reading when one generator is "not determined". Say each generator is read on its own row.
- **"Correctly"** in row 1 should be "competently" (AUC 0.96).

**6. The check that the privileged arm drives the difference is too weak, and tests 1–2 have none.**
- **Tests 3–4.** P at +0.002 (interval above 0) and PR at −0.06 gives a difference of 0.062, read as "settled spillover". *Fix:* require P's own mean to exceed the margin, or to be at least half the difference; otherwise say "largely driven by the replayed arm".
- **Test 2.** Both arms start from an LR1 model that learned the task is irrelevant, and must then learn 0.48 nats of *justified* dependence. If PR under-learns it, PR's excess goes negative. P − PR can then reach +0.4 with P's own excess at 0, and that would also open the expansion. This is the one real way LR1-only pretraining biases an LR9 comparison. *Fix:* apply the same "P's own excess is above 0" check to the verdicts of tests 1–2.

**7. W7's predictions: no primary target is named, and "both starts" is contradictory and incomplete.**
- **Order of events.** W7's predictions were tagged at 06:02, when W6 meant random weights and 4,000 steps. Version 3 came at 06:57. Neither current start is what W7 saw. Scoring both without naming one gives two chances to succeed.
- **Contradiction.** Section 7 says a random-start settled shift "is not evidence for anything".
- **Incomplete.** The run lists have no random-start S, rand or P5 runs. For that start W6-4, and the S and rand parts of W6-2, will print "no data".
- **Smallest fix.** Name the goal-free start as the scored target (W7 says "W6's primary condition"). State that the predictions predate it. Report the random start as a labelled sensitivity check. Ask W7 for one sentence of agreement before any score.
- **Two code differences from W7's rules.** W6-2 says "no type's mean shift", but the "other" type is omitted. A shift below −0.05 is scored "contradicted", although the table counts only a *larger* shift as contradicting.

**8. The sizing disclosure is incomplete, though it does not undermine confirmatory status.** Sizing read only competence of S, random and goal-free models, so the null of P − PR is untouched. Add:
- The full list of configurations and pretraining-data variants tried, including failures.
- The reading that justified stage 2's 2,000 steps. Section 10 claims one but gives none, and this is the most consequential free setting.
- That the tester's follow-up kinds mirror the probe file's own query strata (seen, failed, locked), so stage 1 trains close to the probe distribution.
- That selecting for settled competence favours "no difference" in tests 3–4.

### MINOR

9. **The random-weights table** prints Holm p-values and reading words (`_primary_lines(M["scratch"])`). The report's last line says only the primary family carries them. Drop both columns there.
10. **The difference between the two starts** also confounds pretraining with three times as many updates and five times as much data. Say so in 6.3.
11. **Expansion wording.** Design and code agree on the rule. But section 7's "difference, positive" uses Holm's p ≤ 0.05 and the expansion uses p ≤ 0.0125, so row 1 can hold with no expansion. Add one clause.
12. **Precision.** The settled spreads are for P alone, not P − PR, and come from three seeds, so twice that spread is well within reach. The "0.80" is for a true shift of exactly 0. Quote the 0.02 case too: at B's spread it reads "no difference" 54% of the time. "Not determined" is a live outcome, and the text should say so plainly.
13. **"No learner … can learn a goal dependence"** (section 3) holds for the distribution, and on average over seeds. A single finite model can keep a small one by chance. Add "systematic".
14. **A negative difference inside the margin** is not called small, contrary to 6.1's general statement.

## Checked and found sound

- **The goal-free tester is task-blind (a).** The task is drawn independently. At LR1 the layout draw ignores it, and the action code reads only the history. In 20,000 trajectories, unsettled take success was 0.088 naming, 0.090 other and 0.088 explore. Because task labels are exchangeable with everything else, the expected goal effect over seeds is zero for any learner, even at finite data. At LR9, P and PR share each seed's start, so the contrast is unbiased as a training effect given that start, apart from finding 6.
- **The counts quoted in sections 1 and 3 reproduce.** Naming-task retries 49 (P) and 272 (PR); unsettled success 0.675 and 0.067; carried retakes 1,274 and 127.
- **PR is a valid control for selection.** Its fresh layouts are independent of the actions given the task. The total-effect wording is right.
- **Probability scale with a margin** is the right response to W7's argument. The added leaky learner demonstrates it.
- **Statistics.** Four tests, Holm, 54 of 60 pairs, equivalence only from the margin, and inference stated as conditional on the probes all match the code. Decision changes are counted in both directions.
- **Expansion rule.** It reads only tests 1–2 and is identical in design and code. It is not outcome selection on the settled question, and its contents are labelled exploratory.
- **Gate rates** are chosen by validation loss on arms other than P and PR, with a fresh seed for competence.
- **W7 scoring** otherwise follows the addendum: W6-1's two intervals, W6-3's two parts, W6-4's direction, and W6-5/W6-6 withdrawn.
- **Earlier findings M1, M3, M4, M6–M9, M11, M13, M16–M18 and I7** are genuinely addressed. **M2 and M10** are partly nominal (findings 1 and 6). **I5** is partly undone by finding 4. I did not re-audit the other implementation items.

## Verdict

**Freeze after fixes: resolve findings 1 and 2 first, and preferably 3–8 in the same edit; all are text, analysis or pipeline-script changes, and no further design review is needed if they are made as described.**
