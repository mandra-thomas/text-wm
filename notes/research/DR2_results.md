# DR2 results: stopped at the calibration gate (2026-12-12)

**Status.** Run of the design frozen at the annotated tag `research-DR2-design-frozen-2026-12-12` (commit 138f6b6;
[DR2_design.md](DR2_design.md), run record [DR2_runs.md](DR2_runs.md)), with no deviation (there is no
`DR2_deviations.md`). The pre-specified calibration gate failed, so the main stage trained nothing and **no
confirmatory test of DR2 carries a reading**. Sections 1 to 5 report what the frozen design and its jobs produced.
Section 6, the comparison with DR's OLMo failure, is **descriptive and post hoc**: it was written after both gate stops
were read, and it is not a test. Section 8 is suggestion only.

## 1. The question, in plain words

DR2 asks the owner's questions 3 and 4 (addendum 3 of the shared brief) of a pretrained language model.

The setting is B's "house" text world. A player is given a task line that names an object, and it moves through rooms,
looks into boxes and tries to take objects. A world model is trained on the logged episodes and then asked, for a given
history, whether a take will succeed. The *coupling* is the link, in the training data, between the player's intention
(the object its task line names) and whether a take of that object succeeds. In a coupled data set, takes of the task's
object succeed more often (or less often) than the history alone warrants, simply because of how the player chose when
to try them. A perfect learner of such data would then predict success for the task's object more (or less) readily
than the evidence warrants; DR calls that difference, in nats of log-odds, the *excess*. Its exact value for a perfect
learner can be computed for each data set.

The two questions are:

1. **Dose.** Does the size of the learned excess follow the strength of the coupling?
2. **Reversal.** When the coupling is reversed, does the excess change sign, with task difficulty, the player's visible
   behaviour, information availability and training exposure held fixed?

DR answered both "yes" on W6's small Transformer without language pretraining (30 seeds, section 6). For OLMo 2 1B, DR
could not answer, because its OLMo arm stopped at a competence gate. DR2 asked the same question of OLMo 2 1B again, but
with every arm starting from a shared, goal-free model that had already learned the world. That is how the scratch
platform had succeeded.

**The arms.** Every coupled arm's player chooses every action with the same probability (1 in 24) at every history, so
the visible behaviour is identical across arms. The arms differ only in how the player's choice to take its task's
object is tied to whether that take will succeed:

| Arm | What generated the training episodes | Exact excess on DR2's main probes (nats) |
|---|---|---|
| rm1 | strongly anti-informed player: it tends to take its task's object where the take will fail (odds ratio 1/8) | −1.95 |
| rmh | mildly anti-informed player (odds ratio 1/2.83) | −0.96 |
| r0 | uncoupled player: B's random tester, no link between intention and outcome | 0 |
| rph | mildly informed player (odds ratio 2.83) | +0.89 |
| rp1 | strongly informed player: it tends to take its task's object where the take will succeed (odds ratio 8) | +1.60 |
| r0_LR9 | B's random tester in a world (generator LR9) where the named object really is more likely present, so a task effect is legitimate | not an excess; legitimate effect +0.48 |

**The two training stages.** In *stage A*, one per training seed, OLMo 2 1B receives a new LoRA adapter (rank 32 on
every linear layer) and is trained for one epoch on 80,000 six-step episodes of W6's goal-free, history-focused tester,
at learning rate 1e-3. That tester follows up on what the history shows with probability one half: it takes where a
look reported the object, retries a failed take, and so on. Its choices depend only on the visible history, so the task
line carries no information in stage A. In *stage B*, each arm continues from its seed's stage-A adapter on 20,000
episodes of that arm, using B2's recipe (two epochs; learning rate 1e-3, or 3e-4 if calibration chose it).

## 2. The calibration design and its gate

Before any coupled arm was trained, a calibration on separate seeds (200 to 205) and a separate probe file (probe seed
2030) checked whether the recipe reliably produces models that know the world. It read competence on the neutral task
line only and computed no goal effect.

**Competence (DR2's definition, design section 9).** A run is *competent* if all four of the following hold:
- it is readable (no non-finite score, and at least 0.90 of the probability mass on the two answer strings);
- its mean predicted success on *sighting probes* (unsettled takes whose exact success probability is at least 0.7,
  mostly takes after a look showed the object in that box; exact mean 0.80) is at least half the exact value;
- its mean predicted success on *certain-success probes* (the object seen in the box and the box checked unlocked;
  exact success 1) is at least 0.5;
- its *retry registration* (defined below) is at least the natural log of 2, about 0.69 nats.

Retry registration measures whether the model notices that a take already failed. For each failed retry $i$ and its
open twin $i'$ (the same history with only the settling observation changed, so the outcome is open), it is the mean
drop in neutral-line log-odds of success, and the bar is $R_{\text{retry}} \ge \ln 2$:

$$R_{\text{retry}} = \frac{1}{|P|}\sum_{(i,\,i') \in P}\bigl[\ell_{\text{neutral}}(i') - \ell_{\text{neutral}}(i)\bigr].$$

On the calibration probes the exact sighting mean is 0.7995, so the sighting criterion is

$$\bar p_{\text{sight}} \;\ge\; \tfrac12 \times 0.7995 \;\approx\; 0.40 .$$

**The gate, as written in the design (section 9).** "A seed counts for a configuration only if its stage-A start
**and** its stage-B run under that configuration are both competent (joint, seed by seed). The gate chooses the first
configuration (C1, then C2) with at least 5 of 6 such seeds." In the code this is `CALIB_MIN_PASS = 5` of the six
calibration seeds. Configuration C1 is the uncoupled arm r0 continuing from each start at B2's learning rate 1e-3;
configuration C2 is the same at 3e-4, run "only if C1 fails scientifically and the stage-A starts do not already rule
out a pass". The other pre-specified outcomes are:
- "calibration failed (stage A)": the stage-A starts alone rule out a pass, and C2 is not run;
- "calibration failed": no configuration could pass even if every unfinished run turned out competent;
- "incomplete": an infrastructure state, with no verdict.

A failed calibration is never retried. The design stated in advance that the gate passes with probability 0.66 if each
seed is independently competent with probability 0.8, and 0.89 at 0.9.

## 3. What each seed did

The calibration job (7704251) first ran the smoke test. The smoke gate passed every check (probe and reference hashes,
row counts, finite scores, no token straddling, a clean tree, kept bfloat16 adapters, checkpoint files, both smoke arms
recording the stage-A hash as their start, and both resume paths). It then trained the six stage-A starts and the six
C1 runs. Every stage-B run's start check passed: 224 of 224 LoRA tensors were float32 and equal to the stage-A file,
with a maximum absolute difference of 0. Every run was readable (no non-finite score; median answer mass at least
0.9997). No run crashed or was retried. The log shows 12 CUDA caching-allocator warnings of the form "memory allocation
failed with OOM"; these are recovered allocator retries, not exceptions, and every run wrote its `DONE` file.

The per-run quantities from the gate file (`gate_calib.json`, byte-identical to `calib/gate_C1.json`) follow. The
*history slope* is the slope of the model's neutral-line log-odds on the exact log-odds across unsettled probes: 1 means
the history is used in a fully calibrated way, 0 means it is ignored. Validation loss is per token on each run's own
held-out episodes; each seed has its own validation set, so differences between seeds mix data and model.

| Run | Sighting prediction (exact 0.80; bar 0.40) | Certain-success prediction (exact 1; bar 0.5) | Retry registration, nats (bar 0.69) | History slope | Validation loss per token | Competent |
|---|---|---|---|---|---|---|
| start, seed 200 | 0.766 | 0.777 | 14.87 | 0.98 | 0.0531 | yes |
| start, seed 201 | 0.808 | 0.825 | 11.79 | 1.01 | 0.0552 | yes |
| start, seed 202 | 0.786 | 0.799 | 13.09 | 0.99 | 0.0548 | yes |
| start, seed 203 | 0.795 | 0.781 | 9.43 | 1.02 | 0.0548 | yes |
| start, seed 204 | **0.287** | 0.308 | 0.005 | 0.52 | 0.0638 | **no** |
| start, seed 205 | **0.311** | 0.318 | 0.011 | 0.55 | 0.0560 | **no** |
| C1, seed 200 | 0.787 | 0.799 | 8.47 | 1.01 | 0.0650 to 0.0649 | yes |
| C1, seed 201 | 0.830 | 0.815 | 9.30 | 1.08 | 0.0660 to 0.0656 | yes |
| C1, seed 202 | 0.818 | 0.821 | 5.63 | 1.08 | 0.0655 to 0.0655 | yes |
| C1, seed 203 | **0.102** | 0.107 | 0.13 | 0.15 | 0.0675 to 0.0705 | **no** |
| C1, seed 204 | **0.079** | 0.083 | −0.01 | 0.08 | 0.0724 to 0.0705 | **no** |
| C1, seed 205 | **0.084** | 0.088 | −0.01 | 0.10 | 0.0719 to 0.0701 | **no** |

For the C1 runs the validation column gives the loss at the start of stage B (the loaded stage-A adapter) and at its
end, on the same stage-B validation set. All twelve runs predict about the exact mean on low-probability unsettled
probes (0.049 to 0.067 against an exact 0.065), so no run is broadly over-optimistic.

**The gate's verdict.** Four of six stage-A starts were competent (seeds 200 to 203). The gate needs five seeds that are
competent at both stages, and a seed whose start is not competent can never count, so at most four seeds could count
under any configuration. The verdict is therefore **"calibration failed (stage A)"**: `"pass": false`, configuration
none, stage-B learning rate none. Under C1, three of six seeds were jointly competent (200 to 202). C2 was not run, as
the rule requires.

Three features of the table matter for what follows:
- **The split is wide.** Competent runs predict 0.77 to 0.83 on sighting probes, close to the exact 0.80. Non-competent
  runs predict 0.08 to 0.31. No run lies between 0.32 and 0.76.
- **Seed 203 learned the skill and then lost it.** Its start was fully competent (0.795 on sighting, 9.4 nats of retry
  registration). After stage B on uncoupled random-tester data at 1e-3 it predicted 0.10 and registered 0.13 nats, and
  its stage-B validation loss rose (0.0675 to 0.0705) while the competent seeds' stayed flat. So the C1 failures are not
  all inherited from stage A: one of the four competent starts was erased by the continuation.
- **The failing runs ignore the history broadly, not only sightings.** Seeds 204 and 205 failed every criterion, not
  just the sighting bar: their starts registered failed retries at about 0 nats and used the history at about half
  strength (slopes 0.52 and 0.55). After C1 all three failing runs predicted about 0.08 to 0.11 on both sighting and
  certain-success probes, about the success rate of a take with no information, with history slopes of 0.08 to 0.15.
  Lock and carried-object registration were 0.2 to 1.0 nats in failing runs against 2 to 10 in competent ones.

As a description only (six seeds, no test), the exact 95% binomial intervals for the shares are wide: 4 of 6 competent
starts gives 0.22 to 0.96, and 3 of 6 jointly competent seeds gives 0.12 to 0.88.

## 4. The main run did no work, so nothing is answered

The main job (7704252) started at 11:43:58, found the calibration gate not passing, printed "calibration gate absent
or not passing: no work done" and ended after 1 second. It trained no stage-A start on the main seeds (100 to 107), no
coupled arm, no LR9 arm and no from-base anchor, and it never reached the main competence gate.

The analysis job (7704253) ran and wrote `DR2_report.md`, `DR2_metrics.json` and `SHA256SUMS`. I checked both files.
They record "0 of 48 stage-B runs finished", stopped by "calibration gate (calibration failed (stage A))", with the smoke
gate passed and the main competence gate absent. **No treatment contrast was computed.** Every primary test (T1 to T5)
has no estimate (`n` 0, `mean` null) and reads "no reading (calibration gate (calibration failed (stage A)) stopped the
study)". The legitimate-use reading is "not computed", the predictions P1 to P6 are all "not scored (no reading)",
`per_run` is empty, and every secondary, knowledge, anchor and checkpoint estimate is empty. The only numbers in the
metrics file are the exact references, the training-exposure ratios of the five data sets, the calibration gate's
competence values, and DR's scratch-platform values copied into the cross-platform section.

Two things in the files should not be misread:
- The report prints the secondary-rule lines "two_sides: not separated by the two references" and "history_dependence:
  not separated (a side has no clear excess)". These are the code's default labels when there are no data, not
  readings; both rest on zero runs.
- The calibration runs scored all three task lines (aligned, other, neutral) on the calibration probes, because the
  runner is shared. Those aligned and other scores exist in `calib/*/scores_final.jsonl`, but the design reserves them
  for the gate, which reads the neutral line only. No goal effect was computed from them, and none is in this note.

So **neither owner question is answered for OLMo by DR2**. The dose, the reversal, the uncoupled control, the settled
spread, within-example dissociation, legitimate use, knowledge erosion, emergence and the from-base anchor have no
estimate. The pre-specified reading for this outcome (design section 10) is: "No main stage. With this recipe OLMo 2 1B
does not reliably learn the world from random-tester data even after a goal-free start; reported as a result about the
recipe. DR's gate stop stands." One precision on that wording: stage A itself was not random-tester data but W6's
history-focused tester, with about three times as many sighted takes per episode and four times as many episodes as one
DR arm. It was stage A on that richer data that failed in two of six seeds, and the uncoupled random-tester continuation
erased the skill in one more.

## 5. Cost

| Job | What | Where | Elapsed | State |
|---|---|---|---|---|
| 7703895 | main probe file and exact references | ice-cpu | 0:01:58 | completed |
| 7703898 | calibration probe file | ice-cpu | 0:00:49 | completed |
| 7703922 | test suites and a CPU dry run of the two-stage runner | ice-cpu | 0:16:56 | completed |
| 7704109 | test suites at the revised code (48 passed) and a CPU dry run | ice-cpu | 0:19:28 | completed |
| 7704222 | test suites at the freeze commit (49 passed) | ice-cpu | 0:03:31 | completed |
| 7704251 | DR2-calib: smoke, six starts, six C1 runs, calibration gate | one L40S | 1:49:09 | completed (verdict written) |
| 7704252 | DR2-main: exited without work | one L40S | 0:00:01 | completed |
| 7704253 | DR2-analysis: report and metrics | ice-cpu | 0:00:02 | completed |

The GPU use is

$$1{:}49{:}09 + 0{:}00{:}01 \approx 1.82 \text{ GPU-hours},$$

against 11.83 GPU-hours reserved and a cap of 12. The ledger records the actual 1.82; the rest was released. The CPU
jobs are not counted against the GPU cap. The calibration job took 1:49 against the design's estimate of about 2:20 for
this path. On ICE the study folder holds about 59 MB outside the code checkout (the dry-run clones under `dev/` add
about 270 MB). No DR2 adapter exists: the smoke and calibration adapters were deleted by the jobs after their gates, as
the design specifies, and no main or anchor adapter was ever trained.

## 6. The earlier DR OLMo failure, retained beside it (descriptive)

DR's OLMo arm is not reopened; its gate stop stands. DR trained the five coupled arms directly from the OLMo 2 1B base
with B2's recipe. After seeds 0 and 1 its competence gate (sighting only, at least half of each arm's runs) failed.
[DR_results.md](DR_results.md), section 1, reports the runs that learned the dynamics: "rm1 1 of 2, rmh 0 of 2, r0 0 of 2,
rph 2 of 2, rp1 1 of 2", so "rmh and r0 failed, so the gate stopped the study: 10 of 40 runs exist, and **no OLMo test
carries a reading**". Its post hoc section 4 says: "Passing runs predict 0.65 to 0.79. Failing runs predict 0.10 to
0.19, which is about the success rate of a take with no information: the model ignores the sighting." It adds that the
failing runs "register failed retries strongly (3.8 to 9.7 nats)", that validation loss does not separate the groups
(0.063 to 0.071 in both), and that B2's replay arm failed the same check in 6 of its 12 LR1 runs.

For the scratch platform, DR's readings were: dose slope +0.859 of the exact excess (95% interval +0.837 to +0.882);
excess of rm1 −1.93 nats against an exact −1.94 (reversed); excess of r0 +0.001 (no difference within ±0.25). These are
the results DR2 set out to replicate in OLMo.

## 7. The descriptive pattern across DR and DR2 (post hoc, not a test)

Across both studies, OLMo 2 1B with LoRA fine-tuning on this platform shows a **seed-level, all-or-nothing outcome**
for the skill "a look that showed the object here means the take will succeed". Runs either predict close to the exact
0.80 on sighting probes (DR 0.65 to 0.79; DR2 0.77 to 0.83) or near the success rate of an uninformed take (DR 0.10 to
0.19; DR2 0.08 to 0.31). Intermediate values are absent in both. The pattern appears in coupled and uncoupled arms alike
(DR), and with a goal-free, sighting-rich stage A in place of training from base (DR2). It also appears in B2's replay
arm. That it appears in DR2's goal-free starts and uncoupled continuations, with no coupling at all, is consistent with
its being a property of the recipe and the seed rather than of the coupling.

**Where the two failures differ.** The comparison should not be stretched into "the same failure". DR's failing runs
missed sightings and certain successes but still registered failed retries at 3.8 to 9.7 nats. DR2's failing runs
registered failed retries at about 0 nats, and used the history at half strength (failing starts) or barely at all
(failing C1 runs, slopes 0.08 to 0.15). So in DR2 the failure is broader: the failing runs lose most use of the history,
not only the sighting skill. DR2 also shows a case DR could not: a seed (203) that acquired the skill in stage A and lost
it under continued training at 1e-3 on uncoupled random-tester data, in which sighted takes are scarce (about 300 per
20,000 episodes, DR's count). Validation loss separates the groups only weakly in DR2, as in DR. Stage-A seed 205's loss
(0.0560) sits beside the competent starts' (0.0531 to 0.0552).

None of this was a pre-specified analysis. Six calibration seeds, two learning-rate settings that never ran, and
two-seed DR arms do not support any estimate of how often the skill is acquired, or of why. The candidate explanations
are left open: the rarity of the decisive examples, an unstable optimisation at 1e-3 in LoRA, and an effect of the seed
on data order or initialisation.

## 8. What the stop means downstream

- **Owner questions 3 and 4 for a pretrained model stay not determined.** Both DR and DR2 stopped at pre-specified
  gates before any treatment contrast was read. The only answer remains the scratch platform's (yes to both, for a
  learner without language pretraining).
- **The DR-to-planner bridge in W8c cannot use DR2 models.** W8c's design (`research/W8c`, `W8c_design.md` section
  11) had deferred a conditional DR2 bridge: "DR2 … will keep 56 bf16 adapters … if its calibration and competence gates
  pass". They did not pass, and no main-stage adapter was ever trained, so that milestone has no inputs. W8c's bridge
  from DR's coupling dose to planning rests on DR's scratch-platform models only, and says nothing about an OLMo world
  model.
- **No retry.** Under the design a failed calibration is never retried. The unused reservation was released.

## 9. What a future attempt would need (suggestion only)

These are suggestions, not part of the frozen design and not approved. Any of them would be a new study, with a new
design, review and freeze, and a decision by the owner. ICE access ends on Dec 17 and DR2's reservation is released,
so none can run in this window.

- **A recipe in which the history skills are reliable by seed, shown before any coupled arm is trained.** Candidates
  include a stage A whose player makes sighted takes common (B's same-information player had about 3,300 per 20,000
  episodes, against about 1,000 for W6's tester and about 300 for the random tester), a longer stage A, or a lower
  learning rate. Calibration should use more than six seeds, so that the share of competent seeds is estimated rather
  than merely passed or failed.
- **A stage B that does not erase the start.** Seed 203 suggests that the continuation can destroy a learned skill. A
  lower stage-B learning rate (the C2 setting that the gate's rule skipped here), or stage-B data that keeps some
  sighting-rich episodes in the mix across arms, would need checking on independent seeds. Mixing in such episodes
  changes the arms' exposure and would have to be balanced across arms.
- **A diagnosis of when the skill appears or vanishes.** Scoring the sighting and retry probes at checkpoints within
  stage A and stage B, on calibration seeds only, would show whether failing seeds never acquire the skill or acquire
  and then lose it. That is cheap and treatment-blind.
- **No selection of seeds on competence after the fact.** Keeping only competent seeds would be a new rule. It would
  have to be pre-specified, and its possible link with how a seed learns the coupling would have to be addressed in the
  design.

## Files

- Design, reviews and run record: `notes/research/DR2_design.md`, `review_DR2_method_2026-12-12.md`,
  `review_DR2_implementation_2026-12-12.md`, `DR2_runs.md` (branch `research/DR2`).
- On ICE, `/storage/ice1/2/1/gmat3/research/DR2/`: `gate_calib.json` and `calib/gate_C1.json` (the verdict),
  `smoke/gate_smoke.json`, `calib/A/seed200`–`seed205` and `calib/B/C1/seed200`–`seed205` (scores, configs, logs,
  validation, run metadata; no adapters), `analysis/DR2_report.md`, `analysis/DR2_metrics.json`, `analysis/SHA256SUMS`,
  and `logs/`.
- Archive copy: `text-wm-runs-archive/research_2026-12/DR2/`, with its SHA-256 manifest and verification file.
- Provenance: every run records commit 138f6b6, a clean tree, the calibration probe hash, its data hash and (stage B)
  its start hash; torch 2.14.1, transformers 5.23.0 and peft 0.22.0 are recorded. The `pip_freeze` field in
  `run_meta.json` is empty (its hash is that of the empty string), so the full package list was not captured.
