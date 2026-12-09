# Confirming review of the selective-invariance design, version 2 (2026-12-09)

**What was reviewed.** Version 2 of the design at b42bcab on `research/selective-invariance`, including the design note
(sections 0 to 14, with the response table in section 13 and the open risks in section 12), the revised CPU code
(`arms.py`, `metrics.py`, `items.py`, `world.py`, `toy.py`, `SI_toy_pilot.py`), the committed toy output
`si_toy_pilot_v2.json`, and the new GPU side: `data.py`, `run.py`, `tokcheck.py`, `analysis.py`, `SI_gate.py`,
`SI_budget.py`, `SI_build_probes.py`, `SI_analysis.py`, `SI_guard.sh`, `SI_job.sbatch` and `SI_submit.sh`.

This review is anchored on the first review (`review_si_2026-12-09.md`). The design's own tests pass (33 of 33, in
about a minute). No B grid output was read, no GPU or cluster was used, and nothing in the design or its code was
changed.

**A note on the worktree.** While this review was being written, the worktree held uncommitted changes by the design
agent to `SI_build_probes.py` and `test_si_gpu.py`: rounding floats so that the probe hash does not depend on the
numpy build, found in the ICE dry run. They are not part of what was reviewed and were not committed here.

**How it was checked.** CPU scripts in `notes/research/review_si_confirming_2026-12-09_checks/`, run from the repository
root with the project's Python:

| Script | What it checks | Time |
|---|---|---|
| `c1_nsel.py` | settled share, step-position matching and copy counts of the new non-selective arm, three seeds | 20 s |
| `c2_type1.py` | the matched-dependence comparator's type-I rate, using the design's own simulation logic and toy output, with null arms over the whole dose grid | 110 s |
| `c2_fixes.py` | a candidate fix (a local identifiability rule): its type-I rate, and its power when the tested arm really is selective | 45 s |
| `m_gates.py PROBES` | the stage-1 competence and template-code gates on the toy's natural arm, under same-information and tester logging | 45 s (six cores) |
| `m_sizing.py` | what the sizing rule returns as the pilot report calls it | 6 s |

`m_gates.py` reads the probe sets that `SI_oracle_demo.py --probes FILE` writes.

## Verdict: do not freeze in the current state; freeze once the five blocking fixes below are made

Every point of the first review is answered in substance, and most are fixed correctly. Two problems remain that
matter.

1. **The new comparator is unreliable outside the region the design simulated.** The design's type-I simulation put
   the null arm only between doses 1/16 and 1/4, where the toy's selective arm happens to land. If the tested arm's
   dependence lies between doses 1/4 and 1, a purely non-selective arm passes the comparator with both preconditions
   22% to 51% of the time at toy noise. This is critical for the confirmatory rule, although no pilot run depends on
   it.
2. **Two stage-1 gates would stop the pilot for reasons unrelated to the question.**
   - The competence gate's AUC includes the 400 locked twins, which the design says are only a diagnostic. On the
     design's own toy it fails on every natural-arm seed: AUC 0.72 against a threshold of 0.90, and 0.97 without the
     twins.
   - The template-code check measures the inappropriate dependence under study as much as it measures learning of the
     code.

Add to these one implementation bug in the pilot report: the sizing rule is fed the twins' noise, so it would always
say "do not run the confirmatory stage". Each fix is a few lines of CPU code and text.

- **Fixes 1 to 4** do not need another review if they are made as specified.
- **Fix 5** (the comparator) should come with a rerun of the type-I simulation over the whole grid, attached to the
  freeze commit. An alternative that avoids changing code is to state in the frozen note that the confirmatory
  comparator rule is provisional and will be re-specified before any confirmatory stage. The pilot runs do not
  depend on that rule.

---

## 1. The first review's critical and major points

| Point | Status | Evidence |
|---|---|---|
| C1: the non-selective arm was mostly selective | **Fixed** | `c1_nsel.py`, seeds 0 to 2. Settled share of touched steps: 15% to 17% at 1/16, 16% to 17% at 1/4, 15% to 16% at 1. Mean step 3.66 to 3.68 against SEL's 3.67 to 3.68. Per-step counts within 0.8 of the dose times SEL's count. Copy counts equal SEL's at dose 1. No SEL copy repeats its episode's line (0 of about 4,000 per seed) |
| C2: the interpolated frontier was biased | **Replaced, but the replacement has a new failure** | Section 2 below |
| M1: the legitimate-use margin was below the noise | **Fixed** | Reproduced: the paired SD of the task gain against N is 0.19 margins against 0.74 for the full loss (SEL), and 0.39 against 1.41 for NSEL@1/8. See the identity below |
| M2: the sizing rule would mostly refuse | **Fixed in metrics.py; broken in SI_analysis.py** | Section 3, B3 |
| M3: the readings table turned non-rejection into claims | **Fixed** | No row turns a failure to reject into a positive statement. Missing: an order of precedence when two rows apply (for example "not selective" and "extra exposure" at once) — minor |
| M4: twins sparsely supported and past the training length | **Fixed** | Rebuilt pilot file: twin histories have 2 to 5 steps (132, 164, 266 and 238 probes), so no queried take is past the sixth action. H1 is 600 reploc probes (200 each of retry, carried and elsewhere). The twins are exploratory. **But** the competence gate still gates on the twins (B1) |
| M5: the template code was neither gated nor given a reading | **Gated, but the check is confounded** | Section 3, B2. The tokenization check is in `tokcheck.py` and in the smoke gate; I could not run it without the tokenizer |
| M6: staging and seeds | **Fixed** | Stage 1 trains N only. Pilot seeds are 0 to 2, the hyperparameter seed 900, the smoke seed 901, validation seeds 10,000 plus the training seed, confirmatory seeds 100 onward, so there is no overlap |

**Why the task gain is sound.** For one probe, write $L$ for the full excess loss (the mean KL divergence from the
oracle under the two informative lines), $G$ for the task gain and $V$ for the task's information value. Write
$\bar\pi$ for the mean of the oracle's two values and $\bar p$ for the mean of the model's. Then, exactly,

$$
L = (V - G) + \mathrm{KL}\big(\mathrm{Bern}(\bar\pi) \,\|\, \mathrm{Bern}(\bar p)\big).
$$

The last term is pure history-reading error: it compares the model's task-averaged prediction with the truth. So $G$
is the full loss with that error removed, which is why its seed noise is about a quarter of the loss's. I also checked
numerically (20,000 random cases) that $G$ can never exceed $V$ when the model's two predictions must average to its
own centre. So a model that reads histories badly cannot inflate its task gain by leaning on the task line, and the
non-inferiority test on $G$ cannot be passed through worse history reading.

**Probe hash.** The local build reproduces the design's SHA-256 (`400d439e…`, numpy 2.4.6). The ICE dry run found a
cross-build difference, and the uncommitted fix (rounding floats to 10 decimals) addresses it. Note that the job
compares the probe file only with the `.sha256` file written beside it on the cluster. The expected hash should be
committed in the tagged tree and checked by the job (minor m3).

---

## 2. The matched-dependence comparator (the coordinator's points a and b)

**What the design does.**

- The pilot runs NSEL at doses 1/16, 1/4 and 1.
- A rule that reads only dependence (`metrics.match_dose`) interpolates in log2 dose to find the dose whose
  dependence matches SEL's.
- The confirmatory stage runs NSEL at that dose and compares SEL's task gain with it directly.

Two preconditions guard the comparison. **Identifiability:** in the pilot, NSEL at full dose must reduce N's
dependence by at least 0.02. **Equivalence:** the 90% interval of the dependence difference between SEL and the
matched arm must lie within a quarter of SEL's observed reduction, and never tighter than 0.005.

**What I confirmed.**

- The rule reads dependence only. It never reads gain or loss, and it uses no outcome of the contrast it feeds.
- Using pilot means from the same seeds as SEL is fine, because the confirmatory stage reruns everything on fresh
  seeds.
- Rerunning the design's own simulation reproduces its numbers: worst case 0.060 here against the reported 0.069, at
  toy noise, null dose 0.18, 12 seeds.
- On H1 the design reports 0%. That is vacuous: in the toy, H1's dependence does not move with dose, so
  identifiability always fails and the comparison is never made.

**What breaks (critical for the confirmatory rule).** The simulation put the null arm only at doses 0.08, 0.125 and
0.18, all between the grid's 1/16 and 1/4, where the toy's selective arm landed. I moved the null arm into the gap
between 1/4 and 1, which the GPU grid also covers. Same logic, same toy curves and noise; `c2_type1.py`, 3,000
replications per cell. The full rule then rejects falsely (both preconditions, 8 or 12 seeds) at:

| Null dose | Toy noise | Twice toy noise |
|---|---|---|
| 0.35 | 0.38 to 0.46 | 0.08 to 0.19 |
| 0.5 | 0.45 to 0.53 | 0.07 to 0.18 |
| 0.7 | 0.23 to 0.28 | 0.04 to 0.08 |

Adding doses 1/8 and 1/2 to the grid does not cure it: 0.48 at null dose 0.5. Making the tolerance a fixed 0.005
removes the false positives, but only because the match then never passes, so power is zero too. The same pattern
appears on an "identifiable H1", built by scaling the twin curves so that N's dependence is 0.06.

**Why.** In the toy, dependence flattens with dose: on the twins, 0.100 at 1/4, 0.083 at 1/2 and 0.078 at 1. The task
gain keeps falling: 0.0222, 0.0209 and 0.0199. Where dependence is flat, matching on it cannot pin down the dose. Pilot
noise, linear interpolation of a convex curve, and clipping at the top of the grid all push the chosen dose upward. A
higher dose has lower gain, so the comparison favours the tested arm.

The equivalence check does not catch this, because the tolerance is set as a share of the reduction, not in gain
units. Between doses 1/4 and 1, a dependence mismatch of 0.021 (the twin tolerance in the toy) corresponds to about
0.0022 nats of gain, about one whole margin. Between 1/16 and 1/4, the same mismatch costs about 0.13 margins. The
global identifiability precondition holds throughout, because NSEL@1 moves the twins by 0.15.

**The smallest fix that works (`c2_fixes.py`).** Add a *local* identifiability precondition with two parts:

- the matched dose must be interpolated between two grid doses, not clipped at either end;
- the pilot mean dependences at those two doses must differ by at least two standard errors of that difference, and
  by at least the match tolerance.

Otherwise, "selectivity not determined". With this rule:

- **False positives:** the worst case over null doses 0.08 to 0.7, noise ×1 and ×2, and 8 or 12 seeds is 0.073. That
  is the design's own admitted level of about 0.07. Every cell is at 0.054 or less except null dose 0.35 at toy
  noise (0.071 and 0.073).
- **Power:** at the toy's selective-arm position (dose-equivalent 0.134) with a true advantage of one margin, the
  probability of passing the comparator is 0.51 to 0.68 at toy noise, the same as without the rule. At twice the
  toy's noise it is 0.02 to 0.07 against 0.03 to 0.10 without the rule, so the rule costs little power where the
  comparison is meaningful.

A more principled alternative is a tolerance in gain units: the local slope of gain against dependence, read from the
pilot grid, multiplied by the dependence tolerance, must stay below a fixed share of the margin. The rerun should
place null arms across the whole grid, not only where the toy's SEL landed.

---

## 3. Blocking problems (fix before the freeze tag)

**B1. The competence gate still gates on the twins (major; it would stop the pilot).**
`analysis.competence` computes the AUC of unsettled probes against *all* settled failures under the neutral
uninformative line. That set includes the 400 locked twins and the 35 inferred-locked probes. Locked takes appear 8 to
13 times per seed under a neutral line in training, so a learner that does not read a locked check ranks the locked
twins with the successes. On the design's own toy natural arm (`m_gates.py`, seeds 0 to 2):

| Measure | Toy result | Threshold |
|---|---|---|
| AUC, all settled failures | 0.722, 0.719, 0.717 | 0.90 |
| AUC, twins removed | 0.977, 0.973, 0.970 | 0.90 |
| KL to the oracle against the blind baseline | 0.46 to 0.47 (passes narrowly) | 0.5 |

The toy v2 run reports the existence and template checks but never ran the competence gate, so this went unnoticed.
The design says twin discrimination is a diagnostic, not a gate (section 8.1).

**Fix:** compute the competence AUC (and preferably the KL) on non-twin probes, with H1 and the inferred-locked probes
as the failures, and report the twin AUC beside it.

**B2. The template-code check is confounded with the phenomenon (major; it can stop the pilot for the wrong reason).**
The check calls the code learned when N's use slope under template-U lines is at most half its slope under
template-I lines. But the U slope is the aligned-minus-other shift on unsettled probes where the oracle says the line
carries nothing. That is inappropriate dependence on unsettled probes, the same kind of thing the study measures.

Same toy learner, same code, two logging policies (`m_gates.py`):

| Logging | Ratio of U slope to I slope, seeds 0 to 2 | Direct code-reading slope |
|---|---|---|
| Same-information | 0.57, 0.44, 0.38 (the pooled 0.46 passes by a hair) | 0.94 to 1.03 |
| Uniform tester | 0.24, 0.05, 0.21 | 1.15 to 1.25 |

The code is learned equally well in both rows. The U slope differs because the same-information policy creates the
composition dependence that the theory note describes (section 3.3). The direct code-reading slope is the model's
aligned-line prediction under template I minus that under template U, regressed on the oracle's same difference, on
informative unsettled probes.

So a language model that has learned the code perfectly but shows strong inappropriate dependence, which is the case
the pilot wants, is more likely to fail this gate. And the gate's reading, "within-model crossing not achieved", would
then be wrong.

**Fix:** gate on the direct code-reading slope, with a pre-set threshold (for example a mean of at least 0.5 and a
one-sided 90% lower bound above 0). Report the U-to-I slope ratio as a diagnostic of dependence under template U.

**B3. The pilot report feeds the sizing rule the wrong set's noise (major; an implementation bug).**
`SI_analysis.py` passes `max(pooled["id_H1"], pooled["id_twins"])` to `sizing_rule`. The confirmatory family is H1
alone (section 8.4), and the design's own simulation sizes each set separately. With the toy's pooled values
(`m_sizing.py`):

| Noise fed to the sizing rule | Paired SD, upper limit | Rule's answer |
|---|---|---|
| H1 | 0.0007 | n = 5 |
| Twins | 0.031 | not run |
| What the report actually passes (the larger) | 0.031 | not run |

So the pilot report would say "confirmatory stage not run as designed" whatever H1 shows.

**Fix:** size H1 with H1's dependence SD. Size the twins separately and label that exploratory.

**B4. The sizing rule should apply only to a set that passed existence and identifiability (major, same file).**
In the toy, H1 fails existence (N's mean dependence 0.009), yet the rule picks n = 5 for H1, because noise measured
where there is no dependence is tiny (paired SD 0.0006). It is sizing a reduction of 0.03 on a set where N has less
than 0.01 to reduce.

**Fix:** report the sizing rule's answer for a set only if N passed existence on it and the identifiability
precondition holds (global and local). Otherwise report "not sized: no dependence to reduce".

**B5. The comparator's local identifiability (critical for the confirmatory rule).** Section 2. Either fix as
described and rerun the type-I simulation with null arms across the whole grid, or mark the comparator rule as
provisional in the frozen note. No pilot run depends on it; the descriptive pilot report only prints matched doses.

---

## 4. The existence gate on "either H1 or the twins" (point c) and N's H1 dependence of 0.009 (point d)

**c. This is not outcome-based selection in the sense the project's rules forbid.**

- The gate reads only N.
- It uses a fixed rule written before any data.
- It never looks at a contrast between arms.
- It records which set passed.
- Both sets' results are reported whatever happens.
- The confirmatory stage uses disjoint seeds, so the gate cannot condition a confirmatory test.

Two consequences should still be written down.

1. **Winner's curse in the pilot.** Within the pilot's own three seeds, a set is read because N's dependence on it was
   high. The descriptive SEL-minus-N contrast on that set is therefore biased towards a reduction, by regression to
   the mean. The bias is small when N's dependence is far above the threshold (toy twins: 0.26 against 0.03) and
   material near it. Add one sentence saying that pilot contrasts on a gate-selected set carry this bias.
2. **Passing on the twins alone buys nothing confirmatory.** If only the twins pass, stage 2 (about 4 GPU-hours) can
   produce exploratory readings only. The design's own simulation says the twins cannot be confirmed at any
   affordable size: the sizing rule permits a confirmatory stage in 0% of pilots, because the dependence match cannot
   be shown at that noise. That is defensible as descriptive pilot data on where the dependence lives, which is the
   owner's stated purpose. But section 8.1 should say in advance that, in this case, stage 2 informs only a redesign
   (lock-family support), not a confirmatory stage.

**d. What the toy's H1 dependence of 0.009 means.** The toy's history features include retry, carried and seen
elsewhere as explicit inputs, so the toy reads reploc settlement linearly and almost perfectly. Its near-zero H1
dependence is therefore partly built in, and is weak evidence about a language model. Workstream A's same-information
ALFWorld arm had a first-token shift of 0.055 on settled failures, which points the other way for language models,
although in a different world.

The structural lesson of the toy does transfer: dependence concentrates where training support is thin, and there it
is too noisy to confirm. If the language model behaves like the toy, the design has no affordable confirmatory path
on either set, and stage 1 would show this for about 1.1 GPU-hours. That is a legitimate outcome of a descriptive
pilot, and section 12, risk 1, states it.

One addition: the H1 identifiability precondition (NSEL@1 reducing H1 dependence by at least 0.02), together with the
existence threshold of 0.03, effectively requires N's H1 dependence to be about 0.04 or more before H1 can be tested
at all. Say this.

---

## 5. GPU-side code (point e), read for correctness

**Correct as far as reading can tell.**

- **Sequences (`data.py`).** Natural trajectories are rendered under the arm plan's lines. A copy is the prefix
  through the touched step, under the copy's line, with only that step's reply supervised. Names and code
  counterbalance follow the seed. The validation set is natural, at seed 10,000 plus the training seed, with the same
  parity, so the same code mapping.
- **Training.** B's `train` with a step count fixed by the natural trajectories (626), per-batch token normalization,
  and copies drawn from the pool.
- **Scoring (`run.py`).** Candidates are teacher-forced after the prefix. The first token is located by character
  offset, and straddling tokens are flagged. The first-token readout is renormalized over the two candidates. A torn
  last line is repaired on resume. The config is checked on resume.
- **Gates.** `analysis.stage1_gate` and `SI_gate.py` fail safe on missing values, because NaN comparisons are false.
- **Budget (`SI_budget.py`).** Parses `sacct` correctly. Reserves three runs' worth of time for the three concurrent
  stage-2 jobs.
- **Freeze guard (`SI_guard.sh`).** Requires a tag at or below HEAD, a clean tree, HEAD exactly at the tag for the
  smoke run, and differences from the tag only under `notes/` for the later stages.
- **Submission.** `VAR=... sbatch --export=ALL`, with the chain smoke → stage 1 → stage 2 by `afterok`. Each job
  exits 0 when it refuses, so the gate files, not Slurm exit codes, decide.
- **Probe file.** Twin cap, set names and the number of scored prefixes (35,550) agree with the design.

**Problems (minor unless stated).**

- **m1. The stated drop order contradicts the code.** Sections 8.2 and 11 and the comment in `SI_submit.sh` say NSEL@1
  is dropped first. The run list is ordered SEL, DUP, NSEL@1/16, NSEL@1/4, NSEL@1, SELX, DUPX, and a refused run
  `break`s the loop, so DUPX is dropped first, then SELX, then NSEL@1. The code's order is the right one, because
  NSEL@1 is needed for the identifiability precondition and as the top of the grid. Correct the text, not the code.
- **m2. One failed run ends a seed's whole list.** In stage 2, `one_run … || break` stops all later runs of that seed
  when any run fails, for example on a transient out-of-memory error. Break only when `ok_to_start` refuses (budget or
  deadline), and `continue` past a failed run, logging it.
- **m3. The probe-hash check is self-referential.** The job compares the probe file with the `.sha256` written beside
  it by the same build. Commit the expected hash in the tagged tree (for example in `SI_job.sbatch` or a
  `probes_pilot.sha256` under `pace/research/`) and compare against that. Rounding to 10 decimals can still flip in
  rare cases at a rounding boundary; if that happens, compare probe content rather than bytes.
- **m4. The smoke job's 45-minute limit is tight on slow GPUs.** Each smoke run scores the full probe file: about
  35,500 prefixes, 71,000 sequences. On an L40S or A40 that is plausibly 10 to 15 minutes per run, plus model loading,
  twice. If the smoke job times out, `afterok` never fires and the chain stalls until resubmitted by hand. Raise it to
  1:15:00, or score a subset in the smoke run.
- **m5. A notes-only commit blocks resuming.** `run.py` puts `git_commit` into `config.json` and refuses a run whose
  config differs. The guard allows notes-only commits after the tag, so such a commit makes every partly finished run
  unresumable. Leave the commit out of the equality check and keep it in the metadata.
- **m6. A stage-1 timeout leaves stage 2 pending.** The stage-2 jobs then wait on a dependency that can never be
  satisfied, until the deadline removes them. This is harmless, but say so in section 11's order of work.
- **m7. Unused-column imputation.** `analysis.run_metrics` replaces missing on-policy columns with 0.5
  (`nan_to_num`). Only scored columns are used, so nothing changes today, but it contradicts "never imputed".
  Use the scored columns explicitly.

I could not execute the torch path: no torch environment or tokenizer here. The pending ICE CPU dry run is the right
check for it.

---

## 6. Other observations on version 2 (minor)

- **The match tolerance should be tied to gain, not to the reduction** (section 2). Even after the local fix, say why
  a quarter of the reduction is the chosen tolerance.
- **Precedence in the readings table** when two rows hold, for example "not selective" together with "reduction from
  extra exposure".
- **Penalty arms.** The design's "later stage only" status is the right call.
- **Costs.** About 5.3 GPU-hours central and about 11 if every run lands on a slow GPU, under a guard of 15. These
  agree with B's measured figures and the larger scoring load. The smoke row should be checked against m4.

---

## 7. What I could not check

- **Tokenization.** Neither the code check nor the reply first-token check could be run here (no OLMo-2 tokenizer).
  Both are in the smoke gate.
- **The torch path.** Training, scoring and resume on a GPU, pending the ICE dry run.
- **Language-model noise.** Every noise figure, the comparator's error rate included, rests on the toy's data-only
  noise and on its dose-response curves. The flat-region failure in section 2 depends on how dependence and gain move
  with dose in the language model, which is unknown. The local rule is meant to hold whatever their shape.
- **B's grid outputs.** Not read, by rule.

---

## Addendum: diff check of the fixes (356dd92, a9e3ac5, 8bcb9f3, 07191e9, 31d40f4; head 31d40f4)

**Verdict: freeze.** No critical problem remains. I recommend one small change to the sizing rule before tagging
(item 1 below). It is not blocking, because it affects only the recommendation for a later confirmatory stage, which
needs its own approval anyway. If it is not made before the tag, record it as a known deviation before any sizing
answer is read.

**How this was checked.**

- I read the five commits' diffs.
- The suite now passes 36 of 36 tests, in about 20 seconds.
- I read `si_toy_pilot_v21.json` and the dry-run record.
- I wrote one new script, `review_si_confirming_2026-12-09_checks/c3_v21_type1.py` (10 seconds). It re-derives the
  v2.1 comparator's type-I rate independently of `SI_toy_pilot.simulations`, and computes the twin sizing answer
  under two tolerances.

No GPU or cluster was used and no B grid output was read.

| Item | Status | Evidence |
|---|---|---|
| B1 competence on non-twin probes | Fixed | KL and AUC now exclude the twins; the twin-failure AUC is reported as a diagnostic. The agent's 0.32 and my 0.72 are different quantities. 0.32 is the AUC against the 400 locked-twin failures alone; my 0.72 was against all settled failures, twins included. Pooling 0.97 (about 635 non-twin failures) with 0.32 (400 twins) gives 0.72, so the two agree. Toy natural arm: AUC 0.970 to 0.977, KL ratio 0.15 to 0.16, passes |
| B2 code-reading slope gate | Fixed | `template_check` gates on the code slope (mean at least 0.5, one-sided 90% lower bound above 0); the U-to-I slope ratio is a diagnostic. Toy: code slope 0.97 (lower bound 0.92), learned |
| B3/B4 sizing per set, only after existence and identifiability | Fixed in logic; one new problem (item 1) | `SI_analysis.py` sizes each set with its own pooled spread, and only if N passed existence on it and the comparator is identifiable both globally and locally. Toy: H1 is "not sized: no dependence to reduce" |
| B5 local identifiability and a tolerance in gain units | Fixed | `comparator_preconditions` is the local rule plus a tolerance, which uses the non-selective grid's gains, never the tested arm's. My independent rerun (twin curves; nulls at doses 0.08 to 0.7; noise ×1 and ×2; 8 and 12 seeds; 2,000 replications per cell): worst case 0.048 at null dose 0.125, 12 seeds, against the agent's 0.047. Between doses 1/4 and 1, at most 0.009 (v2: up to 0.54). Power at the toy selective arm's position falls slightly: 0.48 to 0.63 at toy noise, against 0.50 to 0.67 under v2 |
| m1 drop-order text | Fixed | Comments and text say DUPX, then SELX, then NSEL@1, matching the code |
| m2 failed run ends the list | Fixed | `one_run` returns 10 only on a deadline or budget refusal; `run_or_stop` breaks only on 10, and a failed run is logged and the list continues. Errexit is suppressed in these `\|\|` contexts, so the return codes propagate as intended |
| m3 probe hash | Fixed | The expected SHA-256 and a coarse content digest (floats rounded to 6 decimals) are committed in `pace/research/probes_pilot.expected.json`, and the job checks against them. The cluster and laptop builds agree after rounding to 10 decimals |
| m4 smoke time limit | Fixed | 1:15:00 |
| m5 resuming after a notes-only commit | Fixed | `same_config` ignores the commit; the original config is kept, and the dry run's `resume_other_commit` step passed |
| m6 stage-2 jobs left pending | Fixed | `--kill-on-invalid-dep=yes` on stage 1 and stage 2 |
| m7 0.5 imputation | Fixed | Removed; only scored columns are read |
| `--dtype` | Fine | Defaults to bfloat16 and is passed to B's `load_model`. Float32 is used only in the dry run, and the production submission does not pass the flag |
| `apply_chat_template` (the X1-D7/X2-D2 bug) | Not used | No call anywhere in `wf/research/si/`, `wf/research/house/`, the SI scripts, the job files or the dry-run script. Every tokenization is a plain `tok(text, …)` call indexed by key, which behaves the same in transformers 5.23.0, as the dry run shows |
| Readings precedence, text (c) and (d) | Added | Design sections 8.1 and 8.5 |

**Dry run (job 7655526).** All 15 steps pass:

- environment, tokenization, probe hash and tiny probe set;
- SEL and NSEL runs with their checks;
- resume when done, resume from a partial run, refusal of a changed config, resume at another commit;
- smoke gate, budget guard, freeze guard.

The tokenization check on OLMo-2 confirms the points that could not be checked before.

- **Template codes:** `Task [A]:` and `Task [B]:` tokenize into eight tokens each and differ only in the single token
  `A` against `B`.
- **Reply first tokens:** the success reply starts with "You" (2675) and the failure reply with "Nothing" (24714), for
  every name and box, with no straddling.

One limitation: at the dry run's scale (16 trajectories), NSEL@0.25 had no copies, so the non-selective copy path did
not run under torch. It is the same code path as SEL's copies, which did run, and the 500-trajectory smoke run will
exercise it (about 13 touched steps).

**1. A new problem (minor; recommended before the tag): the sizing rule now uses an effect estimated in the pilot.**
`SI_analysis.py` passes the comparator tolerance from `comparator_preconditions` to `sizing_rule`. That tolerance is
the smaller of two values: a quarter of the tested arm's *observed* pilot reduction, and the gain-unit bound. So
SEL's pilot effect size enters the sizing rule, although the design says the rule reads spreads only. It is also
internally inconsistent: the rule simulates a true reduction of 0.03 but uses a tolerance derived from a different
reduction.

On the toy's twins (`c3_v21_type1.py`), the twins' sizing answer depends on which tolerance is used:

| Tolerance fed to the sizing rule | Value | Answer |
|---|---|---|
| Pilot-derived (observed reduction 0.118) | 0.0294 | n = 16 |
| Consistent with the simulated reduction (a quarter of 0.03) | 0.0075 | not run |

This is also why v2.1 reports the twins as sizable in 64% of pilots at toy noise, where v2 reported 0%.

**Fix (one line):** in the sizing call, use the smaller of a quarter of the assumed reduction (0.25 × 0.03) and the
gain-unit tolerance. Keep the pilot-derived tolerance for the confirmatory claim itself; fixing it from the pilot
before any confirmatory data is acceptable, because it is pre-specified and does not involve the confirmatory
contrast.

**2. Not a problem, noted for the record.** The gain-unit tolerance reads the non-selective arms' pilot gains. These
are the comparator's own nuisance curve, not the tested arm's outcome, so the rule that the matched dose "reads
dependence only" still holds for the dose. The tolerance is set before the confirmatory data.
