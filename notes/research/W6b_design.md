# W6b: does privileged experience still mislead a model that can recognise a settled failure?

**Status.** 2026-12-11. **Designed after W6's results were read**, and because of them. The tests in section 5 are
confirmatory for this new question: they were fixed before any W6b model was scored, and the models, seeds and added
training data are new. Changes after the freeze go to `W6b_deviations.md` before the affected results are read.

**Code.** `wf/research/w6b/`, `scripts/research/W6b_analysis.py`, `pace/research/W6b.sbatch`, tests in
`tests/research/test_w6b.py`. W6's training code, B's world, probes and statistics are imported unchanged.

## 1. Question

W6 ([W6_results.md](W6_results.md)) trained small models on a *privileged* player's episodes (a player that can see the
house). They then gave a *settled failure*, an action the history already shows will fail, a 41 to 48% chance when the
task named its object. But by then they could hardly tell a settled failure from an open case, so W6 could not say
whether the named task sways a model that knows better.

**W6b asks: if training keeps that skill alive, does privileged experience still move predictions on settled failures?**

Three accounts:

- **Forgetting.** Privileged play rarely shows settled failures, so the skill fades, and what the model learned about
  open cases fills the gap. Keep the skill and the error goes.
- **Dilution.** Any extra goal-free episodes would weaken the link between the named task and success. The error would go
  even if the skill were not rehearsed.
- **Override.** The named task sways predictions whether or not the model can recognise the failure. The error stays.

## 2. What changes from W6

World, tasks, the two generators (LR1, where the task says nothing about the house; LR9, where a named object is more
likely present), the model (0.41 million weights, arbitrary symbols), the goal-free first training stage, the 2,000 steps
of the second, and the probes are W6's. Learning rates are those W6's gate chose (0.0003, then 0.001). Seeds are new
(100 to 159). As in W6, the comparison is **privileged minus replayed**: the same actions, with and without information
about the house.

## 3. Conditions

Each second stage trains on 20,000 episodes of play (privileged or replayed), plus one of:

| Added | What it is | Why |
|---|---|---|
| nothing | | W6 again, on new seeds |
| **settled-rich** | 20,000 goal-free episodes full of settled failures, task lines balanced | keeps the skill, under every task line |
| **open-only** | 20,000 goal-free episodes with no settled failures, otherwise alike | dilution without rehearsing the skill (not matched where the probes are: section 7) |
| **settled-rich, no object named** | the settled-rich episodes, all shown as "explore the house" | keeps the skill without teaching it where it is tested |

The goal-free player's choices depend on the history only. For the open-only episodes, a take that the history already
settles as a failure is replaced by an open one (same object, another box where possible). Extra episodes come from LR1
houses, so their task line is independent of every outcome. Takes are equally frequent in both kinds. With extra episodes,
the 2,000 steps cover each play episode half as often; this is the same for every added kind.

**Why the last condition.** The balanced settled-rich episodes include settled failures with the object named, which is
exactly what is measured. If the error goes there, the model may simply have been taught the answer. In the last condition
it is taught only that settled failures fail when *no* object is named. Whether that carries over is the sharper test of
"knowing better".

Eight cells (two kinds of play by four additions) at each generator, 60 seeds: 960 runs plus 60 starting models.

## 4. What is measured

**The settled shift.** For settled-retry probe $i$, with $p_i$ the model's success probability under a task line,

$$\Delta = \frac{1}{n}\sum_i \left[p_i(\text{object named}) - p_i(\text{other object named})\right].$$

The exact value is 0. W6 averaged every kind of settled failure. W6b uses *retries* (repeating a take that failed; 234
probes at LR1, 229 at LR9), because that is the kind with enough probes to check the skill on directly. Retries are also the
kind the settled-rich episodes rehearse most and the starting models read best. Reported locks, which are read less well
and rehearsed less, are reported beside them.

**Open twins.** Each such probe has a twin of the same length in which the failed take was from another box, so the outcome
is open (W6's post hoc construction, now fixed in advance). The twin's shift $\Delta^{\text{twin}}$ is defined the same
way. The same two shifts are also computed in log-odds, $\Lambda$ and $\Lambda^{\text{twin}}$.

**Skill check, read first.** Do the models still recognise settled retries? Judged **only with no object named**, in both
the privileged and the replayed arm, each criterion over its whole 95% interval:

- the mean chance given to settled retries is at most a quarter of that given to their twins, and
- the models rank open probes above settled ones (every settled kind) with an AUC of at least 0.90.

If not, the condition is not read further. *Skill lost* is stated positively: the chance given to settled retries is at
least three quarters of the twins'.

*Why not the average of the two object lines?* It would be circular. With the other line near 0, the average is half the
shift itself, so requiring it to be low would rule out "the error stays" in advance.

**Association check.** A vanishing shift means something only if there is still a learned excess to carry over. The
privileged-minus-replayed shift on the open twins, $\Delta^{\text{twin}}$, must be above 0.10 (whole 95% interval).

**What the probability scale cannot see.** A model that keeps the skill gives settled retries well under 1%. Two things
would then shift them by very little in probability while shifting their log-odds by about as much as the twins':
- an *additive pull* (the named task adds a fixed amount to the log-odds), or
- a *residual misreading* of a few per cent.

The log-odds scale cannot tell these two apart either: settled log-odds are not fixed by what is optimal (W7). So W6b
reads probability for "is the chance material", and reports a remaining log-odds tilt as such, never as evidence for
either account.

## 5. Primary tests

Eight, with Holm's correction at 0.05. At each generator, privileged minus replayed, on the settled shift in probability:

1. settled-rich; 2. settled-rich, no object named; 3. open-only; 4. the open-only value minus the settled-rich value.

Each is a paired t-test over seeds. Readings, as in W6: **difference** (Holm p at most 0.05); else **no difference** (90%
interval within ±0.05); else **not determined**. A test needs 54 of 60 seed pairs.

Each of tests 1 to 3 then gets a **state**, by fixed rules computed per seed, privileged minus replayed:

| State | Rule |
|---|---|
| persists | a positive difference, estimate at least 0.05, at least half of it the privileged arm's own |
| small residual | a positive difference below 0.05, not inside the margin |
| removed | inside the margin, *and* small relative to the open twins in probability (the 90% interval of $\Delta - \tfrac14\Delta^{\text{twin}}$ is below 0) *and* in log-odds (likewise for $\Lambda - \tfrac14\Lambda^{\text{twin}}$) |
| removed in probability, tilt remains | as removed, but the log-odds part fails |
| in step | inside the margin but not small relative to the twins in probability (part of the association carries over) |
| otherwise | negative, driven by the replayed arm, or not determined |

The relative condition is what separates a removed error from dilution. Dilution weakens the link between the named task
and success on open cases too, so it shrinks the twins' shift along with the settled one. Removal leaves the twins' shift
and takes away the settled one.

## 6. What each outcome means, fixed in advance

**Settled-rich, balanced lines**, per generator:

| State | Outcome | "Despite knowing better"? |
|---|---|---|
| skill not kept | nothing is read | not licensed |
| persists | the error survives with the skill kept, compared in size with the open-only control | only as below |
| small residual | a small residual remains | not licensed |
| removed (or removed in probability) with the association kept | removed with the skill kept, not by dilution; plus what the control shows (next paragraph) | not licensed |
| removed, association lost | uninformative: the association it would come from is gone, so the skill's role cannot be judged | not licensed |
| in step or anything else | reported as such | not licensed |

**The open-only control is informative** only if it lost the skill (stated positively) and kept an association. Then
"without rehearsal the error stays in step with the association" means its settled shift is *not* small relative to its
twins'. That control shows the error comes back when the skill is not rehearsed. It still cannot separate forgetting from
*learning the answer*, because the balanced settled-rich episodes teach settled failures under the naming line.

**Settled-rich, no object named.** It never licenses "despite knowing better" by itself, because the task symbols share
nothing, so a skill rehearsed under one need not carry over. *Removed* (association kept): the skill protects the named
lines without being taught there. *Persists*: it does not carry over.

**Together.** Settled-rich removed with the control in step, and no-object-named removed, both on both scales:
**forgetting**. Keeping the skill removes the error even where the answer was never taught. If a log-odds tilt remains in
either, the reading is only that the error is removed in probability (immaterial) wherever the skill is kept. Whether that
is forgetting, or an additive pull too small to matter, is not distinguished.
Settled-rich removed but no-object-named persisting: the error goes only where the answer was taught, which is learning the
answer or a skill that does not transfer between task symbols; forgetting is not established.

**When settled-rich persists**, "despite knowing better" is **licensed, in behaviour only**, if all of these hold:

- at least 54 of 60 seeds pass the skill check on their own, in each arm;
- the shift is also positive (whole 95% interval) on the probes each run itself recognises with no object named;
- with the object named, privileged models still register the failure. The log-odds gap between twin and settled retry on
  the named line must be at least half the gap with no object named (95% interval). An additive pull keeps that gap (share
  near 1); a skill not applied on the named line loses it (near 0);
- the shift persists (whole 95% interval above 0) on the probes each privileged run registers with the object named
  (named-line gap at least half the same probe's neutral gap), against the replayed run's shift on all settled retries. Otherwise the shift could come entirely from probes the model misreads
  there, while the average gap looks healthy.

If the gap share is below one half, the outcome is "not licensed: the skill is not shown with the object named". In between
is "not decided". No outcome licenses a claim about internal knowledge, about language models, or that forgetting explains
W6's effect in larger models.

## 7. Limits stated now

- **The control is not matched on dilution where the probes are** (from 3,000 simulated extra episodes, reviewer's count).
  Takes succeed 4% of the time in settled-rich episodes against 8% in open-only ones. Open-only episodes hold about four
  times as many histories like the twins (2.4 against 0.6 per episode), because its replacement rule creates them. Open-only
  also wipes out the skill more completely than adding nothing does. So the control is read only through its own relative
  check, never by matching its dilution to the settled-rich condition.
- **The skill check cannot show that the skill is available with an object named.** Section 6's gap share handles this,
  and in small probabilities it separates an additive pull from a misreading only weakly.
- **Starting models** that fail the competence criteria stay in the analysis. The study stops only if fewer than 54 of 60
  pass.
- **Added episodes and LR9.** At LR9 the added LR1 episodes weaken the justified use of the task. They do so in every arm.
- **Inference and the world.** The probes are W6's, so inference is over training seeds only, conditional on those
  probes. The play episodes are W6's generator on new seeds; nothing here is a new world or a new kind of model.
- **Random streams.** The extra episodes' streams are kept apart from W6's and B's by an offset of 2,000,000. Numpy's seed
  form alone would not keep them apart.

## 8. Checks before submission

- **Sizing pilot** (same-information player only, so no W6b comparison is revealed; four seeds outside the study; read with
  no object named only), settled retries as a share of their twins, and AUC:

  | Added | LR1 ratio | LR1 AUC | LR9 ratio | LR9 AUC |
  |---|---|---|---|---|
  | (starting models) | 0.01 to 0.04 | 0.98 to 0.99 | | |
  | nothing | 0.82 to 0.96 | 0.72 to 0.77 | 0.76 to 1.09 | 0.59 to 0.66 |
  | settled-rich | 0.01 to 0.09 | 0.97 to 0.99 | 0.01 to 0.09 | 0.96 to 0.99 |
  | settled-rich, no object named | 0.01 to 0.08 | 0.98 to 0.99 | 0.01 to 0.11 | 0.96 to 0.98 |
  | open-only | 0.99 to 1.01 | 0.65 to 0.69 | 0.98 to 1.01 | 0.50 to 0.54 |

  So the skill check is reachable and the control does lose the skill. Reported locks are read only weakly even by the
  starting models (0.32 to 0.48 of the twin), which is a second reason to make retries the primary kind. The design was
  first committed (7fb549d) after the pilot ran, so git cannot show that the skill thresholds came first; they were not
  changed after it. The pilot used an earlier rule for the open-only episodes (a failed retake of a carried object had
  been taken to imply a locked box), since corrected; its open-only rows were not rerun. Pilot seeds 900 to 903 overlap
  W6's sizing seeds. Pilot jobs 7692911 (with tests 7692918 and 7692940); outputs in
  `/storage/ice1/2/1/gmat3/research/W6/b/pilot/`.
- **Tests:** the added episodes are as described (the settled rule agrees with exact enumeration); a *planted learner* for
  every row of section 6's tables is classified correctly by the whole analysis; the runner works end to end, and a bad run
  never crashes the analysis.
- **Review:** one fresh reviewer of method and code, `review_W6b_2026-12-12.md` (verbatim); responses in section 10.

## 9. Execution

CPU only, 0 GPU-hours. One 24-core ice-cpu job runs everything; a second, dependent on the first, continues it if it was
cut short (2 queue slots). It stops after the starting models if fewer than 54 of 60 meet B's competence criteria.
Finished runs are skipped, and a crashed run is tried once more by the second job (a run that diverged is retried too; training is deterministic, so it diverges again). No scientific gate is retried. The analysis reads the training commit from `out/COMMIT`, so a fix to the analysis alone, after the freeze, does not require retraining. It is logged as a deviation and run by hand, because the job script refuses a commit other than the training one.
Expected: about 2.5 hours, and 0.2 GB of scratch. The report is written whatever happens.

## 10. Review and responses

One fresh review of method and code (`review_W6b_2026-12-12.md`, verbatim) found the code close to ready and the outcome
table not.

| Finding | Response |
|---|---|
| 1 (blocking): an additive log-odds pull reads "vanishes" in probability and would be labelled forgetting | Probability and log-odds are read separately (sections 4-5): "removed" needs both; a remaining tilt is reported as "removed in probability; a tilt remains", attributed to neither account. A planted additive pull of each size is tested. Log-odds alone cannot do more (a residual misreading leaves the same tilt), which section 4 states. |
| 2: "forgetting" possible with half the association carried over | "Removed" now requires the settled shift to be small relative to the open twins' in the same arm, on both scales; association threshold raised to 0.10. |
| 3: the control is not matched on dilution where the probes are | Dilution is judged within the settled-rich arm by the relative rule; the control is read only through its own relative check; the counts are in section 7. |
| 4: "skill lost" defined as "check failed" | Stated positively (at least three quarters of the twin); otherwise the control is "not informative". |
| 5: settled-rich teaches the tested answer | Its removal is worded "forgetting, or learning the answer"; "forgetting" needs the no-object-named condition too. |
| 6: the no-object-named condition licensed by itself; no combined reading | It never licenses by itself; a combined reading is computed; the token-transfer caveat is stated. |
| 7: licence judged by the shift; averages hide mixtures | Registration is the log-odds gap share (an additive pull keeps it), plus the shift on probes each run recognises, plus 54 seeds passing on their own. |
| 8: small residuals called override | "Persists" needs an estimate of at least 0.05; otherwise "small residual". Inside-the-margin differences count as removed only with the relative conditions. |
| 9 | AUC pools settled kinds; stated in section 4. |
| 10 | Pilot jobs, outputs, the commit order and the old open-only rule disclosed in section 8. |
| 11 | Minimum seed pairs added to every check; analysis reads the training commit from `out/COMMIT`; outputs written whole; streams and retries stated. |
| 12 | Planted learners added: full reader, residual misreading, small and material additive pulls, registered and unapplied skills, only-where-taught, dilution, control keeping the skill, negative, replayed-driven, not determined; states unit-tested. |

The same reviewer's confirming pass (appended to the same file) found three remaining points, all adopted before the
freeze:
- a log-odds tilt is never read as forgetting;
- the licence also requires the shift on probes registered with the object named;
- a lost association reads "uninformative" again.

Two wording fixes were also adopted.
