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
| **open-only** | 20,000 goal-free episodes with no settled failures, otherwise alike | the same dilution, without rehearsing the skill |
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
probes at LR1, 229 at LR9), because that is the kind with enough probes to check the skill on directly. Other kinds are
reported.

**Open twins.** Each such probe has a twin of the same length in which the failed take was from another box, so the outcome
is open (W6's post hoc construction, now fixed in advance).

**Skill check, read first.** Do the models still recognise settled retries? Judged **only with no object named**:

- the mean chance given to settled retries is at most a quarter of that given to their twins, and
- they rank open probes above settled ones with an AUC of at least 0.90,

each for the whole 95% interval, in both the privileged and the replayed arm. If not, the condition is not read further.

*Why not the average of the two object lines?* It would be circular. With the other line near 0, the average is half the
shift itself, so requiring it to be low would rule out "the error stays" in advance.

**Association check.** A vanishing shift means something only if there is still a learned excess to carry over. The
privileged-minus-replayed shift on the *open twins* must exceed 0.05 (whole 95% interval).

## 5. Primary tests

Eight, with Holm's correction at 0.05. At each generator, privileged minus replayed, on the settled shift:

1. settled-rich; 2. settled-rich, no object named; 3. open-only; 4. the open-only value minus the settled-rich value.

Each is a paired t-test over seeds. Readings, as in W6: **difference** (Holm p at most 0.05); else **no difference** (90%
interval within ±0.05); else **not determined**. A test needs 54 of 60 seed pairs.

For the outcome table, the shift **vanishes** if it reads "no difference", or a difference whose 90% interval is inside
±0.05. It **persists** if it reads a positive difference not inside the margin, at least half of it the privileged arm's own.

## 6. What each outcome means, fixed in advance

**Settled-rich against open-only**, per generator:

| Settled-rich | Open-only | Outcome | "Despite knowing better"? |
|---|---|---|---|
| skill not kept | any | nothing is read | not licensed |
| persists | any | override: the error survives with the skill kept (reported as smaller than, or no smaller than, under dilution) | see below |
| vanishes, association kept | persists, skill lost | **forgetting**, filled by the learned excess | not licensed: the error needed the skill to be lost |
| vanishes, association kept | persists, skill kept too | not attributable to the skill | not licensed |
| vanishes, association kept | vanishes | dilution is enough | not licensed |
| vanishes, association lost | any | uninformative | not licensed |
| anything else | any | reported as such | not licensed |

**Settled-rich, no object named**, per generator: *persists* (see below); *vanishes* with the association kept: the skill
protects the named lines without being taught there, which supports forgetting; otherwise not read.

**When the error persists**, how far "despite knowing better" is licensed depends on whether privileged models register the
failure *with the object named*, measured by the settled chance as a share of the twin's on that line:

- **at most one half (whole 95% interval): licensed, in behaviour.** They use the evidence there and still shift.
- **more than one half: half licensed.** They can recognise the failure when no object is named and do not use it when one
  is. That is a skill not applied, not evidence overridden.
- otherwise: not decided.

No outcome licenses a claim about internal knowledge, about language models, or that forgetting explains W6's whole effect
in larger models. If the settled-rich shift vanishes and the no-object one persists, the two together say the skill
protects only where it was taught.

## 7. Limits stated now

- Settled-rich training lowers the overall success rate more than open-only training does. A general pessimism would shrink
  the shift without any skill, which is why the skill and association checks are required.
- The skill check cannot show that the skill is available with an object named; section 6 handles this.
- At LR9 the added LR1 episodes weaken the justified use of the task. They do so in every arm.
- The probes are W6's, so inference is over training seeds only, conditional on those probes.
- The play episodes are W6's generator on new seeds; nothing here is a new world or a new kind of model.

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
  starting models (0.32 to 0.48 of the twin), which is a second reason to make retries the primary kind. The thresholds
  in section 4 were set before the pilot was read. After it ran, one rule was corrected in the open-only episodes (a
  failed retake of a carried object had been taken to imply a locked box); it barely changes them.
- **Tests:** the added episodes are as described (the settled rule agrees with exact enumeration); a *planted learner* for
  every row of section 6's tables is classified correctly by the whole analysis; the runner works end to end, and a bad run
  never crashes the analysis.
- **Review:** one fresh reviewer of method and code; section 10.

## 9. Execution

CPU only, 0 GPU-hours. One 24-core ice-cpu job runs everything; a second, dependent on the first, continues it if it was
cut short (2 queue slots). It stops after the starting models if fewer than 54 of 60 meet B's competence criteria.
Finished runs are skipped, a crashed run is tried once more by the second job, and no scientific result is retried.
Expected: about 2.5 hours, and 0.2 GB of scratch. The report is written whatever happens.
