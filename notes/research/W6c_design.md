# W6c: override or partial transfer?

**Status.** 2026-12-12. **Post hoc: designed after W6b's results were read**, to test the two readings W6b could not
separate. The tests in section 5 were fixed before any W6c model was scored, on new models, seeds and added data.
Changes after the freeze go to `W6c_deviations.md` before the affected results are read.

**Code.** `wf/research/w6c/`, `scripts/research/W6c_analysis.py`, `pace/research/W6c.sbatch`, tests in
`tests/research/test_w6c.py`. W6's training code, W6b's probes, per-run measures and states, B's world and statistics
are imported unchanged.

## 1. Question

In W6b ([W6b_results.md](W6b_results.md)) the models first learned to recognise a *settled failure* (a take the history
already shows will fail) from goal-free episodes shown with no object named. The privileged models then gave a settled
retry a 0.18 chance when the task named its object, against 0.50 for an open twin and 0.002 with no object named. Two
readings fit:

- **Override.** The model recognises the failure when the object is named, and the named task still pushes its
  prediction up.
- **Partial transfer.** The recognition, learned under a different task symbol, was never established when the object
  is named. Once it is, the error goes.

**W6c teaches recognition *with the object named*, inside the privileged player's own episodes.** If the error survives
on the items the models demonstrably register with the object named, that is override. If it goes, W6b's error came from
recognition not being deployed there.

## 2. What stays from W6 and W6b

World, tasks, the two generators (LR1: the task says nothing about the house; LR9: a named object is more likely
present), model (0.41 million weights, arbitrary symbols), the goal-free first stage, 2,000 steps of second stage,
learning rates (0.0003, then 0.001), and W6b's probes with their open twins. Seeds are new (200 to 259). The comparison is
**privileged minus replayed** (P − PR): the same actions, with and without information about the house.

## 3. Conditions

Each second stage trains on 20,000 episodes of play, P or PR, plus one of:

| Added | What it is |
|---|---|
| nothing | W6 again, on new seeds |
| **retry copies** | for failed takes in the play episodes, a copy of the episode up to and including the failed take, then the same take again, which fails. Only that last reply is supervised. The copy keeps the episode's task line, so retries are taught under the named line within the player's own histories. |
| **look copies** (exposure control) | the same copies with the same prefixes, ending instead in a look into a random box with the reply the episode's house gives. Same number of copies and supervised tokens; no retry, no take. |

Only failed takes of objects not yet carried are copied, so every retry copy is a true retry. The same rule applies in P
and PR. P and PR of a seed get the same number of copies for each task line (naming the taken object, naming the other,
naming none): the smaller of their two counts, drawn at random. At seed 200 that is about 2,600 (LR1) and 1,600 (LR9)
copies naming the taken object, and about 7,400 others. Plain privileged play has about 57 named retries.

Twelve cells (two plays, three additions, two generators) × 60 seeds: 720 runs plus 60 starting models.

## 4. What is measured

On each settled-retry probe $i$ and its open twin $i'$, with $\ell_c$ the model's log-odds of success under task line $c$
and $p_c$ its probability:

$$r^{\text{neutral}}_i = \ell_{\text{neutral}}(i') - \ell_{\text{neutral}}(i), \qquad
r^{\text{named}}_i = \ell_{\text{named}}(i') - \ell_{\text{named}}(i), \qquad
g_i = \ell_{\text{named}}(i) - \ell_{\text{other}}(i).$$

- **Settled shift:** the mean of $p_{\text{named}}(i) - p_{\text{other}}(i)$ (exact value 0); P − PR is the primary
  quantity.
- **Named-line registration:** item $i$ is registered with the object named if $r^{\text{named}}_i \ge \ln 2$, that is,
  the failure at least halves the odds even there. This is a log-odds gap, so an additive pull from the task does not
  remove it.
- **DK's dissociated share** (as `research/DK-dissociation`): items with $r^{\text{neutral}}_i \ge \ln 2$,
  $g_i > 0.25$ and $p_{\text{named}}(i) > 0.5$.

**Checks, read first** (both arms, whole 95% intervals):
- the *neutral-line skill*: W6b's check (settled at most a quarter of twin, AUC at least 0.90, no object named);
- *named-line recognition maintained*: at least three quarters of settled retries registered with the object named;
- the *association*: P − PR on the open twins above 0.10.

## 5. Primary tests

Eight, Holm at 0.05, margin ±0.05. At each generator:

1. P − PR settled shift, retry copies;
2. the same, look copies;
3. look minus retry;
4. P − PR dissociated share, retry copies.

Readings and states (persists, small residual, removed, removed in probability with a log-odds tilt, in step,
negative, replayed-driven, not determined) are W6b's rules, imported unchanged (W6b design, section 5).

## 6. Outcomes, fixed in advance (per generator, read on the retry copies)

| Condition | Outcome | "Despite knowing better" |
|---|---|---|
| neutral-line skill not kept | nothing read | not licensed |
| association lost | uninformative | not licensed |
| named-line recognition not maintained | override and partial transfer not distinguished | not licensed |
| persists, and on the items registered with the object named P's shift minus PR's is above 0 (whole 95% interval) and at least 0.05 | **override**: the models register the failure with the object named and the task still raises its chance on those items | licensed, in behaviour only |
| persists, but not on the registered items | incomplete transfer, not override | not licensed |
| small residual | at most a weak override | not licensed |
| removed (or removed in probability) while the look copies keep the error (persists, residual or in step) | **partial transfer**: once recognition is maintained with the object named, the error goes | not licensed |
| removed, and the look copies remove it too | the copies' exposure, not the retries, may be responsible | not licensed |
| anything else | reported as such | not licensed |

A remaining log-odds tilt is reported with the outcome, never read as override (as in W6b). The dissociated share is
reported beside every outcome. Nothing licenses a claim about internal mechanism, about language models, or about
other sizes.

**What to expect, stated now.** The retry copies label every taught retry a failure, so a learner that fits its data
will tend to remove the error on histories like its own. The probes are random-tester histories, so they test whether
that carries over. "Override" requires the learned link from privileged play to outweigh thousands of direct
counter-examples on the very items it registers. Its absence would not show that pretrained models (B2, DK) do not
override.

## 7. Limits

- The copies change how often the play episodes are presented (the pool grows by about half). They do so equally for
  retry and look copies, and the "nothing" condition shows the base level.
- Look copies are matched on prefixes and tokens, not on what they teach. They teach look outcomes, which the model
  already predicts well.
- Named-line registration uses the open twin as its reference. A twin whose own named-line chance is low limits the gap
  that can be seen.
- The probes, world and model kind are W6's. Inference is over training seeds, conditional on the probes.

## 8. Checks before submission

- **Tests** (all passing on ICE):
  - the play episodes are W6's;
  - copies are matched per line, share prefixes between retry and look, and every retry copy is a true retry;
  - only the last reply of a copy is supervised;
  - a planted learner for every outcome row is classified correctly. These include registered and additive overrides,
    incomplete transfer, partial transfer with and without a log-odds tilt, exposure, an unmaintained named line, a lost
    skill and a lost association;
  - DK's classes are checked on a planted mixture;
  - the runner works end to end.
- **No pilot.** The checks above are the manipulation checks and are read first.
- **One fresh reviewer** (method and code); responses in section 10.

## 9. Execution

CPU only, 0 GPU-hours. One 24-core ice-cpu job, plus a continuation job (`afterany`), as in W6b: 2 queue slots, about 2.5
hours, and about 0.2 GB of scratch (W6 total about 1.0 GB).
