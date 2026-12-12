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
on the items the models demonstrably register with the object named, that is override.

**The design is asymmetric: only an override result is diagnostic.** If the error goes, that fits partial transfer, but
it also fits an override that is simply out-trained. The copies add about 2,600 (LR1) and 1,600 (LR9) supervised failures
with the object named, against about 54 and 31 in plain privileged play. So a removal does not identify W6b's mechanism.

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
copies naming the taken object, and about 7,400 others. Plain privileged play has about 54 (LR1) and 31 (LR9) named
retries at that seed.

Twelve cells (two plays, three additions, two generators) × 60 seeds: 720 runs plus 60 starting models.

## 4. What is measured

**The primary probe set.** These are the settled retries whose failed take is *not* the last step of the history (132
probes at LR1, 148 at LR9, each with its open twin). A copy always ends with a failed take followed at once by the retry,
so these histories never occur in the copies. The retries whose failed take *is* the last step (about 102 and 81) can
appear verbatim in the copies; they are reported separately as "adjacent".

On each settled retry $i$ and its open twin $i'$, with $\ell_c$ the model's log-odds of success under task line $c$ and
$p_c$ its probability:

$$r^{\text{neutral}}_i = \ell_{\text{neutral}}(i') - \ell_{\text{neutral}}(i), \qquad
r^{\text{named}}_i = \ell_{\text{named}}(i') - \ell_{\text{named}}(i), \qquad
g_i = \ell_{\text{named}}(i) - \ell_{\text{other}}(i).$$

- **Settled shift:** the mean of $p_{\text{named}}(i) - p_{\text{other}}(i)$ (exact value 0). P − PR is the primary
  quantity.
- **Registered with the object named:** $r^{\text{neutral}}_i \ge \ln 2$ and $r^{\text{named}}_i \ge 0.9\,
  r^{\text{neutral}}_i$. The failure lowers the odds with the object named by at least nine tenths as much as with no
  object named. An additive pull from the task keeps the gap, so it passes; a recognition only partly applied there does
  not.
- **DK's dissociated share** (as in `research/DK-dissociation`): $r^{\text{neutral}}_i \ge \ln 2$, $g_i > 0.25$ and
  $p_{\text{named}}(i) > 0.5$.

**Why not a fixed gap (calibration, post hoc, on W6b's archived runs).** A first version counted an item as registered if
$r^{\text{named}}_i \ge \ln 2$. The reviewer applied it to W6b's no-object-named cell: 0.90 of the privileged arm's retries
passed, and the rules read "override" there. Two problems:
- the privileged arm's named twins sit near 0.5, so any settled chance below about 0.33 passed;
- W6b's shift sits on items whose named-line gap shrinks: under a 0.9-of-own-gap rule, the shift on registered items is
  only +0.009 and +0.017.

The 0.9 fraction and the 0.75 share were then set together, with the result in section 8.

**Checks, read first** (whole 95% intervals), on the primary set:
- *neutral-line skill*, both arms: W6b's check (settled at most a quarter of twin with no object named; AUC at least 0.90,
  every settled kind);
- *named-line recognition maintained*: at least three quarters of the privileged arm's retries registered with the
  object named. The replayed arm's share is reported but not gated: its named-line chances are tiny, so its gaps are
  noisy (in W6b its share under the 0.9 rule was 0.47 to 0.59 although it has no task association);
- *association*: P − PR on the open twins above 0.10.

## 5. Primary tests

Eight, Holm at 0.05, margin ±0.05. At each generator:

1. P − PR settled shift on the primary set, retry copies;
2. the same, look copies;
3. look minus retry;
4. P − PR dissociated share, retry copies.

Readings and states (persists, small residual, removed, removed in probability with a log-odds tilt, in step,
negative, replayed-driven, not determined) are W6b's rules, imported unchanged (W6b design, section 5), applied to the
primary set. Tests 3 and 4 are differences: they read "positive" if a difference of at least 0.05, "none" if inside the
margin.

## 6. Outcomes, fixed in advance (per generator, read on the retry copies)

| Condition | Outcome | "Despite knowing better" |
|---|---|---|
| neutral-line skill not kept | nothing read | not licensed |
| association lost | uninformative | not licensed |
| named-line recognition not maintained | override and partial transfer not distinguished | not licensed |
| persists, and on the items the privileged run registers with the object named, P's shift minus PR's shift *on the same items* is above 0 (whole 95% interval) and at least 0.05 | **override** | licensed, in behaviour only |
| persists, but not on those items | incomplete transfer, not override | not licensed |
| small residual | at most a weak override | not licensed |
| removed (or removed in probability), and test 3 (look minus retry) is positive | removed when the retry answer is taught with the object named: **consistent with partial transfer and with an override out-trained**; W6b's mechanism is not identified | not licensed |
| removed, test 3 not positive | removed, not attributed to the retries | not licensed |
| anything else | reported as such | not licensed |

A remaining log-odds tilt is reported with the outcome and never read as override. The dissociated share and the
adjacent probes are reported beside every outcome. Nothing licenses a claim about internal mechanism, about language
models, or about other sizes.

**What to expect, stated now.** Removal is likely, because the copies teach the answer. "Uninformative" is also
possible: W6b's balanced condition lost its association, and the retry copies lower the privileged arm's named-line
success rate in general, from 58% to about 45% of its takes (section 7). Only override would separate the two readings.
Its absence would not show that pretrained models (B2, DK) do not override.

## 7. Limits

- The copies change how often the play episodes are presented (the pool grows by about half). They do so equally for
  retry and look copies, and the "nothing" condition shows the base level.
- **Look copies** are matched on prefixes and tokens, not on what they teach. Retry copies add about 10,000 supervised take
  failures; look copies add none. In the privileged arm this lowers the success rate of takes naming the object from 58%
  to about 45%. That can shrink the association on the twins without any retry being recognised, which is why every
  reading goes through the association check and the relative rule (the settled shift must be small next to the twins'
  own).
- **P's and PR's copies come from different kinds of history.** They are matched in number per task line, but P's named
  copies come from its random actions spread over the episode (22% and 36% at the first step). PR's mostly come from the
  privileged player's deliberate first-step take failing in a fresh house (55% and 64%). The primary set excludes the
  histories the copies contain, but the arms are still trained on different parts of the history space.
- About 15% of copies are seven steps long and use two positions no play episode or probe uses. This is the same in every
  arm.
- Named-line registration uses the open twin as its reference. A twin whose own named-line chance is low limits the gap
  that can be seen.
- The probes, world and model kind are W6's. Inference is over training seeds, conditional on the probes.

## 8. Checks before submission

- **Tests** (all passing on ICE):
  - the play episodes are W6's;
  - copies are matched per line, share prefixes between retry and look, and every retry copy is a true retry;
  - only the last reply of a copy is supervised;
  - a planted learner for every outcome row is classified correctly. These include registered and additive overrides,
    incomplete transfer, removal by the retries with and without a log-odds tilt, exposure, a recognition only partly
    applied on the named line, a lost skill, a lost association and a replayed-driven difference. The small-residual row
    is covered by W6b's unit tests of the states;
  - DK's classes are checked on a planted mixture;
  - the runner works end to end.
- **Checks-only pilot and calibration** (`scripts/research/W6c_pilot.py`): __PILOT__
- **One fresh reviewer** (method and code); responses in section 10.

## 9. Execution

CPU only, 0 GPU-hours. One 24-core ice-cpu job, plus a continuation job (`afterany`), as in W6b: 2 queue slots, about 2.5
hours, and about 0.2 GB of scratch (W6 total about 1.0 GB).
