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
it also fits an override that is simply out-trained. The copies add thousands of supervised failures with the object
named, against about 54 and 31 in plain privileged play. So a removal does not identify W6b's mechanism.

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
| **retry copies** | for each failed take in the play episodes, copies of the episode up to and including the failed take, and up to each later step while the object is not yet carried, each followed by the same take again, which fails. Only the last reply is supervised. A copy keeps the episode's task line, so retries are taught under the named line within the player's own histories, right after the failure and later. A copy identical to any probe (history and query) is never made. |
| **look copies** (exposure control) | the same copies with the same prefixes, ending instead in a look into a random box with the reply the episode's house gives. Same number of copies and supervised tokens; no retry, no take. |

Only failed takes of objects not yet carried are copied, so every retry copy is a true retry. The same rule applies in P
and PR. P and PR of a seed get the same number of copies for each task line (naming the taken object, naming the other,
naming none): the smaller of their two counts, drawn at random. At seed 200 that is 31,927 copies per 20,000 episodes at
LR1 (7,752 naming the taken object) and 27,309 at LR9 (3,852). Plain privileged play has 54 (LR1) and 31 (LR9) named
retries there.

Because every single-take history is a probe and the exclusion ignores the task line, no copy with a one-step prefix is
ever made, in any arm or line. The 44 (LR1) and 34 (LR9) probes with a one-step history therefore have no retry copies
near them. They are part of the primary set and are not reported separately.

Twelve cells (two plays, three additions, two generators) × 60 seeds: 720 runs plus 60 starting models.

## 4. What is measured

**The primary probe set.** Every settled retry with an open twin (234 probes at LR1, 229 at LR9). No copy equals any
probe, so none is seen in training. Retries whose failed take is not, or is, the last step of the history are also reported
separately ("non-adjacent", "adjacent").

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
- *neutral-line skill*, both arms: with no object named, the chance given to settled retries is at most a quarter of their
  open twins'. The AUC of open probes above settled retries is reported, not gated: a weaker bar than W6b's (section 8);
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
primary set. One exception to W6b's rules: the skill gate uses only the twin ratio (section 8). Tests 3 and 4 are
differences: they read "positive" if a difference of at least 0.05, "none" if inside the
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
success rate in general, from 58% to 32% of its named takes at LR1 (section 7). Only override would separate the two readings.
Its absence would not show that pretrained models (B2, DK) do not override.

## 7. Limits

- The copies change how often the play episodes are presented (the pool grows by about 160%). They do so equally for
  retry and look copies, and the "nothing" condition shows the base level.
- **Look copies** are matched on prefixes and tokens, not on what they teach. Retry copies add about 30,000 supervised take
  failures; look copies add none. In the privileged arm this lowers the success rate of takes naming the object from 58%
  to 32% (LR1) and from 71% to 55% (LR9), at seed 200. That can shrink the association on the twins without any retry being recognised, which is why every
  reading goes through the association check and the relative rule (the settled shift must be small next to the twins'
  own).
- **P's and PR's copies come from different kinds of history.** They are matched in number per task line, but P's named
  copies come from its random actions spread over the episode (24% and 26% at the first step). PR's mostly come from the
  privileged player's deliberate first-step take failing in a fresh house (64% and 70%). The primary set excludes the
  histories the copies contain, but the arms are still trained on different parts of the history space.
- About 30% of copies are seven steps long and use two positions no play episode or probe uses. This is the same in every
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
- **Checks-only pilot and calibration** (`scripts/research/W6c_pilot.py`, jobs 7703639, 7703670 and 7703703). P and PR
  with retry copies, both generators, seeds 900 to 903, from W6b's pilot starting models. Only the no-object skill and the
  association were read, on the non-adjacent retries (the frozen gate uses all retries); the settled shift and the
  named-line share were not.
  - **Adjacent copies only (first version):** the skill was not kept (settled over twin 0.10 to 0.58; AUC 0.80 to 0.89).
  - **Adding copies after a gap:** the skill improved but stayed variable.
  - **With copies at every later step (frozen version):** settled over twin was 0.05 to 0.32 in P and 0.00 to 0.07 in PR
    (LR1), 0.01 to 0.17 and 0.00 to 0.06 (LR9). The retries-only AUC was 0.81 to 0.91 in P at LR1, 0.90 to 0.94 at LR9,
    and 0.88 to 0.98 in PR. The association (P − PR on twins) was 0.09 to 0.16 and 0.15 to 0.22.

  **Changed after this pilot,** which read only these quantities:
  - the dose (copies at every later step);
  - copies stop once the object is carried, a bug found by a test;
  - the AUC is no longer gated; the matched twin ratio is. The AUC is a ranking: values of 0.81 to 0.91 mean some settled
    retries are not fully recognised, so W6c's "skill kept" is a **weaker and more variable level than W6b's** (W6b
    required AUC 0.90 and saw 0.97 to 0.98; a privileged pilot seed reached a twin ratio of 0.32). What protects the reading
    is that an item counts as registered with the object named only if its neutral gap is at least ln 2, so weaker
    recognition makes the named-line check harder to pass, not easier. The AUC is reported beside the gate.

  The association threshold (0.10) is unchanged, although the pilot puts LR1 close to it: "uninformative" at LR1 is a
  real possibility.

  The **calibration** applied W6c's rules to W6b's archived no-object-named cell. It reads "recognition is not
  maintained on the named line" at both generators: the privileged arm's registered share is 0.30 and 0.36, and the
  shift on its registered items is +0.006 and +0.012 against the replayed arm on the same items.
- **One fresh reviewer** (method and code); responses in section 10.

## 9. Execution

CPU only, 0 GPU-hours. One 24-core ice-cpu job, plus a continuation job (`afterany`), as in W6b: 2 queue slots, about 3
hours, and about 0.2 GB of scratch (W6 total about 1.0 GB).

## 10. Review and responses

One fresh review of method and code (`review_W6c_2026-12-12.md`, verbatim). A confirming pass of the revision follows
there.

| Finding | Response |
|---|---|
| 1 (blocking): the ln 2 registration rule would call W6b's ambiguous cell "override" | Registration is now gap preservation (at least 0.9 of the item's own neutral gap), judged on the privileged arm. Calibrated on W6b's archived runs: that cell now reads "recognition not maintained" (section 8). The planted test that passed for the wrong reason now expects "not maintained". |
| 2 (blocking): removal nearly guaranteed and over-labelled; probes in the copies verbatim | Removal is worded "consistent with partial transfer and with an override out-trained"; the asymmetry is stated (sections 1 and 6); no copy equals any probe. |
| 3: attribution ignored test 3; "in step" counted as keeping the error | Attribution now requires test 3 to be a positive difference of at least 0.05; difference tests no longer get W6b's states. |
| 4: look copies do not match the drop in named-line success | Stated in section 7; every reading goes through the association check and the relative rule. A take-copy control was considered and not added: it would teach the twins' true outcomes and so remove the association it is meant to preserve. |
| 5: P's and PR's copies come from different histories | Disclosed (section 7); adjacent and non-adjacent probes reported separately. |
| 6: registered-items comparison unpaired | Now paired: P and PR on the items P registers. |
| 7: no pilot | Checks-only pilot run, three times; it changed the dose and the skill gate (section 8). |
| 8 (minor) | Counts corrected; seven-step copies noted; the registration rule's origin stated. The residual row is covered by W6b's state tests, not a planted learner. |

The confirming pass (appended to the same file) found nothing blocking. Adopted before the freeze:
- the copy numbers were recomputed for the frozen scheme;
- the report's subset note and the docstrings now name the primary set correctly;
- the reason for not gating on the AUC is restated, and the weaker skill bar is stated;
- the one-step-prefix exclusion and the pilot's subset are disclosed;
- the probe-exclusion call moved inside the error handling.
