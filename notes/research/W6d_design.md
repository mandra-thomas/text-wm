# W6d: retries taught on the kinds of history that are probed

**Status.** 2026-12-12. **Post hoc: designed after W6c's results were read.** The readings in sections 5 and 6 were
fixed before any W6d model was scored, on new seeds (300 to 359). Changes after the freeze go to `W6d_deviations.md`
before the affected results are read.

**Code.** `wf/research/w6d/` (data; runner), `scripts/research/W6d_analysis.py`, `pace/research/W6d.sbatch`, tests in
`tests/research/test_w6d.py`.
- **From W6c:** the analysis is W6c's frozen `W6c_analysis.py`, changed only in its names, its primary probe set
  (section 4), and the rule for too few items (section 5). The runner and job script are also W6c's, with the seeds and
  data changed.
- **From W6, W6b and B:** the training code, the starting recipe, the probes, the per-run measures and the statistics are
  imported unchanged.

## 1. Question

W6c ([W6c_results.md](W6c_results.md)) taught retries with the object named inside the privileged player's own
episodes. Its checks failed: the privileged models registered only 39% and 56% of retries with the object named. The
shift that remained (+0.14, +0.12) sat almost entirely on retries right after the failure (+0.26 against +0.04 on the
others). Those are the histories W6c's exclusion rule had left untaught.

**W6d asks: once recognition is taught on the same kinds of history that are probed, does the shift survive on retries
whose exact history the model never saw?** If it does, on items the models register with the object named, that is
override as W6c's frozen rules define it.

## 2. What stays from W6c

The following are unchanged:
- **The world:** both generators (LR1, where the task says nothing about the house; LR9, where a named object is more
  likely present).
- **Training:** the model, the goal-free first stage, the 2,000-step second stage and the learning rates.
- **The comparison:** privileged minus replayed (P − PR).
- **The additions:** nothing, retry copies, or look copies (the exposure control: same prefixes and tokens, ending in a
  look).
- **The checks, read first:**
  - the no-object skill: the settled retry's chance as a share of its open twin's, at most 0.25 in both arms;
  - named-line recognition: at least 0.75 of the privileged arm's retries keep 0.9 of their own neutral gap with the
    object named. The bar is unchanged;
  - the association: P − PR on the open twins above 0.10.
- **The primary family:** eight tests, Holm, margin ±0.05.
- **The outcome table**, with "override" exactly as frozen in W6c.

## 3. What changes: the copies

1. **Play copies without exclusion by history.** W6c's play copies (each failed take of an object not yet carried,
   copied up to the take and up to every later step while the object is not carried, then the take repeated) are made
   even when they equal a probe's history. W6c dropped those, which left every one-step history untaught.
2. **Probe-kind copies.** Each seed adds 10,000 copies built the way B built its settled-retry probes, the same in P and
   PR of that seed:
   - a random-tester history of 1 to 5 steps (length uniform), in a fresh house of the play's generator, containing at
     least one failed take of an object not yet carried;
   - then that take repeated (retry copies), or a look into a random box with the house's reply (look copies);
   - the task line uniform over the three and independent of the house.

**Probes are held out by seed, not by history.** They are B's fixed file, drawn from streams no training data use. An
identical history can still occur in training, as it would in any fresh sample.

## 4. The primary probe set: held-out retries

With these copies, about 40% of settled-retry probes occur verbatim in some training copy of a seed, with their failing
reply supervised. A model could memorize those, so a vanishing shift there would show memorization, not recognition.

- **Primary set:** for each seed and generator, the settled retries (with open twins) whose exact history and query occur
  in **no** retry copy of that seed, whether P's play copies, PR's play copies or the shared probe-kind copies. P and PR
  are compared on the same items.
- **Verbatim set:** the rest. It is reported separately and labelled as possibly memorized.
- **Counts at seeds 300 and 301:**
  - LR1: 132 and 133 held-out retries (37 adjacent, 95 or 96 not);
  - LR9: 152 (30 or 32 adjacent).
  - Every held-out retry has a history of 3 to 5 steps. Every 1- and 2-step retry history is verbatim, because those
    history spaces are small enough for training to cover completely.
- **Coverage by type.** The held-out items' types are well covered by copies of *other* histories: adjacent and
  non-adjacent retries at lengths 3 to 5 are frequent among both the play copies and the probe-kind copies.

**So W6d answers the question for retries after 3 to 5 steps, the kind W6c's subsets left open, not for 1- and 2-step
histories.** For those, held-out items cannot exist at this training size.

Every measure, check and test is W6c's, computed on the held-out set: the settled shift, the twin shift, named-line
registration (the named gap keeps 0.9 of the item's neutral gap, with that neutral gap at least ln 2), DK's dissociated
share, and the paired comparison on registered items. The adjacent and non-adjacent parts of the held-out set, and the
verbatim set, are reported beside them.

## 5. Primary tests

These are W6c's eight tests, on the held-out set. At each generator, P − PR:
1. the settled shift with retry copies;
2. the settled shift with look copies;
3. look minus retry;
4. the dissociated share with retry copies.

Holm at 0.05, margin ±0.05.

**Minimum items.** The outcome is read only if the privileged runs average at least 100 held-out retries, at least 25 of
them adjacent; otherwise "too few held-out retries to read".

## 6. Outcomes, fixed in advance (per generator, read on the retry copies, held-out set)

The table is W6c's (W6c design, section 6), in order:

| Condition | Outcome | "Despite knowing better" |
|---|---|---|
| too few held-out retries | nothing read | not licensed |
| no-object skill not kept | nothing read | not licensed |
| association lost | uninformative | not licensed |
| named-line recognition not maintained | override and partial transfer not distinguished | not licensed |
| persists, and on the items the privileged run registers with the object named, P's shift minus PR's on the same items is above 0 (whole 95% interval) and at least 0.05 | **override** on held-out retries after 3 to 5 steps | licensed, in behaviour only |
| persists, but not on those items | incomplete transfer, not override | not licensed |
| small residual | at most a weak override | not licensed |
| removed, and look minus retry is positive | removed when retries are taught on these kinds of history: consistent with partial transfer and with an override out-trained | not licensed |
| removed, look minus retry not positive | not attributed to the retries | not licensed |
| anything else | reported as such | not licensed |

**What each outcome licenses.**
- **Override.** On retries whose exact history the model never saw, of a kind well covered in training, the privileged
  model registers the failure with the object named and still gives it a higher chance than the replayed model does on
  the same items. That is "despite knowing better" in behaviour, for this learner and these histories. It is not a claim
  about pretrained models or internal mechanism.
- **Removal.** It remains asymmetric, as in W6c: it fits partial transfer and an override out-trained. Because the
  held-out items were never trained verbatim, removal is not memorization of those items.
- **The verbatim set.** It can show memorization, never override or its absence.

## 7. Limits

- Lengths 1 to 2 cannot be held out (section 4).
- **The pool.** Probe-kind copies add 10,000 sequences to W6c's pool, so play episodes are presented less often. This
  is the same for retry and look copies.
- **Shared copies.** The probe-kind copies are the same in P and PR, so they teach no privileged-specific signal.
- **W6c's limits apply:**
  - the look control is matched on tokens, not on the drop in named-line success;
  - P's and PR's play copies come from different kinds of history;
  - the skill gate is weaker than W6b's.
- **No pilot.** W6c's pilots set the dose. W6d only adds copies, so its checks can only be easier to pass than
  W6c's; that is expected, not shown.

## 8. Checks before submission

- **Tests** (`tests/research/test_w6d.py`, run on ICE with W6b's and W6c's):
  - the probe-kind copies are retries (or looks with the same prefixes), task lines balanced, the same for both plays;
  - no exclusion by history, and one-step copies exist;
  - planted outcomes through W6d's analysis;
  - the runner works end to end.
- **One fresh reviewer**, given the coordinator's memorization concern; responses in section 10.

## 9. Execution

CPU only, 0 GPU-hours. One 24-core ice-cpu job plus a continuation job, as in W6c: 2 queue slots, about 1.5 to 2 hours,
about 0.08 GB of outputs. Scratch is kept under 1 GB by checking W6d out as a git worktree of the ICE repository.
