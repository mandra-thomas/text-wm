# W2s: is the absent-line arm's goal effect the object-mention shortcut? (design, 2026-12-12)

**Status: post hoc.** W2s was decided after W2's results had been read (`W2_results.md`). The owner approved it on
2026-12-12. Its question, construction, estimand, readings and decision rules are fixed here, before any W2s score
exists. It has one primary reading; everything else is exploratory. Frozen with its code at
`research-W2s-design-frozen-2026-12-12`, after one fresh review. Budget: 5 GPU-h (ledger cap 11.37 for W2 and W2s
together). At most three queue slots. Outputs only under `/storage/ice1/2/1/gmat3/research/W2s`; W2's tree is read
only.

**Code.**
- `wf/research/w2s/modify.py`: the two data versions.
- `wf/research/w2s/run.py`: a copy of W2's runner with the three differences listed in its header.
- `wf/research/w2s/config.py`.
- `scripts/research/W2s_check.py`, `scripts/research/W2s_analysis.py`.
- `pace/W2s_*`.
- `tests/test_w2s.py`.

Everything else is W2's frozen code, imported unchanged.

## 1. Question

In W2, OLMo-2-1B trained with **no task line at all** kept 0.31 of the natural arm's goal effect (98.3% interval 0.19 to
0.41). The goal effect is the change in success log-odds, on actions the history shows will fail, when the task line
names the action's object instead of another object. W2 could not say where this part comes from. One candidate is a
shortcut that the transcripts themselves teach.

**The shortcut.** In ALFWorld, a take can only succeed on an object the transcript has just listed at the agent's place.
So "the object's type has been listed earlier in the transcript" almost perfectly predicts success: in W2's data, takes
on such types succeed 93% of the time, takes on unlisted types 0.4%. A model can learn "listed earlier, so it works"
without any task line. At test, the aligned task line is the only mention of the object in 89% of the failures, so it
supplies exactly that cue.

> **W2s asks: if the same training data are changed so that "listed earlier" no longer predicts success, and nothing
> else changes, does the absent-line arm's goal effect go away?**

## 2. Accounts and their predictions

Let $r$ be the fraction of the absent arm's goal effect that remains when the take–listing contingency is broken, on
take failures decided by the agent's position (section 5). Let $r_{\text{other}}$ be the same fraction on non-take
failures decided by position, whose contingency is **not** broken (the construction changes takes only).

- **Shortcut (learned "listed earlier, so it works" for takes).** *Predicts* $r$ near 0. It is falsified if $r$ is
  clearly above two thirds. If the shortcut is take-specific, it predicts $r_{\text{other}}$ near 1; if it generalizes
  across verbs, it predicts a drop there too.
- **Pretrained association made usable by training, and robust to the data's contingency.** *Predicts* $r$ near 1 and
  $r_{\text{other}}$ near 1. It is falsified if $r$ is clearly below one third.
- **Other learned structure** unrelated to the listing contingency. *Predicts* $r$ near 1 as well; W2s does not separate
  it from the pretrained account.
- **A mixture** predicts $r$ in between.

**What a low $r$ does and does not establish.** The broken data teach that whether an object was listed is irrelevant to
whether a take works. That could remove a learned shortcut, but it could also override a pretrained association by
counter-evidence. So "removed" is read as **"the effect depends on the take–listing contingency in the training data"**.
That is what makes it a shortcut learned from the agent's experience rather than a fixed pretrained tendency. (W2's
format-only control showed that the pretrained model alone, without outcome training, gives no effect.)

The aligned-minus-neutral and swapped-minus-neutral effects per version show whether a change comes from the aligned
line losing its lift or from the swapped line moving.

## 3. The matched data pair

Both versions are built from one W2 sample of the same seed (A's privileged-player trajectories, as in W2). Takes are
eligible when three conditions hold:
- the object's type was listed earlier only inside content lists ("On the desk 1, you see a mug 1, and a pen 2.");
- the type never appears in an earlier action or in the room description;
- every list that names it also holds at least as many items of types that no action of the trajectory names.

A seeded random set of eligible successful takes is selected. Its size is set from the seed's own counts so that the
two take-success rates become equal: with $L$ takes on listed types, of which $L_s$ succeed and $L_f$ fail, and $U$
takes on unlisted types,

$$k = \frac{L_s \, U}{L_f + U}.$$

That gives about 4,700 takes per seed. For each selected take:

- **broken version:** every earlier list item of the taken object's type is removed, so the take succeeds on a type
  the transcript never listed;
- **sham version:** the same number of items is removed from the same lists, chosen at random among types that no
  action names.

**Achieved (CPU check, seeds 7 to 15):**
- *Broken version, takes.* Takes on listed and unlisted types succeed equally often (0.849 to 0.857 for both, at every
  seed): the cue predicts nothing. **Other verbs keep the cue** (for example, moves succeed 92% after a listing and
  never without one); the construction cannot change them without changing outcomes.
- *Sham version.* The original rates are kept (0.93 and 0.004).

**Held fixed between the versions, by construction and checked for every seed:**
- every action and outcome, so the marginal take success rate (and every other outcome) is identical;
- every task line and opening observation;
- the number of list items removed, observation by observation (about 6,200 per seed in both), so the number of
  mentions is the same;
- the optimizer-step plan, computed once from the sham version and used by all four runs of a seed;
- the seed's initialization and the learning rate (W2's $1.6 \times 10^{-3}$);
- everything else in W2's procedure.

**Residual mismatches that cannot be removed:**
1. **Which items disappear.** In the broken version 99.9% of removed items are of the episode's goal type, because
   nearly every successful take is the player taking its goal object. The sham removes non-goal items. So in the
   broken data the goal object is usually not listed where it is found. For the **natural arm** this also teaches "the
   task line names an object that is not listed, and the take works", which is close to the test situation. It also
   lowers legitimate use of the goal (the goal object no longer shows up where expected). Natural-arm results are
   therefore secondary and read with this in mind. The **absent arm** sees no task line, so the goal's identity is not
   available to it.
2. **Contents failures stop being determined in the broken version.** If listed contents can omit an object that is
   there, a take that fails because the object is not listed is no longer settled by the history. The primary reading
   therefore uses only **take** failures decided by the agent's position (`away_from_receptacle` and
   `away_from_receptacle_never_moved`, 414 items): taking from a receptacle you are not at fails in both versions. The
   418 non-take position failures are a separate pre-specified test, and the other failure types are exploratory.
3. **Tokens.** The removed item names differ in length: token totals differ by 0.05% (broken longer). Observation
   tokens differ by the same small amount.
4. **Both versions have incomplete lists**, unlike W2 and real ALFWorld. Both are equally incomplete; only which items
   are missing differs.
5. **What the absent arm can learn about the goal.** It sees no task line, so before a take it cannot know which object
   is the goal. But in the broken data "the first object taken was never listed" correlates with being the goal.
6. **Noise within a seed pair.** The two versions share the sample, initialization and data order. Their dropout draws
   differ, because sequence lengths differ slightly.

## 4. Arms, seeds, cost

| Arm | Versions | Seeds |
|---|---|---|
| Absent task line (W2's X) | broken, sham | 7 to 15 (fresh) |
| Natural task line (W2's N) | broken, sham | 7 to 10 (fresh) |

There are 26 runs, in one GPU job (H100 or H200), at about 0.155 GPU-h each as measured in W2. The order runs
broken/sham pairs of the absent arm first, then the natural arm, so a cut job leaves complete pairs. The time limit is
4:45, which is the ledger reservation. The CPU check and the analysis are CPU jobs. Queue slots: the check, then the GPU
job and the analysis (at most two at once).

## 5. Primary estimand and readings

The primary is the absent arm on the 414 take failures decided by position. With $b$ the untrained 1B backbone's goal
effect on them (W2's stored scores, −0.016 nats) and $E^{v}_{s}$ the absent arm's effect in version $v$ at seed $s$,

$$r = \frac{\operatorname{mean}_s (E^{\text{broken}}_{s} - b)}{\operatorname{mean}_s (E^{\text{sham}}_{s} - b)}.$$

It gets a 95% Fieller interval, with the seed as the unit. A pair is read when both runs pass A's competence rule, and at
least six pairs are needed; otherwise the reading is "not interpretable". **If the competence exclusions differ between
the versions, the reading over all finished runs governs.** Competence partly reflects the very cue the broken version
removes (the cue alone reaches AUC 0.965), so excluding by version could select. If the sham effect is not above the
backbone (95% paired interval), the reading is "no effect to remove". The same ratio on the standardized effect, the
probability shift and the net share of decisions changed is printed beside it; nats is the declared primary.

| Reading | Interval of $r$ | Meaning |
|---|---|---|
| removed: mostly the shortcut | entirely below 1/3 | the effect depends on the take–listing contingency in training (section 2) |
| partly the shortcut | from 1/3 to 2/3 | a substantial part, not all |
| reduced by at least a third, size not determined | below 2/3, reaching below 1/3 | the contingency matters; how much is open |
| kept: not the shortcut (at most a third removed) | entirely above 2/3 | the listing contingency does not carry it (pretrained or other, not separated) |
| less than two thirds removed, size not determined | above 1/3, reaching above 2/3 | mostly not the contingency; how much is open |
| increased | entirely above 4/3 | not predicted by any account |
| not determined | spans both 1/3 and 2/3, or unbounded | nothing concluded |

The second test, $r_{\text{other}}$ on the 418 non-take position failures, is read with the same table (95%, no
correction) and is labelled exploratory. The two accounts' predictions for it are in section 2.

**Precision.** Simulated with W2's absent arm on these 414 items: 1.163 nats above the backbone, seed SD 0.442. The
spread of the broken-minus-sham difference within a seed is unknown, so three values are shown; nine pairs.

| True $r$ | Spread 0.2 | Spread 0.35 | Spread 0.5 |
|---|---|---|---|
| 0 | removed 0.98 | removed 0.77, reduced-by-a-third 0.22 | removed 0.50, reduced-by-a-third 0.43 |
| 0.5 | partly 0.39, the two "size not determined" 0.55 | not determined 0.44 | not determined 0.65 |
| 1 | kept 0.98 | kept 0.76, less-than-two-thirds 0.23 | kept 0.49, less-than-two-thirds 0.44 |

The wrong side did not occur.

## 6. Exploratory (pre-specified)

- $r$ for the absent arm on all 1,500 failures and on each failure type.
- $r$ on the mention lines: the shortcut predicts it falls too.
- The natural arm's broken-against-sham ratio, and the absent arm's share of the natural arm's effect within each
  version. W2's 0.31 should reappear in the sham version; four seeds.
- Competence and within-cue competence, legitimate use, the reply-opening rate, and curves at W2's checkpoints, per
  version.

## 7. Gates, stopping and retries

1. **CPU check** (at the tag): W2s and W2 unit tests. Then `W2s_check.py`:
   - the matched-pair invariants for all nine seeds;
   - the cue broken and kept;
   - token totals within 0.5%;
   - W2's learning rate copied and hash-checked;
   - W2's backbone scores present.

   It writes `gates/data_gate.json`.
2. **GPU job:**
   - 3-step smoke runs of the broken absent arm and the sham natural arm, seed 7, under `smoke/`. Each must finish with
     finite losses and a final evaluation; this writes `gates/smoke_gate.json`.
   - Then all 26 runs, resuming any partial run.
3. **Analysis** (CPU, `afterany`): `analysis/W2s_metrics.json`, `W2s_report.md`, `SHA256SUMS`.

A failed gate stops everything after it. No seed is added after results are read. Retries: none fit the budget except
the analysis job.

## 8. What W2s cannot show

- Whether the absent arm's remaining effect, if kept, is pretrained or learned some other way.
- Whether a removed effect was a learned shortcut or a pretrained link overridden by the data's counter-evidence
  (section 2).
- The natural arm's composition: its broken version also changes its goal-related data (section 3, mismatch 1).
- Anything beyond OLMo-2-1B, this player, A's items and the first-token readout.
- Any statement about understanding. Competence is only a format check: the "object already named" cue alone reaches
  AUC 0.965 on the competence items.

## 9. Review and responses

One fresh reviewer read the draft (50cf474): [review_W2s_2026-12-12.md](review_W2s_2026-12-12.md), verbatim.

| Finding | Response |
|---|---|
| F1: the cue is broken for takes only, but half the primary items were other verbs | Primary is now the 414 take failures decided by position; the 418 non-take ones are a separate pre-specified test with predictions per account (sections 2, 5) |
| S1: power and baseline from another population; never-moved failures excluded without reason | Both position reasons included; baseline and precision recomputed on the 414 takes |
| S2: "near 1" for the pretrained account asserted; the broken data can override a pretrained link | Section 2 now reads "removed" as "depends on the take–listing contingency"; aligned and swapped against neutral added |
| S3: other scales | Ratio on the standardized effect, probability shift and net flips printed beside the primary |
| S4: sham could remove types an action names (desklamp, etc.) | Acted types are now every "word number" in any action; two new check invariants (broken removes only taken types, sham only never-acted types) |
| S5: competence exclusion could differ by version | Exclusions reported per version; if they differ, every finished run governs; planted test covers both cases |
| Minor | Residuals printed per run in the report; "kept" now says "at most a third removed"; seed-pair noise and the goal-correlation of the first take stated (section 3); `select` docstring fixed. The data gate is never overwritten by design; the submit script refuses `check` when it exists. |

## 10. Deviations

- **2026-12-12, W2s-D1 (analysis code only; logged before any W2s score was read; the GPU job 7702518 was already
  training from the frozen checkout and was not touched).** The confirming review
  ([review_W2s_confirming_2026-12-12.md](review_W2s_confirming_2026-12-12.md)) found that the rule "if competence
  exclusions differ by version, every finished run governs" switched only the primary's ratio and interval. Its seed
  count, per-seed values, the other-scale ratios, the non-take test and the exploratory ratios stayed on the competent
  pairs. **Change:** when the rule triggers, every reading uses all finished runs; the competent-pair primary is kept
  as a sub-entry. A planted test covers the trigger case. Report wording only:
  - the non-take test is labelled exploratory, as in section 5;
  - "takes moved" now reads "takes selected";
  - the effect-over-gap co-reading (review S2) is printed;
  - the competent-pair reading replaces a duplicated column.

  `pace/W2s_env.sh` and `pace/W2s_analysis.sbatch` take the checkout from `W2S_CODE`, so the analysis runs from a
  separate checkout at `research-W2s-deviation-2026-12-12`. The frozen analysis job 7702519 was cancelled before it
  started. No estimand, population, threshold, run or training code changed.
