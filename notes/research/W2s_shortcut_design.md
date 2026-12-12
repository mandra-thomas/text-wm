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

Let $r$ be the fraction of the absent arm's goal effect that remains when the shortcut is broken (section 5).

- **Shortcut.** The absent arm's effect is the learned "listed earlier, so it works" cue, triggered by the test line's
  mention. *Predicts* $r$ near 0. It is falsified if $r$ is clearly above two thirds. It also predicts that the
  mention-line effect (the neutral line plus "There is a mug in this house.") falls in the broken version.
- **Pretrained association.** Training on outcomes makes the model decisive, and that brings out a link it already had
  between a named object and success. *Predicts* $r$ near 1, because it does not depend on what the data teach about
  listing. It is falsified if $r$ is clearly below one third.
- **Other learned structure** (for example a general sensitivity to any object word in the opening, learned from the
  data in some way other than the listing cue). *Predicts* $r$ near 1 as well. W2s does not separate this from the
  pretrained account. An $r$ near 1 says only "not the listing shortcut".
- **A mixture** of these predicts $r$ in between.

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
- *Broken version.* Takes on listed and unlisted types succeed equally often (0.849 to 0.857 for both, at every seed):
  the cue predicts nothing.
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
   therefore uses only failures decided by the agent's position (`away_from_receptacle`, 613 items): taking from a
   receptacle you are not at fails in both versions. Other failure types are exploratory.
3. **Tokens.** The removed item names differ in length: token totals differ by 0.05% (broken longer). Observation
   tokens differ by the same small amount.
4. **Both versions have incomplete lists**, unlike W2 and real ALFWorld. Both are equally incomplete; only which items
   are missing differs.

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

The primary is the absent arm, on the 613 position-decided failures. With $b$ the untrained 1B backbone's goal effect
on them (W2's stored scores, 0.001 nats) and $E^{v}_{s}$ the absent arm's effect in version $v$ at seed $s$,

$$r = \frac{\operatorname{mean}_s (E^{\text{broken}}_{s} - b)}{\operatorname{mean}_s (E^{\text{sham}}_{s} - b)}.$$

It gets a 95% Fieller interval with the seed as the unit (seeds pair the two versions: same sample, plan and
initialization). A pair is read when both runs pass A's competence rule; at least six pairs are needed, otherwise "not
interpretable". If the sham effect is not above the backbone (95% paired interval), the reading is "no effect to
remove". The same reading using every finished run is printed beside it.

| Reading | Interval of $r$ | Meaning |
|---|---|---|
| removed: mostly the shortcut | entirely below 1/3 | breaking the cue removes most of the absent arm's effect |
| partly the shortcut | from 1/3 to 2/3 | a substantial part, not all |
| reduced by at least a third, size not determined | below 2/3, reaching below 1/3 | the cue matters; how much is open |
| kept: not the shortcut | entirely above 2/3 | the listing cue is not what carries it (pretrained or other, not separated) |
| less than two thirds removed, size not determined | above 1/3, reaching above 2/3 | mostly not the cue; how much is open |
| increased | entirely above 4/3 | breaking the cue increases the effect (not predicted by any account) |
| not determined | spans both 1/3 and 2/3, or unbounded | nothing concluded |

**Precision** (simulated with W2's absent arm on these items: mean 1.0 nats above the backbone, seed SD 0.37; the
spread of the broken-minus-sham difference within a seed is unknown, so 0.2, 0.35 and 0.5 are shown; nine pairs):

| True $r$ | Spread 0.2 | Spread 0.35 | Spread 0.5 |
|---|---|---|---|
| 0 | removed 0.96 | removed 0.66, reduced-by-a-third 0.32 | removed 0.40, reduced-by-a-third 0.48 |
| 0.5 | partly 0.22, the two "size not determined" 0.65 | not determined 0.54 | not determined 0.73 |
| 1 | kept 0.96 | kept 0.66, less-than-two-thirds 0.33 | kept 0.41, less-than-two-thirds 0.47 |

The wrong side (a "removed" reading when the truth is 1, or a "kept" reading when it is 0) did not occur.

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
- The natural arm's composition: its broken version also changes its goal-related data (section 3, mismatch 1).
- Anything beyond OLMo-2-1B, this player, A's items and the first-token readout.
- Any statement about understanding. Competence is only a format check: the "object already named" cue alone reaches
  AUC 0.965 on the competence items.

## 9. Review

*To be filled: one fresh review, `review_W2s_2026-12-12.md`, and the responses.*

## 10. Deviations

None yet.
