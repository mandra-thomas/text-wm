# W2s results: is the absent-line arm's goal effect the object-mention shortcut? (2026-12-12)

**Status: post hoc.** W2s was decided after W2's results had been read. It runs the design frozen at
`research-W2s-design-frozen-2026-12-12` (`notes/research/W2s_shortcut_design.md`). The analysis uses deviation W2s-D1,
an analysis-only fix logged before any score was read (tag `research-W2s-deviation-2026-12-12`). Its rule did not
trigger here: no run failed competence, so every reading uses all nine seed pairs.

The design has one pre-specified primary reading; everything else is exploratory.

**Jobs** (PACE ICE, `--nice=300`):

| Job | What it did | Hardware | Ran (2026-12-12) | GPU-h (`sacct`) |
|---|---|---|---|---|
| 7702518 | smoke, then 26 runs | one H100 or H200 | 04:57 to 08:36 | 3.65 |
| 7702573 | analysis | CPU | 08:37 | – |

All 26 runs finished and all passed competence. W2s used 3.65 GPU-h against 4.75 reserved.

**Outputs.** On ICE under `research/W2s/` (2.1 GB). The automatic report and metrics, with their SHA-256 sums (which
verify), are committed in `notes/research/W2s_analysis/`. Numbers below come from those files unless a line says
"computed here".

## 1. What was asked

In W2, OLMo-2-1B trained with **no task line** still learned part of the goal effect: on actions the history shows will
fail, it favoured success more when the test task line named the action's object than when it named another object.
That part was 0.31 of the natural arm's effect.

A candidate source is a shortcut the transcripts themselves teach. In ALFWorld a take works only on an object just
listed at the agent's place, so "this object's type was listed earlier" almost perfectly predicts that a take succeeds
(93% against 0.4%). At test, the task line is usually the object's only mention.

W2s trained on two versions of the same data:
- **broken:** for about 4,700 successful takes per seed, the earlier listings of the taken type were removed, so
  "listed earlier" no longer predicts take success (0.85 whether listed or not);
- **sham:** the same number of list items was removed from the same lists, but of types no action names, so the cue
  stays (0.93 against 0.004).

Actions, outcomes, task lines, the number of items removed per list, the step plan and the initialization were all held
fixed between the versions.

## 2. Pre-specified primary reading

$r$ is the absent arm's goal effect above the untrained backbone in the broken version, as a fraction of that in the sham
version. It is measured on the 414 **take** failures decided by the agent's position (taking from a place the agent is
not at). This is the population where the cue was broken and where the failure stays settled by the history in both
versions. The interval is a 95% Fieller interval over nine seed pairs.

| Pairs | r (95%) | Reading |
|---|---|---|
| 9 | **0.49 (0.32 to 0.66)** | **reduced by at least a third, size not determined** |

**All nine seeds go the same way.** Absent arm, effect above the backbone, in nats:

| Version | Seeds 7 to 15 |
|---|---|
| broken | 0.69, 0.40, 0.30, 0.69, 0.20, 0.86, 0.33, 0.26, 0.37 |
| sham | 0.87, 0.63, 1.06, 1.33, 0.81, 1.01, 0.81, 0.83, 0.98 |

**Pre-specified exploratory test: the take-specific control.** On the 418 non-take failures decided by position (moves,
cleans, cools and heats, whose cue was **not** broken), r = 1.18 (0.76 to 1.88), "kept". The design gave a take-specific
shortcut the prediction "near 1" here, and a shortcut that generalizes across verbs a drop.

**The same primary ratio on other scales (95%)** removes less:

| Scale | r | Reading |
|---|---|---|
| standardized effect ($d_z$) | 0.84 (0.65 to 1.03) | less than two thirds removed, size not determined |
| probability shift | 0.82 (0.53 to 1.40) | less than two thirds removed, size not determined |
| net share of decisions changed to success | 1.00 (0.41 to 2.07) | less than two thirds removed, size not determined |

**What this means.**
- **Half on the nats scale.** Breaking the take–listing contingency in training removes about half of the absent arm's
  effect on take failures in nats (r = 0.49). That fraction depends on the contingency in the training data, which
  is what the "mention shortcut" names.
- **Take-specific.** The same model keeps its effect on non-take failures, whose contingency was left intact (1.18).
- **Size not settled.** Whether it is half or more is not determined (the interval reaches 0.66).
- **Less on other scales.** The standardized and probability scales remove less (0.84, 0.82), so "about half" holds on
  nats only.

**Limits fixed in advance** (design section 2):
- **Shortcut or overridden link.** A low $r$ cannot tell a learned shortcut from a pretrained link between naming and
  success that the broken data's counter-evidence overrides. Either way, the removed part depends on what the data teach
  about listing and takes.
- **Kept part not attributed.** An $r$ above zero leaves the remaining half unexplained: pretrained association or other
  learned structure, which W2s does not separate.
- **Competence is only a format check.** All 26 runs passed the competence rule, but on these items the "object already
  named" cue alone reaches AUC 0.965.

## 3. What else differs between the versions (exploratory; read beside the primary)

**Means over seeds, nats:**

| Version and arm | Effect, position take failures | Aligned / swapped minus neutral, same items | Mention effect, all failures | Effect, all 1,500 failures | Competence AUC | Success-failure gap | Legitimate use |
|---|---|---|---|---|---|---|---|
| sham, absent | 0.91 | 0.86 / −0.05 | 1.17 | 2.09 | 0.992 | 15.8 | 0.19 |
| broken, absent | 0.44 | 0.42 / −0.02 | 0.63 | 1.85 | 0.929 | 12.9 | 0.10 |
| sham, natural | 3.64 | 3.54 / −0.10 | 5.35 | 8.00 | 0.985 | 14.6 | 3.61 |
| broken, natural | 2.50 | 2.54 / 0.04 | 5.42 | 7.47 | 0.975 | 11.9 | 0.84 |

- **The drop is the aligned line losing its lift.** The aligned line's lift over neutral halves (0.86 to 0.42); the
  swapped line stays near neutral.
- **The mention effect falls too.** On the same take items, the mention line (the object named, not as a goal) keeps
  only 0.18 (0.03 to 0.30) of its sham effect. Over all failures it keeps 0.52.
- **The broken-trained model is less decisive.** Its success-failure gap is 12.9 against 15.8 nats, and its competence
  AUC is 0.93 against 0.99. That is expected: in the broken data an unlisted object can be taken, so listing-decided
  failures are no longer settled.
- **Part of the drop could be general.** Divided by each model's own gap, the take-item effect is 0.034 against 0.059.
  The broken version keeps about 0.58 of the sham's (computed here from the arm means, without an interval). So part
  of the nats drop may reflect a general loss of decisiveness rather than the cue alone.
- **Over all 1,500 failures the absent arm keeps 0.89** (0.75 to 1.03). The change is concentrated where the design
  expected it.
- **By failure type (all verbs together), r runs from 0.42 to 1.75:**

  | Failure type | r |
  |---|---|
  | contents or open state | 0.42 |
  | away from receptacle, object never moved | 0.54 |
  | away from receptacle | 1.10 |
  | not holding the object | 1.36 |
  | hands full | 1.75 |

  These mix takes and other verbs, so they do not show where, within the 414 primary take items, the drop sits. The
  contents failures are no longer settled by the history in the broken version.
- **Natural arm** (four seeds, secondary because its broken data also hide the goal object):
  - on the take items, 0.69 (0.18 to 2.08), not determined;
  - over all failures, 0.93;
  - its legitimate use falls from 3.61 to 0.84, as the design expected.
- **The absent-to-natural share.** The pre-specified ratios could not be read: they need six seed pairs and the natural
  arm has four. Computed here from arm means over all failures, it is 0.26 in the sham version (W2: 0.31) and 0.24 in
  the broken one.

**When the effects separate** (learning-curve failures, nats, absent arm; take-and-position subset in brackets):

| Step | sham | broken |
|---|---|---|
| 13 | 0.45 (0.28) | 0.38 (0.19) |
| 18 | 1.40 (0.72) | 0.83 (0.38) |
| end | 1.96 (0.93) | 1.86 (0.51) |

The two separate from step 18, when the effect first appears, as in W2.

## 4. Residual mismatches (from each run's sample record)

- **Token totals:** within 0.05% between the versions (for example seed 7, absent arm: 2,688,561 against 2,687,494).
- **Takes selected and removals:** identical between the versions at every seed. Take success rates after the change:
  0.85 / 0.85 (broken) and 0.93 / 0.00 (sham).
- **Goal-type removals:** 99.9% of the broken version's removed items are of the goal type, which is why the natural arm
  is secondary.
- **Dropout noise** differs within a seed pair.

## 5. Records

- Design, deviation W2s-D1 and responses: `W2s_shortcut_design.md`.
- Reviews: `review_W2s_2026-12-12.md` and `review_W2s_confirming_2026-12-12.md`.
- Run record: `W2s_runs.md`.
