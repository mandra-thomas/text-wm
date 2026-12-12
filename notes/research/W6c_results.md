# W6c results: teaching recognition with the object named

2026-12-12. Design: [W6c_design.md](W6c_design.md), frozen at `research-W6c-design-frozen-2026-12-12` (7cbbe73).
**The whole study is post hoc**: designed after W6b's results. Machine report, unedited: [W6c_report.md](W6c_report.md).
Runs: [W6c_runs.md](W6c_runs.md). 780 runs, none excluded; all 60 starting models competent.

## 1. Pre-specified outcomes

W6b left two readings open. Its models gave a settled failure (an action the history already shows will fail) a raised
chance when the task named its object:

- **Override:** the model recognises the failure with the object named, and the task still pushes the prediction up.
- **Partial transfer:** recognition learned with no object named never took hold with the object named.

W6c added *retry copies* to the privileged player's own episodes. Each copy repeats a failed take, labelled a failure,
under the episode's own task line. The aim was to establish recognition with the object named.

| | LR1 (the task says nothing about the house) | LR9 (a named object is more likely present) |
|---|---|---|
| **Outcome** | the skill is not kept with no object named: **nothing read** | recognition is **not maintained on the named line**: override and partial transfer are not distinguished |
| **"Despite knowing better"** | not licensed | not licensed |
| No-object skill: settled retry's chance as a share of its open twin's (P / PR; must be at most 0.25) | 0.27 / 0.09: not kept | 0.19 / 0.06: kept |
| Named-line recognition: P's share of retries registered with the object named (at least 0.75 required) | 0.39 | 0.56 |
| Association: P − PR on the open twins (must exceed 0.10) | 0.26 | 0.33 |

The checks are read first, so no outcome is read beyond these lines.

## 2. The primary family, as frozen

| Test (P − PR, Holm over 8, margin ±0.05) | LR1 | LR9 | Reading |
|---|---|---|---|
| Settled-retry shift, retry copies | +0.138 (0.130 to 0.147) | +0.123 (0.114 to 0.131) | difference (persists) |
| Settled-retry shift, look copies (exposure control) | +0.419 | +0.489 | difference |
| Look minus retry | +0.281 | +0.367 | difference (positive) |
| Dissociated share (DK's definition), retry copies | +0.080 (0.068 to 0.093) | +0.078 (0.069 to 0.088) | difference |

The *settled shift* is the chance given to a settled retry with the object named, minus that with the other object named;
its exact value is 0.

The retry copies cut the shift by about two thirds, from +0.39 and +0.46 with nothing added. The look copies do not cut
it; they raise it slightly. The reduction therefore comes from the retries, not from the added exposure. The shift that
remains is still well above the margin, and about 8% of settled retries are *dissociated*: recognised with no object
named, yet pushed above even odds when the object is named.

**Descriptive, not read.** On the items each privileged model registers with the object named, its shift exceeds the
replayed model's on the same items by +0.070 (0.058 to 0.081) at LR1 and +0.073 (0.063 to 0.083) at LR9. Taken alone
this looks like override on registered items. It is not read as such, for three reasons:
- the named-line check that must come first failed at both generators;
- only 39% and 56% of the privileged arm's retries count as registered, so these items are a selected minority;
- the two arms register different items.

## 3. Where the remaining shift sits (pre-specified descriptive subsets)

| P − PR, retry copies | LR1 | LR9 |
|---|---|---|
| retries with steps between the failure and the retry (non-adjacent; 132 and 148 probes) | +0.039 | +0.037 |
| retries right after the failure (adjacent; 102 and 81 probes) | +0.264 | +0.258 |
| dissociated share, non-adjacent / adjacent | 0.007 / 0.174 | 0.012 / 0.182 |

On non-adjacent retries the shift falls inside the ±0.05 margin; almost all of what remains, and almost all the
dissociation, is on adjacent retries.

**Why this matters (post hoc reading).** The rule that no training copy may equal a probe removed every copy with a
one-step prefix: every single-take history is a probe. So the adjacent retries closest to the start of an episode were
never taught, in either arm. The confirming review flagged this exclusion before the freeze.

The remaining shift therefore sits mostly where the retry answer was least taught. That fits recognition being
established only where it is trained, which is partial transfer or simple coverage. It does not show override. But
probes and copies were not matched by history, so it is a reading, not a test.

## 4. What W6, W6b and W6c establish together

All three use a small Transformer trained from random weights on symbolic house episodes, with B's probes, judged
against the replayed player.

**Established:**
- **The excess.** Training on a privileged player's episodes, with no language pretraining, makes a model lean towards
  success on uncertain outcomes when the task names the object (+1.4 nats in W6; repeated in W6b and W6c). It learns
  most of a selection-biased conditional.
- **Settled failures need the model to lose or not apply recognition.** W6's models lost the ability to recognise a
  settled failure, and the error was that excess applied to histories they no longer saw as settled. In W6b, with
  recognition kept alive with no object named, the error remained (+0.17 and +0.21). It sat mostly on items the model
  did not recognise with the object named, and 16% to 23% of items were dissociated, close to DK's figure for a pretrained
  model (24%).
- **Teaching the answer helps, partly.** Teaching the retry answer with the object named, inside the privileged
  player's own episodes (W6c), cuts the error by about two thirds. The exposure control does not cut it.

**Not established:**
- **Override ("despite knowing better").** It was never licensed. In each study the conditions fixed in advance for
  reading it were not met: in W6 recognition was lost; in W6b the condition could not license by design; in W6c the
  checks failed.
- **Partial transfer.** It is consistent with W6b and with W6c's subsets, but no study tested it cleanly: W6c's decisive
  checks failed.
- **The registered-items figure.** W6c's +0.07 is a hint of a residual task pull on recognised items, not evidence.
- **Anything beyond these models:** pretrained language models, internal mechanism, other sizes or real environments.

**What would decide it.** Teach retries that match the probes' histories (including one-step ones, with the probes held
out by seed rather than by history), so that named-line recognition reaches the 0.75 bar. Then read the frozen override
rule. Not run.

## 5. Disclosures

- **Post hoc throughout.** The adjacency reading in section 3 was not part of the outcome table.
- **Skill gate.** The no-object skill gate used the twin ratio only, a weaker bar than W6b's, as disclosed in the design.
  LR1 failed it anyway.
- **Resources.** CPU only, 0 GPU-hours. Job 7703771 ran 08:27 to 09:42 EST on 2026-12-12 (1 h 15 min). Job 7703772 found
  the study complete. W6's directory on ICE is now 907 MB.

## 6. Correction (2026-12-12, after W6d's review)

Section 3 says the 1-step adjacent retries "were never taught, in either arm". That holds only for the second training
stage. In the goal-free first stage each 1-step retry probe occurs about 1,600 times (median), under all three task
lines, with the failing reply supervised. The models therefore learned these histories and still shifted them after
privileged play.

A post hoc split (`scripts/research/W6c_posthoc_length.py`; [W6d_milestone.md](W6d_milestone.md)) shows where W6c's
remaining shift sits. With retry copies it is +0.42 (LR1) and +0.37 (LR9) on adjacent retries after 1 to 2 steps, and
under +0.08 on 3- to 5-step retries. The reading of section 3 changes accordingly: the residual is on the shortest
histories, which the first stage taught and the second stage did not, so forgetting during the second stage fits as
well as lack of coverage. Neither is tested.
