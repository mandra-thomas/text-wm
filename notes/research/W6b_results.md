# W6b results: keeping the skill of recognising a settled failure

2026-12-12. Design: [W6b_design.md](W6b_design.md), frozen at `research-W6b-design-frozen-2026-12-12` (9210f9a),
**designed after W6's results were read**. Machine report, unedited: [W6b_report.md](W6b_report.md). Runs:
[W6b_runs.md](W6b_runs.md). Anything labelled **post hoc** was designed after W6b's results were read (script
`scripts/research/W6b_posthoc.py` at 3404345, output `W6b_posthoc.json`).

## 1. Summary

**Pre-specified outcomes, as the machine read them** (identical at both generators):

- **Settled-rich episodes, task lines balanced: "uninformative".** The added episodes kept the skill. But they also wiped
  out the thing the test needed: the privileged models' extra confidence on *open* cases like the probes (their *open
  twins*). Privileged minus replayed on the twins fell from 0.41 to 0.08 (LR1) and from 0.46 to 0.09 (LR9). The settled
  shift was 0.000. With nothing left to spill over, the skill's role cannot be judged.
- **Settled-rich episodes shown with no object named: "persists"** (privileged minus replayed +0.166 at LR1, +0.213 at
  LR9). "Despite knowing better" is **not licensed**. The reason is the design's fixed rule that this condition never
  licenses by itself: its task symbols share nothing with the named ones, so a skill rehearsed there need not carry over.
  It is *not* the registration share of 0.70 and 0.77, which would have met the licence's condition of at least one half.
- **Open-only episodes (the dilution control): skill lost, small shift "in step".** Privileged minus replayed is +0.021
  and +0.026, and settled retries get the same chance as their twins.

**What the persisting cell shows (post hoc reading).** A model that learned to recognise a failed retry with no object
named uses that recognition only partly when the object is named:

| Privileged models (LR1) | Settled retry | Its open twin |
|---|---|---|
| object named | 0.18 | 0.50 |
| other object named | 0.01 | 0.07 |
| no object named | 0.002 | 0.06 |

By DK's item-level definition, 16% (LR1) and 23% (LR9) of settled retries are *dissociated*: recognised as failures,
yet pushed above even odds when the object is named. That is close to DK's 24% for B2's pretrained models, and far from
W6's 1.6%. Replayed models in the same condition have none.

## 2. What was done

A house has six boxes, some locked, and may hold a key and a coin. A player has a task line ("find the key", "find the
coin" or "explore the house") and looks, checks locks and tries to take objects. A small Transformer (0.41 million
weights, arbitrary symbols, never trained on language) learns to predict each reply.

As in W6, each of 60 new seeds first trained on goal-free episodes, then for 2,000 steps on:

- **play:** 20,000 episodes of the *privileged* player (who sees the house) or of its actions *replayed* in a fresh house;
- **plus one addition:**
  - nothing;
  - 20,000 *settled-rich* goal-free episodes (many retries of failed takes), task lines balanced;
  - the same settled-rich episodes, all shown as "explore the house" (**no object named**);
  - 20,000 *open-only* goal-free episodes (no settled failures), the dilution control.

Both generators were used: **LR1** (the task says nothing about the house) and **LR9** (a named object is more likely
present). 1,020 runs, none excluded; all 60 starting models were competent.

The **settled shift** is the chance given to a settled retry when the task names its object, minus the chance when it
names the other object. Its exact value is 0. The design compares the privileged models with the replayed ones (P − PR).

## 3. Pre-specified results

**Skill check, read first** (no object named; settled retry's chance as a share of its open twin's, at most 0.25):

| Added | P, LR1 | PR, LR1 | P, LR9 | PR, LR9 |
|---|---|---|---|---|
| nothing | 0.93 | 0.87 | 0.96 | 0.72 |
| settled-rich, balanced | 0.05 | 0.04 | 0.05 | 0.03 |
| settled-rich, no object named | 0.04 | 0.04 | 0.04 | 0.03 |
| open-only | 0.99 | 0.98 | 0.99 | 0.99 |

Both settled-rich conditions keep the skill in all 60 seeds of each arm (AUC 0.97 to 0.98); the other two lose it.

**Primary tests** (P − PR settled shift on retries; Holm over 8; margin ±0.05):

| Added | LR1 | LR9 | Reading | State |
|---|---|---|---|---|
| settled-rich, balanced | +0.000 | -0.000 | no difference | removed |
| settled-rich, no object named | +0.166 (0.151 to 0.182) | +0.213 (0.189 to 0.238) | difference | persists |
| open-only | +0.021 | +0.026 | difference, inside the margin | in step |
| open-only minus settled-rich | +0.021 | +0.026 | difference, inside the margin | removed |

The "removed" state in the balanced condition is overridden by the association check: P − PR on the open twins is
+0.077 and +0.090, under the required 0.10. Hence "uninformative".

**Why the association collapsed (descriptive).** In the balanced episodes, takes under the naming line often follow a
failed take and themselves fail. That is exactly the history region the twins sample. So the privileged models'
chance on named open twins fell from 0.48 (nothing added) to 0.14, and their excess on all uncertain probes from 1.42 to
0.51 nats. The design did not anticipate this, but its association check caught it. Open-only episodes collapsed the
association further (0.020 and 0.025).

**Nothing added** repeats W6 on new seeds: P − PR shift +0.395 and +0.451 on retries; +0.351 and +0.379 over every
settled kind (W6: +0.347 and +0.387).

## 4. The persisting cell, read post hoc

The no-object-named condition kept both the skill (no object named) and the association (P − PR on twins +0.43 and
+0.51), so it is the one cell where both are present.

**Recognition is deployed only partly when the object is named.**
- *On average.* The log-odds gap between twin and settled retry is 3.1 nats with the object named (LR1), 3.5 with the other
  object named, and 4.5 with no object named. As a share of the neutral gap, the named line keeps 0.70 (LR1) and 0.77 (LR9).
- *By probe.* With the object named, 64% to 66% of probes keep at least half their own neutral gap. The P − PR shift on
  those probes is only +0.041 (LR1) and +0.060 (LR9). Most of the shift sits on the third of probes that the model
  stops recognising when the object is named.

**The named task also pulls settled log-odds about as much as open ones.** P − PR in log-odds is +2.71 nats on settled
retries against +2.30 on twins (LR1), and +2.47 against +2.80 (LR9).

**Item level, DK's definition.** An item is *registered* if, with no object named, the failure at least halves the odds
against the twin. It is *goal-dependent* if naming the object adds more than 0.25 nats. It is *dissociated* if both hold
and the named-line chance exceeds 0.5.

| Privileged models, no object named added | LR1 | LR9 |
|---|---|---|
| dissociated | 0.158 (0.139 to 0.178) | 0.226 (0.197 to 0.256) |
| registered and goal-dependent, not flipped | 0.580 | 0.548 |
| also registered on the named line itself (DK's stricter variant) | 0.104 | 0.142 |
| goal-dependent without registration | 0.010 | 0.012 |

Replayed models in the same condition: no dissociated item. Privileged models with nothing added (as in W6): 0.020
and 0.011, almost all goal-dependent without registration (0.64 and 0.71).

**The replayed models recognise failures with the object named.** In the same condition, their named-line settled retry is
0.004 against a twin of 0.060. So recognition rehearsed with no object named *does* reach the named line when nothing
competes with it there. In the privileged models it is weaker there, where the named line carries a strong learned link
to success.

## 5. Relation to B2 and DK

- **B2** (`research/B2-replication`; pretrained OLMo 2 1B, LoRA). Privileged models register failed retries with no object
  named, yet keep about three quarters of the task line's effect on the open twins (+1.86 against +2.52 nats at LR1).
  W6b's persisting cell keeps all of it in log-odds (above).
- **DK** (`research/DK-dissociation`). It found 23.7% of B2's privileged retries dissociated (17.2% registered on the
  named line too), against 1.6% in W6. It attributed W6's low figure to models losing the reading, and said the
  contrast mixed pretraining, size, rendering and training length.
- **W6b.** A from-scratch symbolic model, with recognition kept alive by goal-free rehearsal, reaches 16% to 23%
  dissociated (10% to 14% registered on the named line too). The B2-like pattern appears once recognition is
  maintained. In this setting language pretraining is not needed for it.

**What this cannot separate.**
- *Override* (the model reads the failure on the named line and the task wins) cannot be told from *partial transfer*
  (recognition learned under one task symbol, and weakened under another by play data in which named takes rarely
  fail). Both predict what was seen, including the replayed models' full transfer.
- The per-item split between the two is visible (65% of probes keep the named-line gap and carry a small shift; 35%
  lose it and carry most of it), but this is behaviour, not mechanism.
- Settled log-odds at chances near 0 have no fixed meaning (W7). The models, renderings, sizes and training differ from
  B2's. The cell was chosen for reading after the outcome was known.

## 6. Limits and disclosures

- **Post hoc.** Section 4 and the comparison in section 5 are post hoc. The item-level script was run once with a bug
  (absent classes were skipped, not counted as 0); it was fixed before any number was read, and the corrected run is the
  one reported.
- **Machine wording.** For the no-object-named cell it says "does not carry over to the named lines". The data say it
  carries over *partly* (registration share 0.70 and 0.77).
- **The balanced test.** Its outcome was correctly "uninformative". A test that keeps the skill *and* the association
  would add settled failures only where the twins do not sample, or add failed retries to the privileged player's own
  episodes, as B's counterfactual-copy arm did (CPU, not run).
- **Resources.** CPU only, 0 GPU-hours: 2 h 42 min of one 24-core node (job 7702441; 7702442 found the study complete).
  816 MB on ICE.
