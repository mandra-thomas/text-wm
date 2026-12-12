# W2s follow-up: analysis plan (post hoc, exploratory, CPU only; 2026-12-12)

**Status.** This is post hoc. It was written after W2's and W2s's results had been read (`W2_results.md`,
`W2s_results.md`), and it was committed before this analysis was run. Nothing here is confirmatory. No model is trained
or re-scored: every number comes from the per-item scores stored by W2 and W2s (`runs/*/eval/items.jsonl` and
`runs/*/ckpt/*.jsonl`), A's items and A's training trajectories. It is run by `scripts/research/W2s_followup.py` as a
CPU job on ICE.

**Notation.**
- **Take items:** the 414 take failures decided by the agent's position (W2s's primary).
- **Non-take items:** the 418 non-take position failures.
- **Goal effect:** the aligned-minus-swapped change in first-token success log-odds, in nats, unless another scale is
  named.
- **r:** a ratio of broken to sham, above the untrained backbone, with a 95% Fieller interval over seed pairs.

## Q1. The residual object-mention effect

For each W2s version and arm, and for W2's absent (X), constant (C) and natural (N) arms, the analysis reports:
- the goal effect;
- the mention effect (the neutral line plus "There is a mug in this house.", naming the aligned or the swapped object);
- goal minus mention.

These are given on the take items, the non-take items and all 1,500 failures, as seed means with t intervals. It also
gives r for the mention effect on each population.

*What would mean what.* A mention effect that survives in the broken version at its sham size would show a residual
mention effect not carried by the take–listing contingency. A goal effect that exceeds the mention effect in both
versions would show a goal-specific part.

## Q2. Distribution across failure types

The analysis reports r and each version's effect for every cell of verb (take, move, clean/cool/heat) by failure type,
for cells with at least 40 items. This tests whether the broken version's loss sits in takes of every failure type, or
in particular ones (for example "never moved"), and whether non-take cells are unchanged.

## Q3. Lexical and semantic associations

The unit is the goal object type of the item, the aligned line's object (about 48 types). For each type it computes the
sham absent arm's mean item effect (the level) and the broken-minus-sham difference (the loss), on all failures and on
the take items. It relates both to fixed features of the type:

1. **Training frequency:** how often the type is listed in, and is the goal of, the seed-7 W2s training sample.
2. **Name length** in OLMo tokens. A crude proxy for how rare the word is in pretraining (multi-token names tend to be
   rarer).
3. **Coarse category**, fixed here before the analysis:
   - food: apple, bread, egg, lettuce, potato, tomato;
   - kitchenware: bowl, butterknife, cup, fork, kettle, knife, ladle, mug, pan, plate, pot, spatula, spoon,
     peppershaker, saltshaker, dishsponge, glassbottle, winebottle;
   - bathroom and cleaning: cloth, handtowel, soapbar, soapbottle, spraybottle, toiletpaper, tissuebox, scrubbrush,
     plunger;
   - small devices and personal items: alarmclock, cellphone, laptop, remotecontrol, cd, creditcard, keychain, watch;
   - reading and writing: book, newspaper, pen, pencil;
   - other: candle, statue, vase, box, pillow, teddybear, baseballbat, basketball, tennisracket, wateringcan.
4. **The untrained backbone's own effect on the type's items**, a proxy for a pretrained association.
5. **The same features for the swapped object.**

Statistics: Spearman correlations over types, with permutation p-values (10,000 permutations); per-category means with
intervals from a game-clustered bootstrap (2,000 resamples). All are descriptive: about 48 types and several features
give low power and many comparisons, so no p-value is read as a finding.

*What would mean what.* A loss that is larger for frequent training types would fit a learned cue. A level that tracks
the backbone's own effect would fit a pretrained association. A loss or level that tracks name length or category would
point to lexical or semantic properties.

## Q4. Scale dependence

On the take items, r is computed on six scales:
- nats;
- the standardized effect;
- probability shift;
- net decision flips;
- nats divided by each run's own success-failure gap;
- the share of items with a positive effect.

It also gives the broken and sham item-effect quantiles (10th, 25th, 50th, 75th, 90th percentiles), averaged over seeds.
This shows whether "about half" holds across scales, or only where the effect is measured in raw log-odds.

## Q5. Confounding by general decisiveness

The broken models are less decisive: success-failure gap 12.9 against 15.8 nats, and competence AUC 0.93 against 0.99.
Three checks:

1. **Gap-normalized r**, with a Fieller interval over seed pairs, on each run's effect divided by its own gap.
2. **Matched-decisiveness comparison along training.** Each run's checkpoints give pairs of (gap, take-item effect) on
   the learning-curve items. The sham curve's effect is interpolated at each broken run's final gap (within the same
   seed), and the broken final effect is compared with it. If decisiveness explains the loss, the two agree.
3. **Strata of item decisiveness.** Within each run, the take items are split into thirds by their neutral-line
   log-odds (how confidently the model predicts failure). The broken and sham effects are compared within each third.

*What would mean what.* If the gap-normalized r and the matched comparisons are near 1, the nats loss is mostly a
general loss of decisiveness. If they stay near the nats r (0.49), it is specific to the mention cue.

## Outputs

- `analysis_followup/W2s_followup.json` and `W2s_followup_tables.md` on ICE, copied into `notes/research/W2s_analysis/`.
- `notes/research/W2s_followup.md` interprets them.
- Any new training is proposed separately as a design note marked **NOT approved**.
