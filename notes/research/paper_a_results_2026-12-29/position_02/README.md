# When the better code appears second

**[Live results and confirmation status](report.md)** · [Frozen plan](plan.md) · [Numerical methods](methods.md)

## Independent OLMo confirmation on 32 new houses

![OLMo position interaction and predictions on 32 new houses](olmo_position_fresh.png)

Moving the statistically better code from first to second reduced accuracy by 71.5 percentage points under conflicting definitions and 16.0 points under unrelated definitions. The difference was **55.5 points** (95% paired house interval 45.7 to 65.0). It was positive in 30 of 32 houses. The original display gave a negative interaction of 29.3 points. The change across presentations was 84.8 points (69.9 to 99.2). On the original display even first-position conflict accuracy was only 24 of 256. A floor on accuracy can change the sign of the contrast.

The display-specific additive model predicted 58.0 points before any new results were inspected. Adding a special coefficient for position in conflicts predicted 70.5 points. The models each predicted 93.0% of OLMo's code-grouped choices, versus 87.1% for always following the evidence. Adding the coefficient changed log loss by 0.0003 nats per choice (interval −0.0048 to 0.0052). Allowing additive weights to vary with the display improved log loss by 0.1021 nats (0.0696 to 0.1338) compared with a shared additive fit. Thus the large observed interaction is compatible with competition among additive cues. These observations cannot identify an internal mechanism. Learning the additive weights from controls and agreement alone failed to predict the drop when the correct code came second.

The analysis was added after launch and frozen before the analyst inspected the fresh answers. All 5,120 choices terminated with a valid letter. Among code-grouped conflict and unrelated choices, 24 tied on the original X and Y logits. Even resolving all ties against the result leaves 49.0 points. Run `python -B confirmation.py` with NumPy for the transition and sensitivity checks using the [tie identities](fresh_ties.json). See the [vector figure](olmo_position_fresh.pdf) and [full report](report.md).

### A boundary from the four-house pilots

On asymmetric tables grouped by code, OLMo got 64 of 64 bare choices correct when the larger occupied count indicated the correct answer and only 3 of 64 when it indicated the wrong answer. OLMo selected the larger occupied count 125 of 128 times. On these asymmetric assignments the same code was also more frequent overall, so the pilot cannot distinguish these two shortcuts. Low baseline accuracy on disagreement cases precludes a claim that definitions displaced an already demonstrated ability to solve them.

The controlled grouping manipulation changed the interference penalty by 2.9 points (−10.0 to 10.5) and the position interaction by 7.4 points (−7.8 to 24.6) in the direction of greater conflict-specific position dependence under code grouping. The four houses overlap the confirmation sample. The [pilot results](../display_02/report.md) leave the contribution of grouping alone unresolved.

## Original 16 houses, retrospective

![OLMo listing order in the original 16 houses](olmo_position_archive.png)

On the original 16 houses, grouping by state left OLMo near the floor on conflicts. Its unrelated choices depended heavily on listing order. Grouping by code improved both conditions overall, but most of the remaining conflict errors occurred when the better code appeared second. Panels A and B show observed accuracy. Panel C compares the same conflict observations with expected accuracy from models fitted while holding out each house in turn. Both the additive and explicit interaction models track much of this pattern. Training without any conflicts misses the decline. See the [paired losses](loss_differences.csv) for uncertainty.

## Before seeing the fresh answers

For the 32 new OLMo houses, the display-specific additive model predicts conflict accuracy of 85.3% when the better code is first and 20.9% when second. The model with a separate listing coefficient on conflicts predicts 89.7% and 15.8%. After subtracting each model's predicted position difference on unrelated definitions, their predictions for the primary interaction are 58.0 and 70.5 percentage points. Those numbers are forecasts. The figure above shows cross-validation on the original material.

The [full-cohort forecasts by position](forecasts_by_position.csv) average the [frozen probabilities](predictions.csv) over the balanced design. To regenerate them and independently verify the original OLMo fits with SciPy's BFGS optimizer, run `python -B verify_fit.py` here after numerical replay. To regenerate the [vector figure](olmo_position_archive.pdf), run `python -B figure.py .` with Matplotlib. This also generates the separate confirmation figure once the 32-house OLMo panel is available.
