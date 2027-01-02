# When the better code appears second

**[Live results and confirmation status](report.md)** · [Frozen plan](plan.md) · [Numerical methods](methods.md)

![OLMo listing order in the original 16 houses](olmo_position_archive.png)

On the original 16 houses, grouping by state left OLMo near the floor on conflicts. Its unrelated choices depended heavily on listing order. Grouping by code improved both conditions overall, but most of the remaining conflict errors occurred when the better code appeared second. Panels A and B show observed accuracy. Panel C compares the same conflict observations with expected accuracy from models fitted while holding out each house in turn. Both the additive and explicit interaction models track much of this pattern. Training without any conflicts misses the decline. See the [paired losses](loss_differences.csv) for uncertainty.

## Before seeing the fresh answers

For the 32 new OLMo houses, the display-specific additive model predicts conflict accuracy of 85.3% when the better code is first and 20.9% when second. The model with a separate listing coefficient on conflicts predicts 89.7% and 15.8%. After subtracting each model's predicted position difference on unrelated definitions, their predictions for the primary interaction are 58.0 and 70.5 percentage points. Those numbers are forecasts. The figure above shows cross-validation on the original material.

The [full-cohort forecasts by position](forecasts_by_position.csv) average the [frozen probabilities](predictions.csv) over the balanced design. To regenerate them and independently verify the original OLMo fits with SciPy's BFGS optimizer, run `python -B verify_fit.py` here after numerical replay. To regenerate the [vector figure](olmo_position_archive.pdf), run `python -B figure.py .` with Matplotlib. This also generates the separate confirmation figure once the 32-house OLMo panel is available.
