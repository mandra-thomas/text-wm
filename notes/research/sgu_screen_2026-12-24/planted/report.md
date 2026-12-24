# Synthetic checks only

No model responses enter these checks. Rational enumeration and the closed form agree on all 4,848 prompts. The exact success predictor recovers all reference regret. A cue-blind predictor recovers none. Predicting 0.40 in every cell reaches exactly one half, yet fails both cue-use and combining checks. Reading cue reliability without conditioning on the prior also fails combining.

For a separate test, use the exact Yes probability clipped to the interval from 0.001 to 0.999, converted to log odds, and assign answer mass 0.9. Fit both polarities on stated probabilities, then apply the fitted maps to independent practice items. The planted outcome passes with share 0.99950890. The small deviation from perfect recovery reflects finite log odds and ridge calibration. All item surfaces carry identical synthetic predictions, so the bootstrap serves only as a code check. It returned 10000 valid draws out of 10000.

These data do not measure Gemma or establish feasibility of a later experiment.
