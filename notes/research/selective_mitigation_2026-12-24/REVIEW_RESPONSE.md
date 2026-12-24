# Review responses and post hoc additions
The independent implementation reviewer found no primary replay/arithmetic defect. Original code and pre-reference output hashes remain unchanged.

1. Extension `random` means all numerical-zero histories, unlike independent replay `open_random`. Supplement separately reports open and settled random conditions and both named shifts versus the fitted neutral task. Reports will name the population.
2. Original gross harm/rescue are squared-error losses. Supplement adds decision-regret gross harm/rescue at every prespecified payoff threshold; reports name the loss.
3. H0-to-Hn transfer includes baseline misspecification, since H0-only baseline fitting chooses zero. It is not pure update transfer; report explicitly.
4. Added post hoc verb-cluster bootstrap: sample the eight verb groups jointly across both folds, refit all coefficients, 200 replicates. This is a dependence sensitivity with only eight clusters, not a confirmatory analysis or justified independent-sample claim. Its choice followed implementation/design review and original replay access. The original 400 paired item resamples remain the prespecified exploratory uncertainty calculation.
