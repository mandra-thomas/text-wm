# Prediction record: the two-level profile law for the value-of-information planner (theory note section 4.7)

Written 2026-12-14 about 20:35 CET, after the planning-transplant prediction record (same date) and the one-seed
diagnostics it discloses, and before the full transplant result, any per-seed DR3p distortion value, or any per-seed
DR3p take-first value other than training seed 1401's was read. Code: `scripts/research/theory_profile_law.py`; output
`notes/research/theory_ae_profile_law.json`.

**Why.** On seed 1401 a uniform shift of every unsettled goal take's log-odds (0 to +3 nats, on exact or on r0's cached
predictions) never produced a premature take in stratum L, while the rp1 perfect learner's per-history level did. The
value-of-information planner compares taking now with looking first and then taking, so a shift that is the same at
both histories largely cancels. The hypothesis is that what moves the first decision is the *difference* between the
shift at the root (the first planner decision, history length 3) and the shift at the histories reached after one
planner action (length 4).

**Construction.** For each training seed $s$ (1401 to 1416) and arm $a$, take r0's aligned-line cached predictions at
seed $s$ and add, to the log-odds of every goal take whose exact success is strictly between 0 and 1, the shift
$\delta_{\text{root}}$ at histories of length 3 and $\delta_{\text{after}}$ at longer histories, where
$\delta_{\text{root}} = u_{\text{root}}(a, s) - u_{\text{root}}(\text{r0}, s)$ and
$\delta_{\text{after}} = u_{\text{after}}(a, s) - u_{\text{after}}(\text{r0}, s)$, with $u$ DR3p's own measured line
shift (aligned minus neutral log-odds) of the model at the planner's queries: `uncertain_root` and
`uncertain_after_empty_look` in DR3p's `distortion_at_queries` (per model). Looks, checks and settled takes unchanged.
This uses DR3p's measurement of the models' *predictions*, never its planner outcomes.

**Predictions.** The predicted contrast for arm $a$ is the take-first share in L of the shifted r0 predictions minus that
of r0's unshifted aligned predictions (H1-type: $d_L(a) - d_L(\text{r0})$), and the corresponding natural-weighted
regret difference (H3-type), value-of-information planner.
- **Profile law (rp1):** the predicted seed-mean H1 lies inside DR3p's observed 95% interval (+0.344 to +0.413), and the
  predicted H3 inside +2.21 to +2.79.
- **Level control:** with both shifts set to their per-seed average, the predicted H1 is below 0.05.
- For rph, rmh and rm1 the predictions are recorded and compared descriptively (their observed values have not been read
  by this author, except rm1's H2 and H4 seed means).

**Readings.** "Profile law holds for rp1" if both rp1 predictions fall inside the observed intervals; "holds for the
share only" or "holds for the cost only" if one does; "fails" otherwise. The per-seed Pearson correlation between
predicted and observed rp1 H1 contributions is reported descriptively.

**Author's expectation.** That the share is predicted to within a factor of 2 and the cost is under-predicted, because
the r0 base differs from rp1's own base predictions (looks and checks), which the construction leaves unchanged.

**Note added after the comparison (2026-12-14b, review finding 7).** Of `DR3p_results.md`, the author had read sections
1 to 3 (up to test H3) before writing this record, not section 6, which publishes the arm-mean distortions at the
planner's queries (including rp1's profile of about +0.17 nats). The construction has no free parameter either way.
