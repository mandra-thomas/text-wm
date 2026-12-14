# Prediction record: planning transplant from DR3's probe-measured excess onto DR3p's cached r0 predictions

Written 2026-12-14 20:16 CET, BEFORE running the full computation below.

What the author had already seen: DR3p_results.md sections 1-3 up to test H3 (H1 +0.379, H2 -0.027, H3 +2.50),
DR3p_design.md section 8 (accounts, design simulation of perfect/partial learners), DR3_results.md primary table and
per-arm excess table, DR3 per-run E and E_len fields. One exploratory run on training seed 1401 only: r0's aligned cache
with a UNIFORM log-odds shift on every take (-2 to +2 nats) gave 0 take-first in L at every shift; rp1's own aligned
cache gave 0.40. NOT seen: DR3p's mild-arm (rph, rmh) results, its dose family G1-G4, its distortion table, its hybrid
decomposition, the per-seed values of any arm except seed 1401.

Construction (parameter-free with respect to DR3p data): for each training seed s in 1401-1416 and arm a, the arm's
aligned-line predictions are modelled as r0's aligned-line cached predictions at seed s, with the success log-odds of
every goal take whose exact interventional success is strictly between 0 and 1 shifted by delta_a(s, L), where L is the
number of steps in the query's history (capped at 5) and delta_a(s, L) = E_len{L}(a, s) - E_len{L}(r0, s) from DR3's
per-run metrics. Looks, checks, settled takes unchanged. The arm's neutral-line predictions are r0's neutral-line
predictions (the line-free part of the models is assumed shared). Variant U uses delta_a(s) = E(a, s) - E(r0, s) at
every length (level only). Exact-learner references: perfect learner of each arm's data (C.Exact with source ("DR", a))
and the log-linear partial learner at DR3's fraction (0.896 = T1 slope), on the same episode sets.

Predictions to be computed and then compared with DR3p's per-seed observed values (metrics file):
H1 = d_L(rp1) - d_L(r0); H2 = d_T*(rm1) - d_T*(r0); H3 = line cost(rp1) - line cost(r0), natural-weighted points;
H4 = line cost(rm1) - line cost(r0); the same contrasts for rph and rmh. VOI planner primary, threshold secondary.

Expectation stated before computing: variant U predicts H1 near 0 (from the seed-1401 exploration), i.e. the theory's
level-only transplant fails on premature commitment; variant L (length profile) predicts H1 > 0 only if DR3's excess
falls between history lengths 3 and 4 by enough to cross the planner's decisions; the author expects it to under-predict
H1 (guess: below half of +0.38).

Agreement criterion: predicted seed-mean inside the observed 95% interval of the same contrast = "agrees"; otherwise
"disagrees", with the ratio predicted/observed reported.

**Addendum (about 20:25 CET; the time first written here, 20:40, was a mistake; before the full 16-seed run; the predictions above are unchanged).** A one-seed test of the
script (training seed 1401) was run and read: for rp1, transplant variants L and U both gave a premature-commitment
shift of 0 in L, the perfect learner 1.0 and the 0.896 partial learner 0.9. Two diagnostics were also run on seed 1401:
W8c's planted predictor (exact predictions, unsettled goal takes shifted by 0 to +3 nats) never took first in L, while
the rp1 perfect learner's "takes" hybrid took first in 0.50 of L and its per-history "level" hybrid in 0.68. On that
basis a post hoc diagnostic (exact predictions plus the arm's per-seed probe excess on unsettled goal takes, "planted_E")
was added to the run. It is labelled post hoc. The SHA-256 of the record as first written (before this addendum) was
8eb472670aa5de7d0ef762bbb939eff254b237fccaf58d11947ff01b30e0f4e4.

**Notes added after the comparison (2026-12-14b, review findings 2 and 7).** (i) The exact-learner references and the
planted diagnostic named above were not in the reported run: they took about 5 minutes a seed, so the script was given a
`--refs` switch (default off) before the 16-seed run; the predictions are unaffected (section 4.7 of the theory note).
(ii) "20:16 CET" is the time this record was written, as a scratch file, before the continuation branch was checked out
(20:19); it was copied into the branch and committed at 20:27. Only the push order (records before comparisons) is
external evidence.
