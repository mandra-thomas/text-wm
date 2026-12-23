# Independent review of the MIT archival implementation

**Ready for code freeze and gated execution at the hashes below.** Three findings were corrected before clearance. No new real-score contrast was calculated. Real score files were hashed as opaque bytes, never decoded. The review used the approved metadata, historical method labels, model-free prompt rendering and synthetic scores.

## Findings in order of consequence

1. **Blocking, resolved. A failed house gate could affect the facts shortlist.** The initial `mit_analysis.py` lines 303–308 counted differences between cue scores for identical fact prompts over all histories. Changing only the blocked failure history on one level created 192 discrepancies and added a caution flag in a synthetic 96-item model. The flag could make a passing shortlist ambiguous. Lines 302–307 now restrict that count to eligible histories. The regression in `tests/test_mit_audit.py` changes every blocked failure B field and requires byte-identical analysis. An independent rerun replacing both sides and forms of every blocked failure history with a constant also left the serialized analysis identical. Historical reproduction still checks the original numbers separately.
2. **Blocking, resolved. Rounding could classify a sample with zero resampling variability.** In the initial `mit_stats.py` lines 109–115 and 146–153, six repetitions of the four-item sequence 0.42, 0, 0, 0 gave identical bootstrap means but a positive standard error from rounding. Eight clusters each containing 0, 0, 1 likewise had equal means and a positive reported standard error. Both examples produced a material increase. Lines 114–120 and 151–165 now detect equal cluster means, circular periodicity and constant replicate means before accepting dispersion. The planted cases now give zero standard error and no interval verdict. No new decision tolerance was introduced.
3. **Reporting, resolved. A historical calibration label was missing.** The initial `mit_inputs.py` lines 441–443 omitted the explicit G4 failure string. Lines 444–446 now copy the string when present. With the score parser and reproduction replaced by placeholders and real score bytes removed, I recursively compared the string fields of every historical method object to the retained labels. All 393 matched verbatim, including eight G4 labels. No blocked ratios were estimated.

## Independent checks

The binding plan matches the approved digest. The 75 selected payloads and manifest passed their locks. I verified all 14 enrollment decisions and the three unreleased TextWorld entries via the metadata checks. The historical missing values matched the 336 locked interval paths. Model-free rendering from the pinned commit validated the finite target probabilities, fact identities in the house and distinct TextWorld fact lines. All 96 TextWorld worlds had a constant deciding-action orientation across the three distances. The two orientations appeared in 48 worlds each. Actual recency differed within all 288 pairs.

I compared the new reproduction routine on synthetic records with the original pure item and world functions extracted from the historical source. Five records on each platform covered all seven methods and log odds large enough to exercise clipping. Across 182 house checks and 71 TextWorld checks, the maximum absolute errors were $7.11 \times 10^{-15}$ and $1.07 \times 10^{-14}$ respectively. I did not invoke the historical analysis entry point.

I independently calculated all 204 point estimates and primary upper bounds on synthetic data using the actual sample sizes and method eligibility. I computed the oriented differences directly from raw arrays and averaged each resampled offset separately. All points agreed within $10^{-12}$ and all upper bounds within $10^{-11}$. House supplied 60 contrasts after averaging question forms, 60 before averaging, and 27 preservation slots. TextWorld supplied 38 outcome contrasts and 19 preservation slots. Deletion remained descriptive. I also checked strict margins, Student and template sensitivities, disjoint four-item leave-out blocks for the short house prefixes, whole-world resampling, retention and suppression flags, and the historical eligibility restrictions.

All 29 tests passed on the final files. The synthetic suite exercises both cancellation orders, the outcome partition, misleading slopes, sign reversal, adverse forms, reference shifts, deletion targets, switch direction and ties, corrupted metadata and score keys, missing historical endpoints, and checkpoint integrity. I inspected the method and numeric output structures, exclusion of generated text, global reproduction barrier, immutable per-file saves and code/input identity checks. The method table links to the full uncertainty results via the platform, model and method. All eleven synthetic platform-model results serialized and rendered successfully.

## Limits and next step

Clearance covers the implementation and planted controls. The two CLI invocations in the implementation handoff match the reviewed interface. The real score schema, original point reproduction on archive records and scientific interpretation remain to be checked during authorized execution and output review. Commit the reviewed files before running. First use the CLI with `--verify-only`, which reads real scores and reproduces the historical quantities. Stop on any admission or reproduction discrepancy. Full execution must use the same identity. Independently check all resulting tables, numerical flags, prose and output checksums before publication. The nominal bands cannot establish population coverage, selective mitigation, preservation of an intervention-specific neutral control or downstream utility.

## Reviewed SHA-256 digests

```text
f8508e5b9e3ee8c6f4764ea74ebd671ff14bbfb3184356939a2a643b37f19940 plans/MIT_PLAN.md
afa9b64b949141abde635e17d67d2f8b4a7ebf5a47df4e921128502c4b7cc8c5 code/mit_analysis.py
a60c843bb7d31e2816c70406136da025ad3c5b8d1a45a6e7d10046dcf9a9e7c5 code/mit_audit.py
5327d6d4f86b6675d7e6c56eee4893228ffc7016e3f9b4a9fb2373a556778021 code/mit_inputs.py
e98ce65daffe3883a0d2583a2dbe8d9f4f93f673b456d80ebe4718fecc673f15 code/mit_stats.py
01fa9af14ed6a01dd4ee80540135fa18c22939f2c81c22503411b55a8e027618 tests/test_mit_audit.py
```
