# Replaying the Pro threshold audit

Read [the report](REPORT.md) and [tables](TABLES.md). Python 3.11 or later and NumPy are required. Use a normal interpreter with assertions enabled. Run from this directory. Set P to the directory containing the published house, diagnostic_verification and reliability_interventions packages. No network or model access is used.

```sh
python3 freeze.py "$P" | cmp - frozen.json
python3 analyze.py "$P"
python3 check.py "$P"
python3 tables.py > TABLES.md
shasum -a 256 -c SHA256SUMS
```

The frozen cutoff file was generated first, using only the original eight scores and the passed event gate. The independent analysis verifies that fit before evaluation. It uses the public renderer for verb and noun information and to decode the ordinary forecast roster. It imports no original analysis functions. The final check reads the existing published numerical results only after estimation. Floating-point serialization can vary by platform. The numerical check accepts absolute differences of at most $10^{-12}$.

The optional raw-data comparison requires authorized local access to the existing campaign archive R. It runs only read queries. The generated answer supplement contains strict integer codes in the same order as the public event-score records. Codes 1 and 0 mean literal Yes and No after whitespace stripping. Code −1 is unresolved. The audit includes manifest and receipt hashes and hashes of the ordered sequences of request-body digests. No texts or receipt IDs are reproduced.

```sh
python3 verify_receipts.py "$R" "$P" | cmp - verified_answers.json
```

The file family_law.csv gives one row per measurement, family, presentation and law. For the balanced, success and inverted failure scores the A and B columns are scores in natural-log units. For generated and ordinary measurements they are binary attempt indicators, with blanks for unresolved replies. Bounds coincide when identified. Family IDs 0 through 7 are original and 8 through 23 additional. Only the two disjoint groups appear in this file. Candidate masses refer to the matched event questions for every row. The summary.csv file gives rates, bounds, intervals and policy values in each tier. Missing counts in that file refer to the named measurement.

The metrics.json file preserves full precision, input digests, fold membership, all contrasts and all paired intervals. The transfer section is indexed by training presentation followed by evaluation presentation. Within each tier and measurement, estimates contains each arm and paired contrast. Mean gives the lower and upper finite-panel mean. Outer95 gives the lower and upper bootstrap limits. The policy section uses signed score coordinates, so decreasing policies first negate the original score. Null fitted cutoffs decline everywhere. Selectivity on the original eight is registered for the combined score and ordinary forecast only. Separate wording and generated score-request analyses are retrospective sensitivities. The verification.json file lists the independent comparison counts and the hashes of the reference results.
