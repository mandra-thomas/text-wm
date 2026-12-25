# Reproduce the top-token analysis

From the repository root, fetch the archived source branch if your clone lacks its objects and run the following commands. Python 3.10 or later and Git are sufficient.

```sh
git fetch origin research/paperA-legit-semantic
python3 notes/research/frontier_measurement_2026-12-25/evaluate.py --repo . --out /tmp/frontier-top1.csv
cmp /tmp/frontier-top1.csv notes/research/frontier_measurement_2026-12-25/metrics.csv
python3 notes/research/frontier_measurement_2026-12-25/verify.py --repo .
(cd notes/research/frontier_measurement_2026-12-25 && shasum -a 256 -c SHA256SUMS)
```

The primary extractor bounds the two answers in log space. The verifier reads the archived tokens again, calculates intervals in probability space with 40-digit decimal arithmetic, and checks all 63 panel summaries. It checks full-information decisions and cue rankings against the earlier published values. Random-cue rows have equal expected payoff for both actions and no scientifically preferred cue order. Their blank order fields are intentional. The strict-order indicator asks whether the preferred cue scores strictly higher, counting ties as unsuccessful. Each payoff bound is a finite-panel identification limit across possible values for the censored observations.
