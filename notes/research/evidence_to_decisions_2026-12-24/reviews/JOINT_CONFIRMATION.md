# Confirmation of the joint rehearsal corrections

**Accepted for CPU preflight on 24 December 2026.** All four findings in `JOINT_REVIEW.md` have been addressed within the stated scope. The frozen EPROC files, generator, prompt counts and manifest remain unchanged. This review used synthetic records only. I did not run a native tokenizer, model, GPU job, or any development or confirmation scoring.

I checked the revised adapter and checker against EPROC commit `2165a7a3e4bbc18591b03fb06cfee9a9448853be`, including the native source-weight and runtime identity checks and observed projection precision checks. The source and design verification succeeded. The joint suite passed all 46 tests. From the package root with the project Python environment, I ran

```sh
export PYTHONPATH=/private/tmp/text-wm-eproc-extensions
python -B -m joint.adapter verify
python -B -m pytest -q -p no:cacheprovider joint/test_joint.py
```

## Independent checks

I copied the synthetic bfloat16 records and runtime measurements to the float32 path, generated a fresh execution identifier and seal with the new adapter, and varied the declared and observed settings. Relabeling the path and declared precision failed. Rewriting parameter counts alone still failed. Rewriting parameter counts and logit dtype together failed on the measured projection precision. Even one bfloat16 projection input failed. In total, 13 fresh-seal mutations were rejected, including changed probe names, missing or inconsistent parameter counts, incorrect timing keys, a Boolean peak byte count, an incompatible reported revision, changed shard metadata with a stale aggregate digest, caching enabled and an incorrect maximum token count.

As a positive control for the trust boundary, replacing all three observed precision fields consistently and minting a new receipt for the same synthetic score records passed. A locally computed digest only detects inconsistency with the bound data. Independent custody of the original receipts, code, execution records, checkpoint and tokenizer is still required to establish that the forwards happened. Positive timing and memory fields do not demonstrate physical feasibility. Approximately 125 GB of float32 weights alone exceed an 80 GB device, and the load, write, recovery and reserved-memory measurements remain external. No token or GPU-hour measurements are inferred here.

On all three paths I independently checked every practice tie group, including ten equal and ten unequal settled presentations and five equal and forty unequal uncertain presentations per form. I separately planted ties only on the omission failure question and on one mapping of the B-named task. The checker correctly distinguished the 70 unique-truth omission failure ties from zero omission mean ties, recovered 14 unique-truth B-named ties per form and retained the ten equal-truth ties per task and form. The side-by-mapping denominators were four in practice and seven in the technical fixture. These diagnostics leave the original marginal admission rules intact. Shared-coin integration remains the downstream evaluator's responsibility.

The reviewed SHA-256 prefixes are `6363ca143cac3481` for the adapter, `c915587baa3cd853` for qualification and `d5ef415c39b7ee44` for tests. The unchanged generator and manifest prefixes are `2fcf6c7ce63e12b6` and `a7e6c18b1cf56749`. The next eligible technical step is the CPU-only offline tokenizer check in `joint/REPORT.md` using the pinned local snapshot, first on practice. A tokenizer pass cannot qualify the model or admit later scoring.
