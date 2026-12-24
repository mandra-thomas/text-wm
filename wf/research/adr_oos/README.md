# Predicting responses to unfamiliar prize-machine rules

This secondary analysis tests whether responses to two ordinary machine rules predict how a task changes forecasts under three withheld rules. The strict forecast uses only training summaries and the rules. The conditional reconstruction adds measurements about the evaluation cases, recorded in separate belief and stated-state prompts. Neither forecast may access the evaluation responses being predicted. This comparison can assess prediction and transport. It cannot establish internal mediation or the cost of a decision.

The original trained-model files, development gates and primary analysis belong to the frozen ADR package at commit `6339ae42b9e8f0d7f143747e0a6b6128503e9b18`. Keep those files unchanged. The reviewed [secondary protocol](../../../notes/research/paperA_cpu/designs/ADR_OOS_protocol.md) has original SHA-256 `bc1325d76f7fdf841129a2582578416fc71e45f689abb8d98c361000e20eee35`. The implementation requires independent review before using model records. Tests use simulated inputs exclusively.

### Validation before use

From the checkout root, run the following with the reviewed NumPy installation.

```sh
python -m pytest -q tests/test_adr_oos.py tests/test_adr_oos_firewall.py
```

Before importing any score files, record the date, review decision, source revision and who has seen each outcome summary. If those summaries informed an analytic choice, identify the affected comparison as exploratory. Record the digest returned by `design.prepare(fresh_directory)` separately from the working directory. The function writes the metadata-only split, both fixed resampling arrays and code and design hashes. Use this same directory and recorded hash for every model.

An isolated archive custodian verifies the external per-file source checksums, copies the approved snapshot, and supplies a JSON object mapping each scientific input path relative to the model directory to its original SHA-256. The list of required files is defined by `views.inventory` and excludes timing logs. Do not create the trusted source receipt from unverified input files. Retain both the original archive manifest and the hash of the JSON object independently. If the launch differs from the pinned revision or parameter or item hashes the loader stops. Reconcile documentary differences separately before any continuation.

### Order of operations

Run `pipeline.roster(scores_root)` to capture availability for the five specified models. An isolated process calls `pipeline.lock(scores_root, model, prepared_directory, design_sha, inventory_path, inventory_sha, fresh_lock_directory)` once for each complete model. This includes isolated validation by the original loader. Use the scored model directory's parent as the scores root. Keep the full input and validation records private. The forecasting functions accept only the restricted numerical views. The strict and conditional tables are locked in that order, including predictions for the restricted-vocabulary check. Keep each returned status hash independently and preserve all failed or refused statuses. Diagnose any integrity failure before interpretation.

For a model with two valid locks, `pipeline.release(scores_root, prepared_directory, lock_directory, status_sha, fresh_output_directory)` revalidates provenance and requires exact reproduction of both tables from the allowed views. It then runs the unchanged ADR analysis, computes errors and performs the 10,000 paired target-cluster resamples. A joint secondary gate failure makes the extension unavailable. Original ADR reporting remains subject to its own criteria. Report every model separately, including missing, refused and failed models. Review the original audit, determinism flags, sensitivity limits, secondary sign tier and references alongside the new metrics. An integrity warning requires investigation.

Tables use JSON Lines. Each row contains the model, sample, regime, arm, family identifier, mode, line, rule, prediction and unavailability reason, in that order. Each prediction is the named line minus the same arm's neutral line. The first eight fields form the sorted key. Fit files retain coefficients and singular values. In the metrics arrays, rows follow the stated mode order and columns are own and other, each relative to neutral. The positive modes are descriptive. Only the seven prespecified comparisons for the main informative arm in the three primary modes receive simultaneous intervals. A positive difference favors the second rule. An unresolved difference does not establish equivalence. Conditional evidence for needing the combination requires both component comparisons to improve simultaneously. A rule must beat zero change numerically to count as useful. A strict improvement against gain only supports that specific comparison. The random-task analysis transfers coefficients unchanged, with different wording and task generation. It cannot identify a general reliability curve.

Partner objects can recur across targets. The bootstrap treats target clusters as exchangeable conditional on the split and fixed modes. The disjoint-vocabulary check is descriptive and refitted separately with equal target weights. Neither check warrants a guarantee across models, new splits or arbitrary unseen rules. The reference audit scores the pooled readings after averaging oriented log odds. It counts each neutral, belief and stated-state reading once. For the compensation decomposition, the algebraic reference may be outside the probability range. It is never clipped or presented as a feasible forecast.

### Separation and reporting

Use four distinct private locations for the pre-score design, the read-only source snapshot, the custodian's lock directory and the released analysis. Run validation and locking under an identity or workspace that does not show source data, audit warnings, logs or original analysis to the forecaster. Keep write access to the receipt register separate from write access to the payloads. Offer the analyst only the permitted numerical projections in protocol order. The isolated process first seals all strict predictions and fit diagnostics, then makes evaluation probes available, seals conditional predictions and records the lock hash. Both digests must be traceable to the external register before release. The code enforces data-flow ordering within the process. It cannot grant or enforce file-system permissions on another user's workstation.

If a model passed original admission but failed one of KB, KG-SIGN, KG-MAG or KG-NULL, retain the signed ineligible status in place of both extension locks. Resolve any validation failure first. In that case the original analysis is still required independently, using the same verified source and a new output path at the pinned scoring revision.

```sh
python -m wf.research.adr.analysis --root "$verified_scores" --model "$model" --out "$new_original_output"
```

For models with locked forecasts, the original analysis is preserved in the released directory. Never use a gate failure to skip original reporting or enlarge the eligible sample. Quote CS-H1 for propagation, CS-a for the zero mode, and CS-a together with CS-a8 and CS-Q8 or CS-Q8st for the applicable reversal reading. For the random arm report CS-B for beliefs, CS-a for its mean residual and CS-H1 for its slope. Retain the original Holm decisions, margins, audit caution and duplicate-prompt check. Investigate determinism departures above the frozen tolerance before interpreting apparent effects. Do not select cases by these summaries.

For each line separately, report the fixed-gain correction, observed residual and improvement for each primary mode. Describe persistence only when the correction and residual have matching nonzero signs within each mode, their direction agrees across all three modes and the loss improvement is positive in each. Otherwise list the exceptions. For random-task transfer report which of the gain, direct, product and zero alternatives beat, tied or lost to the unchanged combined rule in every mode and line. Show the ablation separately. Maintain the goal neutral stated-state probe as the shared kernel and disclose this cross-arm assumption.

### Commands for the sealed archive

Use `python -m wf.research.adr_oos prepare` with a fresh directory before accessing newly completed scores. The JSON inventory command takes the sealed per-model directory that contains SHA256SUMS and scores, along with the externally recorded digest of that SHA256SUMS file. The lock and release commands take the scores subdirectory. Record each printed receipt independently after each stage. Use a fresh directory for each model lock and each output.

```sh
python -m wf.research.adr_oos prepare "$design"
python -m wf.research.adr_oos inventory "$snapshot" "$model" "$snapshot_sha" "$inventory"
python -m wf.research.adr_oos lock "$snapshot/scores" "$model" "$design" "$design_sha" "$inventory" "$inventory_sha" "$locks"
python -m wf.research.adr_oos release "$snapshot/scores" "$design" "$locks" "$status_sha" "$out"
```

Do not combine these into a blind batch run. Inspect eligibility status and the integrity records at each boundary. An undefined ratio in the frozen secondary qualifiers can produce a non-finite value in its original CLI output. The separate original.json retains the original serializer. original_warnings.json lists the affected fields and any duplicate-prompt warnings. Hold interpretation until these are reconciled. The forecast and metrics files require finite JSON values.
