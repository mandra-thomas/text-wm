# Independent review of the prior and sequential development launcher

**Approved for supervised execution of the qualifying development panels.** The launcher's scientific dependencies match pilot commit `699661396fa07de8f20fdad78dc37e49e33f17de`. This review covered the controller, three batch wrappers and focused tests. I used synthetic or mocked inputs throughout. No model job, live scheduler query, empirical outcome or confirmation family was needed for this review.

## Scientific eligibility and interpretation

The frozen sensor assigns the zero report equal probability in the two states. Its posterior therefore equals the assigned starting probability. I checked that equality at all five priors with the exact oracle. I also checked that independent weak readings in either direction add their evidence twice, whereas copying the first reading leaves the posterior unchanged. Both independent-zero and copied-zero histories are present. The manipulation controls the information in a report while preserving the possibility of task-specific responses to the displayed symbol or source label.

I exercised all sixteen combinations of development admission, interaction, zero-report starting gap and neutral strong-report error against the frozen trigger function. I included equality at the threshold and a zero signed mean with nonzero absolute interaction. The prior and comprehension triggers make different decisions when the only qualifying evidence is a starting gap or a neutral response error. They remain model-specific.

I independently enumerated 256 combinations of the two base gates, two extension triggers and four extension gate outcomes. Each produced the expected order, admitted panels and prior disposition. Failed base admission excludes the extensions. The frequency-prior panel, when triggered, must pass before the separately recorded descriptive percentage panel. The percentage panel cannot rescue a failed frequency panel. A legitimate prior skip or a sealed prior failure permits a separately triggered source-comprehension check. Pending or incomplete work cannot supply that disposition. Two-report outcomes require a passed comprehension check and the same bound prior disposition. The launcher contains no confirmation route.

The matching and other-object comparisons against neutral, question-specific estimates, starting-score checks and ideal-update errors remain the responsibility of the frozen analysis. A change in response size alone does not show that evidence use deteriorated. The timing stop preserves the first complete family of the full manifest. It never defines a smaller population for scientific analysis.

## Implementation checks and corrections

The initial implementation contained a duplicated, misindented block in the supervisor. The reviewed version imports and all three shell wrappers pass syntax checks. The deployed revision must preserve the original scorer, stimulus generator, analysis, design and dependency sources. I found no change to those files relative to the pilot. The controller verifies the deployment pin, compares pilot dependencies, rechecks input receipts and report seals, and records trigger values and per-model dispositions. Each scoring pass depends on the same decision and exact prerequisite gate digests.

The following operational findings were resolved during review.

- An unrelated pending reservation could interrupt a previously accepted worker. Workers now verify their own submission history. The supervisor still refuses ambiguous submissions. I reproduced both behaviors with a valid accepted receipt and several unrelated pending records.
- The initial timing interval excluded worker validation. The corrected wrapper starts its clock before validation. An independent timing perturbation showed that adding fifteen seconds of measured setup increased both continuation projections by fifteen seconds before the scheduling allowance. The original precision-device measurement remains separate. The allowance also covers work outside the measured interval, including final receipt processing. These are projections subject to live hardware and filesystem variation.
- Transient scheduler read failures could terminate supervision on the first error. I injected two successive read failures followed by success and verified bounded recovery. An uncertain submission retains its reservation for reconciliation.
- A stale queue snapshot showing 47 occupied slots initially allowed four submissions for different models. With the correction, exactly one submission occurred in that simulation. The launcher counts its accepted jobs missing from the visible queue until their terminal status can be established. Another independent submitter can still consume capacity between a read and a submission. Shared scheduling coordination remains necessary.

I reran the 26 focused tests. All passed. The real full 48-family source-check manifest ran through the scoring writer using a synthetic model, with a planned first-family stop, a checked resume, both paired passes and a deliberately corrupted checkpoint. The six-stage operational fixture uses short synthetic panels and programmed scientific gates after smoke. It exercises actual pass files, decisions, receipts and report seals, without estimating scientific accuracy or reproducing a full native analysis. Seven additional mocked shell executions checked timing-stop success and error cases, baseline success and interruption, baseline failure and precision success. Journal entries and wrapper exit codes agreed in each case.

The four extension panels together require at most 115,648 scored prompts per model before interrupted retries. The first timing family is reused. The allocation envelope assumes at most three attempts for each of three GPU phases per panel, with a sixteen-hour limit per job. The resulting 2,304 GPU-hour upper bound across all four models is an accounting bound. Empirical runtime and admission remain unknown. Over-limit projections require operational review without shrinking the scientific panel. The reviewed launcher uses a finite supervisor allocation, so a later restart must check that the previous supervisor is terminal and reuse the existing receipts and lock.

## Reviewed SHA-256 digests

| File | Digest |
|---|---|
| `pace/EPROC_extensions.py` | `2806903393e0d998ca19ffc789d413ee34299262c690aae72e544d0ee3b77b46` |
| `pace/EPROC_extension_analysis.sbatch` | `2f050ebe34884b402ba80d6522953fe370fc6324ff6c9b96ebee143d76afb1f1` |
| `pace/EPROC_extension_gpu.sbatch` | `93e148184720926ab44c5f76074ef188207f99d86f6df850cc2ff99788761a93` |
| `pace/EPROC_extension_watch.sbatch` | `68bd36d3fb13444e1e683e78f7e55f82cce29abda33f49240811f313425b221b` |
| `tests/test_eproc_extensions.py` | `57df2b3015f14d42d873ae4502f223094b85c468354ea66db63d510b98af0f89` |
