# Confirmation of the analysis and scheduling revisions

**Approved for the smoke and gated development freeze.** The revisions address the outstanding [analysis review](ANALYSIS_OPERATIONS_REVIEW.md) findings. This check supersedes that review’s description of the scheduling allowance and interrupted report recovery. It covers the revised analysis, report builder, controller and their two test modules. All checks used CPU fixtures. No model output, eligibility decision, resource estimate or study allocation is reported here.

## What changed and what was checked

**Confirmation eligibility.** A register is mandatory for prospective sizing. It records the family cap and its resource basis, each of the four models, and each base, frequency-prior, percentage-prior and sequence disposition. The percentage check remains descriptive. Admitted reports must match the registered seals, primary identities, family order and base gates. Supplying the 12 eligible synthetic reports in reverse order gave all 28 signed targets. Omitting a report, repeating one, changing the cap, omitting a model or either prior disposition, substituting a seal and excluding the parent of an admitted extension each caused refusal. The register and its digest travel with the plan. Scientific review must still verify the written exclusions and resource basis against the actual records.

**Numerical stability.** Subtracting a shared origin and scaling each nonconstant column before centering preserved a single floating-point step above one among 47 identical values. The estimated sample standard deviation agreed with the exact step divided by the square root of 48. The skew was finite, strict JSON serialization succeeded, and the empirical simulation agreed with the same column translated to zero. The truly constant case retains its documented normal fallback.

**Report publication.** A temporary sibling directory now holds the report until its seal passes verification. In a resumed smoke fixture with paired passes, deliberately changing a report after sealing prevented publication, preserved the failed attempt for inspection and left the destination available for a clean retry. The next attempt succeeded and a third refused to overwrite the result. This is an atomic publication check on a single filesystem. The source-comprehension description now identifies one mapping, two source conditions and two questions. The smoke text distinguishes the throughput preview from the governing schedule.

**Scheduling.** Let $r$ be the measured projection in seconds before allowances, including weight preparation, required loads and the slowest family time multiplied by the number of evaluations on that path. The controller now allocates minutes as follows.

$$
m=\max\left(15,\left\lceil\frac{1.3r+600}{60}\right\rceil\right).
$$

The two five-minute allowances cover execution overhead and the nominal advance signal separately. Independent checks exercised both modes, the minimum duration and the 24-hour cap. With 31 seconds of fixed baseline costs and 50 family evaluations, synthetic family times of 1,318, 1,319 and 1,320 seconds produced 1,439, 1,440 and 1,441 minutes. Only the last exceeded the scheduler limit. The calculation does not certify actual signal timing, throughput or device availability.

## Reviewed files

SHA-256 values identify the final implementation and tests. Comparison with the reviewed copies confirmed that only a trailing blank line was removed from the analysis, report, extensions and synthetic modules, the analysis test and the review response. The hashes below reflect that normalization.

| File | SHA-256 |
|---|---|
| `wf/evidence_processing/analysis.py` | `2d11e2fbfc4088ea4fb07b296d75fd88cb50d94484e02336eae8785020026bb1` |
| `wf/evidence_processing/report.py` | `19215198a024351094441308cbd29382bde7f841f9cff8dd46a387ba90ca47a8` |
| `pace/EPROC_control.py` | `c5d7de1ad9a25527b1bce8ff4af34c945dc57b1cda8bf9583cdac0d6a18e21c2` |
| `tests/test_evidence_processing_analysis.py` | `930fa31f7552b8cca656b72e05ca44aaa5357df5eb37f76b5a3d6ac98aded5be` |
| `tests/test_evidence_operations.py` | `1f93d9737a92039af3a08705e17c298e9950e6fdfe376721f79098cec940ff31` |

All 40 tests in the two modules above passed. The independent fixture checks supplemented those tests.
