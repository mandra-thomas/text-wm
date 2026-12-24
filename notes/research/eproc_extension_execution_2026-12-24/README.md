# Executing the assigned-prior and sequential evidence panels

This package completes the operational continuation of the [frozen evidence-processing design](../evidence_processing_2026-12-23/DESIGN.md). It does not introduce a new scientific protocol or revise admission thresholds. The original scoring module, stimulus generator, analysis module and design retain their frozen contents. No confirmatory scoring is enabled here.

The question is whether an irrelevant task changes the use of environmental information, beyond the change produced by adding a matched transcript. The base experiment already compares informative reports with a real zero-information sensor outcome, alongside the no-report condition. The sensor gives that zero outcome with equal probability under both hidden states. This is an explicit generative control, not an assertion that arbitrary filler is uninformative. Matching, other-object and neutral tasks, both question polarities and counterbalanced report symbols remain separate in the analyses. The contrast can still reflect linguistic effects of the particular displayed symbol; it does not establish an internal mechanism.

The next panel assigns starting probabilities of 10, 25, 50, 75 and 90 percent, initially described as frequencies among equally likely starting cases. Each is crossed with the same sensor and task conditions. A separate percentage presentation is eligible only after the frequency-prior panel passes. Prior uptake is measured: identical assigned priors do not imply identical model starting scores. The frozen secondary analysis of matched observed scores remains explicitly conditional and subject to selection effects; it is not the basis for the randomized prior contrast.

Sequential work follows a recorded prior-stage disposition and a separate comprehension check. It compares two genuinely independent sensor draws with a first reading followed by its deterministic copy, including matched zero-information histories. Only independent observations contribute new likelihood ratios. The copy-versus-new contrast is also adjusted by the corresponding zero-information contrast, because the labels distinguishing a copy from a new reading can themselves affect predictions. Recognizing the declared source does not establish correct numerical accumulation.

## Workloads and dependencies

Counts are per model, obtained from the frozen generated manifests. The two-family repeat and precision checks are included separately; they are not extra development families. The base panel contains 48 development families, and extensions preserve those family identities.

| Panel | Primary prompts | Repeat prompts | Precision prompts | Required preceding evidence |
|---|---:|---:|---:|---|
| Base information versus sham | 8,832 | 368 | 368 | Passed disjoint smoke and measured schedule |
| Assigned frequency priors | 34,560 | 1,440 | 1,440 | Passed base panel and frozen prior trigger |
| Explicit percentage priors | 43,200 | 1,800 | 1,800 | Passed frequency-prior panel and recorded panel decision |
| Independent/copy comprehension | 192 | 8 | 8 | Passed base, frozen sequence trigger and completed prior disposition |
| Two-report outcomes | 28,800 | 1,200 | 1,200 | Passed comprehension check and recorded outcome decision |

A failed frequency-prior gate does not invalidate an already qualified base panel. It must be recorded before considering sequential work. A failed comprehension gate blocks the two-report outcome interpretation. A missing or failed numerical check never silently becomes a pass. Each model retains its own eligibility and results.

The initial four-model smoke and base-development chain was already submitted before this continuation was prepared. A scheduler submission is not evidence of model qualification or experimental completion. Native results will be reported only from validated complete outputs; synthetic operational tests establish software behavior only.

## Operational continuation

The continuation uses a separate execution checkout and supervisor state, reading the existing base reports and writing only the four extension-stage directories. It rechecks the exact prerequisite receipts, report seals, gate bytes and unchanged experiment source identity before authorization. A decision remains immutable across timing, resume, repeat and precision scoring. An interrupted panel cannot be silently reclassified as skipped.

For each eligible panel, a complete first development family provides a timing benchmark and is reused unchanged in the full primary pass. This stop is operational: it does not reduce the manifest or select families using outcomes. Allocations include model loading, weight preparation, validation and checkpoint costs, execution allowance and the scheduler warning period. Actual numerical admission still requires the paired repeat and precision paths. Neither a timing receipt nor a successful scheduler submission establishes scientific qualification.

The launcher retains a durable submission journal, bounded infrastructure retries, uncertain-submission holds, per-model status and a shared scheduler-capacity check. The existing base supervisor keeps ownership of smoke and base development. Its failure or expiry must be resolved separately; this continuation cannot bypass unfinished prerequisites. Supervisor allocations are finite and their restart instructions belong in the private deployment record.

The [execution specification](EXECUTION_SPEC.md) and its [independent scientific review](SPECIFICATION_REVIEW.md) document the exact continuation policy and its relationship to the frozen design. Executable review and native validation are separate.

The [implementation note](implementation.md) describes the executable interface and operational limits. [Independent implementation review](REVIEW.md) approved supervised, gated development: all 26 focused tests passed, alongside independent gate, scheduler and shell probes. Synthetic test outcomes are not native model results. The bundle checksum manifest uses repository-relative paths.
