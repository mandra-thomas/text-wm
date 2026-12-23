# Response to the independent core implementation review

The fixes address all five findings from the [core review](CORE_CODE_REVIEW.md). They precede model scoring. The exact sensor, stimulus generator and reviewed design are unchanged.

## 1. Admission follows the measured outputs

Each prerequisite gate binds a dictionary of SHA-256 digests of the exact completion files for every available pass. Each completion file in turn binds every family and the identity file. The runner checks the complete pass set and these digests on admission and when reading dependent results. A local decision of infeasibility cannot coexist with a completed precision comparison. The sequential analysis can separately record a missing precision prefix while retaining its available local measurements. The user of an inherited decision still depends on the original gate.

A CPU regression test replaces a precision answer with one six nats higher and recomputes the family and completion seals. The new pass validates on its own, while the original gate refuses admission. A second test creates a previously unavailable completed precision comparison and verifies that the old decision is no longer valid.

## 2. Computation and stored weights

Before each load the adapter hashes the pinned safetensors index and every named shard, compares the digest with the cache blob identifier when it is a SHA-256 name, and records sizes, basenames and hashes in the execution identity. The loader uses that cache and revision explicitly. A change in the weight bytes blocks the paired comparison. Public metadata omits cache paths. Computing these digests adds measured load time.

On the first forward in each process the adapter records input and output dtypes at executed query, output and feed-forward down projections of the text model. It requires coverage in at least three distinct layers and rejects any observed reduced precision on the float32 path. These measurements supplement parameter, attention, autocast, TF32 and last-logit checks. They cannot reveal every operation inside every kernel or restore precision lost in the original stored checkpoint. CPU tests exercise a reduced activation with a float32 output, missing observations, altered weights and a cache content mismatch. Compatibility with each physical GPU still requires the model smoke.

## 3. Paths across stages

Before scoring a dependent panel, the runner compares its configuration with the corresponding approved prerequisite path. The comparison includes model and tokenizer revisions, template, weights, device, precision, runtime metadata and implementation hashes. The full-forward comparison may use a different device from the baseline, which is recorded separately. When a prerequisite has no full-forward result, a later feasible comparison still has to match its own primary's weights and tokens. Tests verify that changing the primary GPU after smoke admission blocks scoring before the first model call.

## 4. Timing across interruptions

Each process emits a synchronized load event and writes a separate immutable attempt receipt, including on controlled stops. It records load, family checkpoint writing and verification, resume validation, measured process time, peak allocated memory, numbers of new and skipped families, and completion status. The receipt is separate from the scientific completion seal so that a read-only repeat of completion validation cannot mutate a passing result. The family timing in the score file excludes checkpoint writing. The completion wall time concerns the finishing invocation only. Use the per-attempt durations and outer job receipts for total cost, without adding overlapping durations. An abrupt process kill can prevent the final attempt receipt. Saved complete family checkpoints remain independently validated.

## 5. Prior-stage record

Both sequential stages require the same embedded prior decision, including model, development trigger, disposition and a nonempty reason. When prior panels have completed, the record also binds the exact gates for the frequency panel and any percentage panel. A reported failure can accompany a qualified half-prior sequence experiment. A passing prior gate cannot be relabeled as a failure, and a completed panel cannot silently become a skipped panel. The tests include a changed source gate, a missing reason and a changed prior disposition across stages.

## Verification

All 59 CPU tests in the two files below passed together. These are synthetic and integrity checks. No GPU compatibility, actual activation dtype, timing, admission outcome or evidence-response effect follows from them.

| Revised file | SHA-256 |
|---|---|
| wf/evidence_processing/model.py | eb3819499edb66ef06588db5c06cbe6147a5fd6762eaf63212daf5285b599984 |
| wf/evidence_processing/run.py | 4632efee973f460202b4e3f7c347ac0764574948ae6be14eed99f8406f48cf36 |
| tests/test_evidence_model.py | 940e3452d3175a9364430875055a2f9d84181769ca95611511d7b994c839d43f |
| tests/test_evidence_processing_core.py | cc4951efc3b497c2c9d624ea1d1c1c3793f745b40b8e2843a9a5f9cb97cc4d67 |
