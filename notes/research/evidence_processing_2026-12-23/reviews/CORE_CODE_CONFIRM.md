# Independent confirmation of the scoring implementation

**All five original findings are resolved. I found no remaining core implementation blocker for technical smoke testing.** I verified the [response](CORE_RESPONSE.md) against the [initial review](CORE_CODE_REVIEW.md), reran both test files and independently repeated the score substitution. All 64 CPU tests passed after a further input validation fix described below. This review covers the core implementation and its gate interface. It gives no authorization to score a model or start confirmation.

## Evidence for each disposition

**1. Admission and numerical scope.** In `run.py` lines 177–254 and 293–328, the launch decision binds the prerequisite gate. The gate binds the exact set of completed passes and the SHA-256 digest of each completion file. Each completion binds its identity and all family files. I reproduced the original interrupted smoke with temporary synthetic answers, a resume, repeat and full-forward comparison. The report writer produced the same completion digests I computed from the three files. Its passing gate admitted the next stage.

In each pass separately, I increased one matching-task strong-report answer by six nats and recomputed the family and completion seals. Each changed pass validated on its own. All three substitutions now invalidate the unchanged decision. Restoring just the completion file still failed the dependent reader's unit check. Restoring both files reinstated admission. Local infeasibility with an available comparison and a Boolean claim of inherited unavailability on smoke were both rejected.

Only the two-report outcome panel can inherit a missing full-precision development prefix. The development gate remains bound through the stage decision. In `report.py` lines 108–131 and 145–162, local measurements are retained and checked when that prefix is missing. I exercised the gate constructor with synthetic statuses. Successful local checks under that limitation produced computation-specific scope. A failed local comparison produced an unassessable outcome. This checks the interface and leaves the scientific analysis to its separate review.

**2. Weight bytes and observed precision.** In `model.py` lines 27–83, 242–261 and 282–306, the loader hashes the pinned safetensors index and every referenced shard in the same local cache used for loading. It also checks SHA-256 cache names where available. Both computation paths must have equal source manifests, including file sizes and digests, under `run.py` lines 149–167 and 347–358. The changed-source test stopped before the first paired score. This assumes a stable cache between hashing and loading.

Hooks record input and output dtypes at executed text query, output and feed-forward down projections on the first scored prompt of a process. At least three distinct layer indices must appear. The float32 path rejects any reduced input or output at those boundaries, including a simulated reduced body input followed by a float32 output. The hooks are then removed. These checks sample projection boundaries. They cannot establish every kernel's internal precision, certify subsequent prompts individually or recover precision lost when the source weights were stored.

**3. Cross-stage execution.** In `run.py` lines 331–358 and 402–433, the runner checks the approved prerequisite configuration before scoring. The changed primary device test made zero new score calls. A full-forward comparison can use another device from the primary. Its own available prerequisite paths remain bound, and its local primary still fixes the source weights and token sequence.

**4. Interrupted timing.** In `run.py` lines 361–401 and 419–481, my interrupted smoke retained two distinct receipts. The first recorded one newly scored family and a clean stop. The second recorded one validated skip and one newly scored family. Both recorded checkpoint time and the second recorded resume validation time. Use the outer job record for total elapsed cost. Internal attempt timings start after admission and manifest construction, and the completion wall time covers only the finishing invocation. A hard kill may prevent a final receipt. The external journal was outside this review.

**5. Prior decision.** In `run.py` lines 257–290 and 312–318, the record binds the model, development trigger, disposition, reason and applicable prior gates. Both sequential stages require the same record. Tests rejected an absent reason, conflicting stage records, a changed prior gate and relabeling a failed gate as successful. A documented prior failure can coexist with a separately qualified half-prior panel.

## Additional input validation fix confirmed

During confirmation I constructed a new smoke gate with all three correct completion hashes, a local infeasibility reason and the JSON string `"false"` in `precision_inherited`. After updating the decision to bind this new gate, admission succeeded despite the completed precision pass. The writer normally supplies a Boolean. This example required replacing and reauthorizing the gate.

The final revision of `run.py` lines 219–237 now validates the type once and uses that Boolean consistently. I repeated the counterexample after the fix. Both strings, both integer flags, null, an empty array and an empty object were all refused. I also reran the three score substitutions and the successful unchanged admission against that revision. Five new regression cases cover the flag type in `tests/test_evidence_processing_core.py` lines 406–411.

## Snapshot and limits

The four original SHA-256 digests in the [response table](CORE_RESPONSE.md#verification) matched on first review. I verified that the final changes from that snapshot were confined to the Boolean validation and its tests. The design and stimulus generator match the initial review's digests, so its oracle and prompt checks still apply. I used temporary CPU fixtures and ran `python -m pytest -q tests/test_evidence_model.py tests/test_evidence_processing_core.py`. No model data or GPU was used. Actual per-model tokenization, physical device support, memory, projection observations and throughput still require smoke measurements.

| Final reviewed file | SHA-256 |
|---|---|
| wf/evidence_processing/model.py | eb3819499edb66ef06588db5c06cbe6147a5fd6762eaf63212daf5285b599984 |
| wf/evidence_processing/run.py | c70242e0a775b7d067181cb91fb1d2cd68014b26f270fc65958f76a51e643d60 |
| tests/test_evidence_model.py | 940e3452d3175a9364430875055a2f9d84181769ca95611511d7b994c839d43f |
| tests/test_evidence_processing_core.py | 5b0eb942ed3259caa5f7dbbf483a854872a8d7917de5069ceb5092ba6a7bdd6b |
