# Independent pre-execution review of the paired training forecast audit

**Ready for execution after committing this exact version.** The implementation meets the frozen exploratory protocol at `b764230`, including the binding amendments and the separate clarification of cancellation across seeds. I found no blocking defect and made no code changes. I reviewed the tested version below. I did not decode empirical score fields or calculate any new empirical contrasts.

## Findings by priority

1. **Nonblocking publication precaution.** In `pb_audit.py` lines 67–79 and 217, the completion seal hashes every file beneath a bound output directory. I confirmed with a planted file that an unrelated file placed there during a partial run would also enter the seal. Use a dedicated fresh directory, keep logs outside it and check the exact file set before staging. Expect 31 files including 24 world-by-seed blocks, inputs, metrics, probe metadata, seed distributions, the report, figure and seal. If an unexpected file appears, quarantine the directory for review. A future hardening option is to reject unrecognized files before sealing. This does not affect estimators or a clean run.
2. **Scope of the present pass.** Eligibility of the numerical rows, all 56 historical level checks, real-data arithmetic identities and final appearance of the figure remain unverified until execution. Keep every stop in force. Preserve a failed attempt for independent diagnosis. Inspect the final figure, serialized output and scientific interpretation separately before publication. Manifest binding cannot expose semantic mislabeling upstream that preserved every serialized key.

## Evidence

- Re-ran the full planted suite with the linked worktree's code and the project's Python environment. All 31 tests passed. The CLI verification-only mode independently passed on the approved archive. It verified all 96 file hashes, the plan, probe and public-source hashes, the original gate, fixed metadata, literal seed keys, published prediction means and forecast invariants. File hashing used opaque bytes. I also confirmed the expected row schema against `research-B2-design-frozen-2026-12-11:wf/research/house/run.py` lines 227–239.
- The allowlist fixes OLMo-2-0425-1B, both worlds, 12 paired seeds and four study-specific final arms. Manifest normalization rejects traversal and duplicate aliases. The original third arm appears only in the published PB-E3A gate attestation. It requires 72 completed and 24 valid and competent in each arm. TLD adds no competence screen. The parser checks 9,360 rows and one role triple per ID in each world. Only 900 selected IDs per world supply numerical data. All 2,700 selected rows per file must have the required set and tags, finite scores, consistent full-reply arithmetic and mass and a Boolean straddle flag. The total must reach 259,200. Diagnostic values do not gate model quality.
- Probe metadata ties the named role to the queried object, the other role to the remaining object and neutral to task index two. Exact interventional logits are subtracted separately from each neutral contrast. Repeated history-query pairs keep the original ID weights. The 748 and 738 distinct pairs, world-specific length quotas, 300 IDs per band, boundary rules and exact forecast join are checked. The implementation checks 48 TLD seed-arm levels by literal seed and eight PB-E3A means before computing new interactions or writing blocks.
- The four arm and two increment errors and the interaction error use observed minus predicted for both learners. Raw and excess arithmetic are checked using separate orders of differencing. No neutral forecast is invented. All 56 movement quantities have seed-specific, typical-run and seed-mean-pattern summaries with the frozen denominator rule. The typical-run cancellation separates the between-seed term from the average within-seed term. Length and evidence decompositions weight observed ID counts separately. Absolute changes, gross increases and decreases, and mean absolute movements retain both neutral references and the direct contrast.
- Each forecast is fixed. Squared gains, the factored identity, alignment minus amplitude, finer-control telescoping and seed-mean gain invariance are checked. Root mean squared errors take the root after averaging squared loss. Evidence and length analyses, nonempty histories and absolute-error comparisons remain descriptive. Inference uses only the twelve paired seed gains per comparison and exactly nine tests. Numerically constant cells enter Holm adjustment at one without a test or interval. The two directions use the same adjusted threshold. The pooled and both-world conjunctions match the plan.
- Atomic checkpoints bind the input and software hashes, world and seed. They retain two task-minus-neutral differences per item and arm, with diagnostics, and omit individual reply scores and transcript text. Metadata gives the order, probabilities and six simulator fields required for reconstruction. The code and planted output paths support restart, mismatch rejection and a final checksum seal.

## Independent planted reconstruction

For one item I set the three reference probabilities to three quarters, one quarter and one half. I used four distinct neutral offsets. The raw named-minus-other shifts in arm order were 3, 0, −1 and 1. Their common reference difference is $\log 9$. The named and other interactions versus neutral were 2 and −3, giving a direct interaction of 5. The episode and step interaction forecasts were 4 and −3, giving residuals of 1 and 8. All fourteen arm, increment and interaction errors agreed.

In a separate four-ID case the first two IDs carried identical data. Episode forecasts were 1, 1, 4 and 2. The first three IDs shared a history length, so the length-only prediction was 2 everywhere. For responses 3, 3, 0 and 4, episode mean squared error was 7, length-only error 2.5 and additive-zero error 8.5. The length-only gain was −4.5 squared nats, with twice alignment −3 and amplitude penalty 1.5. The finer control reproduced the episode prediction. All checks passed.

A separate scalar implementation used two distinct and uneven length distributions, 12 seeds and all nine tests. It reproduced the seed gains, all seed and length omissions, simultaneous intervals, Holm values by exhaustive closed testing and directional decisions. The additional checks are in `PB_REVIEW_ORACLE.py` beside this review.

## Reviewed SHA-256 digests

| File | SHA-256 |
|---|---|
| `plans/PB_PLAN.md` | `f5e8e3ff267238b77920f3d6b95f7168360b9416e4cef589c8592001a6f8da59` |
| `code/pb_analysis.py` | `2b6581b8ce261b664935e7cae4dcc7fdbdbecbda8b95306cc3c962602e8d242f` |
| `code/pb_audit.py` | `6f35ca51605e1ca9eaa7d8fe01aa1ee19cade6aff822b7d74db0153b82319cf8` |
| `code/pb_display.py` | `794aa8db660746e7ebc2cce3f7509e11e22db263edf06dd99987b3c7d1200b7b` |
| `code/pb_inputs.py` | `8d0ee254167a80908604a8b5833974ff5e6611207414c35bb53f18cf192008b6` |
| `tests/test_pb_audit.py` | `fa3aa05d0d094ce011df4f7921b94242a4053dc39fa6906a7b417fc61220ea60` |
