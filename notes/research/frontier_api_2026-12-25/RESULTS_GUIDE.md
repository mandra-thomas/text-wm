# Finding and checking an API result

Start with the [live matrix](MATRIX.md). Select a model, a reasoning setting, and the measurement used for the claim. A successful call establishes access. A practice panel asks whether its answers or probabilities support a particular measurement. Only a qualified main panel can answer the corresponding scientific question. An empty estimates object means that the selected release contains no completed core main-panel estimates.

| Question | Evidence in this directory |
|---|---|
| Which comparisons were allowed and which failed? | [Panel matrix](matrix.json), including stage, scheduled and attempted items, alignment, exact candidate coverage, and per-channel gates. The house and cross-setting protocols define the criteria. |
| What was observed on each attempted item? | [Compressed core observations](observations.jsonl.gz), with the manifest item ID, model, effort, panel, completion status, coded answer, reported candidate likelihoods, probability bounds and token counts where available. |
| What effect was estimated? | [Core main-panel estimates](estimates.json). Each key gives the model, effort and panel. Use the stated reference condition and the independent unit in the corresponding protocol. |
| How many unique calls and what cost? | [Usage and accounting](accounting.json). Estimates use recorded usage and the listed rates. The conservative liability also covers uncertain requests and reserved rollout capacity. The provider invoice is a separate record. |
| Which inputs, code and scientific gates produced it? | The [house protocol](house/PROTOCOL.md) and [cross-setting protocol](worlds/PROTOCOL.md) link the controlled stimuli and analysis. The [OpenAI capability](CAPABILITY_AUDIT.md), [censoring](live-censor/README.md) and [DeepSeek byte-level](deepseek_measurement/README.md) audits document the technical evidence. |

The observation key is the combination of model, effort, panel and item ID. A request reused by two panels produces two panel memberships and one ledger charge. A missing coded answer can be a truncated or malformed response or text outside the accepted vocabulary. A missing candidate probability can leave only an interval. An open endpoint in a log-odds interval is represented by a JSON null. Keep these observations in the scheduled denominator. A high-effort behavioral result cannot by itself establish the direct first-token probability effect.

Each core release is a Git commit. Its [checksum inventory](SHA256SUMS) binds the matrix, estimates, observations, accounting and human-readable summary. From this directory run the following offline check with Python 3. It decompresses every observation, joins each item to the frozen roster, reconstructs two-candidate log odds and mass where both were observed, checks that item keys are unique within panels, reconstructs the completed and exact-score counts for each panel, checks that published estimates have a main-panel record, and reproduces the provider accounting.

```sh
python3 -B verify_results.py
```

The private archive also retains generated answer text, returned token alternatives, usage metadata, request identities, timestamps and the tested settings alongside frozen input manifests and analyses. Reasoning-token counts are retained where supplied. The transport preserves the response fields used in the experiment. It does not archive complete HTTP envelopes or hidden reasoning text. A request reserved without a verified response remains identifiable in the ledger. Scheduled and unattempted items remain identifiable from their manifest. Public releases contain coded observations and scientific estimates. Raw response text, provider request IDs and account information stay private.

To cite a result, link to the release commit, the panel and the corresponding estimate. Include the model identifier and effort, named comparison and reference, number of independent families or games, missing observations and the identification or uncertainty interval where available. A change in the branch tip does not change the cited commit.

## Scientific and accounting verification

The scientific verifier joins previously released coded items to frozen design labels. It reconstructs the house and cross-setting practice gates, finite-panel estimates, paired intervals and available effort comparisons. It checks provider admission for each observed main panel. A separate private check joins each observation to the original receipt and reconstructs the aggregate charges. Complete per-request financial records stay in the private archive. A consistently altered public usage field and its accounting summary require an independent receipt or previously authenticated release to verify.

On a restored release with 1,618 unique calls, the former public verifier accepted all four deliberately altered test copies. They changed a main-panel mean, the provider's admission, an exact log-odds bound, or an item's token count together with its aggregate. Independent scientific and private-ledger checks rejected all four. The historical release itself passed. For reproducibility the public replay uses NumPy and SciPy.

## Checking the full public package

Run `python -B verify_package.py` in this directory with Git available. This checks each study checksum inventory. The top-level protocol inventory fingerprints the original frozen sources. Six workshop sources subsequently received the reviewed optimization and missing-data corrections. The verifier checks their original bytes at the frozen Git commit and their current bytes against the pinned equivalence record. Use `python -B verify_results.py` for numerical recomputation and private receipt reconciliation for the underlying charges.
