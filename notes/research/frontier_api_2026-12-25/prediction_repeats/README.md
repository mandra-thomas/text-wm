# Does changing the route matter more than asking again?

This prospective secondary diagnostic compares **repeated predictions under identical wording** with predictions under two different routes to the same physical success probability. The [registered predecessor](../reliability_interventions/) has two sham headings, “Record” and “Ledger”. Those change wording. Its 11,520 intervention manifest rows use draw zero. No second draw of the selected fixed-posterior predictions was present at registration.

## Scope frozen before second draws

Use only DeepSeek V4 Pro with reasoning disabled and GPT-6.3 Astra at low effort. Each must have passed its own original prediction screen and the subsequent formatted behavioral practice screen. A model can enter only after the owner's full 528-row fixed-posterior prediction panel closes and is analyzed. Existing law and supplied-probability comprehension outcomes retain their separate interpretations. No failed gate is replaced.

The experiment uses three familiar families chosen by index, one per posterior. It crosses the original prose with a format-matched sham entry and the same prose with the correct posterior supplied. Neither condition changes the assignment table. Within each family the reversed and favorable routes change the law and name together while holding the initial prevalence and success probability fixed. A is the queried object. B is its alternative.

| Family index | Physical success probability | Reversed name | Favorable name |
|---|---:|---|---|
| 0 | 0.25 | A | B |
| 1 | 0.50 | A | B |
| 3 | 0.75 | B | A |

Each model contributes twelve previously scheduled answers and at most twelve new answers. These form the smallest complete set with three probabilities, two routes and both presentation conditions. Reuse draw zero exactly. Draw one changes only the local draw index and therefore the ledger key. The request body, role messages, label convention, model, effort, output cap and sampling settings remain identical. No seed or temperature is added. The controller requires separate response identifiers, matching request bodies and a common returned model and fingerprint when available. These are distinct network requests. Independent sampling inside the service cannot be verified. Repeated text is retained.

This follows primary acquisition and remains subordinate to other commitments and confirmation reserves. Every new slice must fit at its entire cost ceiling after accrued charges. A shortfall leaves unsent rows pending. No response-dependent selection, retries or expansion. Report progress but no effect estimate for an incomplete 12-prompt block. A completed block keeps all malformed, truncated and structurally invalid responses and bounds the analysis over every feasible binary assignment.

## Estimands

For each probability and presentation, write $X_0,Y_0$ for the original reversed and favorable Yes indicators, and $X_1,Y_1$ for their exact-prompt repetitions. Report the two route differences within draws, signed favorable minus reversed responses averaged over draws, and the same-prompt disagreement

$$
S=\frac{|X_0-X_1|+|Y_0-Y_1|}{2}.
$$

Compare it with disagreement when the route and the draw both change,

$$
C=\frac{|X_0-Y_1|+|Y_0-X_1|}{2}.
$$

The primary descriptive contrast is

$$
C-S=(X_0-Y_0)(X_1-Y_1).
$$

Using both cross-draw pairings avoids privileging a particular draw for one route. Under independent draws with stable route-specific Yes probabilities, the expected contrast is the squared difference of those probabilities. Independence of the two response pairs across draws suffices. Under drift, correlated delivery or nondeterministic serving this interpretation may fail. Negative observations are retained. We compare the supplied condition with the sham condition using a paired difference and show each probability separately before equally averaging the three. The reported ranges are identification bounds, not confidence intervals. Joint completion of each four-answer block preserves the shared responses in both terms.

Only one family represents each posterior. The roster cannot identify a population curve, distinguish family and probability effects or prove sampling invariance. Agreement on repeated queries is compatible with deterministic output. A change in route also changes the named object and the assignment description. No separate interpretation of those components follows. We do not pool models.

## Replay

Use Python 3.10 or newer. Run `python test_repeat.py` then `shasum -a 256 -c SHA256SUMS` in this directory. The source digest and zero-based positions in `index.json` identify the predecessor and selected rows. With its fixed prediction manifest, `python same_prompt.py --build input.jsonl output_directory` regenerates the private manifest and index in an existing directory. No prompts or provider response identifiers are released here.

After a completed block is released, run `python same_prompt.py live/*.observations.json` to reproduce its numerical summary. Codes are ordered by ascending probability, sham before supplied, reversed before favorable. One means Yes, zero No, minus one malformed text, minus two truncation and minus three invalid response structure. Each model has its own file. The gate and exact-body audit precede publication and cannot be reconstructed from binary answers alone.
