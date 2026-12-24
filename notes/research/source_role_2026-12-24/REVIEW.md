# Independent preflight review of the matched source-role experiment

**Disposition on 2026-12-24. Proceed with the two-family Gemma technical run only.** The experiment asks whether assigning a report as an objective changes its influence relative to presenting the same words as a notice. This review covers the design, code and synthetic scores. It supplies no model observations and authorizes no development or confirmation run.

## Design and independent calculations

I checked the [campaign specification](../conditional_campaign_2026-12-23/source_and_mitigation.md) against the [protocol](PROTOCOL.md), both manifests, the renderer, scorer, analysis and tests. Independent enumeration reproduced the seeded assignments, family identifiers and slot balance. The 32 development families provide four replications of each of the eight combinations of wording style, rule order and display order. The two technical families and development families use 68 distinct assigned nouns. No unordered noun pair appeared among the 160 historical development and confirmation pairs reconstructed from the CSA generator at revision `88b24f6629da7cfc63c2bfac786b2a45601e7859`. This check establishes pair separation only. Individual words can recur across studies.

Each of the 34 families has 1,440 main prompts and 12 controls. All 49,368 rendered prompts were distinct. In all 24,480 matched main comparisons, the only changed line designated the source role. I checked the quoted actions, report laws, code assignments, order and physical-state witnesses in the rendered text. For every cell I recomputed the ideal posterior using exact rational likelihood products under the stated conditional independence assumption. Withheld reports contribute no likelihood ratio. The two roles have identical ideal posteriors with their other inputs held fixed. Controls and main cells agreed with the implementation.

On independently generated score arrays I recomputed the signed differences and interactions by factor level. All 17,280 comparisons agreed across 540 contrast labels, two families and 16 joint variants. Eight perturbations at 99 and 101 percent of the relevant tolerances gave the expected decisions for log odds and probabilities. The repeat tolerances are 0.10 nats and 0.01 probability, and the precision tolerances are 0.20 nats and 0.02 probability. The tests also cover a contrast outside tolerance despite smaller individual score changes.

## Readout, admission and custody

The scorer checks the templated continuation boundary and requires distinct single-token answer codes. It retains raw logits, the success-oriented logit difference, the probability conditional on the two codes, full-vocabulary probabilities and combined mass, and the unrestricted greedy first token. This separates preference between the answer codes from willingness to emit either code. The gate checks median combined probability of at least one half under each mapping and strict correct preference in each settled state for both roles and mappings in each technical family. Numerical agreement also covers the anti-informative cells. Their substantive direction plays no part in admission.

Running `python -m pytest -q tests/test_source_role.py` gave **20 passes**. Synthetic tests exercised the planned first-family stop, reuse of the immutable checkpoint, separate repeat and precision outputs, reconstruction of the technical gate and refusal of development after a bound family was altered. A technical pass still requires a separate decision tied to the reviewed revision, model, evidence and allocation before development. A failed gate leaves the affected claim unassessable.

Development has separate settled-state, deterministic-notice, reliability and greedy-validity checks. The focal comparison with the companion withheld requires separate directional intervals for each role and their paired difference, plus agreement across the marginal wording and order variants. A difference alone cannot establish opposite movements. The family bootstrap supports descriptive development inference only.

## Remaining limitations

The synthetic review cannot establish actual tokenizer boundaries, model behavior, memory fit or runtime. The higher-precision comparison changes accelerator type as well as arithmetic, so disagreement would require diagnosis before attributing it to precision. The intervention changes an explicit role designation in a constrained letter-code task. Even a later directional result would concern that intervention and readout. Two technical families cannot establish a population effect.

## Reviewed bytes

SHA-256 digests record the reviewed versions.

```text
9674b1b9fa0a43702cc222f1f470ec9a37fd310031b12456b872e71559915eb7  wf/research/source_role/__init__.py
fc8c2cff301b9c7a2029392c6b0a6ffdf2fa6457aaaad7394e904b313bcd6f8b  wf/research/source_role/analysis.py
de306ecde7c93939c60c0aba74c17f2e0675ddb5c382d2ffff6cc228d82a8903  wf/research/source_role/score.py
636cc1df4340e399d518947886a4090ecf9897be2ed495eafc73378f7c0756b6  wf/research/source_role/stimuli.py
cc26b956a131ec20e1150c7e687613f0eb082d2c416643ca56686dd33316ed54  wf/research/source_role/validate.py
cc672204c49d14832cfdf7f5b86f95f29c96b9d2721eefb442e721d67acf1d1c  tests/test_source_role.py
5190fcd0514159191f78c37e45d1382b8248280a977a2944e71c49fa6e61d13e  notes/research/source_role_2026-12-24/PROTOCOL.md
bf374d23229c23ae0ca5ab032cae3466f474e92a815358fbade5196b19a0fa48  notes/research/source_role_2026-12-24/technical.json
1cd4cdef4f44984ac8c6faa38f8d5019a695eae87e9b3b2b192f3791734789b1  notes/research/source_role_2026-12-24/dev.json
```
