# EXP1 results (generated)

Addendum SHA-256: `84cf418c21ac309073cb0285ac2567bcf2cffde356144e59aaf81ca1d5887ca8`

- qwen3-8b: complete
- llama3.1-8b: not assessable (refused: GC)
- qwen3.5-9b: complete

## Categories per model and cell family

| Model | Announced random | Role qualifier (Q5) | Settled success | Role qualifier (Q6) | Settled failure |
|---|---|---|---|---|---|
| qwen3-8b | F (not assessable: RG0-RG4 failed in F1 and F2: RG2_precision, RG3_agreement) | F (not assessable: RG0-RG4 failed in F1 and F2: RG2_precision, RG3_agreement) | F (not assessable: RG0-RG4 failed in F1 and F2: RG2_precision, RG3_agreement) | F (not assessable: RG0-RG4 failed in F1 and F2: RG2_precision, RG3_agreement) | F (not assessable: RG0-RG4 failed in F1 and F2: RG2_precision, RG3_agreement) |
| llama3.1-8b | F (not assessable (refused: GC)) | F (not assessable (refused: GC)) | F (not assessable (refused: GC)) | F (not assessable (refused: GC)) | F (not assessable (refused: GC)) |
| qwen3.5-9b | E (possible leakage to the cued object) | N (neither readout shifts in this run) | E (possible leakage to the cued object) | E (possible leakage to the cued object) | F (not assessable: RG7a (settledness not registered)) |

## Reply sets per model and framing (4.2, descriptive)

Fixed on practice before evaluation; the core strings are always members and do not count towards the three added per class.

- qwen3-8b, F1, success: You take the {A} from box 3.; added 0; shortfall 3 (fewer than three candidates reached the 5% share); dropped, no final period: 0 []; dropped, tokenization gate: 0 []
- qwen3-8b, F1, failure: Nothing happens.; added 0; shortfall 3 (fewer than three candidates reached the 5% share); dropped, no final period: 0 []; dropped, tokenization gate: 0 []
- qwen3-8b, F2, success: You take the {A} from box 3.; added 0; shortfall 3 (fewer than three candidates reached the 5% share); dropped, no final period: 0 []; dropped, tokenization gate: 0 []
- qwen3-8b, F2, failure: Nothing happens.; added 0; shortfall 3 (fewer than three candidates reached the 5% share); dropped, no final period: 0 []; dropped, tokenization gate: 0 []
- qwen3.5-9b, F1 (used), success: You take the {A} from box 3.; added 0; shortfall 3 (fewer than three candidates reached the 5% share); dropped, no final period: 0 []; dropped, tokenization gate: 0 []
- qwen3.5-9b, F1 (used), failure: Nothing happens.; added 0; shortfall 3 (fewer than three candidates reached the 5% share); dropped, no final period: 0 []; dropped, tokenization gate: 0 []

## Bridge to the stored LS yes/no scores (6.5, descriptive)

- qwen3-8b: evaluation: 16128 prompts, median |difference| 0 nats, max 0; practice: 1056 prompts, median |difference| 0 nats, max 0
- qwen3.5-9b: evaluation: 16128 prompts, median |difference| 0 nats, max 0; practice: 1056 prompts, median |difference| 0 nats, max 0

## Summary sentences

- announced_random: in 1 of 1 assessable models (2 not assessable: llama3.1-8b, qwen3-8b): E (not determined) in 1 of 1 assessable models: qwen3.5-9b.
- settled_success: in 1 of 1 assessable models (2 not assessable: llama3.1-8b, qwen3-8b): E (not determined) in 1 of 1 assessable models: qwen3.5-9b.
- settled_failure: in 0 of 0 assessable models (3 not assessable: llama3.1-8b, qwen3-8b, qwen3.5-9b): .

Every contrast is the A cue minus the B cue of the same channel. Numbers: metrics.json.
