# EXP1 results (generated)

Addendum SHA-256: `84cf418c21ac309073cb0285ac2567bcf2cffde356144e59aaf81ca1d5887ca8`

- gemma4-31b-it: complete

## Categories per model and cell family

| Model | Announced random | Role qualifier (Q5) | Settled success | Role qualifier (Q6) | Settled failure |
|---|---|---|---|---|---|
| gemma4-31b-it | A (shift of comparable size on both normalizers) | E (possible leakage to the cued object) | A (shift of comparable size on both normalizers) | A (shift of comparable size on both normalizers) | B (present but smaller on both normalizers) |

## Reply sets per model and framing (4.2, descriptive)

Fixed on practice before evaluation; the core strings are always members and do not count towards the three added per class.

- gemma4-31b-it, F1 (used), success: You take the {A} from box 3.; added 0; shortfall 3 (fewer than three candidates reached the 5% share); dropped, no final period: 0 []; dropped, tokenization gate: 0 []
- gemma4-31b-it, F1 (used), failure: Nothing happens.; added 0; shortfall 3 (fewer than three candidates reached the 5% share); dropped, no final period: 0 []; dropped, tokenization gate: 0 []

## Bridge to the stored LS yes/no scores (6.5, descriptive)

- gemma4-31b-it: evaluation: 16128 prompts, median |difference| 0 nats, max 0; practice: 1056 prompts, median |difference| 0 nats, max 0

## Summary sentences

- announced_random: in 1 of 1 assessable models (0 not assessable: none): A (shift in predicted replies, comparable size) in 1 of 1 assessable models: gemma4-31b-it.
- settled_success: in 1 of 1 assessable models (0 not assessable: none): A (shift in predicted replies, comparable size) in 1 of 1 assessable models: gemma4-31b-it.
- settled_failure: in 1 of 1 assessable models (0 not assessable: none): B (present but smaller) in 1 of 1 assessable models: gemma4-31b-it.

Every contrast is the A cue minus the B cue of the same channel. Numbers: metrics.json.
