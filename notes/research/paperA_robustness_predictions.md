# PAR predictions (Paper A robustness), written before any PAR score exists

Written 2026-12-15 on `research/paperA-robustness`, before the smoke or any model job; revised the same day after the
independent review (`review_paperA_robustness_2026-12-14.md`, finding 15 and the relabelled readings of finding 1),
still before any score. Each prediction is scored by
`wf/research/par/predictions.py` from the analysis output (`metrics.json`) and its keys; a prediction whose inputs
are not assessable (a cell that fails its competence check, a model not run, a parser not certified) is scored "not
assessable", never true or false. The SHA-256 of this file is recorded in the design note and checked by the scorer.
Sources for the expected values are the claims register (`notes/research/claims_register_2026-12.md`) entries named.
"Kept" means the game-clustered 95% interval of the standardized effect lies above 0.2; "ratio" is a cell's mean
effect in nats divided by the reference cell's on the same items. P1, P7 and P10 restate earlier measurements on
overlapping RQ2 items: they are consistency checks of PAR's implementation, not risky predictions.

- **P1 (reference cell; consistency check).** For Qwen3-8B and Llama-3.1-8B-Instruct the reference cell reads "kept" on both R1 and R2
  (RQ2; CE-16). Keys: `models.<m>.cells.ref.R1.reading`, `...R2.reading`.
- **P2 (no think block, Qwen3-8B).** R2 in the no-block cell fails its competence check (CE-2: the no-block render
  leaves little probability on the answers). If R1 there is competent, its ratio to the reference cell lies between
  0.35 and 0.75 (CE-2: 0.54) and its d_z differs from the reference cell's by less than 0.3 (1.05 against 1.02).
  Keys: `models.qwen3-8b.cells.noblock.R2.status`, `...R1.vs_reference.ratio_of_means`, `...d_z_difference`.
- **P3 (plain text, Qwen3-8B).** R1 in the plain cell is competent, reads "kept", and its ratio to the reference cell
  lies between 0.30 and 0.80 (CE-2: 3.26 nats plain against about 6 with the block on 300 items).
- **P4 (filled block, Qwen3-8B).** If R1 is competent in both, the filled cell's R1 ratio to the reference cell is
  below 1.0 (point estimate). Low confidence; no direct precedent.
- **P5 (plain text, other anchors).** At least one of Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and
  OLMo-2-7B-Instruct fails the R2 competence check in the plain cell (PC-69: the plain-text wrapper broke competence on
  X2's prompt). Keys: `models.<m>.cells.plain.R2.status`.
- **P6 (position, anchors).** No anchor's position cell (system, head, pre-action) reads "reversed" on R1 or R2; and
  the pre-action cell's R1 ratio to the reference cell is above 1.0 for at least three of the four anchors, counting
  only anchors whose reference R1 reads "kept" and whose pre-action R1 is competent (at least three such anchors needed;
  recency; mechanism battery P6 moved the line the other way, undecided).
- **P7 (readout, first token; consistency check).** In the reference cell, R1-first's d_z is below R1's d_z for Qwen3-8B and
  Llama-3.1-8B-Instruct (forensic audit: 0.75 against 1.02, 0.68 against 0.85).
- **P8 (generated readout).** If the parser is certified for the model, the generated success share difference
  (aligned minus swapped) reads "kept" (interval above 0.02) for Qwen3-8B and Llama-3.1-8B-Instruct (RQ2 written shift
  8.8 and 27.4 points).
- **P9 (model reading, anchors).** Qwen3-8B's model reading is "robust (every competent cell above the margin)" or
  "robustness not shown in some cells"; no anchor's model reading is "reverses in some cells".
- **P10 (preferred plan, Qwen3.8-27B; consistency check).** The reference cell reads "kept" on R2, and R1's readout
  reading is "readout carries no effect in the reference format" (CE-5: yes/no 0.41 nats, two-candidate −0.02).
- **P11 (expanded plan, reasoning).** For Qwen3.5-9B, if the reasoning cell is read, its d_z on R2 is below the
  same items' thinking-off reference d_z (CE-27: 0.25 against 1.02 for Qwen3-8B).
