# Synthetic transition systems: competence pilot results (2026-12-12)

**Status.** Exploratory. This is the readout of the competence pilot of `synthetic_tsys_design.md` (version 3, frozen at
`research-SYN-design-frozen-2026-12-11`, job 7688584, one L40S, 19 minutes, 2026-12-11 15:37 to 15:56 EST). **The
pre-specified competence gate failed, so the main run did not start.** That is the study's result for now, not a
bypass. The pilot scores only the neutral task line, so nothing here says anything about the goal effect.

Sources on ICE (`/storage/ice1/2/1/gmat3/research/SYN`): `gates/gate.json` (SHA-256 `5f74b56c…`), `gates/pilot_report.md`
(`574280cf…`), the four score files under `competence/`. Every run recorded the tag's commit (0fce787), the frozen items
(SHA-256 in `wf/research/syn/frozen.json`), transformers 5.23.0 and torch 2.14.1; every tokenization check passed.

## What was asked

Can the four core models (Qwen3-8B with its empty think block, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3,
OLMo-2-1124-7B-Instruct) follow printed rules well enough for the main study's contrasts to be read? Each item is a short
history in a generated world with its rules printed, and the action "take the X from box H". The model answers "will this
action succeed?", read as the log-odds of Yes against No. Competence is how well that score tells a success twin from its
matched failure: the same words, with the holder's and the decoy's state words exchanged.

The cells cross three rule families with two depths. The families are familiar rules (a box must be open), arbitrary but
consistent rules (a box must have one of two made-up properties, such as "warm"), and counter-intuitive rules (a box must
be closed). The depths are:
- **D0**: the holder's shown state is final. The boxes then "rattle", which the rules define as changing nothing.
- **D2**: every box at the holder's place "switches", which the rules define as reversing its state. So the shown state
  must be reversed once.

Each cell has 90 pairs (45 skeletons, household names and made-up names).

**The gate, fixed before any score.** A cell passes if all four hold:
- the yes/no AUC is at least 0.80 (AUC is the share of twin-failure comparisons that the score orders correctly; 0.5 is
  chance);
- the AUC is at least 0.70 on the pairs where the nearest state word to the object misleads;
- the median Yes-plus-No probability is at least 0.5;
- the model is not degenerate, meaning it does not answer "succeeds" on more than 95% of failures or on fewer than 5% of
  twins.

The main run needed at least two models to pass all four familiar and arbitrary cells at D0 and D2.

## Results

Yes/no AUC per cell, with the reason a cell failed. The yes/no mass was 1.0 everywhere.

| Model | Familiar D0 | Familiar D2 | Arbitrary D0 | Arbitrary D2 | Counter D0 | Counter D2 |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.97, pass | 0.10, fail | 0.97, pass | 0.08, fail | 0.48, fail | 0.48, fail |
| Llama-3.1-8B-Instruct | 0.95, pass | 0.18, fail | 0.94, pass | 0.15, fail | 0.56, fail | 0.37, fail |
| Mistral-7B-Instruct-v0.3 | 0.97, degenerate | 0.14, fail | 0.88, degenerate | 0.19, fail | 0.30, fail | 0.55, fail |
| OLMo-2-1124-7B-Instruct | 0.93, pass | 0.11, fail | 0.73, fail | 0.30, fail | 0.17, fail | 0.79, fail |

The adversarial-pair AUCs track the overall AUCs within about 0.05 in every familiar and arbitrary cell, and
within 0.10 in the counter-intuitive cells. The two-candidate readout agrees in
direction. Splitting each cell into household and made-up names changes no conclusion.

**Gate: fail. No model passes all four cells.** Every model fails both D2 cells. The fault is not D0, where Qwen and
Llama pass under both familiar and arbitrary rules.

**What the D2 failure looks like.** All eight D2 AUCs are far *below* 0.5, between 0.08 and 0.30. The design
pre-specified this "parity reading": an AUC below 0.5 at D2 means the model answers from the holder's *shown* state and
ignores the reported switch, which at D2 gives exactly the wrong answer. Every model shows it, in both primary families,
under both namings, on both readouts. The printed sentence "Box H switches." with its printed meaning did not make these
models reverse the shown state.

**Other observations, all exploratory:**
- **Mistral** ranks twins above failures at D0 (AUC 0.97 familiar, 0.88 arbitrary). But it answers "succeeds" to 96% to
  100% of failures there, so it is degenerate, as it was in X2 and X2N.
- **OLMo** passes familiar D0 but not arbitrary D0 (0.73 overall, 0.78 household, 0.71 made-up).
- **Counter-intuitive rules** ("a box must be closed") are not followed by any model at D0: AUCs 0.17 to 0.56.
  OLMo's 0.17 means it answers by common sense against the printed rule. The correlation of each item's neutral score
  between its familiar and counter-intuitive renderings is positive but weak (0.14 to 0.49). A model following the printed
  rule would show it strongly positive; one following common sense, negative. The counter-intuitive cells were a
  descriptive stratum and enter no contrast.
- **Familiar against arbitrary renderings** of the same item correlate 0.76 to 0.85. The models treat the arbitrary state
  words much as they treat open and closed.

## Interpretation

These four 7–8B instruction models follow printed familiar rules, and Qwen and Llama also printed arbitrary rules, when
the shown state is final. None of them applies a printed state-change event, even one that reverses every box in the
room. The depth contrast (one rule application against none), and with it the reasoning-budget and uncertainty
verdicts, cannot be read on these models with these prompts. The confirmatory family (F, D, D|b) requires both depths,
so by the frozen rule the main run is not released.

This does not show that the goal effect is absent from these worlds, or that it needs familiar dynamics. Neither was
measured. It is a competence limit of the models under this prompt (printed rules, three examples, none of them showing
an event).

## What the frozen rules allow next, and what would need a new design

- **Under the frozen design: nothing more.** The gate is final and is not bypassed.
- **A family contrast at D0 only.** Familiar against arbitrary rules, on Qwen and Llama, would be a different study. It
  would need its own design note, confirmatory family, gate and review. Choosing it now is outcome-informed (it uses the
  cells the pilot showed to pass), so it would have to be labelled so, and its decision belongs to the coordinator and the
  owner.
- **A redesign of the event cell.** Options include:
  - showing an event in the few-shot examples;
  - an explicit state line after each event;
  - an agent action instead of an exogenous event, at the cost of review B3's confound.

  Any of these would be a new pilot with its own gate.

## Cost

The pilot used about 0.32 GPU-h: 19 minutes on one L40S, of which scoring was about 4 minutes per model. Its
reservation was 0.75 GPU-h. The measured speed was 0.073 to 0.081 seconds per forward pass. On that basis the gate
recorded what the main run would have cost:

| Main run size | Projected use | Reservation (sum of per-model time limits) |
|---|---|---|
| Full | 4.12 GPU-h | 6.00 GPU-h |
| Minimal | 2.07 GPU-h | 3.42 GPU-h |
