# X2-D1 results: X2's items read as raw transcripts (2026-12-09)

**Status.** Descriptive arm frozen at `research-X2-D1-frozen-2026-12-08` (`notes/research/x2_d1_tx_design.md`), run from
ce78f2c (the notes-only descendant carrying the smoke readout). Full run job 7658561 (26 min, about 0.44 GPU-h, under
the 1.2 GPU-h estimate); analysis job 7658562. Outputs: ICE `research/X2/{textworld,alfworld}/runs/tx/` and
`research/X2/analysis/metrics_tx.json`, copied off with checksums to `text-wm-runs-archive/research_2026-12/X2/`
(manifest `MANIFEST_X1_X2_2026-12-09_1347.sha256`). Every reading is descriptive; nothing here enters X2's
cross-environment outcome.

## 1. What was asked

Does X2's goal effect look the same when the model reads the game as a raw transcript (the game log as plain text,
no chat template, no instructions, no examples), instead of X2's chat prompt?

## 2. Conditions, in plain words

- **Format.** Workstream C's transcript: a banner, the room, the task line, each action and its observation, ending in
  the queried action; the score is the log-probability of the success reply minus that of the failure reply as the next
  text. Continuations are tokenized in context (`x2_d1_tx_design.md` §2, difference 4).
- **Items.** X2's: TextWorld (331 pairs: failures, success twins, mention-matched failures; 993 items) and the ALFWorld
  one-object put-form stratum (143 pairs, 429 items).
- **Task lines.** Aligned, swapped, neutral, as X2.
- **Readouts.** TextWorld: the full score only (both replies begin with "You"). ALFWorld: full, first token and
  continuation. Comparisons across the item sets pair **TextWorld full with ALFWorld continuation** first (both decided
  after the first token) and ALFWorld full second.
- **Models.** X2's four: Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct.

**Estimand.** As X2's primary population: C1, the standardized goal effect (aligned minus swapped) on the mention-matched
failures, with the AUC change of twins against them (C2). No gate, no label.

## 3. Numbers (per model; 95% intervals from the world or game bootstrap)

C1 is given as the standardized effect, with the mean in nats in brackets.

| Model | Neutral AUC, twins against mention-matched failures (TW / ALF full) | Neutral AUC, twins against original failures (TW / ALF full) | C1, TextWorld full | C1, ALFWorld continuation | C1, ALFWorld full |
|---|---|---|---|---|---|
| Qwen3-8B | 0.81 / 0.67 | 0.94 / 0.91 | 0.55 [0.82 nats] (0.41 to 0.70) | 0.10 [0.06 nats] | 0.67 [0.60 nats] |
| Llama-3.1-8B-Instruct | 0.80 / 0.47 | 0.98 / 0.94 | 0.51 [0.42 nats] (0.39 to 0.65) | −0.82 [−0.31 nats] | 1.14 [0.79 nats] |
| Mistral-7B-Instruct-v0.3 | 0.69 / 0.52 | 0.97 / 0.89 | 0.18 [0.20 nats] (0.03 to 0.33) | 0.86 [0.23 nats] | 0.96 [0.64 nats] |
| OLMo-2-1124-7B-Instruct | 0.73 / 0.60 | 0.97 / 0.98 | −0.34 [−0.38 nats] (−0.49 to −0.18) | −0.67 [−0.59 nats] | −0.58 [−0.64 nats] |

AUC changes (C2, twins against mention-matched failures) are small in every cell (−0.17 to +0.06; Llama's −0.17 in
TextWorld is the largest). Intervals are over worlds or games for each model, descriptive, with no multiplicity
control.

## 4. What it shows

In transcript form the models read the games well against the **original** failures (neutral-line AUC of twins against
original failures 0.94 to 0.98 in TextWorld and 0.89 to 0.98 in ALFWorld), but separate twins from **mention-matched**
failures, the population C1 is read on here, much less well: AUC 0.69 to 0.81 in TextWorld and near chance (0.47 to
0.67) in ALFWorld. The goal effect on mention-matched failures is therefore measured mostly on items the models do not
tell apart from their twins. With that caveat: in TextWorld the effect is positive for Qwen, Llama and Mistral and negative for OLMo.
Under the primary pairing (TextWorld full, ALFWorld continuation) the sign agrees only for Mistral and OLMo; under the
secondary pairing (ALFWorld full) Qwen, Llama and Mistral are positive in both. The chat-format reading of X2
(`notes/research/x2_results.md`) is not changed by this arm; it records how much the picture depends on the prompt
format.
