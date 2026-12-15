# Paper A robustness: what already exists (2026-12-15)

**Purpose.** Before building the robustness experiments the Paper A gap audit asks for (§4.1 and experiment F of
`notes/research/paperA_gap_audit.md`), this note lists every study that already varied one of the four factors, what
it measured, on which items, with what competence checking, and what it leaves open. It decides what PAR builds.
Numbers are copied from the claims register (`notes/research/claims_register_2026-12.md`, sixth update) and the
results notes it cites; branch and commit are given where the note is not on this branch.

**The quantity.** For an item (a history, a proposed action, the environment's true reply) the goal effect is the
change in the model's log-odds of success when the task line names the action's object (aligned) rather than another
object (swapped). Two readouts recur: the two-candidate log-odds of the success reply against "Nothing happens." (R1,
RQ2's preregistered readout) and the log-odds of "Yes" against "No" to an anchored success question (R2). A third
reads the model's generated next observation through a parser.

## Verdict

Every factor has been touched, but never on one item set with competence checked in every cell, and never across the
anchor models together. The largest known factor (the template and Qwen's empty think block) was varied for Qwen only;
the task line's position was varied only at step 0 in ALFWorld and only in TextWorld elsewhere; no study put the task
line in the system message; plain text was scored on RQ2's items only in 200- and 300-item subsamples without a
competence gate (Qwen3.5-9B in wave B is the exception). None of the three Paper A studies now running varies any of
these factors: all score in chat with thinking off. PAR therefore builds the crossed-where-cheap, one-factor-at-a-time
check on one frozen item set, for all four anchors and the three stronger models, with a competence check in every cell
and readout, and does not rebuild the reasoning probe for Qwen3.8-27B (see section 2).

## 1. Chat template against plain text

- **Qwen pipeline audit §4** (`notes/qwen_effect_audit_pipeline.md` at 485c012, exploratory): 200 seeded RQ2 items,
  Qwen3-8B and Llama-3.1-8B. Native 7.34 nats (Llama 1.72), plain text 3.63 (0.85), system folded into the first user
  turn 7.77 (1.58). No competence check; only first-token mass (plain 90%, with block 99%).
- **Follow-up §7.2 B** (frozen exploratory, plan 8810f24): 300 RQ2 items, Qwen3-4B, 8B, 14B plain text 2.58, 3.26,
  1.02 nats, standardized 1.05, 1.15, 0.72 (with block 0.97, 1.02, 1.00). Register CE-2 quotes plain text 3.26 against
  3.28 without the block on these 300 items.
- **Wave B** (`notes/families_waveb_results.md`, frozen exploratory): Qwen3.5-9B chat against plain on all 4,666 items,
  competence passed in both (AUC 0.996 and 0.994); yes/no 1.38 against 0.64 nats, two-candidate 0.87 against 0.39.
  Wave B's standardized values use a different denominator and are not compared with the ones here (CE-8).
- **FM** (`origin/research/FM-format`, PC-69, frozen): X2's 331 TextWorld pairs, yes/no only. The plain-text wrapper
  broke competence (Qwen3-8B AUC 0.50 and 0.46 in two of four screening formats; Llama and Mistral fail every cell),
  so FM's claim set is empty.
- **X1 chat against transcript** (PC-48/51, descriptive): 289 take failures; chat R1 standardized Qwen3-8B 1.08,
  Llama 1.33; transcript 0.71 and 1.47. Not RQ2's prompt.
- **Open:** plain text on RQ2's items with a competence check per cell for Llama, Mistral and OLMo-2; any of them in
  plain text on RQ2's prompt beyond the 200-item audit (Llama only).

## 2. Qwen's think block, and reasoning

- **Empty block present against absent** (CE-2, CE-3, frozen exploratory): Qwen3-8B on all 4,666 items, 6.12 nats with
  the block, 3.31 (2.95 to 3.64) without, ratio 0.54; standardized 1.02 and 1.05; items moved 87.9% and 88.7%; step 0
  10.99 against 2.73. The no-block render is Qwen's thinking-on template, which leaves little probability on the answers
  (off the model's usual path) and reverses the sign for Qwen3-4B. No competence check per cell.
- **Qwen3.8-27B without the empty blocks in its examples** (wave B, 300 items): yes/no −0.23 against 0.41 native,
  two-candidate +0.57 against 0.06; read as format-dependent.
- **Filled block (reasoning)** (CE-27, "not determined"): Qwen3-8B, 1,000 items, sampled traces, one per line, scored
  with vLLM against HF transformers without reasoning; 4.01 nats after reasoning, standardized 0.25 against 1.02.
- **Reasoning cells in running Paper A studies:** `research/paperA-alfworld-validity` deviation D1 (f038455) runs
  Qwen3.8-27B with thinking on inside its strong-tier job, on fresh ALFWorld items in RQ2's prompt format;
  `research/paperA-legit-semantic` and `research/paperA-state-belief` have Qwen3.8-27B thinking-on cells in their
  expanded plans on their own platforms.
- **Open:** the block varied with competence checked; a block filled with fixed, task-free text (does the block's
  presence or its emptiness matter); the block for Qwen3.5-9B and Qwen3.8-27B on RQ2's items; a reasoning cell for
  Qwen3.5-9B (no study has one). PAR costs a Qwen3.8-27B reasoning cell but does not recommend it (about 3 GPU-h at
  batch size 1, and the ALFWorld study already runs one).

## 3. Task-line position

- **What RQ2 does:** the task line is the history's second line (after the room description) inside the last user
  turn; at step 0 it is the last history line before "Action:".
- **Mechanism battery P6** (`notes/mechanism2_results.md` §6, frozen): 514 step-0 items, line moved to the top of the
  history: undecided for every model (two-candidate Qwen +0.65, Llama +0.51, Mistral −1.07; yes/no −1.77, −0.80,
  −1.70). The planned end-of-history variant was dropped before scoring.
- **FM within chat** (Qwen, TextWorld, exploratory): line last, standardized −0.11 (−0.27 to +0.04); direction depends
  on the examples (PC-69).
- **System text placement (not the task line):** wave A Mistral and wave B Gemma 4 E4B placement checks, τ-bench Mistral.
- **Open:** the task line in the system message; immediately before the action at every step; any position test on
  ALFWorld with competence per cell.

## 4. Readout

- **RQ2:** R1 6.12 and 1.65 nats (Qwen, Llama); first token 2.52 and 0.68; written success shift 8.8 and 27.4 points,
  through a parser that never passed its audit (CE-12). Yes/no on RQ2 items 2.80 and 2.21 (CE-16).
- **Forensic audit §6:** standardized two-candidate, first token, yes/no: Qwen3-8B 1.02, 0.75, 0.88; Llama 0.85, 0.68,
  1.12.
- **Wave B:** Qwen3.8-27B two-candidate −0.02 against yes/no 0.41 nats (CE-5). X1: OLMo-2 R1 0.09 against R2 1.04.
- **The ALFWorld validity study** (running) reads R1, R2 and generated predictions with a blind parser audit on fresh
  items, in the reference format only.
- **Open:** readouts compared within every format cell; the generated readout on RQ2's items with a certified parser.

## 5. What PAR builds, and what it reuses

PAR reuses RQ2's public items (`repro/rq2-headline-inputs.tar.gz`), RQ2's prompt builders (`wf/rq1.py`,
`wf/rq1v.py`), RQ2's candidate rule (as `LogoddsScorer`), wave B's plain-text rule, wave A's competence gate (extended
per readout), the Paper A roster with pinned revisions and node-local weight manifests (copied unchanged from
`origin/research/paperA-legit-semantic`: `wf/research/ls/{models,weights,encode}.py` and manifests), and the ALFWorld
validity study's generated-outcome classifier (copied unchanged). New: the cells (template, think block, position),
the per-cell competence gates, the analysis with a per-model robustness reading, and the PACE pipeline. Design:
`notes/research/paperA_robustness_design.md`.
