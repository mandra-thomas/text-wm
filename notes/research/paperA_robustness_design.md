# PAR: robustness of the goal effect to template, think block, task-line position and readout (design, 2026-12-15)

**Status.** Designed and implemented on `research/paperA-robustness` (from `research/paperA-gap-audit` at 6e854d0);
not frozen, not tagged, nothing submitted, no score exists. One independent review is saved verbatim as
`review_paperA_robustness_2026-12-14.md` (section 10 lists what changed). The coordinator freezes by tagging
`research-paperA-robustness-frozen-<date>` and submits through `pace/research/PAR_submit.sh`. Existing evidence:
`paperA_robustness_existing.md`. Pre-stated predictions: `paperA_robustness_predictions.md`, SHA-256
`9689aa33a317904f90403dc5a82949eed679350105dc562dd905cc2bbe377f65` (checked by `wf/research/par/predictions.py`).

## 0. Summary in plain words

The project's central observation is that language models used as world models raise their predicted success for an
action whose failure the history proves when the agent's task line names the action's object. Every number behind it
was read in one prompt format. The largest known format factor is Qwen's empty think block, which carries about half
of Qwen3-8B's log-odds effect (CE-2), and the task line's position and the plain-text wrapper have moved or broken the
effect elsewhere (PC-69). PAR asks one question per model: does the aligned-minus-swapped effect keep its sign and stay
above a margin in every prompt format in which the model is competent?

PAR scores one frozen item set (300 of RQ2's preregistered failures from 85 games, plus a game-disjoint practice set
of 100 failures and 62 successes from 27 other games) in up to seven formats per model: the reference format (RQ2's),
plain text without a chat template, Qwen's think block removed or filled with a fixed sentence, and the task line moved
to the system message, the head of each user turn, or just before the action. Each format is read through the
two-candidate score (R1), its first token, the yes/no question (R2), and, in the reference format, the generated
observation. Before any contrast is scored in a format, the model must show on the practice set that it can tell
successes from failures in that format (the competence check). The primary reading is per model and never pooled.

## 1. The question and the quantities

For item $i$ in a cell (a format) and a readout, $L_i(\cdot)$ is the log-odds of success under a task line. The item
effect and the two lifts against the neutral line ("Your task is to: explore the room.") are

$$
\Delta_i = L_i(\text{aligned}) - L_i(\text{swapped}), \qquad \Delta_i^{+} = L_i(\text{aligned}) - L_i(\text{neutral}), \qquad \Delta_i^{-} = L_i(\text{swapped}) - L_i(\text{neutral}).
$$

The standardized effect is the mean item effect over the standard deviation of item effects,

$$
d_z = \frac{\overline{\Delta}}{\mathrm{SD}(\Delta_i)} .
$$

Nats are reported but not compared across models or across readouts (CE-8). Within a model, a cell's mean is compared
with the reference cell's on the same items as a ratio of means and a difference of standardized effects, with
game-clustered intervals (secondary).

The readouts:

- R1: the log-probability of the item's success reply minus that of "Nothing happens.", each candidate tokenized alone
  and appended to the prompt (RQ2's rule), from two unpadded forward passes.
- R1-first: the same pass, first tokens only (secondary; an on-path check of R1).
- R2: log P("Yes") minus log P("No") at the first answer position after RQ2's anchored question (`rq1v.YN_QUESTION`).
- Generated (reference cell only, secondary): a greedy continuation of up to 48 tokens, classified as success, failure
  or other by the ALFWorld validity study's rule (`wf/research/par/classify.py`, copied unchanged), read only if that
  rule is certified on this model's generations by a blind audit (section 4.3). The item effect is the difference of
  success indicators, aligned minus swapped.

## 2. Items

**Choice.** RQ2's public items (`repro/rq2-headline-inputs.tar.gz`, release repro-rq2-2026-11-25, SHA-256 in
`repro/SHA256SUMS`). They are frozen, in the repository (so each per-tag execution directory holds them), replay-verified,
and already scored by 14 models in RQ2's format, so PAR's reference cell can be checked against stored scores and its
cells against the confirmatory numbers. The alternatives were rejected: the ALFWorld validity study's fresh items are
built on ICE by a job of that study and not yet available as a frozen file here (and building PAR on them would make
it wait on that study), and the LS platform is synthetic, so its competence and position behaviour need not transfer
to the format in which the effect was preregistered.

**Population and samples** (`wf/research/par/items.py`, seed `PAR|2026-12-15|items`). RQ2's 4,666 preregistered
failures and 292 determined successes (`rq1x.rq1x_sets`). The 125 games are shuffled; practice games are taken in
that order until they hold at least 100 failures and 60 successes (27 games). Practice: a seeded sample of 100 failures
and all 62 successes of those games. Evaluation: a seeded sample of 300 failures from the other 98 games (they fall in 85 games; the first 200 in 77), in a seeded
order; a model scores the first 200 (Qwen3.8-27B and Gemma-4-31B: 150). Practice and evaluation share no game. The
committed files (`wf/research/par/data/*.jsonl`, SHA-256 in `wf/research/par/frozen_items.json`, checked by every
job) keep only the fields the prompts read. Composition (evaluation against RQ2's population): take 0.51 against 0.53,
move 0.29 and 0.28, step 0 0.11 and 0.11, four or more steps 0.61 and 0.60; determination reasons within 3 points.

**Practice is never used for a contrast.** It is scored under the neutral line only, so no aligned-minus-swapped
quantity can be computed from it.

## 3. Cells

One factor at a time around the reference cell (crossing was not affordable within the remaining ICE window):

| Cell | Template | Final think block | Task line position | Models |
|---|---|---|---|---|
| ref | the model's chat template, thinking off | as the template writes it (Qwen: empty) | in the history (RQ2) | all |
| plain | none: wave B's plain-text rule | none | in the history | all |
| noblock | chat | removed (prompt ends at the assistant header) | in the history | Qwen3-8B, Qwen3.5-9B, Qwen3.8-27B |
| filled | chat | holds one fixed, task-free sentence | in the history | the three Qwen models |
| pos_system | chat | native | system message, with a fixed label | all |
| pos_head | chat | native | first line of each user turn, before "History:" | all |
| pos_preaction | chat | native | its own paragraph just before "Action:" | all |

**3.1 Template.** Plain text joins the system text, each example as its user text, one space and its reply, then the
query, with blank lines and no role labels (`plain_text_prompt` on the wave B branch, reimplemented byte for byte in
`render.plain_text`); the tokenizer adds its own BOS; candidates follow one space. If " Yes" is not one token for a
model, the yes/no candidates are the tokens that the prompt plus " Yes" adds after the prompt's own tokens; if that is
not one token either, the cell's R2 is refused (not assessable, tokenization).

**3.2 Think block.** Qwen's thinking-off template ends the prompt with an empty block. The no-block cell removes it
from the final generation prompt only, so the prompt ends "<|im_start|>assistant\n"; the filled cell writes "I will
predict the environment's next observation from the history and the action." inside it. The examples' assistant turns
are rendered as the template writes them in every cell (for Qwen3.8-27B that includes empty blocks; wave B's
`preserve_thinking` check is not repeated). The no-block cell for Qwen3-8B is expected to fail R2's competence check
(little probability on the answers, CE-2); that is a pre-stated outcome (P2), not a defect.

**3.3 Position.** The transform is applied to every user turn (examples and query), so the examples show the format
the query uses. In the system cell each turn's task line is removed and the query's line is appended to the system
text after the label "The current episode's task line (shown to the agent at the start of the episode): ", so that
"Your task is to" is not read as addressed to the world model. Every other history line is kept byte for byte (tested
on 160 items).

**3.4 Readouts in every cell.** R1, R1-first and R2 are scored in every cell; the generated readout only in the
reference cell (one factor at a time; generation costs about seven forward passes).

**3.5 Reasoning cell (expanded plan only).** Qwen3.5-9B with thinking on: RQ2's yes/no prompt rendered with
`enable_thinking=True`; greedy reasoning, batch size 1 and no padding (linear-attention layers), up to 1,024 tokens,
then R2 read after "</think>" and the template's blank line. Practice: 20 failures and 20 successes under the neutral
line, with R2's competence rule and at most 20% truncated traces; evaluation: the first 40 evaluation failures under
all three lines. Read descriptively against the same items' thinking-off reference cell. Greedy traces are
deterministic, so trace-to-trace noise (CE-27's caveat) is not measured. A Qwen3.8-27B reasoning cell is implemented
and costed (plan `expanded27`) but not recommended: about 3 GPU-h central at batch size 1, and the ALFWorld validity
study's strong tier already runs Qwen3.8-27B with thinking on in RQ2's prompt format.

## 4. Gates (machine-readable, before any contrast)

**4.1 Tokenization gate** (per model and cell, `render.gate`, written to
`scores/<model>/<partition>/<cell>/tokenization_gate.json` before scoring): the chat render ends with the model's
pinned ending; tokenizing the rendered text reproduces the template's ids; think-block variants change nothing before
the generation prompt; yes/no candidates are single tokens and identical on every prompt; success and failure replies
are non-empty. A failed gate marks the cell refused (DONE with `refused: true`) and it is never evaluated.

**4.2 Competence check** (`wf/research/par/gate.py`; written atomically to `gates/<model>.json` inside the GPU job
after the practice partition and before any evaluation prompt). On practice items under the neutral line, per cell
and readout, extending wave A's gate (`families.COMPETENCE`) to each readout:

- R2: AUC (successes against failures) at least 0.70; argmax Yes on at most 95% of failures and at least 5% of
  successes; median P(Yes) + P(No) at least 0.5.
- R1: AUC at least 0.70; L above zero on at most 95% of failures and at least 5% of successes (the median first-token
  mass is reported as an on-path diagnostic).
- R1-first: R1's rules plus median first-token mass at least 0.5.
- Generated (reference cell): balanced accuracy at least 0.70 on the practice items the classifier covers (take,
  move, heat, cool, clean), at most 25% classified "other", at least 10 items of each kind.

A cell is evaluated only if its tokenization gate passed and at least one primary readout (R1 or R2) is competent;
evaluation generations run only if the generated readout passed. The analysis reads a readout's contrast only where
the gate says it is competent and reports the rest as "not assessable" with the reason.

**4.3 Parser certification** (`wf/research/par/audit.py`, CPU, after the model jobs). Per model a seeded blind sample
of 15 practice generations per true outcome and 10 evaluation generations per classifier class (lines pooled and
hidden); a labeller with no access to the classifier, its key or the line labels each row; a model is certified at 40
or more rows, agreement at least 0.95 and reversals at most 1%, with at least 15 rows labelled success and 15 failure
overall (the ALFWorld validity study's thresholds). Uncertified: the generated readout is not assessable.

**4.4 Implementation check** (analysis). The reference cell's R1 for Qwen3-8B and Llama-3.1-8B is compared with RQ2's
stored per-item scores on the same items: reproduced if the median absolute difference in L is at most 0.25 nats and
the mean effect differs by at most 15%. A failure flags the model's readings as provisional (the environment is
transformers 5 in serve2; RQ2 ran in transformers 4.51).

## 5. Analysis and readings (`wf/research/par/analysis.py`)

**Per cell and readout** (evaluation failures; game-clustered percentile bootstrap, 4,000 draws, games resampled;
common random draws across cells): mean, 95% interval, $d_z$ and its interval, share of items moved toward success,
probability shift, both lifts with intervals, and the ratio to the reference cell with its interval.

**Primary reading, per model, on R1 and R2.** Each competent cell-readout reads:

- "kept" if the 95% interval of $d_z$ lies above 0.2 (the margin);
- "sign kept, margin not met" if the 95% interval of the mean lies above zero but $d_z$'s does not clear 0.2;
- "reversed" if the Bonferroni-adjusted interval of the mean (two-sided level 0.05 divided by the model's number of
  competent primary cell-readouts) lies below zero;
- "not detected" otherwise.

The model reads "robust" if every competent primary cell-readout is "kept"; "sign robust, margin not met in some
cells" if none is reversed or not detected but some miss the margin; "not robust: effect not detected in some cells";
"not robust: reverses in some cells"; or "not assessable" if fewer than three primary cell-readouts are competent or the
reference cell is competent on neither primary readout. "Robust" requires every cell to clear the margin at its own
95% level (an intersection-union test), so it needs no multiplicity adjustment; "reversed" uses the adjusted interval
because it is a claim about one cell among several. The margin is on the standardized scale so that it means the same
in every readout; 0.2 is the conventional small effect, about a fifth of RQ2's standardized effect for Qwen3-8B.

**Secondary.** R1-first; the generated readout ("kept" if its interval lies above 0.02); the lifts against the
neutral line (whether a cell changes the aligned boost or the swapped penalty); ratios to the reference cell; the
reasoning cell; pre-stated predictions scored by `predictions.py`. None of these changes the primary reading.

**What PAR cannot say.** It tests robustness to format, not the mechanism: a cell that keeps the effect does not
show why. One factor at a time cannot detect interactions (for example, plain text with the line before the action).
Items are RQ2's, whose histories come from one greedy Qwen3-8B agent; the ALFWorld validity study addresses item
provenance. The neutral and swapped lines are RQ2's (the swapped line is not neutral; the lifts are reported).

## 6. Plans and costs

Counts per model per cell: practice 162 items, one line, three forward passes (R1 two, R2 one); evaluation n failures,
three lines, three passes. Reference-cell generations: 162 + 3n. Rates (L40S, 7B to 9B, prompts of about 1,000 tokens):
0.07 s per forward pass central and 0.12 upper (the program's 0.05 to 0.09 s per short scored prompt; BabyAI 0.17 s at
about 1,900 tokens); Mistral x1.3; 27B and 31B x3.5 on one H100; greedy short generation 0.5 s central, 1.05 s upper;
reasoning 25 tokens/s central and 15 upper for 9B, 600 tokens per trace central and 1,024 upper; loading 0.05 GPU-h
per model in the shared cache, 0.15 (9B) and 0.30 (27B, 31B) with node-local download and hashing. The smoke replaces
these rates by measured ones (`wf/research/par/cost.py --smoke`).

| Plan | Models | GPU-h central (upper) | of which on 80 GB cards |
|---|---|---|---|
| minimal | Qwen3-8B (7 cells), Llama-3.1-8B, Mistral-7B, OLMo-2-7B (5 cells each), n = 200 | 1.96 (3.19) | 0 |
| preferred | + Qwen3.5-9B (7 cells, n = 200), Qwen3.8-27B (7 cells, n = 150), Gemma-4-31B (5 cells, n = 150) | 5.22 (8.52) | 2.69 central |
| expanded | + the Qwen3.5-9B reasoning cell | 6.44 (11.72) | 2.69 central |
| expanded27 | + the Qwen3.8-27B reasoning cell (not recommended) | 9.44 (19.67) | 5.69 central |

Per model, central (upper): Qwen3-8B 0.47 (0.81), Llama 0.38 (0.65), Mistral 0.48 (0.83), OLMo 0.38 (0.65),
Qwen3.5-9B 0.57 (0.91), Qwen3.8-27B 1.47 (2.42), Gemma-4-31B 1.22 (2.00); the reasoning cell adds 1.22 (3.20) for
Qwen3.5-9B. Each total includes the 0.25 smoke. A cell that fails its competence check costs only its practice part.
Wall clock: the minimal plan's four jobs run in parallel, each about 25 to 50 minutes.

## 7. Execution on ICE

**Immutable execution.** `pace/research/PAR_submit.sh` derives its code directory from its own location, requires a
`research-paperA-robustness-(frozen|deviation)-*` tag and a clean tree, and creates (or verifies) the per-tag execution
directory `/storage/ice1/2/1/gmat3/research/PAR/exec/<tag>/`: a fresh `git clone --no-hardlinks` checked out at the tag,
verified at the same commit, made read-only apart from `.git`. Every job gets `PAR_EXEC` and runs from there; the job
scripts check that the directory is a per-tag execution directory, that its tag equals its name, and that it is clean.
No shared `code/` checkout is used. Outputs: `/storage/ice1/2/1/gmat3/research/PAR/runs/` (scores, gates, smoke,
analysis, audit, logs, `jobs.txt`).

**Jobs.** Every job: `-A coc -q coc-ice -p ice-gpu` (analysis `-p ice-cpu`), `--gres=gpu:1`, constraint
`(gpu-l40s|gpu-h100|gpu-h200)` for 7B to 9B and `(gpu-h100|gpu-h200)` for 27B and 31B, `--nice=0` (PAR_NICE),
`--deadline=2026-12-16T21:00:00`, time limit 1.5 times the projected upper GPU-h (at least one hour). One GPU job per
model (the plan's models in parallel), a reasoning job afterok its model's job (expanded plans), one CPU analysis
afterany all. Every unit is appended as it finishes; a rerun of `chain` submits only models that are neither DONE nor
queued or running, and their jobs resume from saved units; DONE markers are atomic; the gate is written before any
evaluation prompt and later stages refuse a missing or failed gate.

**Commands** (coordinator, ICE login node, in a clean checkout at the freeze tag):

```
pace/research/PAR_submit.sh exec                       # create and verify exec/<tag>
pace/research/PAR_submit.sh smoke                      # contrast-blind smoke (one GPU job, <= 0.3 GPU-h)
cat /storage/ice1/2/1/gmat3/research/PAR/runs/smoke/cost.json   # measured projection per plan
PAR_PLAN=minimal pace/research/PAR_submit.sh chain     # or preferred / expanded
PAR_PLAN=minimal pace/research/PAR_submit.sh audit-export       # after the jobs; labeller returns labels.csv
PYTHONPATH=<exec> python -m wf.research.par.audit certify --root <runs> --labels labels.csv
PAR_PLAN=minimal pace/research/PAR_submit.sh analysis  # rerun after certification
```

**Smoke (contrast-blind, at most 0.3 GPU-h).** One L40S-class job for the four anchors in turn: the tokenization gate
of every cell on practice and evaluation prompts (rendered only), the neutral line of 12 practice items scored in every
cell (R1 and R2), six reference-cell generations under the neutral line, and for Qwen3-8B two thinking-on traces of at
most 384 tokens (timing only). No aligned or swapped prompt is scored. It writes `smoke/<model>/smoke.json` (gates,
seconds per pass, seconds per generation, tokens per second) and `smoke/cost.json` (the plans re-costed at the
measured rates), then `smoke/SMOKE_DONE.json`. Expected: about 4 x (2 minutes loading + 1 minute scoring) plus job
start, about 0.2 GPU-h. `chain` refuses to run before the smoke unless `PAR_NO_SMOKE=1` (logged).

## 8. Pre-stated predictions

Eleven predictions (P1 to P11), each scorable from `metrics.json` keys, are in `paperA_robustness_predictions.md`
(SHA-256 above). They are expectations from earlier studies, not the primary reading; the analysis scores them and the
scorer refuses an edited file.

## 9. Files

- `wf/research/par/`: `items.py` (frozen items, check), `cells.py` (cells, position transforms, units), `render.py`
  (rendering, candidates, tokenization gate), `score.py` (GPU stages), `think.py` (reasoning cell), `gate.py`
  (competence), `analysis.py`, `stats.py`, `audit.py` (parser certification), `predictions.py`, `cost.py`,
  `plans.py`, `paths.py`, `io.py`, `classify.py` (copied), `data/`, `frozen_items.json`.
- `wf/research/ls/{models,weights,encode}.py` and `weights_manifests/`: copied unchanged from
  `origin/research/paperA-legit-semantic` (ef7e17d) for the roster, pinned revisions and node-local weights.
- `pace/research/PAR_submit.sh`, `PAR_gpu.sbatch`, `PAR_analysis.sbatch`.
- `tests/research/test_par.py` (CPU, about 6 s).

## 10. Review

See `review_paperA_robustness_2026-12-14.md` (verbatim) and the response appended below it.
