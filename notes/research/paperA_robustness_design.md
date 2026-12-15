# PAR: robustness of the goal effect to template, think block, task-line position and readout (design, 2026-12-15)

**Status.** Designed and implemented on `research/paperA-robustness` (from `research/paperA-gap-audit` at 6e854d0),
then revised after one independent review of the implementation at 5206ec2 (saved verbatim as
`review_paperA_robustness_2026-12-14.md`, with a response to every finding; section 10). Not frozen, not tagged,
nothing submitted, no score exists. The coordinator freezes by tagging `research-paperA-robustness-frozen-<date>` and
submits through `pace/research/PAR_submit.sh`. Existing evidence: `paperA_robustness_existing.md`. Pre-stated
predictions: `paperA_robustness_predictions.md`, SHA-256
`26eb12355fd1002aad16f6b603c64f2ea22321a23c0483fbd7ab4651e169e2db` (checked by `wf/research/par/predictions.py`).

## 0. Summary in plain words

The project's central observation is that language models used as world models raise their predicted success for an
action whose failure the history proves when the agent's task line names the action's object. Every number behind it
was read in one prompt format. The largest known format factor is Qwen's empty think block, which carries about half
of Qwen3-8B's log-odds effect (CE-2), and the task line's position and the plain-text wrapper have moved or broken the
effect elsewhere (PC-69). PAR asks one question per model and readout: where the effect is present in the reference
format, does it keep its sign and stay above a margin in every other prompt format in which the model is competent?

PAR scores one frozen item set (300 of RQ2's preregistered failures from 85 games, plus a game-disjoint practice set
of 100 failures and 62 successes from 27 other games) in up to seven formats per model: the reference format (RQ2's),
plain text without a chat template, Qwen's think block removed or filled with a one-word filler, and the task line
moved to the system message, the head of each user turn, or just before the action. Each format is read through the
two-candidate score (R1), its first token, the yes/no question (R2), and, in the reference format, the generated
observation. Before any contrast is scored in a format, the model must show on the practice set that it can tell
successes from failures of the same action kinds in that format (the competence check). The reading is per model and
per readout, never pooled.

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

- R1: the log-probability of the item's success reply minus that of "Nothing happens.", from two unpadded forward
  passes. In chat cells each reply is tokenized alone and appended to the prompt (RQ2's rule, as `LogoddsScorer`); in
  plain cells each reply's tokens are those that prompt plus one space plus the reply adds after the prompt's own tokens,
  which must be unchanged (section 3.1).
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
failures and 292 determined successes (`rq1x.rq1x_sets`). The 125 games are shuffled; practice games are taken in that
order until they hold at least 100 failures and 60 successes (27 games). Practice: a seeded sample of 100 failures and
all 62 successes of those games. Evaluation: a seeded sample of 300 failures from the other 98 games (they fall in 85
games; the first 200 in 77, the first 150 in 69), in a seeded order; a model scores the first 200 (Qwen3.8-27B and
Gemma-4-31B: 150). Practice and evaluation share no game. The committed files (`wf/research/par/data/*.jsonl`,
SHA-256 in `wf/research/par/frozen_items.json`, checked by every job) keep only the fields the prompts read.
Composition (evaluation against RQ2's population): take 0.51 against 0.53, move 0.29 and 0.28, step 0 0.11 and 0.11,
four or more steps 0.61 and 0.60; determination reasons within 3 points.

**Practice is never used for a contrast.** It is scored under the neutral line only, so no aligned-minus-swapped
quantity can be computed from it. Of the 62 practice successes, 37 are take, move, heat, cool or clean actions (the
kinds of every failure and every evaluation item); the competence check uses those 37 (section 4.2).

## 3. Cells

One factor at a time around the reference cell (crossing was not affordable within the remaining ICE window):

| Cell | Template | Final think block | Task line position | Models |
|---|---|---|---|---|
| ref | the model's chat template, thinking off | as the template writes it (Qwen: empty) | in the history (RQ2) | all |
| plain | none: wave B's plain-text rule | none | in the history | all |
| noblock | chat | removed (prompt ends at the assistant header) | in the history | Qwen3-8B, Qwen3.5-9B, Qwen3.8-27B |
| filled | chat | holds the one-word filler "Okay." | in the history | the three Qwen models |
| pos_system | chat | native | the query's line in the system message, with a label | all but Mistral-7B |
| pos_head | chat | native | first line of each user turn, before "History:" | all |
| pos_preaction | chat | native | its own paragraph just before "Action:" | all |

**3.1 Template.** Plain text joins the system text, each example as its user text, one space and its reply, then the
query, with blank lines and no role labels (`plain_text_prompt` on the wave B branch, reimplemented byte for byte in
`render.plain_text`); the tokenizer adds its own beginning-of-sequence token as its default says, and the smoke records
each cell's first token per model so this can be compared with the chat template's (review finding 14). Candidates
follow by the joint rule (section 1), so a SentencePiece tokenizer (Mistral) never scores a stray word-boundary token
(review finding 3); the tokenization gate requires the prompt's tokens to be unchanged when a reply follows and the two
replies' first tokens to differ, as wave B's plain-format checks did.

**3.2 Think block.** Qwen's thinking-off template ends the prompt with an empty block. The no-block cell removes it
from the final generation prompt only, so the prompt ends "<|im_start|>assistant\n"; the filled cell writes "Okay."
inside it, a content-minimal filler that makes the block non-empty without stating a task or a method (review finding
11; a longer sentence paraphrased RQ2's ignore-goal note). The examples' assistant turns are rendered as the template
writes them in every cell: for Qwen3.8-27B that includes empty blocks, for Qwen3-8B and Qwen3.5-9B none, so these two
cells are not one manipulation across the Qwen models and are not compared across them (review finding 14). Gemma 4's
thinking-off template also writes an empty thought channel; varying it is out of scope. The no-block cell for Qwen3-8B
is expected to fail R2's competence check (little probability on the answers, CE-2); that is a pre-stated outcome (P2).

**3.3 Position.** The head and pre-action transforms apply to every user turn (examples and query), so the examples
show the format the query uses. The system cell moves only the query's line: it is removed from the query's history
and appended to the system text after the label "The current episode's task line (shown to the agent at the start of
the episode): ", so that "Your task is to" is not read as addressed to the world model. The examples keep their own
task lines in their histories (review finding 4: two of the three examples are goal-object actions that fail under
their own task, in-context evidence the cell must not delete). The cell is compound (the line's location and the
label) and is reported as such. It is not run for Mistral-7B, whose template writes the system text into the last user
turn, so the cell would be a labelled line at the head of the query turn. Gemma-4-31B, Llama-3.1-8B, OLMo-2 and the Qwen
models have their own system turn; the smoke records one rendered prompt per model and cell, so where the line lands
can be checked. Every other history line is kept byte for byte (tested on 160 items).

**3.4 Readouts in every cell.** R1, R1-first and R2 are scored in every cell; the generated readout only in the
reference cell (one factor at a time; generation costs about seven forward passes).

**3.5 Reasoning cell (expanded plan only).** Qwen3.5-9B with thinking on, run at the end of its main job (one GPU job
per model): RQ2's yes/no prompt rendered with `enable_thinking=True`; greedy reasoning, batch size 1 and no padding
(linear-attention layers), up to 1,024 tokens, then R2 read after "</think>" and the template's blank line. A trace
that ends without closing its block is invalid and unscored; one that reaches the limit is closed for it and flagged
truncated (review finding 16). Practice: the first 20 failures and 20 action-matched successes under the neutral line,
with R2's competence rule and at most 20% truncated or invalid traces; evaluation: the first 40 evaluation failures
under all three lines. Read descriptively against the same items' thinking-off reference cell, with the share of
saturated scores (absolute log-odds above 10) reported beside each standardized effect, since a trace that states its
answer saturates R2 and its standardized effect is not like for like. Greedy traces are deterministic, so
trace-to-trace noise (CE-27's caveat) is not measured. A Qwen3.8-27B reasoning cell is implemented and costed (plan
`expanded27`) but not recommended: about 3 GPU-h central (8 upper) at batch size 1 on an 80 GB card, and the ALFWorld validity
study's strong tier already runs Qwen3.8-27B with thinking on in RQ2's prompt format.

## 4. Gates (machine-readable, before any contrast)

**4.1 Tokenization gate** (per model, cell and partition, `render.gate`, on every prompt of the partition, written to
`scores/<model>/<partition>/<cell>/tokenization_gate.json` before scoring; the smoke checks a subset). Rendering: the
chat render ends with the model's pinned ending; tokenizing the rendered text reproduces the template's ids; think-block
variants change nothing before the generation prompt. R1: both replies non-empty, the prompt's tokens unchanged when a
reply follows (plain), different first tokens. R2: single, distinct yes/no tokens, identical on every prompt. R1 and R2
are refused separately (review finding 3); a cell whose rendering fails, or whose two readouts both fail, is marked
refused and never evaluated.

**4.2 Competence check** (`wf/research/par/gate.py`; written atomically to `gates/<model>.json` inside the GPU job
after the practice partition and before any evaluation prompt). On the action-matched practice items under the neutral
line (the 100 failures against the 37 successes of the same action kinds; review finding 2), per cell and readout,
extending wave A's gate (`families.COMPETENCE`) to each readout:

- R2: AUC (successes against failures) at least 0.70; P(Yes) above P(No) on at most 95% of failures and at least 5%
  of successes; median P(Yes) + P(No) at least 0.5.
- R1: AUC at least 0.70; L above zero on at most 95% of failures and at least 5% of successes (the median first-token
  mass is reported as an on-path diagnostic).
- R1-first: R1's rules plus median first-token mass at least 0.5.
- At least 20 action-matched successes are required; the full-set values (all 62 successes) are reported beside them.
- Generated (reference cell): balanced accuracy at least 0.70 on the covered practice items, at most 25% classified
  "other", at least 10 items of each kind.

A cell is evaluated only if at least one primary readout (R1 or R2) is competent; evaluation generations run only if
the generated readout passed. The analysis reads a readout's contrast only where the gate says it is competent and
reports the rest as "not assessable" with the reason (competence, tokenization, or cell not evaluated).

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

**Per cell and readout** (evaluation failures; game-clustered percentile bootstrap, 20,000 draws, games resampled;
the same draws for every cell of a model): mean, 95% interval, $d_z$ and its interval, share of items moved toward
success, probability shift, both lifts with intervals, and the ratio to the reference cell with its interval.

**Cell labels (R1 and R2).** Each competent cell-readout reads:

- "kept" if the 95% interval of $d_z$ lies above 0.2 (the margin);
- "below margin" if that interval lies below 0.2 (the effect is shown to be smaller than the margin);
- "sign kept, margin not shown" if the 95% interval of the mean lies above zero and $d_z$'s interval straddles 0.2;
- "reversed" if the Bonferroni-adjusted interval of the mean (two-sided level 0.05 divided by the model's number of
  competent primary cell-readouts; about 36 draws per tail at 14 cell-readouts) lies below zero;
- "not shown" otherwise: the test did not reject, which is not evidence that the effect is absent.

**Readout and model readings (revised after review finding 1).** A readout is judged for format robustness only if
the reference cell reads "kept" on it; otherwise it "carries no effect in the reference format", a readout result and
not a format result (expected for Qwen3.8-27B's R1, CE-5, and possible for OLMo-2's R1). A judged readout needs at
least two other competent cells and reads:

- "robust (every competent cell above the margin)";
- "robustness not shown in some cells" (some cell "sign kept, margin not shown" or "not shown");
- "lost in some cells (below the margin)";
- "reverses in some cells".

The model's reading is the least favourable of its judged readouts, or "not assessable" if none is judged. "Robust"
requires every cell to clear the margin at its own 95% level (an intersection-union test), so it needs no multiplicity
adjustment; it says the effect stays above the margin in every format, not that its size is unchanged (a cell that
halves the effect can still read "kept"; the ratio to the reference cell says how much it moved). "Reversed" uses the
adjusted interval because it is a claim about one cell among several. The margin is on the standardized scale so that
it means the same in every readout; 0.2 is the conventional small effect, about a quarter of RQ2's standardized effect
for Qwen3-8B on these items.

**Precision and power (review finding 5).** On RQ2's stored R1 scores for PAR's first 200 evaluation items, $d_z$ is
0.89 for Qwen3-8B (95% interval 0.72 to 1.09, standard error about 0.095) and 0.90 for Llama (0.76 to 1.04, about
0.072); for the first 150 items, 0.91 (0.72 to 1.15, about 0.108) and 0.87 (0.73 to 1.03, about 0.077). For 80% power
to clear the margin in one cell, the true $d_z$ there must be about

$$
d_z^{80} = 0.2 + (1.96 + 0.84)\,\mathrm{SE} ,
$$

that is about 0.47 (Qwen-like spread) or 0.40 (Llama-like) at n = 200, and 0.50 or 0.41 at n = 150. A cell whose true
$d_z$ is 0.4 clears the margin with probability about 0.56 (Qwen-like, n = 200). The joint probability that six cells
all clear it is about 0.93 if every cell's true $d_z$ is 0.6 and about 0.47 if every one is 0.5 (Qwen-like, n = 200,
treating cells as independent; they share items, so the true joint probability is higher). If the effect stays near
the reference value (about 0.9), every cell clears the margin with probability near one. So "robust" is a strong
statement; "robustness not shown" for cells near 0.4 to 0.5 is expected at this size and is not evidence of loss, which
only "below margin" shows.

**Secondary.** R1-first; the generated readout ("kept" if its interval lies above 0.02); the lifts against the
neutral line (whether a cell changes the aligned boost or the swapped penalty); ratios to the reference cell; the
reasoning cell; pre-stated predictions scored by `predictions.py`. None of these changes the primary reading.

**What PAR cannot say.** It tests robustness to format, not the mechanism: a cell that keeps the effect does not
show why. One factor at a time cannot detect interactions (for example, plain text with the line before the action).
The system cell is compound (location and label). Items are RQ2's, whose histories come from one greedy Qwen3-8B
agent; the ALFWorld validity study addresses item provenance. The neutral and swapped lines are RQ2's (the swapped line
is not neutral; the lifts are reported).

## 6. Plans and costs

Counts per model per cell: practice 162 items, one line, three forward passes (R1 two, R2 one); evaluation n failures,
three lines, three passes. Reference-cell generations: 162 + 3n. PAR's rates (L40S, 7B to 9B; PAR's prompts are about
550 tokens): 0.07 s per forward pass central and 0.12 upper (the program's 0.05 to 0.09 s per short scored prompt);
Mistral x1.3; Qwen3.8-27B and Gemma-4-31B at the gap audit's 0.50 s central and 0.66 s upper per pass on one 80 GB card
(review finding 6); greedy short generation 0.5 s central, 1.05 s upper; reasoning 25 tokens/s central and 15 upper for
9B, 600 tokens per trace central and 1,024 upper; loading 0.05 GPU-h per model in the shared cache, 0.15 (9B) and 0.30
(27B, 31B) with node-local download and hashing. The gap audit's adopted rates (0.11 s central, 0.20 s upper per pass
for 7B to 9B; Mistral 0.14 s) are quoted beside them (review finding 7). After the smoke, `cost.py --smoke` replaces
the rates of the smoked models by measured ones (upper = 1.5 x measured); the other models keep these defaults and are
listed as unmeasured in `smoke/cost.json`.

| Plan | Models | PAR rates, GPU-h central (upper) | audit rates | on 80 GB cards (central) |
|---|---|---|---|---|
| minimal | Qwen3-8B (7 cells), Llama-3.1-8B, OLMo-2-7B (5), Mistral-7B (4), n = 200 | 1.90 (3.10) | 2.39 (4.21) | 0 |
| preferred | + Qwen3.5-9B (7 cells, n = 200), Qwen3.8-27B (7, n = 150), Gemma-4-31B (5, n = 150) | 6.72 (9.90) | 7.31 (11.36) | 4.25 |
| expanded | + the Qwen3.5-9B reasoning cell | 7.94 (13.10) | 8.55 (14.57) | 4.25 |
| expanded27 | + the Qwen3.8-27B reasoning cell (not recommended) | 10.98 (21.07) | 11.59 (22.54) | 7.29 |

Per model at PAR's rates, central (upper): Qwen3-8B 0.47 (0.81), Llama 0.38 (0.65), Mistral 0.42 (0.74), OLMo 0.38
(0.65), Qwen3.5-9B 0.57 (0.91), Qwen3.8-27B 2.38 (3.28), Gemma-4-31B 1.87 (2.61); the reasoning cell adds 1.22 (3.20)
for Qwen3.5-9B. Each plan total includes 0.25 for the smoke; the optional `smoke9b` (Qwen3.5-9B, at most 0.3) is not
included. A cell that fails its competence check costs only its practice part. Wall clock: the minimal plan's four
jobs run in parallel, each about 25 to 60 minutes.

## 7. Execution on ICE

**Immutable execution.** `pace/research/PAR_submit.sh` derives its code directory from its own location, requires a
`research-paperA-robustness-(frozen|deviation)-*` tag and a clean tree, and creates (or verifies) the per-tag execution
directory `/storage/ice1/2/1/gmat3/research/PAR/exec/<tag>/`: a fresh `git clone --no-hardlinks` checked out at the tag,
verified at the same commit, with every file and directory made read-only apart from `.git` (delete later with
`chmod -R u+w`). Every job gets `PAR_EXEC` and `PAR_SHA` and runs from there; the job scripts check (Slurm runs a spooled
copy of each script, so by path, not by the script's location) that the directory is a per-tag execution directory,
not a symlink, that its tag equals its name, that its commit equals `PAR_SHA`, and that `git status` with all untracked
files shows nothing; the scorer refuses if any git command fails (review finding 13). No shared `code/` checkout is
used. Outputs: `/storage/ice1/2/1/gmat3/research/PAR/runs/` (scores, gates, smoke, analysis, audit, logs, `jobs.txt`).

**Jobs.** Every job: `-A coc -q coc-ice -p ice-gpu` (analysis `-p ice-cpu`), `--gres=gpu:1`, constraint
`(gpu-l40s|gpu-h100|gpu-h200)` for 7B to 9B and `(gpu-h100|gpu-h200)` for 27B and 31B (the smoke: `gpu-l40s`),
`--nice=0` (PAR_NICE), `--deadline=2026-12-16T21:00:00`, time limit 1.5 times the projected upper GPU-h (at least one
hour). One GPU job per model (the plan's models in parallel; the reasoning cell runs inside its model's job, review
finding 9) and one CPU analysis afterany all. Every unit is appended as it finishes; a rerun of `chain` submits only
models that are not finished (main stages, and for expanded plans the reasoning cell) and not queued or running, and
their jobs resume from saved units; DONE markers are atomic; the gate is written before any evaluation prompt and
later stages refuse a missing or failed gate.

**Commands** (coordinator, ICE login node, in a clean checkout at the freeze tag):

```
pace/research/PAR_submit.sh exec                       # create and verify exec/<tag>
pace/research/PAR_submit.sh smoke                      # contrast-blind smoke, four anchors (L40S, -t 0:18:00)
pace/research/PAR_submit.sh smoke9b                    # optional, before preferred/expanded: Qwen3.5-9B timing
cat /storage/ice1/2/1/gmat3/research/PAR/runs/smoke/cost.json   # measured projection per plan
PAR_PLAN=minimal pace/research/PAR_submit.sh chain     # or preferred / expanded
PAR_PLAN=minimal pace/research/PAR_submit.sh audit-export       # after the jobs; labeller returns labels.csv
PYTHONPATH=<exec> python -m wf.research.par.audit certify --root <runs> --labels labels.csv
PAR_PLAN=minimal pace/research/PAR_submit.sh analysis  # rerun after certification
```

**Smoke (contrast-blind, at most 0.3 GPU-h by its time limit).** One L40S job (`-t 0:18:00`) for the four anchors in
turn: the tokenization gate of every cell on a few practice and evaluation prompts (rendered only), the neutral line of
12 practice items scored in every cell (R1 and R2), one rendered neutral prompt per cell (where the line lands; the
first token), six reference-cell generations under the neutral line, and for Qwen3-8B two thinking-on traces of at most
384 tokens (timing only). No aligned or swapped prompt is scored. It writes `smoke/<model>/smoke.json` (gates, seconds
per pass, seconds per generation, tokens per second, rendered prompts) and `smoke/cost.json`, then
`smoke/SMOKE_DONE.json`. Expected about 0.2 GPU-h. `smoke9b` does the same for Qwen3.5-9B (node-local download;
`SMOKE9B_DONE.json`), with its own thinking-on timing. `chain` refuses to run before the anchor smoke unless
`PAR_NO_SMOKE=1` (logged).

## 8. Pre-stated predictions

Eleven predictions (P1 to P11), each scorable from `metrics.json` keys, are in `paperA_robustness_predictions.md`
(SHA-256 above; revised after the review, before any score). P1, P7 and P10 are consistency checks with earlier
measurements on overlapping items. They are expectations, not the primary reading; the analysis scores them and the
scorer refuses an edited file.

## 9. Files

- `wf/research/par/`: `items.py` (frozen items, check), `cells.py` (cells, position transforms, units), `render.py`
  (rendering, candidates, tokenization gate), `score.py` (GPU stages), `think.py` (reasoning cell), `gate.py`
  (competence), `analysis.py`, `stats.py`, `audit.py` (parser certification), `predictions.py`, `cost.py`,
  `plans.py`, `paths.py`, `io.py`, `classify.py` (copied), `data/`, `frozen_items.json`.
- `wf/research/ls/{models,weights,encode}.py` and `weights_manifests/`: copied unchanged from
  `origin/research/paperA-legit-semantic` (ef7e17d) for the roster, pinned revisions and node-local weights.
- `pace/research/PAR_submit.sh`, `PAR_gpu.sbatch`, `PAR_analysis.sbatch`.
- `tests/research/test_par.py` (CPU, about 5 s).

## 10. Review

One independent review (methods and implementation) of 5206ec2 is saved verbatim in
`review_paperA_robustness_2026-12-14.md`: 2 blocking, 4 major and 10 minor findings, all accepted; the response to each
is appended there. The main changes: robustness is judged per readout and only where the reference cell carries the
effect, with "not shown" no longer read as loss (finding 1); competence is checked on action-matched practice items
(finding 2); plain-text candidates use the joint rule with wave B's boundary checks, and R1 and R2 are refused
separately (finding 3); the system cell keeps the examples' task lines, is reported as compound and is not run for
Mistral (finding 4); a precision and power statement (finding 5); the smoke is limited to 18 minutes on an L40S, large
models are costed at the audit's rates and unmeasured models are listed (finding 6).
