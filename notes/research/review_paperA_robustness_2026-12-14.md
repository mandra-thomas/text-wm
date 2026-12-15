# Independent review: PAR (Paper A robustness), design and implementation at 5206ec2

*Saved verbatim (2026-12-15); one fresh independent reviewer, given file paths only. The file name keeps the date the
brief asked for. Responses follow the review, below the line.*

**Scope and method.** I read the design, the existing-evidence note, the predictions file, every module in `wf/research/par/`, the three PACE scripts and the tests. I also read the code the study reuses: `wf/rq1.py` and `wf/rq1v.py`; `wf/scoring/logodds.py` on this branch and on `origin/families-waveb-serve2-rescore`; wave B's `plain_checks` and `COMPETENCE` in `wf/families.py`; the roster in `wf/research/ls/models.py`; and §4.1 and §6.1 of the gap audit. The CPU tests pass (29 in 6.5 s). On CPU I also checked the following, using the frozen items and RQ2's stored scores in `repro/rq2-headline-inputs.tar.gz`:
- The item split.
- The position transforms on all 462 items.
- Prompt sizes.
- The practice set's action mix.
- How precise the primary statistic is at n = 200.

No tokenizer is installed locally, so the tokenization findings for SentencePiece models are reasoned from the tokenizer type and need confirming on ICE.

I confirmed these work as intended:
- **Log-probability positions.** `Engine.r1` keeps `len(c)+1` logits. Row i is position P−1+i, which predicts c[i], so there is no off-by-one. R2 and the reasoning cell read the last position correctly.
- **Candidate rule.** In chat cells the candidates follow RQ2's rule: each one is tokenized alone, without special tokens, and appended to the prompt.
- **Item split.** Practice and evaluation are game-disjoint: 27 practice games, 85 evaluation games, 77 among the first 200 and 69 among the first 150. No item id is shared.
- **Position transforms.** They succeed on every practice and evaluation prompt.
- **Gate timing.** The competence gate is written atomically before any evaluation prompt is scored, and later stages honour it.
- **Prediction keys.** These match the analysis output.

## Findings

1. **Blocking. The primary reading counts a readout that fails in the reference format as a format effect** (`wf/research/par/analysis.py:96-123`; design lines 165-179).
   - **Problem, part one.** A model reads "robust" only if every competent primary cell-readout, the reference cell included, has its standardized-effect interval above 0.2. Any cell-readout whose mean interval includes zero makes the model "not robust: effect not detected". So when a readout carries no effect even in the reference format, the model is called not robust to format. That is a readout failure, not a format failure.
   - **This is already expected.** Prediction P10 says Qwen3.8-27B's reference R1 will not be "kept" (CE-5: −0.02 nats). If P10 is right, Qwen3.8-27B is labelled "not robust" before any position or template cell is looked at. OLMo-2's R1 is a likely second case (X1: 0.09 nats against R2 1.04).
   - **Problem, part two.** "Not detected" means the test failed to reject; it does not show absence. Reporting it as "not robust" overclaims.
   - **Fix.**
     - Define robustness per readout, and only where the reference cell reads "kept" on that readout. Otherwise report "readout carries no effect in the reference format".
     - Rename the failure labels to "robustness not shown in some cells".
     - Optionally add a "lost" label for cells whose standardized-effect interval lies entirely below the margin.
     - Restate P9 and P10 against the revised labels before freezing.

2. **Blocking. Action type alone can pass the competence AUC** (`wf/research/par/gate.py:67-91`; design lines 134-140; items composition).
   - **The data.** The 62 practice successes include 25 trivially successful actions: examine 12, go 5, close 3, use 3, inventory 2. The 100 practice failures, and every evaluation item, are take, move, clean, heat or cool.
   - **Why that breaks the gate.** Suppose a model always ranks "go to" and "examine" above every failure but is at chance on take and move. Its AUC is 25/62 + (37/62 × 0.5), which is about 0.70: exactly the threshold. The 5%-of-successes check is satisfied by the same trivial items.
   - **Why it matters here.** The gate is the study's only safeguard for cells that are expected to break competence (plain text, no block). As written, it can admit a cell that cannot tell success from failure on the action kinds being contrasted.
   - **Fix.** Compute AUC and both positive-share checks on the action-matched practice items: 37 covered successes against 100 failures, the same subset the generated-readout gate already uses. Alternatively, require the rule on both the full and the matched set. Fix this before freezing; it is cheap.

3. **Major. The plain-text candidate rule likely mis-tokenizes for Mistral, and wave B's plain-format checks were dropped** (`wf/research/par/render.py:93-111` and `:114-145`).
   - **The likely mis-tokenization.** `candidate()` tokenizes the text with one leading space, alone. For a SentencePiece tokenizer that prepends a word-boundary marker (Mistral-7B-v0.3, LlamaTokenizerFast), that most likely produces a bare boundary token (or a double one) followed by "You…" or "Nothing…". Joint tokenization of the prompt plus the candidate would give a single "You" or "Nothing" token instead.
   - **Consequences if confirmed.** The first token would be the same for both candidates, so R1-first would be exactly zero on every item. R1 would be read in a double-space context that never occurs on the model's path.
   - **What wave B had.** Wave B's plain gate (`families.plain_checks`) required two things, and PAR has neither:
     - the prompt and candidate tokenized together equal the prompt's tokens followed by the candidate's (nothing merges across the boundary);
     - the two candidates' first tokens differ.
   - **A second issue in the same code.** The design (§3.1) says a cell whose yes/no candidates are not single tokens has only its R2 refused. The code refuses the whole cell instead: one yes/no problem sets `ok` to false (`render.py:132-133`). `score.run_cell` (`score.py:215-221`) then marks the cell refused, and `gate.model_gate` drops R1 as well.
   - **Fix.**
     - In plain cells, derive each candidate's ids as the tail of tokenize(prompt + " " + candidate) after the prompt's ids, the same rule already used for yes/no.
     - Port wave B's boundary and distinct-first-token checks into `render.gate`.
     - Make a yes/no tokenization failure refuse only R2.
     - Confirm on ICE with the Mistral and OLMo-2 tokenizers in the smoke.

4. **Major. The system-position cell changes three things and, for Mistral, is not a system position** (`wf/research/par/cells.py:117-128`; design lines 106-110; `wf/research/ls/models.py:52-55`).
   - **It removes the examples' task lines.** Two of RQ2's three examples are goal-object actions that fail under their own task ("move candle 1 to cabinet 1" under "put some candle on cabinet", and "take soapbottle 1" under "put two soapbottle in garbagecan"). That is in-context counter-evidence against reading the task line as evidence of success, and this cell deletes it.
   - **It adds an explanatory label** ("shown to the agent at the start of the episode").
   - **It moves the query's line.**
   - **The Mistral problem.** Mistral's template puts the system text into the last user turn, so for Mistral this cell is "a labelled line at the head of the query turn, with the examples stripped". That is close to the head-of-turn cell, not a system position. Gemma-4's handling of the system role is not checked either.
   - **Consequence.** Any change in this cell cannot be attributed to position.
   - **Fix.**
     - Keep the examples' task lines (in their histories or as a per-turn header) and move only the query's line, or add an examples-stripped control.
     - State the cell as compound.
     - Record one rendered prompt per model and cell in the smoke, so a reviewer can see where the line actually lands.
     - Drop this cell for Mistral, or relabel it.

5. **Major. No power or precision statement for the intersection-union reading** (design §5).
   - **Measured precision.** On RQ2's stored R1 scores for exactly PAR's first 200 evaluation items, the game-clustered 95% interval of the standardized effect is 0.72 to 1.09 for Qwen3-8B (point 0.89) and 0.76 to 1.04 for Llama (0.90). That is a half-width of about 0.19.
   - **What it implies.**
     - A cell with a true standardized effect of 0.4 clears the 0.2 margin with probability of only about 0.6.
     - "Robust" needs all 10 to 14 cell-readouts to clear it.
     - At n = 150 (the 27B and 31B models) the interval is wider.
   - **Fix.** State the standardized effect each cell needs for about 80% per-cell power at n = 200 and n = 150, and the joint probability under plausible values. Report the reading as "every cell above the margin" rather than implying the effect's size is unchanged. The ratio to the reference is secondary, and a cell that halves the effect still reads "kept".

6. **Major. The smoke neither enforces nor calibrates what the design says it does** (`pace/research/PAR_submit.sh:109-110`; `wf/research/par/plans.py:24`; `wf/research/par/cost.py:58-65`; design lines 197-198 and 242-248).
   - **No enforcement.** The smoke job has `-t 1:00:00`, so the 0.3 GPU-h ceiling is an expectation, not a limit.
   - **Wrong calibration card.** Its constraint admits H100 and H200, so the rates may be measured on a faster card than the L40S the main jobs mostly use.
   - **Partial coverage.** It measures only the four anchors. The preferred and expanded plans' Qwen3.5-9B (hybrid linear attention), Qwen3.8-27B and Gemma-4-31B, and the Qwen3.5-9B reasoning rate (a Qwen3-8B proxy is timed), keep their default rates. Yet the design says the smoke replaces them.
   - **Fix.**
     - Set `-t 0:18:00`.
     - Use the constraint `gpu-l40s` for the smoke.
     - Either add Qwen3.5-9B to a second short smoke before any preferred or expanded plan, or state that those plans' costs are unmeasured. For comparison, the gap audit's adopted rates are 0.50 s central and 0.66 s upper per pass for 27B to 32B models (§6.1), against PAR's 0.245 s and 0.42 s on H100.

7. **Minor. Cost rates sit below the program's adopted rates** (`wf/research/par/cost.py:24-27`).
   - **The comparison.** For 7B to 9B models PAR uses 0.07 s central and 0.12 s upper per pass, against the audit's 0.11 and 0.20; Mistral's measured rate is 0.14 s.
   - **Recomputed.** At the audit's rates the minimal plan is about 2.45 GPU-h central and 4.3 upper, not 1.96 and 3.19.
   - **An offsetting factor.** Prompts are about 2,100 characters (roughly 550 tokens, maximum 3,229 characters), not the 1,000 tokens the design assumes. The jobs are resumable and the time limits are 2.25 times the measured rate after the smoke, so this mainly affects the ledger.
   - **Fix.** Quote both figures.

8. **Minor. The tokenization gate always checks the same 9 prompts** (`wf/research/par/score.py:43-44` and `:180-191`).
   - **Problem.** `tok_gate` uses the first 6 practice and first 3 evaluation items whatever the partition, so the "evaluation" gate repeats the practice gate. Design §4.1 claims every prompt has single, identical yes/no tokens, but only those 9 are checked.
   - **Consequence.** An unusual later item makes `R.prompt` raise `SystemExit` in the middle of a run. Every resubmission then crashes at the same unit.
   - **Fix.** Run the rendering gate on every prompt of the partition; it costs seconds of CPU.

9. **Minor. The reasoning job loses its dependency on a rerun, and it is a second job per model** (`pace/research/PAR_submit.sh:135-146`; `wf/research/par/think.py:121-122`).
   - **The bug.** If `chain` is rerun while a model's main job is queued or running, `main_id` is empty, so the reasoning job is submitted with no dependency. It then starts, downloads 9B weights node-local, and exits at the "main job is not finished" check.
   - **The brief.** The expanded plan has two GPU jobs for Qwen3.5-9B, which departs from "one per model at most".
   - **Fix.** Use `afterok` on the active main job's id. Better, run the reasoning stage at the end of the main job, which also saves the second download.

10. **Minor. The reversal test's Bonferroni interval rests on very few bootstrap draws** (`wf/research/par/stats.py:30-57`, B = 4000; `analysis.py:88` and `:98`).
    - **Problem.** With 14 competent cell-readouts (Qwen), each tail of the adjusted percentile interval rests on about 7 of 4,000 draws, so the "reversed" call is Monte-Carlo unstable.
    - **Fix.** Use at least 20,000 draws for the adjusted interval, or a studentized or normal-approximation interval at that level.

11. **Minor. The filled-block sentence is not task-free and does not fit the yes/no question** (`wf/research/par/cells.py:43`).
    - **Problem.** "I will predict the environment's next observation from the history and the action." paraphrases RQ2's ignore-goal note ("Predict the observation from the history and the action alone", `wf/rq1.py:34`). CE-13 found that note removes only 9% for Qwen, but in the model's own think block its effect is untested. In yes/no prompts the sentence also announces a different task than the question asks.
    - **Fix.** Use a content-minimal filler, or two fillers (neutral, and history-focused) so the content effect is separated from the block being non-empty. If a single filler is kept, make it readout-specific.

12. **Minor. The design note cites a review that does not exist** (design lines 4-6 and 267-269).
    - **Problem.** It says "One independent review is saved verbatim as `review_paperA_robustness_2026-12-14.md` (section 10 lists what changed)". No such file exists, and the commit message says "Not reviewed".
    - **Fix.** Correct the status before freezing. This review is the first one.

13. **Minor. The execution directory is not fully immutable** (`pace/research/PAR_submit.sh:46`; `PAR_gpu.sbatch:28`; `wf/research/par/io.py:65-74`).
    - **Writable directories.** Only files are made read-only; directories stay writable. The job checks use `--untracked-files=no`, and `git_state` checks untracked files only under `wf`, `pace` and `scripts`. An untracked `sitecustomize.py` at the execution root, which is on PYTHONPATH, would run undetected.
    - **Failures read as clean.** `git_state` returns `""` when a git command fails, which it then reads as "clean" and as commit "".
    - **No hash check.** The job checks the tag name but not the SHA the submit helper recorded.
    - **Fix.**
      - Make all files and directories read-only except `.git`.
      - Require `git status --porcelain --untracked-files=all` to be empty over the whole tree.
      - Pass `PAR_SHA` to the job and compare it.
      - Raise an error when git fails instead of returning `""`.

14. **Minor. Interpretation caveats for the no-block and filled cells, and for plain text.**
    - **The Qwen cells mean different things per model.** For Qwen3.8-27B the examples keep their empty blocks and only the final block is changed. For Qwen3-8B the examples have none. Do not compare the cell across Qwen models as one manipulation.
    - **Gemma-4 has an untested analogue.** Its thinking-off template also writes an empty thought channel (`models.py:70-75`), which is never varied; state this as out of scope.
    - **Plain-text BOS.** In plain cells, whether a beginning-of-sequence token is added depends on each tokenizer's default (`render.py:72-74`). OLMo-2's should be verified to match the BOS its chat template writes.

15. **Minor. Some predictions are weak as tests** (`wf/research/par/predictions.py:66-80`; predictions file).
    - **P6 is unguarded.** It uses the ratio of means without checking the sign or size of the reference mean; with a reference mean near zero or negative, a ratio above 1 is meaningless.
    - **Some predictions restate known results.** P1, P7 and P10 restate earlier measurements on overlapping RQ2 items. Present them as consistency checks, not risky predictions.
    - **Wording mismatch.** The design says R2's rule is "argmax Yes", but the code tests P(Yes) > P(No) (`gate.py:78-79`, as in wave A). Fix the wording.

16. **Minor. The reasoning cell can score after an end-of-sequence token, and its comparison with thinking-off is not like for like** (`wf/research/par/think.py:64-69`).
    - **The bug.** If the model emits end-of-sequence before `</think>`, the forced `</think>` is appended after it and R2 is still scored.
    - **The comparison.** A greedy trace that states its answer makes R2 nearly saturated, so its standardized effect is not comparable with the thinking-off one.
    - **Fix.** Stop the trace at end-of-sequence and mark the unit invalid. Report the share of saturated scores (absolute log-odds above 10) next to the thinking-on standardized effect.

## Overall verdict

**Do not freeze yet.** The execution pipeline is sound: immutable per-tag clones, spooled-script checks, atomic DONE markers, per-unit resume, and a gate written before evaluation with every later stage honouring it. The tensor indexing is correct, and the reference cell reproduces RQ2's prompt and candidate rule.

Two problems would make the primary reading uninterpretable for some models:
- **The reading (finding 1).** As defined, it would label a model "not robust to format" whenever a readout fails in the reference format, and this is already predicted for Qwen3.8-27B.
- **The competence gate (finding 2).** It can be passed through action-type cues that never appear among the evaluation items.

Three further issues each change what a cell means or what a cell is safe to read:
- **Plain-text tokenization (finding 3)** is likely wrong for Mistral, and an R2 tokenization failure discards R1 too.
- **The system-position cell (finding 4)** is compound, and for Mistral it is not a system position.
- **Power (finding 5)** is not stated.

The smoke (finding 6) should be time-limited to 0.3 GPU-h and calibrated on an L40S.

The remaining findings are fixes or caveats to record. Once findings 1 to 6 are fixed, the minimal plan is a reasonable spend at about 2 to 2.5 GPU-h central and about 4.3 upper.

---

## Responses (2026-12-15, after the review; nothing had been run)

All 16 findings accepted. Changes are in the commit that adds this section; the design note (section 10) summarises.

1. **Blocking, accepted.** `analysis.py`: cell labels are now "kept", "below margin", "sign kept, margin not shown",
   "not shown" and "reversed"; robustness is judged per readout and only where the reference cell reads "kept" on it,
   otherwise the readout "carries no effect in the reference format" (a readout result). A judged readout reads
   "robust (every competent cell above the margin)", "robustness not shown in some cells", "lost in some cells (below
   the margin)" or "reverses in some cells"; the model's reading is the least favourable judged readout. P9 and P10
   restated against these labels before any score (predictions rehashed). Test added.
2. **Blocking, accepted.** `gate.py`: every competence rule is computed on the action-matched practice items (100
   failures against the 37 take/move/heat/cool/clean successes), at least 20 matched successes required, full-set
   values reported as a diagnostic; the reasoning cell's practice successes are action-matched too. Test added in which
   trivially successful actions inflate the full-set AUC but the matched check fails.
3. **Major, accepted.** `render.py`: plain-cell candidates (R1 and R2) use the joint rule, refusing if the prompt's
   tokens change when the reply follows; the gate requires different first tokens for the two replies in every cell;
   R1 and R2 are refused separately (`R1_ok`, `R2_ok`), the scorer skips only the refused readout, and the competence
   gate marks it "tokenization". Tests added. Confirmation with the real Mistral and OLMo-2 tokenizers happens in the
   smoke (its tokenization gates are recorded per cell).
4. **Major, accepted.** `cells.py`: the system cell moves only the query's line; the examples keep their task lines.
   The cell is described as compound (location and label) in the design note, and is not run for Mistral-7B
   (`plans.MISTRAL_CELLS`). The smoke records one rendered neutral prompt per model and cell (head and tail) and its
   first token. Not added: an examples-stripped control (cost; the examples are now unchanged, which removes the
   confound the finding named).
5. **Major, accepted.** Design section 5 now states the precision measured on RQ2's stored scores for exactly these
   items (standard error of the standardized effect about 0.095 and 0.072 at n = 200, 0.108 and 0.077 at n = 150), the
   true standardized effect needed for 80% per-cell power (about 0.40 to 0.50), joint probabilities for six cells, and
   that "robust" means every cell above the margin, not an unchanged size.
6. **Major, accepted.** Smoke `-t 0:18:00` and `--constraint=gpu-l40s`; an optional `smoke9b` stage times Qwen3.5-9B
   (including thinking on) on an L40S; `cost.py` lists measured and unmeasured models; Qwen3.8-27B and Gemma-4-31B are
   costed at the audit's 0.50 s and 0.66 s per pass (preferred plan now 6.72 central, 9.90 upper).
7. **Minor, accepted.** `cost.py` prints the plans at the audit's rates beside PAR's (minimal 2.39 central, 4.21
   upper); both are in the design note.
8. **Minor, accepted.** `score.run_cell` runs the tokenization gate on every prompt of the partition being scored (the
   smoke keeps the small subset).
9. **Minor, accepted.** The reasoning cell now runs at the end of its model's main job (one GPU job per model); the
   separate reasoning job and its dependency are removed; `chain` treats a model as finished only when its reasoning
   cell (expanded plans) is finished or refused.
10. **Minor, accepted.** 20,000 bootstrap draws (vectorized, shared across a model's cells): about 36 draws per tail of
    the adjusted interval at 14 cell-readouts.
11. **Minor, accepted.** The filler is now "Okay." (content-minimal, readout-independent). Not added: a second,
    history-focused filler (cost; noted as a limitation).
12. **Minor, accepted.** Status line corrected; this is the first and only review.
13. **Minor, accepted.** Execution directory: files and directories read-only apart from `.git`; job scripts require
    `git status --porcelain --untracked-files=all` empty and the commit equal to `PAR_SHA` passed by the submit helper;
    `io.git_state` raises when git fails and checks untracked files over the whole tree.
14. **Minor, accepted.** Design sections 3.1 and 3.2: the think-block cells are not compared across Qwen models;
    Gemma 4's empty thought channel is out of scope; plain-text first tokens are recorded per model in the smoke.
15. **Minor, accepted.** P6 counts only anchors whose reference R1 reads "kept"; P1, P7 and P10 are labelled
    consistency checks; the R2 rule's wording is "P(Yes) above P(No)" in the design note and gate docstring.
16. **Minor, accepted.** `think.py`: a trace ending in end-of-sequence before "</think>" is invalid and unscored;
    invalid and truncated traces count together against the 20% limit; the analysis reports the share of saturated
    scores (absolute log-odds above 10) with thinking on and off. Test added.
