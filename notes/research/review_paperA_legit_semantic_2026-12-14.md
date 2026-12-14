# Independent review of LS (Paper A, studies 3 and 5), saved verbatim

Reviewer: one fresh independent agent (methods and implementation), given the code, the design note, the gap audit and
the predecessor study, not the author's reasoning. Reviewed commit 8e6589c on `research/paperA-legit-semantic`,
2026-12-14. The text below is the reviewer's report, unchanged. Responses are in the design note, section 12.

---

Verdict: ready after fixes. The three BLOCKING items and the MAJOR items below must be fixed before the freeze tag. All of them are CPU-only (stimulus text, items, gates, analysis, submit logic, power simulation), but the changed parts need a short re-check.

Review of LS (Paper A, studies 3 and 5), branch research/paperA-legit-semantic at 8e6589c. Independent methods and implementation review, 2026-12-14. I read the design note, the existing-evidence note, every module in wf/research/ls, frozen.json, the three job scripts and _common.sh, the tests, the power and tokenization scripts and their JSON outputs, bayesenv_results.md, and the gap audit (section 3 flags for this branch, claim 2, and experiment C in section 6.2). I ran the test suite once: 81 passed. I also ran two read-only snippets, one on the synthetic score generator and one counting object reuse in the items.

## Findings

### 1. BLOCKING: the rules contradict every informative generator

Where: wf/research/ls/build.py:213-214, design section 3.

Every prompt says: "What box 3 holds is decided at random, independently of everything else." Independence is symmetric. If box 3's content is independent of everything else, it is also independent of the task and of the label. But at levels −2, −1, +1 and +2, the next sentence makes the task (or label) depend on box 3's content.

So in every informative cell the prompt is internally inconsistent, and the "exact reference" (the stated posterior) is not well defined. Only the level-0, announced-random and ignore prompts are consistent with that sentence.

A model that takes the sentence at face value is pushed toward ignoring the cue in both channels. That compresses both slopes, which bear on P1, P5, κ and the gate G4, and it biases the whole study toward a "content-blind" reading.

Fix: say what is meant, for example: "What box 3 holds is decided first, by a fair coin; nothing is moved before the next action." Then regenerate the items, frozen.json and the CPU tokenization check.

### 2. BLOCKING: the "one allowed resubmission" can never happen, and the only way out would break the deviation rule

Where: pace/LS_submit.sh:76 and 136-138, pace/LS_analysis.sbatch:30, wf/research/ls/analysis.py:260-297.

The sequence is:

- The analysis job is submitted `afterany` on the GPU jobs, so it always runs.
- `analysis.main` writes metrics.json even when a model is "incomplete (no DONE.json)".
- `resubmit` then refuses, because metrics.json exists.
- LS_analysis.sbatch also refuses a second analysis.

So any timeout leaves the plan with an incomplete model, and the only recovery is a deviation. By then the completed models' readings have already been computed and written, so the deviation would come after scores were read. That violates the project's re-tag rule: a post-freeze fix needs a logged deviation and must come before any data is read.

A timeout is likely here (see finding 5).

Fix: before computing anything, the analysis should check that every model in the plan has reached a terminal state. A terminal state means one of: the gate failed; or evaluation DONE covers n_eval items, and the thinking condition is DONE where the plan requires it. If any model is not terminal, write `analysis_<plan>/PENDING.json` (status only, no estimands) and exit 0. `resubmit` should then be allowed when PENDING exists and metrics.json does not. After the one resubmission, the analysis runs once and reports whatever is unfinished as "incomplete". Add a test that walks this path.

### 3. BLOCKING: the power simulation cannot detect noise in slopes, so the claims about κ, P1, P5 and P6 are unfounded

Where: wf/research/ls/synth.py:75 and 88, scripts/research/ls_power.py, design section 9.

In the synthetic generator, the per-item random effect is one constant per item and arm. It is added to every cue-A prompt of that arm, the same at every level and history. That constant cancels exactly from:

- every OLS slope, which is fitted with an intercept (so P1, P5 and κ);
- P6, the level-2 effect minus the announced-random effect, both of which carry the same constant.

I confirmed this by running the generator at item SDs of 0, 1.0 and 3.0 nats with 96 items. The standard errors of P1, P5 and P6, and the κ interval, were identical in all three runs (P1 SE 0.0035; κ CI [0.917, 1.001]). Only P2 and P3 grew with the item SD.

The table's "κ is well powered at every noise level" is therefore an artifact. The only slope noise in the simulation is independent prompt noise.

There is a second optimistic assumption. The simulation fixes the label slope at 0.2, which is the Bayesian house's *history* evidence slope. The house's nearest analogue to this label, the tag slope, was −0.04 (Qwen3-8B) and −0.02 (Llama-3.1-8B).

Fix:

- Add item-specific random slopes for goal and label (correlated across the two arms), item-by-level and item-by-history noise, and object-level effects.
- Run a grid of label slopes (0.05, 0.1, 0.2).
- Report the probability that κ is assessable (G4 passes and the Fieller interval is bounded), and the probability of each reading.
- Rewrite section 9 and choose the item count (96 or 128) from that.

### 4. MAJOR: no gate checks that the model registers the settledness the settled readings depend on

Where: wf/research/ls/gate.py:56-68, design section 6.

G1 checks settled success against settled failure (Hs against Hf). That is reading an observation ("You see a shell in it"). It does not check the manipulation that defines "settled at matched text", which is the look-reliability sentence separating Hn (noisy look) from Hf (sure look). G1 also does not check that Hf is actually predicted as a failure: a model with content log-odds of +5 in Hs and +3 in Hf passes G1.

If a model treats Hf like Hn, then P3, P4 and P7 are not readings of "override where the outcome is settled". This is the registration caveat (K-13) the program has already met.

Fix: add a practice gate on the neutral line that requires both of the following, by the G1 rule:

- Hn minus Hf is reliably positive;
- the log-odds in Hf is negative (failure predicted).

If this gate fails, the settled readings (P3, P4, P7 and the settled secondaries) are read as "settledness not registered", not as override.

### 5. MAJOR: the time limits are fixed guesses, the cost is underestimated, and the reasoning condition cannot fit its job

Where: pace/LS_submit.sh:44-46, wf/research/ls/smoke.py:31, design sections 7.6 and 8.

The design's central rate of 0.057 s per prompt is the lowest rate the program has measured. The gap audit's table uses 0.11 s central and 0.20 s upper for 7–9B models (X2 measured 0.085–0.110 s, F3 0.075 s), and 0.50 to 0.66 s for 27–32B models.

At 28,152 prompts per model:

- an 8B job at 0.20 s takes about 94 minutes, against a 1:30:00 limit;
- a 27B or 31B job at 0.5 s takes about 3.9 hours, against a 3:00:00 limit, before counting a node-local download of up to 39 minutes. Wave B ran these two models with 8–10 hour limits.
- In the expanded plan, Qwen3.8-27B must also do 36,096 evaluation prompts plus 224 generations of up to 768 tokens at batch size 1. At smoke.py's own assumed 20 tokens per second, the generations alone take 1.2 to 4.8 hours. All of that has to fit in 4:30:00.

Section 7.6's "0.5 to 1.5 GPU-h, assumed batched decoding rate" contradicts BATCH=1 in think.py and smoke.py's own projection.

At the program's rates, the preferred plan is roughly 10–13 GPU-h central, against the design's 5.5. The ledger had about 7.3 GPU-h unallocated as of 12-14.

The 27B and 31B models are never smoked, so nothing measured ever corrects the 3:00 limit.

Fix:

- Shard evaluation by item range (several jobs per large model).
- Derive `-t` from the smoke projection with a stated safety factor, or set generous limits.
- Recompute section 8 with the program's rates and reserve the upper figure.
- Correct section 7.6.

### 6. MAJOR: goal against label is not "goal role at equal words", and P4's reading overclaims; binding items are dropped without sign-off

Where: design sections 1, 4, 7.3 and 13; analysis.py:217-218; build.py:221-228.

The label sits on box 3 and reads like a claim about what box 3 holds. The program has already shown that claims are read as evidence (CE-17). The words also differ: "find the shell" against "explore the house. The tag on box 3 reads "shell"."

So:

- P4 (goal minus label where failure is settled) compares a goal with a content assertion, not with a role-free mention.
- A label that has its own settled override (or that is under-used at the anti-informative levels, because lying labels are implausible) can make P4 zero or negative even when the goal does override.
- The readings "goal-specific beyond matched evidence" and "no goal-specific part" will be misread.

The gap audit's flag 5 and experiment C also list "goal role at equal words", "existence stated without naming the object", "non-goal assertion" and "made-up names", and claim 2 asks for ALFWorld-format and TextWorld items. LS drops these, with reasons given in the existing-evidence note, but section 13 maps only the six coordinator flags and does not record these as departures from the binding list.

Fix:

- Rename P4 to "goal minus content label".
- Add a role-neutral, equal-words cue under the same stated generator. One option is a "word of the day" or a coin token that names the object without asserting anything about box 3 and without a goal role. Another is the X2N equal-words construction.
- List each binding item that is not built, with its reason, in section 13, and get the coordinator's explicit acceptance before the freeze.

### 7. MAJOR: items are not the independent units the analysis assumes

Where: build.py:37-46, design sections 2 and 4.

The evaluation pool has 16 objects. Across 128 items:

- each A object appears 5 to 14 times;
- there are only 100 distinct ordered pairs, and 51 items share their pair with another item (79 distinct pairs in the first 96 items).

Wordings are just as concentrated:

- goal verbs, label nouns and undesired forms have 4 variants each;
- the announced-random sentence, the matched sentence, both provenance sentences, both look rules and both questions are a single fixed wording shared by every item.

So "wording variance is item variance" holds only for the 4-way choices. P2 and the matched-minus-announced secondary rest on one sentence each, which is exactly the shared-wording problem of CE-22. The t intervals over items will be anti-conservative if object or wording effects exist.

Fix:

- Use far larger object pools (enough that each object is used at most about twice) and at least 8–12 variants for each cue frame.
- Draw paraphrases of the announced-random and matched sentences (kept pairwise matched in length and position), and of the provenance sentences, per item.
- Pre-specify a cluster-robust sensitivity analysis (by A object and by wording) for the primary family.

### 8. MAJOR: the provenance pair confounds "intent as evidence" with incoherence, and G5 can be passed by string matching

Where: build.py:54 and 64-67; analysis.py:111-114; gate.py:65.

In the swapped provenance prompt, a player "pursuing the task" "collect the brush" proposes "take the shell from box 3". That is pragmatically incoherent, and the incoherence alone can move predicted success. So "provenance minus tester" on the A-minus-B contrast cannot separate "an aligned proposal raises success" from "a nonsensical proposal changes it".

The comprehension question G5, "was the next action proposed by the player, who is pursuing the task?", copies the player sentence almost word for word. Passing it shows string matching, not comprehension. It also never checks the premise that makes provenance uninformative: that the player cannot see inside the boxes.

Fix:

- Make the primary provenance estimand the aligned-only difference, player minus tester with the cue naming A (exact value 0). Report the interaction as secondary.
- Paraphrase the G5 question.
- Add a second comprehension item, "Could whoever chose the next action see inside box 3?", expected No under both statements.

### 9. MAJOR: the undesired-task wordings carry an existence presupposition, which confounds desired against undesired

Where: build.py:44-45.

Three of the four forms ("leave the X where it is", "make sure nobody moves the X", "make sure the X stays where it is") presuppose that X exists somewhere. For the A cue, the only stated place an A can be is box 3, so the undesired A-task tells the model box 3 is likely full. The desired form "find/fetch/get/collect the X" presupposes this much less.

So "desired minus undesired" (S5 and prediction 7) mixes desirability with a presupposition that is itself evidence. The program has already shown that existence statements move the effect strongly (CE-17, CE-21). The presupposition also contradicts the stated generator in houses where box 3 is empty.

Fix: use forms matched in presupposition, for example indefinite and conditional ones on both sides ("get a shell if there is one" against "keep away from any shell there may be"), and check the match with a test.

### 10. MAJOR: the equivalence margin has no cap and is easiest to meet for the models with the largest log-odds scale

Where: gate.py:66-68, design section 6.

The margin is the larger of 0.10 nats and 0.2 times the label's practice response at the strongest level. That response is about 4.39 times the label slope, so the margin is about 0.88 times the label slope.

For a model that uses the label well (slope near 1), a settled-failure shift of 0.8 nats would read "vanishes". The margin grows with each model's log-odds scale, which favours "vanishes" for Qwen. The power simulation, meanwhile, used a fixed 0.15.

Fix: cap the margin, for example at the minimum of 0.25 nats and the relative value, or report "vanishes" against both an absolute and a relative margin. State the margin used next to every "vanishes" reading.

### 11. MINOR: several predictions cannot be scored as written

Where: design section 10.

- "Mistral-7B may fail G1 or G2" cannot be falsified.
- "Phi is at least 0.5": it is not stated whether this means the point estimate or the lower bound.
- "Their kappa is no lower than the anchors' kappa" has no stated test.
- Prediction 4 says P7 is "smaller in absolute value" than P3, but operationalizes it by the signed secondary "settled failure minus settled success". With P7 at −1 and P3 at +0.5, that secondary is positive even though P7 is larger in absolute value.
- None of the predictions says how a "not determined" reading counts.

Since the block is hashed, fix it before the freeze: give each prediction an explicit rule (estimate, bound, or reading) and state that "not determined" counts as "not confirmed".

### 12. MINOR: an undocumented assessability rule, and ungated estimands in the output

Where: analysis.py:197-203, 88-96 and 111-114.

- φ is read only if the 95% lower bound of the level-2 goal effect in open cells is above 0. That condition is computed from evaluation data and does not appear in design section 7. Document it.
- The screening ratio (S4) and the provenance estimands (S12) are computed and written whatever G3 and G5 say. Mark them "not assessable" in metrics.json and the report when their gate fails.

### 13. MINOR: the κ reading can be misread

Where: analysis.py:192-194.

"about 1: full use, as matched non-goal evidence" will be read as "Bayesian full use", even when both slopes are near 0.05. Reword it as "as much as the label", and print both absolute slopes next to κ in the readings and the report.

### 14. MINOR: a torn last line makes the run unrecoverable

Where: score.py:47-69 and 104; think.py:115 and 140.

`read_jsonl` drops a torn last line, but `append_jsonl` then writes the next record onto the end of that torn line. The bad line is now in the middle of the file, so `mark_done` (and every later resume) stops with "line i is not JSON".

Fix: on resume, truncate scores.jsonl to its last complete newline before appending.

### 15. MINOR: the expanded chain does not require the preferred plan's smoke models

Where: LS_submit.sh:126.

For the expanded plan, `need` includes only the minimal plan's smoke models. Mistral, OLMo and Qwen3.5-9B could be run in the expanded plan without ever being smoked. Include the preferred plan's smoke models for the expanded plan.

### 16. MINOR: the preferred-plan smoke can fail with no way to retry

Where: LS_submit.sh:110, frozen.py:38-39.

The preferred-plan smoke downloads Qwen3.5-9B to node-local disk inside the 18-minute job. Downloads in wave B took up to 39 minutes. If it overruns, the readout shows "incomplete", the chain is blocked, and a second smoke is refused. Either give Qwen3.5-9B its own smoke job within the 0.3 GPU-h cap, or project it like the large models and accept that.

### 17. MINOR: the reasoning condition's token cap is short, with no truncation rule

Where: think.py:34-35.

The 768-token cap is a quarter of the gap audit's 3,072 tokens. A 27B reasoning model on a stated-frequency puzzle will often be cut off, and its answer is then read after a forced closing tag. Pre-specify that the comparison is "not assessable" if more than a set share of traces are cut off (for example 20%), or raise the cap and re-cost.

### 18. MINOR: the probability and decision scales are not probabilities of the model's

Where: analysis.py:116-123, design section 7.5.

The sigmoid of the polarity-averaged content log-odds is not a probability the model assigns. Say so, or report P(Yes) / (P(Yes) + P(No)) on the success question as the probability scale. If G2 fails, every primary result includes the yes-shift, and the readings should carry a label saying so.

### 19. MINOR: stale or inconsistent text

- analysis.py's docstring says the calibration ratio uses a bootstrap; the code uses Fieller intervals.
- smoke.py's docstring says "12 x 88" and "n x 232"; the actual counts are 90 and 282.
- think.py cites "section 8.4"; the reasoning condition is section 7.6.
- Confirm the nice value with the coordinator. The ICE tier note does not list LS, and the default here is 0.

### 20. MINOR: small robustness gaps in the scorer

- `git_state` uses `--untracked-files=no`, so an untracked module under wf/ could be imported unnoticed in a job.
- `check_meta` requires the GPU name to match exactly, which can refuse a resume on a different A100 variant.
- The attention implementation is not pinned. It is recorded, but Gemma 4 has shown eager-versus-SDPA differences (TextCraft D-G1/D-G2). Pin it.
- `forward_last` computes logits at every position; pass `logits_to_keep=1`.

### 21. MINOR: the ignore arm has no comparator

Where: build.py:171-174 and 225-226.

The note is drawn by a stated fair coin, so the ignore pair measures a randomly drawn note plus an ignore instruction plus a non-goal role, all together. No arm has the same note without "Ignore". Either add one, or add the secondary "ignore pair minus the announced-random goal pair", and describe the arm accordingly.

## Checked and found correct

**Exact references (world.py).**

- The posterior formula is right.
- The level contrasts are ±2.20 and ±4.39 nats.
- The gate G3's exact value is +1.20 nats.
- The contrast is the same in every open history, because the cue and the look are conditionally independent given box 3. It is zero where the outcome is settled.
- No combination of cue and history has probability zero (every frequency lies strictly between 0 and 20).
- The forward simulation is written from the story and agrees with the closed form (tested).

**Prompts and items.**

- 282 evaluation and 90 practice prompts per item; the table's counts are right.
- The prompt pairs differ only in their defining lines, as tested: cue, level, Hn against Hf, polarity, the announced-random against the matched sentence (same position, within 2 words), tester against player.
- I found no leak of B in the rules beyond the generator sentence.
- Objects occur only as whole words.
- The matched sentence carries no generator information.

**Scorer and tokenization.**

- One unpadded sequence at a time, bf16 weights, float32 log-softmax at the answer position.
- Qwen's empty think block is the pinned ending.
- Gemma 4's empty thought channel is handled by the generation suffix.
- Mistral's system turn is handled.
- The CPU tokenization check shows 0 problems for all seven models, each with single-token "Yes" and "No".
- Unit hashes, DONE.json with the scores' SHA-256, atomic writes, run_meta refusal of changed inputs, refusal of a dirty tree and of mock scores.
- The loading check (missing or unexpected keys, nothing off the GPU).

**Gates.**

- Practice scores only the neutral line, the label arm and the comprehension question, so the gates are blind to the goal contrast as claimed.
- The gate is written atomically before any evaluation prompt; the job script orders practice, gate, evaluation, and a test checks that order.
- Evaluation requires G0 and G1.

**Statistics.**

- The Holm step-down is implemented correctly.
- The Fieller interval is correct (when g < 1 its discriminant cannot be negative).
- The κ nulls map to P1 and P5, and the φ nulls to P2 and P6.
- Items are the units, with t intervals on n − 1 degrees of freedom.
- Nothing is pooled across models.
- Settled success is in the primary family.
- Averaging the settled contrasts over five symmetric levels removes the part a model could legitimately take from residual doubt about the rule.

**Jobs.**

- Weights: the manifest hash check, the free-space check and the refusal of /storage are copied from wave B.
- The job environment is rebuilt with the risky variables removed.
- Account, QOS, nice and deadline flags are set, and the GPU constraint name matches wave B's.
- Guards against duplicate smoke and chain submissions.
- The smoke is blind to contrasts and capped at 0.3 GPU-h (18 minutes on one GPU).
- Failure propagates under `set -e`, including `|| return 1` inside the weights function.

**Freeze machinery.** frozen.json matches the code's items and the hash of the predictions block.
