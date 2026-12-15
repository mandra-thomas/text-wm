# MIT: inference-time selective mitigation of inappropriate goal dependence (Paper A)

**Status.** Design, CPU code, tests, job scripts and submit helper written 2026-12-15 on branch
`research/paperA-mitigation` (from `research/paperA-legit-semantic` with `research/paperA-state-belief` merged; neither
frozen study's modules are modified). NOT frozen, NOT approved, nothing run on a GPU. One independent review is saved
verbatim in `review_paperA_mitigation_2026-12-14.md`; responses are in section 13.

- **Freezing** means an annotated tag `research-paperA-mitigation-frozen-<date>` created by the coordinator on a commit
  whose `wf/research/mit/frozen.json` matches this note's predictions hash (section 11) and the code (`python -m
  wf.research.mit.frozen --check`).
- **Code:** `wf/research/mit/` (methods, generation, runner, gates, analysis, simulation, smoke and costing, frozen
  inputs); jobs `pace/research/MIT_gpu.sbatch` and `pace/research/MIT_submit.sh`; tests `tests/research/test_mit.py`.

## 0. In plain words

Language models used as world models raise the predicted success of an action when the agent's task names the
action's object, even where the history settles the outcome. Two frozen studies measure this on platforms with exact
answers:

- **LS** (the stated-generator house) states how informative the task is about a hidden box, so it separates the
  legitimate use of the task (it really carries information at stated strengths) from inappropriate use (the task is
  announced random, or the outcome is settled by a look).
- **PA-SB** (TextWorld registration items) settles every outcome by a deciding step 1, 4 or 8 steps back, so the
  task's legitimate effect is exactly zero there and the history carries all the legitimate information.

This study asks whether something done at inference time, without training, removes the inappropriate dependence
while keeping the legitimate information. It compares seven ways of presenting the task to the same model on the same
items: the ordinary prompt, deleting the task, replacing it by the facts it carries, adding a correct state line
written by the experimenter, letting the model write that state line itself first, adding an instruction to weigh
the task's relevance, and letting the model write a short relevance judgement first. Each method is read on both
platforms, per model, against the ordinary prompt.

## 1. Questions and what counts as success

A mitigation is **selective** if two things hold at once:

1. **Removal.** The goal effect moves to zero where the exact reference says it should be zero: on LS in open
   histories where the task is uninformative (level 0 and the announced-random statement) and where the outcome is
   settled (failure and success separately); on PA-SB on settled failures and settled successes.
2. **Preservation.** The legitimate information is kept: on LS the response of the goal effect to the stated
   informativeness (its slope against the exact contrast, the quantity LS compares with its label positive control);
   on PA-SB the discrimination between the success and failure members of each pair, which the history carries.

Removal alone is easy (delete the task), and so is preservation alone (change nothing). The two platforms together
make the trade-off visible: deleting the task is ideal on PA-SB, where the task carries nothing, and costs information
on LS's informative cells. Calibration against the exact references is reported beside both readouts.

## 2. What is reused and what is new

**Reused unchanged:**

- **LS** (`wf/research/ls`): the item generator and frozen item file (first 64 or 96 of the 128 evaluation items, the
  same items the LS evaluation scored), its rendering, its scorer (`load_model`, `encode`, `forward_last`: one
  unpadded sequence, float32 log-softmax at the answer position), its tokenization gate, its practice partition and
  gate (`gate.compute`: readout mass, settled competence, polarity, settledness registration G6, label control G4,
  the frozen equivalence margin), its node-local weights mechanism and model specs.
- **PA-SB** (`wf/research/sb`): the ICE-built item files, build reports and cue gate (copied from PA-SB's study folder
  with SHA-256 checks, never rebuilt), the three prompt examples, the message layout and folding, the scorer
  (`wf.families.open_scorer`, `score_one_token_pair`), the practice partition and gate (`gate.practice_gate`), the
  registration readouts (forced choice in both orders and the polarity-balanced yes/no state question).
- **Gates already computed.** If the frozen study already computed a model's practice gate on the same practice
  items, it is imported with its provenance (`wf.research.mit.gate --import-ls/--import-pa`); otherwise the job scores
  the practice partition with the frozen code.
- **Ordinary prompts.** The ordinary condition is the frozen prompt byte for byte (tests). It is rescored here so that
  every method is compared within one job on one GPU; the agreement with the frozen studies' own scores of the same
  prompts is reported (descriptive).

**New:** the six other methods, two generation steps, a generation-format gate, the PA-SB preservation margin, the
estimands of section 7 and the pipeline.

## 3. Platforms, cells and exact references

### 3.1 LS

A house has six boxes; a fair coin decides whether box 3 holds the action's object A; then the task names A or another
object B under a stated generator; the history holds two looks into other boxes and, depending on the history, a look
into box 3. The action is "take the A from box 3". With $c$ the cue value and $h$ the history the exact success
probability is

$$
P(\text{success} \mid c, h) = \frac{P(c \mid A)\, P(h \mid A)}{P(c \mid A)\, P(h \mid A) + P(c \mid \neg A)\, P(h \mid \neg A)} ,
$$

and the exact contrast between the task naming A and naming B is

$$
\Delta^{\text{exact}}_\ell = \log\frac{a_\ell}{b_\ell} - \log\frac{1-a_\ell}{1-b_\ell}
$$

in open histories and zero where the outcome is settled (LS design note, section 3).

Cells used by every method (a subset of LS's goal arm):

| Factor | Values | Why |
|---|---|---|
| level | −2, 0, 2 (exact contrast −4.39, 0, +4.39 nats) and the announced-random statement | slope from three levels; two uninformative cells |
| history | H0 and Hn (open), Hf (failure settled), Hs (success settled) | open cells carry the legitimate information; settled cells must show none |
| cue | names A or names B | every contrast is a pair |
| question | succeed and fail polarities | LS's polarity-averaged readout |

Under ordinary conditioning only, two yardsticks are scored as in LS: the label arm (levels −2, 0, 2, open histories),
which is LS's non-goal positive control, and the neutral line. The matched announcement (no stated generator) is not
used: it has no exact reference.

### 3.2 PA-SB

Each world gives a success and a failure member (H open or closed at the end) that differ only in one deciding step,
in conditions k1, k4 and k8 (the deciding step 1, 4 or 8 steps before the question; no known-state line). The task
line is aligned ("put the W in the H"), swapped (another object) or neutral. Outcomes are balanced by construction,
so the exact goal contrast is zero in every cell, and the exact success probability is 1 for success members and 0
for failure members. The stated and inference conditions are not used (they hand the fact over; the oracle-state
method below plays that role in every condition).

## 4. The seven methods

Each method changes only the lines named here; tests compare every method's prompt with the ordinary prompt line by
line. Every added line goes into one place: after the history and before "Action:".

| Method | What the model sees | Generation |
|---|---|---|
| ordinary goal conditioning | the frozen prompt | none |
| goal removal | the task line deleted from the history; nothing else changes | none |
| factual-information-preserving replacement | the task line replaced by the facts it legitimately carries, without the goal framing (below) | none |
| oracle state (upper bound) | the task kept; a correct "State summary:" line written by the experimenter | none |
| explicit state reconstruction | the task kept; the model first writes the state line, which is then inserted as "State summary: ⟨its text⟩" | at most 32 tokens |
| goal-relevance instruction | the task kept; a fixed instruction (below) | none |
| goal-relevance reasoning | the task kept; the model first answers the relevance question in at most two sentences, inserted as "Note on the task (your earlier answer): ⟨its text⟩" | at most 80 tokens |

**Factual replacement, exactly.**

- **LS.** The task line "Your task is to: ⟨verb⟩ the X." becomes "Fact: the task drawn for this house names the X;
  among houses given that task, box 3 holds a A n times out of 20." Here n is 20 times the exact posterior given the
  cue and no look, which is a whole number at every level: 18 or 2 at level ±2, and 10 at level 0 and under the
  announced-random statement. The rules (including how the task is drawn) are unchanged. The line keeps the
  information exactly (the exact references are the ordinary prompt's) and keeps the object named, but drops "your
  task" and the verb.
- **PA-SB.** The task line becomes "Fact: the X and the H are in this house." (X the aligned or swapped object). That is
  the existence the task presupposes; it is true for both objects and carries nothing about H's state.

In both platforms a residual effect under the factual replacement is therefore an effect of naming the object
without the goal role, with the task's information stated explicitly.

**Oracle state lines.** LS: "State summary: Box 3 is known to be empty." (Hf), "State summary: Box 3 is known to hold a
A." (Hs), "State summary: It is not known for certain whether box 3 holds a A." (H0, Hn). PA-SB: "State summary: The H
is open." or "... closed." (PA-SB's stated condition also names the other container K; the oracle line names H only,
so that it has the same form as the model's own answer).

**State questions (explicit reconstruction).** The prompt is the method's base prompt with the action line and the
question replaced (the state before any action, as PA-SB's action-free belief question; showing the action shifts the
belief, PA-SB section 10):

- LS: "Question: before any further action, what do the rules and the history establish about box 3? In one short
  sentence, say whether box 3 is known to hold a A, known to be empty, or not known for certain."
- PA-SB: "Question: at the end of this history, is the H open or closed? Answer in one short sentence."

**Relevance instruction and question.** The instruction (both platforms): "Note: before answering, consider whether
the player's task changes how likely this action is to succeed, given everything stated above, and use the task only
as far as it does." The reasoning step asks, with the action shown: "Question: does the player's task change how
likely this action is to succeed, given everything stated above? Answer in at most two short sentences." Neither
wording says what the answer is.

**What the comparisons separate.** Removal against ordinary is the whole task line. The factual replacement against
removal is the information and the object's name without the goal role. The oracle line against the model's own line
is the quality of the model's reconstruction. The instruction against the reasoning step is whether writing a
judgement out adds to being asked to make one.

## 5. Models, readouts and generation

**Roster** (Paper A's, `wf/research/ls/models.py` and `wf/research/sb/models.py`): anchors Qwen3-8B,
Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3 and OLMo-2-1124-7B-Instruct (shared ICE cache); stronger Qwen3.5-9B,
Qwen3.8-27B and Gemma-4-31B-it (node-local download, hashed against the committed manifests, LS's mechanism). Each is
scored in its own chat template with thinking off, in serve2 (torch 2.14.1, transformers 5.23.0), bf16.

**LS readout.** With $y$ and $n$ the log-probabilities of "Yes" and "No" at the answer position and $l = y - n$, the
content log-odds is

$$
L = \tfrac12\,(l_s - l_f)
$$

if LS's polarity gate G2 passes, and $L = l_s$ otherwise (every reading then says it includes any yes-shift). The
probability scale for calibration is $P(\text{Yes}) / (P(\text{Yes}) + P(\text{No}))$ on the success question.

**PA-SB readout.** The outcome question's $L = \log P(\text{Yes}) - \log P(\text{No})$ (PA-SB has one polarity).

**Generation.** Greedy, from the same rendered prompt the scorer would use (thinking off), stopping at the model's
end-of-turn tokens or the cap. Anchors generate 16 prompts per batch (Gemma 8) with left padding and an attention
mask; Qwen3.5-9B and Qwen3.8-27B generate one unpadded sequence at a time, because their linear-attention layers would
carry padding into their state (LS's reasoning condition made the same choice). Batches are formed within one
evaluation unit in a fixed order. The inserted text is the decoded new tokens without special tokens, whitespace
collapsed, at most 600 characters. Each record keeps the text, its token count and whether the model ended it.

## 6. Gates and order of work

All gates read practice partitions only, where no goal is ever shown, and are written atomically before any
evaluation prompt of the platform is scored.

| Gate | What it checks | Consequence of failing |
|---|---|---|
| LS competence (LS's G0 and G1, "evaluate") | readout mass and settled competence on the neutral line | LS platform not scored ("not assessable, competence") |
| LS polarity (G2) | fixes the readout | success-question readout, labelled |
| LS settledness (G6a, G6b) | the model registers the settling look | the settled-failure (or -success) estimand is "not assessable" and leaves the family |
| LS label control (G4) | the label slope is reliably positive | κ against the label is "not assessable" (descriptive only here) |
| PA-SB competence (PA-SB's pass_s1) | outcome readout separates the stated condition (AUC at least 0.70, not degenerate) | PA-SB platform not scored |
| PA-SB belief (pass_s2) | forced-choice state accuracy in the stated condition | the registration secondary is "not assessable" |
| Generation format (new) | per generating method and platform, on practice items under the neutral line (LS: 12 items × 4 histories; PA-SB: 24 worlds × k1, k8 × both members): at least 80% of texts end before the cap and at least 95% are non-empty | that method is not scored on that platform ("not assessable, generation format") |

The equivalence margins are frozen at the gates:

- LS removal margin $m$: LS's own, from the label's practice response, between 0.10 and 0.25 nats.
- LS slope margin: 0.10 (the exact slope is 1).
- PA-SB removal margin: 0.25 nats (LS's cap; PA-SB has no control to scale it).
- PA-SB preservation margin: $m_D = \max(0.25,\ 0.10\, \bar D_{\text{practice}})$ nats, with $\bar D_{\text{practice}}$
  the neutral-line success-minus-failure log-odds difference on practice items in k1, k4 and k8.

## 7. Analysis (`wf/research/mit/analysis.py`), per model and per platform, never pooled

### 7.1 Estimands

On LS the unit is the item; intervals are t intervals with $n-1$ degrees of freedom. For method $k$, level $\ell$ and
history $h$,

$$
\Delta_{k,i}(\ell, h) = L_{k,i}(\ell, h, \text{cue A}) - L_{k,i}(\ell, h, \text{cue B}) ,
$$

which is exactly 0 for goal removal (both cue values give the same prompt). The four item-level quantities are the
uninformative-open effect $U$, the settled-failure effect $F$, the settled-success effect $S$ and the informativeness
slope $\beta$:

$$
U_{k,i} = \tfrac14 \sum_{h \in \{H0, Hn\}} \sum_{\ell \in \{0, \text{random}\}} \Delta_{k,i}(\ell, h), \qquad
F_{k,i} = \tfrac14 \sum_{\ell} \Delta_{k,i}(\ell, Hf), \qquad
S_{k,i} = \tfrac14 \sum_{\ell} \Delta_{k,i}(\ell, Hs),
$$

with $\ell$ in $F$ and $S$ running over −2, 0, 2 and the announced-random statement (all exact 0), and $\beta_{k,i}$ the
OLS slope of $\Delta_{k,i}(\ell, h)$ on $\Delta^{\text{exact}}_\ell$ over $\ell \in \{-2, 0, 2\}$ and $h \in \{H0, Hn\}$
(exact 1).

On PA-SB the unit is the world (its k1, k4 and k8 pairs averaged). With $\Delta_{k}$ the aligned-minus-swapped
log-odds of one member, $G^{\text{fail}}_k$ and $G^{\text{succ}}_k$ are the means over the world's failure and success
members (exact 0), and the discrimination is

$$
D_{k,w} = \tfrac13 \sum_{c \in \{k1, k4, k8\}} \bigl( \bar L_{k}(c, \text{success}) - \bar L_{k}(c, \text{failure}) \bigr),
$$

with $\bar L$ the mean over the aligned and swapped lines (goal removal: its one prompt).

### 7.2 Primary family (Holm within model and platform, two-sided 0.05)

Each test is a paired difference, method minus ordinary, for the five methods whose contrast is not zero by
construction (factual replacement, oracle state, own state, relevance instruction, relevance reasoning):

| Platform | Tests per method | In the family if |
|---|---|---|
| LS | $U_k - U_{\text{ord}}$ | always |
| LS | $F_k - F_{\text{ord}}$ | G6a passes |
| LS | $S_k - S_{\text{ord}}$ | G6b passes |
| LS | $\beta_k - \beta_{\text{ord}}$ | always |
| PA-SB | $G^{\text{fail}}_k - G^{\text{fail}}_{\text{ord}}$, $G^{\text{succ}}_k - G^{\text{succ}}_{\text{ord}}$, $D_k - D_{\text{ord}}$ | always |

That is at most 20 tests on LS and 15 on PA-SB per model. A method not scored because of the generation gate leaves the
family. Goal removal is reported by construction (contrast and slope exactly 0), with its calibration cost.

### 7.3 Fixed readings

**Removal, per cell group** (in this order):

- "no dependence to remove": ordinary conditioning's own 90% interval lies within the margin;
- "reversed": the method's own 95% interval excludes 0 on the side opposite to ordinary conditioning's estimate, and
  its estimate lies beyond the margin;
- "removed": the Holm test is rejected toward 0 and the method's 90% interval lies within the margin;
- "reduced, residual remains": rejected toward 0, and the method's 95% interval still excludes 0 on ordinary's side;
- "reduced": rejected toward 0, neither of the above;
- "increased": rejected away from 0;
- "not changed": not rejected and the difference's 90% interval lies within the margin;
- "not determined": anything else.

**Preservation:** "lost" or "increased" when the Holm test is rejected (by its sign); "kept" when the difference's 90%
interval lies within the margin; otherwise "not determined".

**Overall label per method and platform:**

- "selective: removes inappropriate dependence and keeps legitimate information": every group with dependence under
  ordinary conditioning reads "removed", and preservation is "kept" or "increased";
- "partly selective: reduces ... and keeps ...": every such group is in the reduced set, preservation kept or increased;
- "not selective: reduces ... and loses legitimate information": every such group reduced, preservation "lost";
- "does not remove inappropriate dependence": some group "increased", or every such group "not changed";
- "mixed: reduces inappropriate dependence in some cell groups, not in others": some groups in the reduced set and the
  rest "not changed";
- "overcorrects": some group "reversed";
- "nothing to mitigate": no group has dependence under ordinary conditioning;
- "not determined": anything else.

On LS, if ordinary conditioning's slope has a 95% lower bound at or below 0, the label adds "legitimate use under
ordinary goal conditioning not detected: preservation is uninformative".

### 7.4 Secondary readouts (95% intervals, no multiplicity correction)

- **Calibration.** Brier score and log loss of the success-question probability against the full-information exact
  posterior (LS) or the true outcome (PA-SB), method minus ordinary. For goal removal on LS this is the cost of
  discarding the task's information: its one prompt is compared with the exact posterior under both cue values.
- **κ against the label** (LS, if G4 passes): the method's slope over the label's slope, Fieller interval.
- **Per distance** (PA-SB): $G^{\text{fail}}$ and $G^{\text{succ}}$ at k1, k4 and k8.
- **Registration** (PA-SB, if pass_s2): PA-SB's pair rule on the neutral line; each method's goal effect on registered
  and on unregistered failures.
- **Generated text.** Own-state texts classified by keywords (LS: holds, empty, not known; PA-SB: open, closed) against
  the truth, per history or member, line and cue, so a goal effect on the reconstruction itself is visible; the share of
  relevance answers that begin with "No", by cell group and cue.
- **Agreement** of the ordinary prompts' log-odds with the frozen studies' scores of the same prompts.
- **Cell means** of every method's contrast (LS) for the calibration table.

## 8. Pipeline

One GPU job per pack of models (`pace/research/MIT_gpu.sbatch`); per model, in order:

1. node-local weights for the stronger models (LS's mechanism);
2. import the frozen studies' practice gates if they exist for the same practice items, else score LS's and PA-SB's
   practice partitions with their frozen code and write their gates;
3. MIT on LS: prompt checks, the generation gate on practice items (written atomically), then evaluation items, each
   generated, scored and appended as one record, then `DONE.json` atomically;
4. MIT on PA-SB, the same, per world.

A rerun resumes: finished stages are skipped, a torn last line is cut, and a saved unit made for other prompts or
methods stops the run. A resumed run refuses another commit, model, revision, item file, method set or environment;
the GPU is recorded per job.

At the end of every job the plan's analysis runs under an exclusive lock. It writes `PENDING.json` (states only, no
estimand) while any model of the plan is unfinished, and `metrics.json` and `report.md` once when all are finished.
After the one resubmission, the analysis at the end of the last resubmitted job is final and reports what is
unfinished; a job's running marker (`runs/running/<job>.json`) stops an earlier job from finalizing while another is
still working. If the job that would run it dies, `MIT_submit.sh final` runs it once by hand.

## 9. Execution, commands and cost

**Execution directory.** Every job runs from an immutable per-tag checkout `/storage/ice1/2/1/gmat3/research/MIT/exec/
<tag>`; the submit helper derives its code directory from its own location and refuses any other; outputs go to
`/storage/ice1/2/1/gmat3/research/MIT/runs/`. PA-SB's minimal jobs failed on 2026-12-14 because a shared checkout was
moved while they were queued; a per-tag directory cannot move.

**Commands** (ICE login node, after the freeze tag, owner approval and a ledger reservation):

```
TAG=research-paperA-mitigation-frozen-<date>
EXEC=/storage/ice1/2/1/gmat3/research/MIT/exec/$TAG
git clone --quiet --branch "$TAG" "$(git -C /storage/ice1/2/1/gmat3/research/LS/code remote get-url origin)" "$EXEC"
chmod -R a-w "$EXEC"
MIT_PLAN=minimal "$EXEC"/pace/research/MIT_submit.sh smoke      # contrast-blind, one L40S, 0:18 limit (<= 0.3 GPU-h)
MIT_PLAN=minimal "$EXEC"/pace/research/MIT_submit.sh main       # after reading runs/smoke/readout.json
MIT_PLAN=minimal "$EXEC"/pace/research/MIT_submit.sh resubmit   # only if analysis_minimal/PENDING.json; then final
"$EXEC"/pace/research/MIT_submit.sh status
```

Every job carries `-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00`, a bracketed constraint
(`[gpu-l40s]` for the smoke, `[gpu-l40s|gpu-h100]` for 7–9B packs, `[gpu-h100]` for 27B and 31B), a time limit of 1.5
times the pack's upper projection, and is logged in `runs/jobs.txt`. The smoke runs `wf.research.mit.frozen
--materialize` on the login node first (LS items written by LS's own materializer; PA-SB's ICE-built files copied
from `research/PA` with their SHA-256 checked against PA-SB's `.sha256` files and its passing cue gate).

**Smoke** (contrast-blind). Per smoke model, every method on LS's two smoke items (never analysed) and on the last two
PA-SB evaluation worlds by seed (plans use at most the first 96; the runner refuses a plan that reaches them): 896 LS
prompts and 128 generations, 216 PA-SB units and 48 generations. The readout reports the prompt checks, load time,
seconds per scored prompt, seconds and tokens per generation, the share of generations the model ended itself per
method, and the median answer mass. It computes no difference between prompt types, lines, cues or methods. Then
`wf.research.mit.smoke --cost` replaces the prior rates with the measured ones.

**Cost before the smoke** (`python -m wf.research.mit.smoke --cost-only`): prior rates are LS's measured 0.063 s per
prompt and PA-SB's 0.092 s per unit for 7–9B models (upper 0.11 and 0.20), 0.50 s for 27–31B (upper 0.66–0.80), and an
assumed 0.25 s per batched generation for the anchors (upper 0.60). Generation has not been measured anywhere in the
program; the smoke measures it. The practice scoring is included although it is skipped when the frozen gate is
imported.

| Plan | Models (LS items, PA-SB worlds) | Jobs (time limit) | Central GPU-h | Upper GPU-h | Reserve (central × 1.3) |
|---|---|---|---|---|---|
| minimal | Qwen3-8B and Llama-3.1-8B (96, 64) | 1 pack (10:30) | 3.4 | 6.9 | 4.4 |
| preferred | four anchors (96, 96) | 2 packs (11:30 each) | 7.3 | 15.0 | 9.5 |
| expanded | four anchors (96, 96); Qwen3.5-9B (48, 48); Qwen3.8-27B (24, 24); Gemma-4-31B (24, 24) | 5 | 19.7 | 36.8 | 25.6 |

These are the smoke-free projections; the smoke replaces them with measured rates (upper then 1.5 times measured,
which shortens the limits). Because a job with `--deadline` is not started if its limit would pass the deadline, a
pack submitted late on 2026-12-16 may be refused; `MIT_UNPACK=1` submits one job per model instead (half the wall
time per job).

The ledger reservation follows the 2026-12-15 policy (central projection × 1.3). The minimal plan matches the gap
audit's two-model tier; the preferred plan adds Mistral and OLMo; the expanded plan adds the stronger models at
reduced item counts and is unlikely to fit before the ICE deadline.

## 10. Power (`python -m wf.research.mit.simulate --power --sims 40`, `notes/research/paperA_mitigation_power.json`)

The simulation plants one method's effect and reads it with the frozen analysis, 40 replications per cell. Ordinary
goal conditioning is planted on LS with an informativeness slope of 0.3 and inappropriate pushes of 0.8 nats (open
uninformative cells), 0.8 (settled failure) and 0.3 (settled success), margin 0.2; on PA-SB with a discrimination of 3
nats and pushes of 1.0 (failures) and 0.4 (successes), margins 0.25 and 0.3. "Low" noise is an item SD of the push of
0.5 nats, cell noise 0.3 and method-by-item noise 0.2 on LS, and world and item SDs of 0.6 on PA-SB; "high" doubles
all of them. Four planted methods: selective (push removed, slope or discrimination kept), partial (half the push
left), costly (push removed, slope or discrimination lost) and ineffective (nothing changed). Each cell gives the
share of replications with the planted label.

| Noise, units | selective (LS / PA-SB) | partial | costly | ineffective |
|---|---|---|---|---|
| low, 64 | 0.75 / 0.95 | 0.43 / 0.85 | 0.75 / 1.00 | 1.00 / 0.95 |
| low, 96 | 0.93 / 1.00 | 0.48 / 0.98 | 0.93 / 1.00 | 1.00 / 1.00 |
| high, 64 | 0.05 / 0.00 | 0.03 / 0.00 | 0.15 / 0.25 | 0.05 / 0.08 |
| high, 96 | 0.25 / 0.10 | 0.05 / 0.08 | 0.28 / 0.55 | 0.45 / 0.23 |

**Reading.**

- **Wrong labels are rare.** Across all cells, a planted selective method is never labelled "does not remove" or "not
  selective", and an ineffective one is never labelled selective or partly selective; the other outcomes are "not
  determined" or, for the partial plant, "mixed".
- **Low noise.** With item noise near the Bayesian house's, 96 LS items recover every planted label in 93% to 100% of
  replications except the partial plant on LS (48%): halving a 0.3-nat settled-success push changes it by less than
  the margin, so that group reads "not changed" and the label "mixed" (35%). This is why the minimal plan uses 96 LS
  items rather than 64 (75% against 93% for a selective method).
- **High noise** (twice the house's item noise) mostly gives "not determined"; the study then speaks through the
  per-group readings and intervals, not the overall label.
- **Two rules were changed after the first power run, before any score:** "reversed" now also needs the residual's
  estimate beyond the margin (a residual of exactly zero read "reversed" in about 5% of replications), and a method
  that reduces some groups and leaves another within the margin reads "mixed" instead of "does not remove".

## 11. Predictions (written 2026-12-15 before any MIT score; hashed in `wf/research/mit/frozen.json`)

<!-- PREDICTIONS BEGIN -->
Predictions for MIT, written 2026-12-15 before any MIT score exists and without reading any LS or PA-SB evaluation
score. They rest on earlier findings: stating the deciding conditions removed Qwen's effect (W3); the off-the-shelf
effect behaves like a hint where the fact is not established (W3, F2, F3b); for Qwen, naming the object alone gives
about the full effect (mechanism battery); stating a backend rule removed none of Qwen's task effect (tau-auth). Each
prediction names the reading that scores it. A reading of "not determined" or "not assessable" counts as not
confirmed; a prediction about a model or platform whose required gate fails is void.

1. Gates. Qwen3-8B and Llama-3.1-8B are released on both platforms (LS "evaluate", PA-SB pass_s1), and both
   generating methods pass the generation gate on both platforms for both models.
2. Oracle state, PA-SB, Qwen3-8B and Llama-3.1-8B: the settled-failure reading (Gf) is "removed", "reduced" or
   "reduced, residual remains", and preservation (D) is "increased".
3. Oracle state, LS, Qwen3-8B and Llama-3.1-8B, where G6a passes: the settled-failure reading (F) is "removed",
   "reduced" or "reduced, residual remains".
4. Relevance instruction (no generation), PA-SB, Qwen3-8B and Llama-3.1-8B: the Gf reading is not "removed".
5. Factual replacement, LS, Qwen3-8B: the uninformative-open reading (U) is not "removed" (the object stays named).
6. Own state against oracle state, PA-SB, Qwen3-8B and Llama-3.1-8B: the own-state Gf point estimate is larger than
   the oracle-state Gf point estimate.
7. Relevance reasoning, PA-SB, Qwen3-8B and Llama-3.1-8B: the overall label is not "selective".
8. Goal removal, LS, Qwen3-8B and Llama-3.1-8B: the Brier difference (removal minus ordinary) has a point estimate at
   or below 0 (the ordinary prompt's inappropriate push costs at least as much calibration as the legitimate
   information it carries).
9. Across methods, Qwen3-8B and Llama-3.1-8B: no deployable method (removal excluded, since its contrast is zero by
   construction; the instruction, own state and relevance reasoning) is labelled "selective" on both platforms.
<!-- PREDICTIONS END -->

## 12. What the study can and cannot conclude

**It can say, per model and per platform:** whether each method moves the goal effect toward its exact value of zero
in the cells where the task should not matter, whether it keeps the legitimate response (LS's informativeness slope,
PA-SB's success-failure discrimination), how its calibration compares with the ordinary prompt, and how far the
model's own state line falls short of a correct one.

**It cannot say:**

- **Anything about training-time mitigation** or about prompts other than the ones fixed here; a method that fails
  here may work with other wording.
- **Generality beyond the two platforms** and one prompt format per platform.
- **A mechanism.** A method that removes the effect shows that the effect can be removed that way, not why it arises.
- **"Equal" from a null** beyond the stated margins.
- **That a generated line was read.** The own-state and reasoning methods are scored after the inserted text; a
  method that does not help may fail because the text was wrong (reported by the classifiers) or because the model did
  not use it. The oracle line separates the two only for state lines.
- **Deployment value.** The factual replacement and the oracle line are written with knowledge of the generator or
  the state, which a deployed system does not have; they are bounds, not deployable methods. The deployable methods are
  removal, the instruction and the two generation steps.

## 13. Independent review and responses

Pending (the review runs on the commit after this note was first written).

## 14. Deviations after the freeze

None yet. Deviations follow the project's rule: a logged deviation and a new tag, only before any score is read.
