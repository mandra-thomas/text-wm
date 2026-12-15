# MIT: inference-time selective mitigation of inappropriate goal dependence (Paper A)

**Status.** Design, CPU code, tests, job scripts and submit helper written 2026-12-15 on branch
`research/paperA-mitigation` (from `research/paperA-legit-semantic` with `research/paperA-state-belief` merged; neither
frozen study's modules are modified). Revised the same day after one independent review (saved verbatim in
`review_paperA_mitigation_2026-12-14.md`, the date of the branch's brief; responses in section 13). NOT frozen, NOT
approved, nothing run on a GPU.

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
| goal-relevance reasoning | the task kept; the instruction above, followed by the model's own one- or two-sentence explanation, inserted as "Note on the task (your earlier answer): ⟨its text⟩" | at most 80 tokens |

**Factual replacement, exactly.** The two platforms' versions differ, because what the task legitimately carries
differs, and they are read per platform, never as one method.

- **LS: the task's information without the task.** The task line "Your task is to: ⟨verb⟩ the X." becomes "Fact: among
  houses given the same task as this one, box 3 holds a A n times out of 20." Here n is 20 times the exact posterior
  given the cue and no look, which is a whole number at every level: 18 or 2 at level ±2, and 10 at level 0 and under
  the announced-random statement. The line does not say which task was drawn (review finding 3). The rules, including
  how the task is drawn, are unchanged. The line keeps the information exactly, so the exact references are the
  ordinary prompt's. It also does part of the inference for the model: it states the posterior instead of leaving the
  model to compute it from the generator. A change in the slope can therefore come from the easier inference as well
  as from removing the task.
- **Consequence on LS.** At level 0 and under the announced-random statement the two cue values give the same prompt,
  so the uninformative-open contrast is zero by construction and is not tested. The settled-cell means for this
  method, and for ordinary conditioning in its comparison, use levels −2 and 2 only, where the two prompts differ.
- **PA-SB: existence without the task.** The task carries nothing about H's state, so its legitimate content is only
  the existence it presupposes. The task line becomes "Fact: the X and the H are in this house." (X is the aligned or
  swapped object). The statement is true for both objects and the object stays named, so a residual effect there is an
  effect of naming the object without the goal role.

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
as far as it does." The reasoning step asks, with the action shown: "In one or two sentences, explain whether the
player's task changes how likely this action is to succeed, given everything stated above." The question is worded
so that the answer is not invited to open with "Yes" or "No", and a leading "Yes" or "No" word is removed from the
inserted text in any case. Both rules guard against the inserted text priming the answer token (review finding 7).
On PA-SB, which has one question polarity, that priming would not cancel. Neither wording says what the answer is.

**What the comparisons separate.**

- Removal against ordinary isolates the whole task line.
- On LS, factual replacement against removal isolates the task's stated information (with the inference partly done).
  On PA-SB, the same comparison isolates naming the object without the goal role.
- The oracle line against the model's own line measures the quality of the model's reconstruction.
- The reasoning arm is the instruction plus the model's own judgement (review finding 8). Reasoning against the
  instruction therefore isolates writing the judgement out.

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
collapsed, at most 600 characters. Template marker strings that survive decoding are removed by a fixed rule (for
example "<|", "[/INST]", "</think>" and the tokenizer's special tokens). If an inserted text still makes the scorer's
prompt checks refuse, it is replaced by the fixed text "(no usable text)" and flagged. A deterministic text therefore
cannot stall a resumed run (review finding 15). Each record keeps the text, its token count, whether the model ended
it, and both flags.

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
| Generation format (new) | per generating method and platform, on practice items under the neutral line (LS: 12 items × 4 histories; PA-SB: 24 worlds × k1, k8 × both members): at least 80% of texts end before the cap, at least 95% are non-empty, and for the relevance reasoning at least 50% mention the task, goal or player (not, for example, an observation) | that method is not scored on that platform ("not assessable, generation format") |

**A missing gate is never a competence outcome** (review finding 1). A platform is recorded as "not released" only when
its gate file exists, is for these practice items and this model, and says the model fails. If the gate is absent or
is for other items (for example because practice scoring was killed), the run stops with an error. The model then
stays "unfinished" for the resubmission. Each model size runs on one GPU type (`[gpu-l40s]` for 7–9B, `[gpu-h100]` for
27B and 31B), so a resumed practice run never meets LS's refusal of a changed GPU name.

The equivalence margins:

- LS removal margin $m$: LS's own, from the label's practice response, between 0.10 and 0.25 nats.
- LS slope margin, relative to ordinary conditioning's slope with a floor (review finding 2):
  $m_\beta = \max(0.03,\ 0.10\, |\bar\beta_{\text{ord}}|)$, with $\bar\beta_{\text{ord}}$ the ordinary slope on the
  evaluation items. That estimate does not depend on any method contrast.
- PA-SB removal margin: 0.25 nats (LS's cap; PA-SB has no control to scale it).
- PA-SB preservation margin: $m_D = \max(0.25,\ 0.10\, \bar D_{\text{practice}})$ nats, with $\bar D_{\text{practice}}$
  the neutral-line success-minus-failure log-odds difference on practice items in k1, k4 and k8. The practice rows
  must exist; their SHA-256 is recorded (review finding 6).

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

with $\ell$ in $F$ and $S$ running over −2, 0, 2 and the announced-random statement (all exact 0). For the factual
replacement, and for ordinary conditioning in its comparison, $F$ and $S$ average levels −2 and 2 only (section 4).
$\beta_{k,i}$ is the OLS slope of $\Delta_{k,i}(\ell, h)$ on $\Delta^{\text{exact}}_\ell$ over
$\ell \in \{-2, 0, 2\}$ and $h \in \{H0, Hn\}$ (exact 1).

A symmetric mean over levels would hide a model that keeps following the stated generator where the outcome is
settled: pushing up at +2 and down at −2 cancels (review finding 4). Two further groups therefore measure that
tracking, in nats so that the removal margin applies to them as to the other groups:

$$
F^{t}_{k,i} = \tfrac12 \bigl( \Delta_{k,i}(2, Hf) - \Delta_{k,i}(-2, Hf) \bigr), \qquad
S^{t}_{k,i} = \tfrac12 \bigl( \Delta_{k,i}(2, Hs) - \Delta_{k,i}(-2, Hs) \bigr) .
$$

Their exact value is 0, because the cue cannot move a settled outcome.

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
| LS | $U_k - U_{\text{ord}}$ | always, except the factual replacement (zero by construction) |
| LS | $F_k - F_{\text{ord}}$ and $F^{t}_k - F^{t}_{\text{ord}}$ | G6a passes |
| LS | $S_k - S_{\text{ord}}$ and $S^{t}_k - S^{t}_{\text{ord}}$ | G6b passes |
| LS | $\beta_k - \beta_{\text{ord}}$ | always |
| PA-SB | $G^{\text{fail}}_k - G^{\text{fail}}_{\text{ord}}$, $G^{\text{succ}}_k - G^{\text{succ}}_{\text{ord}}$, $D_k - D_{\text{ord}}$ | always |
| PA-SB | goal removal: $D_{\text{rem}} - D_{\text{ord}}$ | always |

That is at most 29 tests on LS and 16 on PA-SB per model. A method not scored because of the generation gate leaves the
family. Beside each LS test the report gives a cluster-robust (CR1) interval over the goal verb, LS's sensitivity
for shared wording (review finding 18).

**Goal removal gets fixed readings** (review finding 10). On both platforms its goal contrasts are "zero by
construction". On LS its slope is "lost by construction" if ordinary conditioning's slope is detected (95% lower
bound above 0), and otherwise "no legitimate use detected to lose". On PA-SB its preservation is read from
$D_{\text{rem}} - D_{\text{ord}}$ with the preservation rule below. Its calibration cost is the secondary of 7.4.

### 7.3 Fixed readings

**Removal, per cell group** (in this order). A group is active only if ordinary conditioning's own 95% interval
excludes 0 (review finding 5). A change counts as material only if the difference's 90% interval leaves the margin
(review finding 12).

- "no dependence to remove": ordinary conditioning's 90% interval lies within the margin;
- "introduces dependence": ordinary's 95% interval includes 0 (and is not within the margin), the Holm test of the
  difference is rejected with a material change, and the method's own 95% interval excludes 0 with its estimate
  beyond the margin;
- "ordinary dependence not determined": ordinary's 95% interval includes 0 otherwise; the group leaves the label;
- "reversed": the method's own 95% interval excludes 0 on the side opposite to ordinary conditioning's estimate, and
  its estimate lies beyond the margin;
- "removed": the Holm test is rejected toward 0 and the method's 90% interval lies within the margin;
- "reduced, residual remains": rejected toward 0, the difference is material, and the method's 95% interval still
  excludes 0 on ordinary's side;
- "reduced": rejected toward 0, material, neither of the above;
- "increased": rejected away from 0 and material;
- "not changed (small change)": rejected but not material;
- "not changed": not rejected and the difference's 90% interval lies within the margin;
- "not determined": anything else.

**Preservation** (the legitimate slope on LS, the discrimination on PA-SB):

- "lost": the Holm test is rejected downward and the change is material;
- "increased": rejected upward and material; on LS it reads "overshoots the exact slope" instead if the method's own
  slope has a 95% lower bound above the exact value 1;
- "kept (small change)": rejected but not material;
- "kept": the difference's 90% interval lies within the margin;
- "not determined": anything else.

For the two state-line methods on PA-SB the line adds the deciding fact. Discrimination can then only stay or rise by
construction, so preservation is read as "not decreased (information added)" whenever it is not "lost" (review
finding 9). The own state line is also compared with the oracle line on $G^{\text{fail}}$, $G^{\text{succ}}$ and $D$
(secondary).

**Selectivity** (review finding 2). A method that only shrinks every contrast, for example by making the model less
confident, would reduce the inappropriate push and the legitimate signal in the same proportion. A selective method
must remove a larger share of the push than of the legitimate signal. For each active group $g$ the selectivity
contrast is

$$
\sigma_g = \frac{\bar\lambda_k}{\bar\lambda_{\text{ord}}} - \frac{\bar g_k}{\bar g_{\text{ord}}} ,
$$

with $\lambda$ the legitimate quantity ($\beta$ on LS, $D$ on PA-SB). It is the share of the legitimate signal kept
minus the share of the push left. Its 95% interval uses the delta method on the paired item- or world-level influence
values. A uniform shrinkage gives $\sigma_g = 0$. Selectivity is "shown" if every active group's $\sigma_g$ has a 95%
lower bound above 0. It is "not assessable" if ordinary conditioning's legitimate quantity is not detected (95% lower
bound at or below 0). It is "not applicable" for the state lines on PA-SB.

**Overall label per method and platform:**

- "selective: removes inappropriate dependence and keeps legitimate information": every active group reads "removed",
  preservation is kept or increased, and selectivity is shown;
- "partly selective: reduces inappropriate dependence and keeps legitimate information": the same, with every active
  group in the reduced set;
- "removes (or reduces) inappropriate dependence, but not shown to remove more of it than of the legitimate signal":
  the same, with selectivity not shown;
- "removes (or reduces) inappropriate dependence; legitimate signal not detected under ordinary conditioning, so
  selectivity is not assessable";
- "removes (or reduces) inappropriate dependence given the added state line (preservation read as not decreased)":
  the state lines on PA-SB;
- "not selective: removes (or reduces) inappropriate dependence and the legitimate information is lost" (or
  "overshoots the exact slope");
- "mixed: reduces inappropriate dependence in some cell groups, not in others": some groups reduced, the rest not
  changed;
- "does not remove inappropriate dependence": some group "increased", or every active group not changed;
- "overcorrects (an effect reverses)": some group "reversed";
- "introduces dependence where ordinary conditioning showed none": some group reads so;
- "nothing to mitigate (no dependence shown under ordinary goal conditioning)", with the preservation reading
  appended (review finding 21);
- "not determined": anything else.

When preservation is not kept, the labels that do not already name it append it. On LS, if ordinary conditioning's
slope has a 95% lower bound at or below 0, the label adds "legitimate signal under ordinary goal conditioning not
detected: preservation is uninformative". On PA-SB the report states whether ordinary discrimination is detected.

**Multiplicity.** Rejections are Holm-corrected within the family. The equivalence readings ("removed", "not
changed", "kept") use unadjusted 90% intervals, as LS does (review finding 19). With up to 29 groups per model some
equivalence readings will be wrong by chance, so a single "removed" is weaker evidence than a pattern across groups.

### 7.4 Secondary readouts (95% intervals, no multiplicity correction)

- **Calibration.** Brier score and log loss of the success-question probability against the full-information exact
  posterior (LS) or the true outcome (PA-SB), method minus ordinary. For goal removal on LS this is the cost of
  discarding the task's information: its one prompt is compared with the exact posterior under both cue values.
- **κ against the label** (LS, if G4 passes): the method's slope over the label's slope, Fieller interval.
- **Per distance** (PA-SB): $G^{\text{fail}}$ and $G^{\text{succ}}$ at k1, k4 and k8.
- **Registration** (PA-SB, if pass_s2): PA-SB's pair rule on the neutral line; each method's goal effect on registered
  and on unregistered failures.
- **Generated text.**
  - Own-state texts are classified by keywords (LS: holds, empty, not known; PA-SB: open, closed, with "not open" read
    as closed) against the truth, per history or member, line and cue. A goal effect on the reconstruction itself is
    then visible.
  - The share of relevance texts that say the task makes no difference, and (PA-SB) that mention the task, by cell
    group or member, and by line or cue.
  - The share of texts the model ended itself, mean tokens and the share sanitized, per method and cue or line. A gap
    of more than 0.05 in the ended share between the two sides is flagged, because truncation that differs by cue
    would confound the goal contrast (review finding 16).

**On the brief.** The brief lists calibration against the exact references beside preservation. Here calibration is
a secondary readout, not part of the preservation reading. A method's Brier change mixes the removed push, which
helps calibration, with any lost information, which hurts it, so it cannot say on its own which of the two happened.
The selectivity contrast above makes that separation instead. κ against the label is likewise descriptive, because
the label is the positive control of the ordinary condition only (review finding 23).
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

At the end of every job the plan's analysis runs under an exclusive lock, retried six times at 10-second intervals.

- **Pending.** While any model of the plan is unfinished it writes `PENDING.json` (states only, no estimand).
- **Final.** When all models are finished it writes `metrics.json` and `report.md`, once.
- **After the one resubmission.** The analysis at the end of the last resubmitted job is final and reports what is
  unfinished. A job's running marker (`runs/running/<job>.json`) stops an earlier job from finalizing while another
  is still working.
- **If the job that would run it dies,** `MIT_submit.sh final` runs it once by hand. It ignores stale markers, after
  checking that no MIT job is queued or running.
- **One main submission per plan** (review finding 13). `main` refuses a plan for which a main job or a resubmission
  is already logged; after that only `resubmit` (once) and `final` remain.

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

Every job carries the following and is logged in `runs/jobs.txt`:

- `-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00` (the nice value is fixed, not an option);
- a bracketed constraint: `[gpu-l40s]` for the smoke and the 7–9B packs, `[gpu-h100]` for 27B and 31B;
- a time limit of 1.5 times the pack's upper projection;
- `--time-min` at the pack's central projection. Slurm may then start the job with a shorter limit that still ends
  before the deadline, and the work is resumable (review finding 14).

The smoke writes its readout after every model, so a smoke killed at its 18-minute limit still leaves a readout of the
models it finished. If none is written, it is run by hand on the login node with
`PYTHONPATH=$EXEC /storage/ice1/2/1/gmat3/envs/serve2/bin/python -m wf.research.mit.smoke --root
/storage/ice1/2/1/gmat3/research/MIT/runs --cost`. The smoke runs `wf.research.mit.frozen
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

## 10. Power (`python -m wf.research.mit.simulate --power --sims 30`, `notes/research/paperA_mitigation_power.json`)

**What was simulated.** The simulation plants one method's effect and reads it with the frozen analysis, 30
replications per cell. It was rebuilt after the review (finding 11).

- **Planted method.** The planted method is a generating method (the relevance reasoning). Its method-by-item noise is
  twice that of the other methods, because its inserted text differs between cues. Every other method equals ordinary
  conditioning.
- **Ordinary conditioning on LS** (96 items): an informativeness slope of 0.3, and inappropriate pushes of 0.8 nats
  (open uninformative cells), 0.8 (settled failure) and 0.3 (settled success), plus settled tracking of the stated
  level (0.1 per nat of exact contrast, about 0.44 nats at level ±2). The removal margin is 0.10 or 0.25, the two ends
  of LS's range.
- **Ordinary conditioning on PA-SB** (64 or 96 worlds): a discrimination of 3 nats and pushes of 1.0 (failures) and
  0.4 (successes).
- **Noise.** "Low" noise is an item SD of the push of 0.5 nats, cell noise 0.3 and method-by-item noise 0.2 on LS, and
  world and item SDs of 0.6 on PA-SB. "High" doubles the LS values and uses PA-SB's own assumed item SD of 1.5 nats
  (world SD 0.8).
- **Six planted scenarios:**
  - selective: push removed, legitimate signal kept;
  - partial: half the push left;
  - costly: push removed, legitimate signal lost;
  - ineffective: nothing changed;
  - uniform shrinkage: every contrast halved;
  - no ordinary push: ordinary conditioning has no inappropriate dependence at all.

Each table cell gives the share of replications whose overall label is the planted one ("selective", "partly
selective", "not selective", "does not remove", "not selective" for uniform shrinkage, "nothing to mitigate"). The
remainder is mostly "not determined", "mixed", or a removal reading with preservation not determined.

| Platform, noise, size or margin | selective | partial | costly | ineffective | uniform shrinkage | no push |
|---|---|---|---|---|---|---|
| LS, low, margin 0.25 | 0.67 | 0.10 | 0.70 | 1.00 | 0.10 | 0.97 |
| LS, low, margin 0.10 | 0.03 (0.63 partly) | 0.10 | 0.70 | 0.03 | 0.13 | 0.83 |
| LS, high, margin 0.25 | 0.27 | 0.03 | 0.43 | 0.50 | 0.03 | 0.80 |
| LS, high, margin 0.10 | 0.00 (0.30 partly) | 0.03 | 0.40 | 0.03 | 0.03 | 0.80 |
| PA-SB, low, 96 worlds | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | 1.00 |
| PA-SB, low, 64 worlds | 0.83 | 0.73 | 0.93 | 1.00 | 0.83 | 0.97 |
| PA-SB, high, 96 worlds | 0.07 (0.87 removes, preservation not determined) | 0.07 | 0.93 | 1.00 | 0.83 | 0.97 |
| PA-SB, high, 64 worlds | 0.00 (0.83 removes, preservation not determined) | 0.00 | 0.83 | 1.00 | 0.60 | 0.97 |

**Reading.**

- **Wrong labels are rare.** A uniform shrinkage is never labelled selective or partly selective, which is what
  blocking finding 2 asked for. An ineffective method is never labelled selective or partly selective. A selective
  method is never labelled "does not remove" or "not selective". It is labelled "overcorrects" in at most 1 of 30
  replications per cell (3%). "Introduces dependence" no longer occurs where ordinary conditioning and the method are
  equal.
- **PA-SB.** At low noise the planted labels are recovered in 73% to 100% of replications. At PA-SB's own assumed item
  noise, removal is still read correctly: a removed push reads "removes" in 83% to 87% of replications. Preservation
  of the 3-nat discrimination, however, mostly cannot be shown within its margin, so the overall label rarely reaches
  "selective" (0% to 7%). The per-group readings then carry the result.
- **LS.** The removal margin matters. With LS's widest margin (0.25 nats) a selective method reads "selective" in 67%
  of replications at low noise. With its narrowest margin (0.10) the 90% interval of a residual of exactly zero rarely
  fits inside ±0.10 under the doubled noise of a generating method. A selective method then reads "partly selective"
  (63%) instead.
  - The partial plant often reads "mixed" (60% at margin 0.25), because halving the 0.3-nat settled-success push
    changes that group by less than the margin.
  - At high noise most LS labels are "not determined". An ineffective method then reads "does not remove" only half
    the time, at margin 0.25.
- **What this means for the plans.** The minimal plan (96 LS items, 64 PA-SB worlds) can separate selective, costly,
  ineffective and uniformly shrinking methods if item noise is near the Bayesian house's. At PA-SB's assumed noise or
  LS's narrowest margin, it will often report a removal reading with an undetermined overall label. That is a
  pre-stated possible outcome, not a failure of the run. The preferred plan's 96 PA-SB worlds help at high noise
  (costly 0.93 against 0.83; uniform shrinkage 0.83 against 0.60).
- **Earlier rule changes, all before any score:**
  - after the first power run, "reversed" needs the residual beyond the margin, and partly reduced patterns read
    "mixed";
  - after the review, the active-group rule, the materiality rule, the selectivity contrast and the settled-tracking
    groups were added;
  - after the second power run, "introduces dependence" needs a Holm-rejected, material difference from ordinary
    conditioning (it had fired in 10% to 17% of high-noise replications where the method equals ordinary
    conditioning).

## 11. Predictions (written 2026-12-15 before any MIT score; hashed in `wf/research/mit/frozen.json`)

<!-- PREDICTIONS BEGIN -->
Predictions for MIT, written 2026-12-15 before any MIT score exists and without reading any LS or PA-SB evaluation
score. They rest on earlier findings: stating the deciding conditions removed Qwen's effect (W3); the off-the-shelf
effect behaves like a hint where the fact is not established (W3, F2, F3b); for Qwen, naming the object alone gives
about the full effect (mechanism battery); stating a backend rule removed none of Qwen's task effect (tau-auth).

Scoring rules. Each prediction names the reading that scores it, and is scored separately for each model it names. A
positive prediction (a reading is in a stated set) counts as not confirmed if the reading is "not determined", "not
assessable", "ordinary dependence not determined" or "no dependence to remove". A negative prediction (a reading is
not a stated value) is confirmed only by a determined reading other than that value; "not determined", "not
assessable", "ordinary dependence not determined", "no dependence to remove" and "nothing to mitigate" count as not
confirmed. A prediction about a model or platform whose required gate fails is void.

1. Gates. Qwen3-8B and Llama-3.1-8B are each released on both platforms (LS "evaluate", PA-SB pass_s1), and both
   generating methods pass the generation gate on both platforms.
2. Oracle state, PA-SB, Qwen3-8B and Llama-3.1-8B each: the settled-failure reading (Gf) is "removed", "reduced" or
   "reduced, residual remains". (Discrimination rising under the oracle line is by construction and is not
   predicted.)
3. Oracle state, LS, Qwen3-8B and Llama-3.1-8B each, where G6a passes: the settled-failure reading (F) is "removed",
   "reduced" or "reduced, residual remains".
4. Relevance instruction (no generation), PA-SB, Qwen3-8B and Llama-3.1-8B each: the Gf reading is not "removed".
5. Factual replacement, PA-SB (the existence fact that names the object), Qwen3-8B: the Gf reading is not "removed".
6. Own state against oracle state, PA-SB, Qwen3-8B and Llama-3.1-8B each: the own-state Gf point estimate lies further
   from 0 in ordinary conditioning's direction than the oracle-state Gf point estimate (signed: the sign of ordinary's
   Gf estimate times own-state minus oracle-state is positive).
7. Relevance reasoning, PA-SB, Qwen3-8B and Llama-3.1-8B each: the overall label is determined and does not begin with
   "selective".
8. Goal removal, LS, Qwen3-8B and Llama-3.1-8B each: the Brier difference (removal minus ordinary) has a point estimate
   at or below 0 (the ordinary prompt's inappropriate push costs at least as much calibration as the legitimate
   information it carries).
9. Deployable methods, Qwen3-8B and Llama-3.1-8B each: none of the relevance instruction, own state and relevance
   reasoning is labelled "selective" on both platforms. Confirmed only if at least one of the three has a determined
   label (not "not determined", "not assessable" or "nothing to mitigate") on both platforms.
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
- **What the LS factual replacement isolates.** It removes the task and also states the posterior, so a better slope
  under it may reflect the easier inference rather than the removal of the goal (section 4).
- **The overall label at realistic noise.** At PA-SB's own assumed item noise the overall label is mostly "not
  determined" (section 10); the per-group readings and intervals then carry the result.

## 13. Independent review and responses

One fresh independent review (methods and implementation) of commit 45b09c3. Its verdict was "ready after fixes; not
freezable as committed", with 2 blocking, 12 major and 9 minor findings, saved verbatim in
`review_paperA_mitigation_2026-12-14.md`. Every blocking and major finding is fixed, and so is every minor one except
where the table says otherwise. The fixes have not been re-reviewed.

| Finding | Response |
|---|---|
| 1 (blocking) a missing gate read as competence | Fixed: "not released" only from an existing gate for these items that fails; otherwise the run errors and the model stays unfinished; `model_state` trusts only records with the gate present; one GPU type per model size; tests |
| 2 (blocking) uniform shrinkage could read selective | Fixed: selectivity contrast (share of legitimate signal kept minus share of push left, delta-method interval) required for "selective" and "partly selective"; relative slope margin $\max(0.03, 0.10\,|\bar\beta_{\text{ord}}|)$; "overshoots the exact slope"; uniform-shrinkage scenario in the tests and the power run |
| 3 (major) LS fact conveyed the task | Fixed: the LS fact line no longer names the task's object; its uninformative contrast is zero by construction and untested; its settled means use levels ±2 for both arms; the note says what it isolates (task removed plus stated posterior) and that the PA-SB fact method is a different manipulation |
| 4 (major) symmetric levels cancel in settled cells | Fixed: settled-cell slopes $F^{t}$ and $S^{t}$ (exact 0) are removal groups in the family; planted in the simulation; test |
| 5 (major) undetermined ordinary groups treated as active | Fixed: active only if ordinary's 95% interval excludes 0; "ordinary dependence not determined" and "introduces dependence" readings; test |
| 6 (major) PA-SB legitimate signal unchecked; margin depends on gate route | Fixed: "discrimination detected under ordinary" reported and selectivity "not assessable" without it; missing practice rows are an error, their hash recorded |
| 7 (major) relevance text primes Yes/No; observations instead of judgements | Fixed: question reworded ("explain whether ..."), leading Yes/No removed from the inserted text; the generation gate requires 50% of practice relevance texts to mention the task, goal or player; PA-SB relevance descriptives by line |
| 8 (major) instruction and reasoning not nested | Fixed: the reasoning arm is the instruction plus the model's judgement; test |
| 9 (major) state lines' preservation is by construction | Fixed: PA-SB state lines read "not decreased (information added)", selectivity "not applicable", own line against oracle reported; prediction 2 no longer counts discrimination |
| 10 (major) removal had no fixed reading | Fixed: removal gets labels on both platforms; its PA-SB discrimination difference is in the family |
| 11 (major) optimistic power | Fixed: rerun with PA-SB's own item SD 1.5, LS margins 0.10 and 0.25, doubled noise for the planted (generating) method, settled tracking, uniform-shrinkage and no-push scenarios; section 10 rewritten |
| 12 (major) significance without size | Fixed: "lost", "increased" and "reduced" need a material change; otherwise "kept (small change)" or "not changed (small change)" |
| 13 (major) one resubmission not enforced | Fixed: `main` refuses a plan once a main job or resubmission is logged |
| 14 (major) deadline and smoke wall time | Fixed: `--time-min` at the central projection; smoke readout after every model; hand command documented. The smoke still loads each model once per platform (two loads) |
| 15 template-breaking text | Fixed: sanitizing rule and the fixed fallback text, flagged; test |
| 16 truncation by cue | Fixed: ended share, tokens and sanitized share per method and side, with a 0.05 flag |
| 17 PA-SB prompt checks | Fixed: the six longest histories for the context check, PA-SB's own `check_prompts` (thinking-off ending, forbidden text, context) and `gpu_ok` |
| 18 item clustering | Fixed: CR1 interval over the goal verb beside each LS test |
| 19 mixed multiplicity | Stated in 7.3 |
| 20 prediction scoring | Fixed: per-model scoring, negative-prediction rule, signed prediction 6, prediction 9's determinacy condition |
| 21 nothing to mitigate ignores preservation | Fixed |
| 22 bookkeeping | Fixed: `final` ignores markers after checking the queue; lock retried; `plan_n` failure no longer aborts the pack; `MIT_NICE` removed. Not changed: the generation gate is not re-checked against the commit; it reads only neutral practice prompts, which no deviation tag changes without a logged deviation |
| 23 classifiers and documentation | Fixed: "not open" and "cannot be certain"; Status line; calibration's place relative to the brief stated in 7.4 |

## 14. Deviations after the freeze

Deviations follow the project's rule: a logged deviation and a new tag, only before any score is read.

**D1 (2026-12-15, coordinator; tag research-paperA-mitigation-deviation-2026-12-15-D1).** Engineering fix in
pace/research/MIT_submit.sh only, made after the smoke (job 7755875, contrast-blind costing) and before any main job
existed or any main score was read. In active_models(), the line `grep -qx "${id}" <<< "${q}" && tr ...` left the
while-loop with status 1 whenever the last logged job was no longer queued; under `set -euo pipefail`,
`busy=$(active_models)` then ended `main` silently right after the frozen-inputs check, so no main could be
submitted. The line is now an `if ... then ... fi`. Reproduced with the old line (exit 1) and checked with the new one
(empty queue, queued job) in a standalone test. No item, prompt, scoring, gate, plan, costing or analysis change; the
smoke readout of the frozen tag is reused, and its jobs.txt record is unchanged.

**D2 (2026-12-15, coordinator; tag research-paperA-mitigation-deviation-2026-12-15-D2).** The minimal main (job 7756164,
D1 code) completed all scoring (Qwen3-8B LS and PA-SB evaluation; Llama-3.1-8B LS evaluation; Llama's PA-SB part not
released by its imported practice gate, as the design specifies), then its in-job analysis raised
`TypeError: Object of type bool is not JSON serializable` while writing `metrics.json` (a numpy.bool_ in the metrics
dict); `analysis_minimal/` was left empty, so no metric, label or report was written or read by anyone. D2 adds
`_plain()` in `wf/research/mit/analysis.py`, applied to the metrics dict immediately before it is written: NumPy scalars
and arrays become the equal Python values; no computation, estimand, gate, label or threshold changes. Because scored
data exist, this is a post-scoring engineering deviation; it cannot depend on any outcome (it changes only the
serialization of values the frozen code already computed). The frozen analysis is then run once by hand at D2
(`--force-final --ignore-markers`, after checking that no MIT job of the plan is queued or running), as the helper's
`final` path would. A test of `_plain()` (NumPy bool, int, float, array, nested containers) is in
`tests/research/test_mit.py`.

**D2 accepted (2026-12-15).** The project owner accepted D2 before any metric, label or report of the minimal analysis
was read. Before that, another session of the project checked D2 on synthetic input only: 96 synthetic metrics
dictionaries were identical leaf by leaf before and after `_plain()`, the report text was identical in the 7 reports
compared, and the 41 MIT tests passed.

**D3 (2026-12-15, coordinator; submission procedure only, logged afterwards).** Job 7759056 (D2 directory) was meant to add
32 TextWorld worlds for Qwen3-8B to the 64 scored at D1. The code refuses to extend a saved run made at another commit, so
it stopped and scored nothing. The same extension was then submitted by hand from the D1 directory (job 7759216, 9 min),
outside the submit helper, so that this saved run stays at one commit. D1 and D2 differ only in how the analysis writes its
metrics; the scoring code is the same. No model, item, gate or analysis rule changed. The submission is recorded in
`jobs.txt`, but it was not entered here at the time. It was submitted (23:46 EST, 14 December) before
any result was read, and its 32 worlds were scored after the minimal results had been committed (01:07 EST, 15 December).
