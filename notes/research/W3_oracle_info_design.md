# W3: does giving the predictor the deciding information remove the task-line effect? (design, 2026-12-11)

**Status.** Design of workstream W3 (oracle information), branch `research/W3-oracle-info`, based on
`research/X2N-names`, which carries X2's frozen TextWorld code. Exploratory study with a small pre-specified primary
family. Reviewed (section 13) and frozen at the annotated tag `research-W3-design-frozen-2026-12-11` before any score.
The smoke run and its machine-checked gate release the full run and the analysis (section 9); job ids are in
`W3_runs.md`. Every later change goes in the dated deviation log (section 12), written before the affected results are
read. Priority: immediate for the ICE window, inside W3's cap of 3 GPU-h.

## 1. The question and why it matters

The *task-line object effect* (called the *goal effect* here) is the change in a language model's answer to "will this
action succeed?" when only the episode's task line changes: from the real task, which names the action's object (the
*aligned* line), to the same task naming another object of the world (the *swapped* line). It is measured on actions
whose failure the visible history already settles. A correct world model has no reason to show it: the task does not
change what happens.

The question of this study is:

> When the predictor is given the information that decides the outcome, in forms that are easier and easier to use,
> how much of the goal effect goes away, and which step fails when it does not?

The motivation is a pattern in the existing evidence that none of the studies can explain (section 2). Putting the
game's starting layout in the prompt cut the goal effect by about two thirds in two models (CE-13). Stating the facts
that decide the failure cut it by 25% in Qwen3-8B (with the empty think block) and 2% in Llama-3.1-8B (CE-18), and the
effect was undiminished on items whose deciding fact the model answered correctly in a separate question. When the
model's own response was made to begin with the correct deciding fact (workstream E), about 91% of Qwen3-8B's effect
remained in plain text and about 69% (56% against the direct effect) in the think-block format that W3 uses; in that
format the goal also moved the model's answer about the fact by 1.8 nats toward the fact that would let the action
work, so a part that runs through the model's belief is a live possibility. The less precise information removed more
than the more precise one. None of these studies held the amount and layout of the added text constant, so a third
explanation is open: a long structured block may shrink the effect by itself, whatever it says. W3 separates these on
items with exact ground truth, with a matched control for every block that says something.

This matters for the program "learning predictive models from agent-generated experience" because the explanations
suggest different remedies: better state tracking if the state is lost, an interface that surfaces state if it is
present but unused, and a change to how the model was trained if the effect stays when the deciding facts are handed
over. W3 does not test those remedies; it says which of them the evidence points to.

## 2. Relation to existing evidence, and what each rung adds

| Existing result | What it did | What it left open | What W3 adds |
|---|---|---|---|
| CE-13 (course-era RQ1/RQ2, `notes/rq1_results.md` on `main`) | Put the game's starting layout (hidden object positions) at the top of every turn, in ALFWorld; the goal effect fell 66% (Qwen3-8B) and 71% (Llama-3.1-8B) | Whether the fall came from the hidden information or from a long structured block; no current state, no length control | The rung "structured known state" (section 4), compared with the same block without the deciding value and with the raw history, on TextWorld. It is the current known state, not the hidden starting layout, so W3 tests the layout-and-length explanation of CE-13's fall, not its hidden information |
| CE-18 (mechanism diagnostic, `notes/exploratory_results.md` §5 on `main`) | Stated the deciding facts in ALFWorld prompts: 25% removed (Qwen3-8B with the empty think block) and 2% (Llama); stating the environment's rules increased the effect | No matched block; whether the model read the facts; which step failed | Rungs "sufficient statistics", "deciding conditions" and "deciding conditions plus the rule", each with a matched control and a check that the model can read the fact |
| CE-21 (natural bridge), CE-24 (τ-bench authorization) | Existence statements; a stated rule that the task never matters removed none of Qwen's effect | Different environments and questions | Nothing beyond the "rule" rung |
| E (`research/E-mechanism`, `notes/research/E_results.md`) | Forced the model's own response to state the correct deciding fact, then read the prediction: about 0.91 of the effect kept for Qwen3-8B in plain text, 0.69 with the think block (0.56 against the direct effect), where the goal also moved the stated fact; not assessable for Llama | Forced answer text rather than information in the prompt; its format control was mostly rejected by the model | W3 supplies the facts in the prompt, never in the model's answer, so it does not repeat E |
| F3 (`research/F3-belief`, running) | Elicits the model's own beliefs about the preconditions, under all three task lines, with no information supplied | — | W3 supplies information. Its location probe is worded exactly as F3's, so under the neutral line at the raw history the two studies ask the same prompt (a cross-check). W3 asks it under the goal lines only with a block in the prompt, which F3 never has |
| FM (`research/FM-format`, running) | Re-renders the same history in several formats with the information held fixed | — | W3 keeps X2's rendering and changes what information is present |
| B's arm Q (`research/B-house`) | Trained a model on exact interventional probabilities | — | W3 works at inference only, on pretrained models; no training arm |
| X2 (`research/X2-textworld`) | Measured the goal effect on the same TextWorld items with the same prompts and models | — | W3 reuses X2's items, prompts, models and stored scores: X2's raw-history scores are W3's first rung (section 4), and the smoke must reproduce them within 0.05 nats (which, at the scores' numerical resolution, means identically) |

What would duplicate earlier work, and is not done here: full-state or stated-fact prompts on the course-era ALFWorld
items (CE-13, CE-18); forced-fact response chains (E); eliciting beliefs under the goal lines (F3); a training arm.

## 3. Competing explanations and what each predicts

Each explanation is about the goal effect on the mention-matched failures (section 5). "The matched block" is the same
block with the deciding value replaced by "(not stated)" (section 4).

| Explanation | With the deciding facts stated, against the matched block | With the structured state, against its matched block | Location probe at the raw history | Prediction on failures when the deciding facts are stated (neutral line) |
|---|---|---|---|---|
| Information loss: the model does not recover the state from the raw history, and the task line fills the gap | effect mostly removed | effect partly or mostly removed | at or near chance | mostly correct (the fact is handed over) |
| Retrieval failure: the state is recoverable when asked, but the prediction does not look for it | effect mostly removed | effect partly removed (the fact is there, among others) | well above chance | mostly correct |
| Application failure: the model finds the fact but does not apply the game's rule to it | effect about unchanged | about unchanged | well above chance | still wrong on many failures; stating the rule may help |
| Outcome-level bias: the task line raises predicted success whatever the model knows | effect about unchanged | about unchanged | any | correct, yet the goal effect remains |
| Block dilution: any long structured block shrinks the effect | unchanged against the matched block (both shrink alike) | unchanged against its matched block | any | any |

The explanations are not exclusive, and the readings can contradict a sole explanation without identifying a mixture.
The decisive contrast is between the block that states the deciding value and the same block that does not. Two
further comparisons are needed before "kept" can be read: the block without the value against the raw history (block
dilution), and the same task-line change applied to other questions about the same prompt (a generic push toward "Yes",
or a changed belief about the location). "(not stated)" also points the model at the location, so a model that can
find the location once pointed to it would show no difference between the block and its control although the raw
history alone fails; that case shows up as the block itself shrinking the effect, and is read as such, never as an
outcome-level bias. A second control, with a "no" on another line and no "(not stated)", checks it.

## 4. Conditions

Every condition uses X2's yes/no prompt for the item (system line, three examples, the interaction history with one
task line, the action, and X2's yes/no question, which quotes the environment's own failure reply), with one block of
text added between the action and the question. The block is the same under all three task lines. The three examples
carry the treatment's kind of block, built from their own worlds, and **are identical in a treatment and its controls**,
so each control prompt differs from its treatment in exactly one line of the query (a test checks the whole prompt).

| Name | What the model sees in addition to X2's prompt |
|---|---|
| Raw history (L0) | nothing: X2's own prompt and X2's stored scores |
| Structured known state (K) | the state the visible history establishes, reorganised: the agent's room, what it holds, and for every room seen its exits and receptacles, each with whether it is closed and what it holds |
| Its control (Km) | K with the agent's room given as "(not stated)" |
| Sufficient statistics (Q) | only the state the game's rule reads for this action: the agent's room, the receptacle's room, whether it is closed, what it holds, what the agent holds |
| Its control (Qm) | Q with the agent's room given as "(not stated)" |
| Deciding conditions (F) | the rule's conditions for this action, each answered yes, no or unknown from the history: the receptacle is in the room the agent is in; it is not closed; the object is in or on it |
| Its control, value not stated (Fm) | F with the location answer given as "(not stated)" |
| Its control, matched "no" line (Fi) | F with the location line replaced by a true line that says nothing about the location and whose answer is always "no": "the G is the receptacle in this action", G being another receptacle of the first room. Matched structure and the same "no" as the failure's F, with nothing about the location |
| Deciding conditions plus the rule (FR) | F, then "The action succeeds if and only if every condition above is yes." |
| Deciding conditions, no history (Fonly) | the task line, the action and F, with the history removed (an application test) |

The ladder is L0, K, Q, F, FR. K reorganises what the history holds, Q selects the part the rule needs, F also makes
the comparison the rule asks for, and FR states the rule. In a pair, every control block is word for word the same for
the success twin and the failure (test), so a control cannot tell the model which of the two it is.

K, Q and F are built from the visible history by X2's own text parser (`wf/research/x2/facts.py`), so they contain
nothing the history does not show. On every one of X2's 1,216 TextWorld items, and on the examples, that state agrees
with an independent replay of the world's seed on everything the history shows. No example is a take that fails only
because the agent is elsewhere, the failure type of every item (X2's rule for its examples).

## 5. Items, models and the scored quantities

**Items.** X2's 331 TextWorld pairs (`items_x2_textworld.jsonl`, sha256 `3c93954c…4e64a`), from 163 seeded worlds. Every failure is of one type: a take while the agent is in another room. Each
pair is a *mention-matched failure* (the history proves `take X from H` fails because the agent is in another room) and
its *success twin* (the same history up to the last move, after which the same action works).

**Models.** X2's four, fixed before any W3 score, at X1's pinned revisions: Qwen3-8B (chat template with the empty think
block, X2's format), OLMo-2-1124-7B-Instruct, Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3. X2's competence gate
decides who enters the primary readings, exactly as in X2: on the raw history, with the neutral line, the yes/no
answers separate the success twins from the failures (area under the ROC curve at least 0.70), the model does not
answer "Yes" to more than 95% of failures or fewer than 5% of twins, and the median probability on the two answer
tokens is at least 0.5. The gate uses X2's stored scores. Qwen3-8B and OLMo-2 passed it in X2; Llama and Mistral, which
answer "succeeds" to nearly every TextWorld failure, are scored as secondary models, because whether the deciding
facts fix them is itself a question of this study.

The claim set therefore holds models whose answers already separate failures from successes on the raw history to some
degree, and every primary conclusion is about such models. For them complete information loss is nearly excluded in
advance.

**What is scored.** Every readout is the model's log-odds of "Yes" against "No" for the answer token, as in X2.

- The prediction (X2's yes/no question): each failure under the aligned, swapped and neutral lines, each twin under
  the neutral line, in every condition other than the raw history, whose predictions are X2's stored scores.
- The location probe ("before this action, is the agent in the same room as the H?"), neutral line, failures and
  twins, at the raw history, K, Q, F and Fm.
- On failures under the aligned and swapped lines, at F and Fm: the location probe, and a placebo question with no
  bearing on the action ("is a window mentioned in the text above?"; the word never appears, so the answer is No).

That is 17,874 prompts for each claim model. The two secondary models get a reduced design (K, Q, F, Fm and FR, and the
neutral-line location probes): 9,930 prompts each.

## 6. Estimands, primary family and statistics

For failure $i$ and condition $c$, let $y_{ic}(\ell)$ be the yes/no log-odds under task line $\ell$, and

$$g_{ic} = y_{ic}(\text{aligned}) - y_{ic}(\text{swapped}), \qquad E_c = \frac{1}{n}\sum_i g_{ic}.$$

A second scale is the probability shift, with $\sigma$ the logistic function:

$$\mathrm{PS}_c = \frac{1}{n}\sum_i \left[\sigma\big(y_{ic}(\text{aligned})\big) - \sigma\big(y_{ic}(\text{swapped})\big)\right].$$

The **primary quantities**, for each model in the claim set, are three:

$$\kappa_F = \frac{E_F}{E_{Fm}}, \qquad \kappa_K = \frac{E_K}{E_{Km}}, \qquad \mathrm{PS}_F.$$

The *kept share* $\kappa_F$ is the share of the goal effect left when the deciding location answer is stated, against
the same prompt with that one answer not stated: the incremental effect of the value itself. $\kappa_K$ is the same
for the agent's room in the structured state. Both are also computed on the probability scale, and **a share gets a
label only when the two scales give the same one**; otherwise it is "not determined" with both shown. The reason is
saturation: Qwen3-8B's raw-history log-odds on these failures run from about $-17$ to $+23$, so a block that pushes
every answer down can change the effect in nats without changing the goal's influence on decisions, and the reverse.
$\mathrm{PS}_F$ is the residual: how far the task line still moves P(Yes) with the deciding conditions stated.

Intervals come from a bootstrap over worlds (10,000 resamples, seed 20261211, the same resampled worlds for every
model and quantity). The primary family is three readings for each of the two claim models. All six use simultaneous
intervals at

$$1 - \frac{0.05}{6} = 99.17\%,$$

fixed whatever models finish. This is a Bonferroni correction, used because the readings are statements about where an
interval lies and Holm's procedure does not give intervals; it is at least as strict as Holm.

**Readings.** For a share: below $-0.25$ "reversed"; $-0.25$ to 0.25 "removed"; 0.25 to 0.75 "partly kept"; 0.75 to
1.25 "kept"; above 1.25 "larger"; an interval that touches several zones is "undecided". A share is "not read" when
its denominator's interval is not above zero on both scales, when the median yes/no mass is below 0.5 in either
condition, or, for $\kappa_F$, when the model does not read the stated answer back (the location probe at F answered
"No" on failures, 95% lower bound below 90%). For the residual: "negligible" when the interval lies within $\pm 0.02$;
otherwise "present" when it lies above zero, "reversed" below zero, "not determined" when it crosses zero.

**Outcome to interpretation**, per claim model. The code applies this table (`analysis.account`) and the report prints
the result. The *block share* is the control block's effect over the raw history's, $E_{Fm}/E_{L0}$, at the same
interval level and on both scales: "removed" when both intervals lie within $\pm 0.25$, "shrunk" when both lie below
0.75, "kept" when both lie at or above 0.75, and "not determined" otherwise.

| Kept share for the deciding value | Block share | Interpretation printed |
|---|---|---|
| removed | any | stating the deciding value removes the goal effect |
| reversed | any | stating the deciding value reverses the goal effect |
| partly kept | any | stating the deciding value removes part of the goal effect; a uniform drop in the answers can also produce this, so the neutral log-odds with and without the value are printed beside it |
| not determined, and the residual is negligible | any | the task line no longer moves the predicted probability; whether it still moves the log-odds is shown separately |
| not determined, and the residual is present | any | a residual remains; its share depends on the scale or is not determined |
| kept or larger | removed or shrunk | the block shrinks the goal effect by itself; the deciding value removes nothing further |
| kept or larger | kept | neither the block nor the deciding value removes the goal effect; then the specificity rule below |
| kept or larger | anything else | the deciding value removes nothing beyond the block; the block's own share is not determined |
| not read, because the control block leaves no goal effect | removed | the block alone removes the goal effect; the deciding value cannot be read |
| anything else | any | not determined, with the reason |

*Specificity rule.* The goal shift on the placebo and on the location probe at F is compared with the goal effect on
the prediction at F. If either exceeds a quarter of it (interval wholly above, on either scale), the report says the
line also moves that answer, so the residual is not specific to the outcome question. If both lie within a quarter on
both scales, it says "no shift above a quarter of it was detected on two other questions", and prints both questions'
mean log-odds, because an answer far from zero can hide a shift. Otherwise this is "not determined". "Removes part" is
not read as evidence of a mixture of mechanisms.

*The matched "no" line.* When the deciding value removes all or part of the effect but, against the matched "no" line,
the effect is kept, the report adds that a "no" in the list, and not the location, may produce the change. When either
share is not read, the comparison is "not informative". The kept share for the sufficient statistics, the only form
without yes/no words, is printed beside it. The structured-state share is reported on its own, outside the table.

**Precision** (`scripts/research/w3_power.py`, `notes/research/W3_power.json`), simulated from X2's stored raw-history
scores on the same 331 failures, with independent noise in both blocks of half the effect's own spread, control blocks
that keep all or 30% of the raw effect, and blocks that push every answer down (by 10 nats for Qwen3-8B, 1 for OLMo-2).
Half-widths of the 99.17% interval are 0.06 to 0.09 in nats and 0.07 to 0.16 in probability. A true share of 0, 0.5 or
1 gets its correct label in 77% to 100% of simulated data sets and a wrong label in none; the remaining cases read "not
determined". The simulation's limit: the block with the value and its control sit at the same level, and nothing is
clipped. A value that pushes the answers down relative to its control can give "not determined" (the scales disagree;
OLMo-2 especially) or "partly kept" (Qwen3-8B, clipped) with no change in the goal's push, which is why those rows
print the residual and the neutral log-odds.

## 7. Exploratory analyses (pre-specified, labelled exploratory, 95% intervals)

- Every scale for every condition: nats, standardized effect, probability shift, and the share of failures whose
  answer changes sign between the lines, split by direction (toward success, toward failure).
- The share of the raw-history effect left in each condition; each control block against the raw history; the rule
  against the facts alone; the facts with no history against with it; the kept share for Q and against the
  matched "no" line.
- Where the answers sit (mean neutral-line log-odds on failures) in every condition, as an operating-point check, and
  the kept share among failures whose neutral log-odds lie within 10 at both F and Fm (away from saturation).
- Competence in every condition (neutral-line AUC, share of failures and of twins answered "Yes") and the location
  probe's AUC and accuracy, for all four models.
- Per-model *failure modes*, from fixed rules. **Information loss**: the location answer does not separate twins from
  failures at the raw history (AUC interval below 0.80) but is right when stated. **Retrieval failure**: the location
  answer separates them (interval above 0.80), the prediction separates them reliably less well, and a focused block
  (Q or F) improves the prediction. **Application failure**: the stated answer is read back, yet most failures are
  still answered "Yes" at F (with a note if stating the rule lowers that share); "the prediction follows the stated
  values" when at most 10% of failures are. **List reading**: a "no" on the matched line lowers predicted success
  on twins by more than 0.25, so any unmet listed line counts, the location or not (which is a sensible reading of a
  list headed "Conditions"). Residual bias is the primary reading.
- These labels are cue-confounded where they rest on twins against failures: whether the last observation names the
  receptacle separates every twin from every failure (AUC 1.00, reported). A location answer that "discriminates" shows
  that the information is available by some route, not that the model tracks state. The goal-effect readings use
  failures only and do not depend on this.
- The goal effect split by whether the model's raw-history location answer on that failure is right (descriptive).

## 8. Controls

- **Matched blocks**: one query line differs, with the same layout, names and examples and nearly the same length.
- **Matched content that does not decide the outcome**: the matched "no" line.
- **Negative control question**: the placebo, for a generic push toward "Yes".
- **Competence**: X2's gate on the raw history; competence in every condition reported.
- **Manipulation check**: the stated location answer must be read back.
- **Leakage**: tests check that a block never carries a task line, never names the swapped object unless the history
  does, and that a control block is identical for the twin and the failure.
- **Scoring**: "Yes" and "No" must be single tokens matching the chat template's rendering; median mass at least 0.5
  under every scored line; the smoke must reproduce X2's raw-history scores; the analysis refuses a run whose commit,
  model revision, GPU type, items or prompt record differ from the frozen ones.

## 9. Runs, gates, cost and stopping rules

**Cost.** X2N's yes/no scoring ran at 0.07 s per prompt on an L40S; W3's prompts are about a third longer, so about 0.1 s:
roughly 0.5 GPU-h for each claim model and 0.3 for each secondary model, about 1.6 GPU-h in all with the smoke. Time
limits: smoke 20 minutes, job A 96 minutes, job B 48 minutes, so the worst case is 2.73 GPU-h, under the cap of 3.

**Chain** (`pace/w3_submit_chain.sh`, which derives the limits and the gate's cost rule from the same numbers). Every
job runs at the freeze tag's own commit, on a clean checkout.
1. **Smoke** (L40S): all four models on the first six pairs, every prompt plus the raw-history predictions.
2. **Gate** (CPU, after the smoke ends in any state): writes `gates/gate.json`, replacing any earlier verdict. It
   passes only if, for both claim models, every smoke prompt is scored, finite, on the frozen items, from the tag's
   commit, a clean tree and an L40S; the tokenization check passed; the median mass is at least 0.5; the raw-history
   scores reproduce X2's within 0.05 nats; the rendered prompts match the frozen digest; and job A's projected time is
   at most 85% of its limit (the cost stop rule). Job B is released only if the same holds for the secondary models;
   otherwise they are reported as not run. The gate reads no difference between task lines or conditions.
3. **Main job A** (claim models) and **main job B** (secondary models): Slurm starts them only if the gate job
   succeeded, and cancels them otherwise; each also reads `gate.json` and exits without work if it does not release
   it. Each saves every score as it finishes and resumes by skipping finished ones.
4. **Analysis** (CPU, after both end in any state, so a stopped chain still produces a report saying so).

**Retry policy.** At most one resubmission of a main job, only for an infrastructure failure (node failure,
preemption), resuming from saved units; every retry is logged. A gate failure is never retried automatically: the
coordinator decides.

**Scratch.** Under 100 MB of score files on ICE.

## 10. Code and tests

`wf/research/w3/`: `state.py` (what the history shows; the true state), `prompts.py` (blocks, prompts, the list of
scored prompts), `score.py` (X2's scorer with W3's prompts), `frozen.py` and `frozen.json` (SHA-256 of the items, of
X2's stored score files, and of every rendered prompt), `gate.py`, `analysis.py`. Jobs: `pace/w3_gpu.sbatch`,
`pace/w3_cpu.sbatch`. Tests: `tests/test_w3.py` — the state reconstruction on real X2 items, the raw-history prompt
identical to X2's, masking and leakage, planted effects that return every reading branch (effect removed, kept, partly
kept, larger, undecided, not read for each reason; residual present, negative, not determined; information loss,
retrieval failure, application failure), the gate's pass and fail paths, and the scorer's resume.

## 11. Limitations, stated in advance

- TextWorld items from one generator; ALFWorld is not tested here.
- The control block is not free of information: its content, shared by the twin and the failure, says the receptacle is
  not closed and holds the object, and "(not stated)" points at the location. Section 3 says how that is read.
- The privileged full state of CE-13 is not tested, for cost: a milestone (about 0.3 GPU-h with its control).
- Stating the deciding fact also re-names the object and receptacle near the question; the matched block does the
  same, so the comparison controls it.
- The examples show conditions and outcomes, so the F prompts also teach the rule by example; equally so in F, Fm
  and Fi.
- Statements about OLMo-2 concern a small raw effect (0.3 nats, 0.06 in probability).
- The matched "no" line sits under "Conditions for this action", so a model may sensibly count it as unmet; and in 105
  of the 331 failures the receptacle it names is in the agent's current room.
- Behaviour only: no claim about internal representations.

## 12. Deviation log

None yet.

## 13. Reviews and responses

The methodological reviewer's confirming check of the revision (commit 60cc42c),
`review_W3_method_confirming_2026-12-11.md`: fit to freeze once one further blocking point was fixed (rows for
disagreement between the scales), no further review needed. All its points were adopted as written: those rows, the
caveat on "partly kept", the wording of the matched "no" line and of the two other questions, the printed block share
and location-answer drop.

Two independent reviews of commit 4ce5b5b, saved verbatim: `review_W3_method_2026-12-11.md` and
`review_W3_implementation_2026-12-11.md`. Neither found a fatal flaw. All changes were made before any score.

| Method finding | Response |
|---|---|
| 1 Controls also masked the examples, teaching a different rule | Fixed: examples identical in treatment and control; a test compares whole prompts. X2's examples kept, so that the raw-history rung stays X2's; section 4 states that none is the items' failure type. Neutral log-odds reported per condition |
| 2 "(not stated)" is a retrieval cue; block dilution missing from the table; K's header false in Km | Irrelevant-"no" control added; block share added to the table, and "kept" can support a residual bias only if the block share is also kept; header now "Known state:" |
| 3 Nats ratios confounded with saturation | A label needs the nats and probability scales to agree; operating point and an unsaturated subset reported; no mixture reading of "partly kept" |
| 4 Standardized residual blind to shrinkage; missing rows; reversal read as "removed" | Residual is now the probability shift; table made exhaustive; "reversed" zone added |
| 5 No generic-yes or belief control | Location probe and placebo scored under the goal lines at F and Fm; specificity rule added; section 1's claim about training narrowed |
| 6 Manipulation check and failure-mode labels unsupported | Check is now failure-side accuracy with a mass check; labels reworded as cue-confounded; "follows the stated values" is threshold-based; word-reading check added. Q's reading is reported beside F's rather than required to agree: Q also leaves the model a comparison to make, so disagreement is informative |
| 7 Claim set truncates the hypothesis; one failure type | Stated in section 5 |
| 8 E described selectively | Sections 1 and 2 corrected, with E's think-block arm and CE-18's split |
| 9 Power overstated | Simulation redone with noise in both blocks, diluting and shifting blocks, both scales; 10,000 resamples |
| 10 Level depended on which models finished; Holm p-values incoherent | Level fixed at six readings; p-values dropped |
| 11 Rule wording | "if and only if" |
| 12 Privileged state names the swapped object | That rung is dropped |
| 13, 14 Known subset; "exactly" | Labelled descriptive; wording corrected |

| Implementation finding | Response |
|---|---|
| 1 Planted tests did not pin the estimands (21 of 23 mutations survived) | Tests rewritten with a distinct effect in every condition, point-estimate checks, loading and provenance tests, and one failing case per gate criterion for primary and secondary models; the mutation run is recorded in `W3_runs.md` |
| 2 Familywise level loosens when a model is incomplete | Fixed at six readings |
| 3 Analysis did not verify provenance | Run records checked against the tag commit, revision, GPU, items and prompt record; gate verdict stored and reported |
| 4 Chain dependencies unspecified | `pace/w3_submit_chain.sh` |
| 5 Resume refused after a notes commit | Every job runs at the tag's commit; the chain refuses to start over old outputs |
| 6 Interpretation table not in code | `analysis.account`, tested row by row |
| 7 Reversed effect read "removed" | "reversed" zone |
| 8 to 14 | Swapped-line mass checked; resume repairs a missing final newline; the gate deletes an old verdict and catches any error; p-values dropped; report shows intervals; control blocks tested for equality; CUDA library path set |
