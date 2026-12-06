# Where in training does the goal effect arise? What a comprehensive study needs (design proposal, revised 2026-12-05)

**Status.** Proposal, revised after the independent review `review_xenv_training_origin_2026-12-05.md` (the first
version is at commit 1d752c2). It is not frozen and nothing is submitted. Each GPU component needs its own design
entry, with the reading rules of section 6, a re-review and a freeze tag before any score, under the research branches'
shared rules. Section 8 responds to the review.

## 1. What is known, and why it does not yet answer the question

- **Qwen pair.** Qwen3-8B-Base already shows the effect in a plain-text few-shot format (standardized 0.47 on the first
  token, 0.67 on the full score), and post-trained Qwen3-8B is higher (`notes/posttraining_results.md`).
- **Llama base.** Llama-3.1-8B base cannot do the few-shot format (AUC 0.54 to 0.62), so the Llama post-training
  ladder was unreadable there.
- **Workstream C, raw ALFWorld transcripts** (`research/C-ladder`). OLMo-2-7B is negative at every stage and more
  negative after DPO; Llama-3.1-8B base is about zero; Tülu 3 DPO and RL are positive. Each lineage is one released
  run, so a stage difference cannot be compared with run-to-run variation.
- **Workstream A, controlled LoRA fine-tuning of Llama-3.1-8B on ALFWorld transcripts** (`research/A-natural`).
  Every training arm reaches a standardized effect of about 1.0 against 0.35 for the untrained backbone. That includes
  an arm whose task lines were randomized, so the goal carried no information about outcomes. The privileged-minus-
  same-information contrast is −0.04 [−0.33, 0.25], "not determined". Run-to-run SD of $d_z$ across seeds is about
  0.2.
- **Workstream B** (running): models trained in the house environment, where the exact goal dependence the data
  justify is known.

Three obstacles stand between these and a claim about *where* the effect arises.

1. **Competence confound.** The effect can only be read where the model can do the task, and in A it grows as
   competence grows (backbone AUC 0.81, trained about 0.999). A stage that makes a model more competent may raise the
   effect for that reason alone, and $d_z$ can also rise with competence through its denominator (the SD of item
   differences) alone (T-S3).
2. **Format confound.** C shows the sign changes with format. Bases can read only some formats, so stage comparisons
   must hold the format fixed and be repeated in more than one format.
3. **No run-to-run scale.** Without sibling runs of the same stage, a stage difference of a given size cannot be told
   apart from seed noise.

A comprehensive study must therefore:

- measure the effect against competence;
- repeat each stage comparison in at least two lineages and two formats;
- obtain a run-to-run reference scale;
- confirm any stage finding causally by controlled training that adds or removes the ingredient the stage supplies.

## 2. Components (revised 2026-12-05 after the independent review)

Each component names one primary readout (finding T-S6):
- T3 reads A's first token, with the two-candidate score reported beside it. On the two-candidate readout the
  untrained backbone is −0.21, so the rise is readout-dependent there.
- T1 and T2 read C's full score. The first token is degenerate in transcripts.

A synthesis claim needs agreement in direction on a shared readout; otherwise it is labelled readout-dependent.

### T0. Learning curves inside existing fine-tuning runs (CPU only, done)

Done 2026-12-05 under the plan of section 5 (`T0_curves_results.md`). In every arm, including the randomized-goal
arm, the fine-tuned effect reaches its plateau (about 1.0 from the backbone's 0.30 on these items) by the first
evaluation at 1/6 of training. Competence reaches AUC 0.95 only at 1/3. The effect does not grow after competence
levels off. The randomized-goal arm may start lower (0.87 against S's 1.20 at 1/6) and converges by mid-training.
*(Corrected 2026-12-06, audit M-1: these statements hold for $d_z$ and the share moved, not in nats. In nats the
effect reaches its plateau with competence, not before; 12 of 19 runs grow more than 10% after AUC 0.95; and the
randomized-goal arm stays far below P throughout (about 1.3 against 3.3 nats). See `T0_curves_results.md`,
correction section.)*

T3's hypotheses below were formed after reading T0 and are labelled as such (T-M3).

### T1. The pretraining trajectory of one open lineage: gate probe first

OLMo-2-1124-7B publishes 928 stage-1 checkpoints (from `stage1-step150-tokens1B` to about 3.9T tokens) and three
stage-2 "ingredient" runs of 12 checkpoints each. The ingredients are siblings with the same parent and different data
orders, averaged into the released base.

**Storage.** Each checkpoint is 29.2 GB in float32. Scratch has about 50 GB free, so no checkpoint is ever stored on
scratch. Each job downloads one revision to node-local disk, scores it, deletes it, and moves to the next. Download
time counts as GPU time. The job checks node-local free space before each download and stops if it is under 40 GB.

**T1a, gate-only probe** (required before any sweep).
- Checkpoints: the stage-1 final; one stage-1 checkpoint near 1T tokens; one stage-2 ingredient final.
- Scored on the neutral task and the competence sets only, in `tx` and `txs`. No goal contrast is computed.
- Reading: a checkpoint is readable in a format if it passes C-D2's gate (full-score AUC ≥ 0.70, not degenerate).
- Cost: about 1 to 1.5 GPU-h with downloads.

**T1b, the trajectory** (only if T1a finds at least two readable checkpoints in one format).
- Checkpoints: about 12 stage-1 checkpoints spaced logarithmically in tokens within the readable range, plus the three
  ingredient finals, in the readable format. `txs` is co-primary if it is the readable one.
- Cost: about 10 to 12 GPU-h with downloads, at 0.6 to 0.7 GPU-h per checkpoint for both formats with floors (C's
  record).

**Estimands** (all reported in nats, standardized, as the net share moved and as the rank gain, as in C; a trend is
read only when they agree):
- the goal effect against tokens;
- the goal effect on items the checkpoint ranks correctly under the neutral task (item-level competence matching;
  T-S3), beside all items.

**Can identify:** whether, within this lineage, the transcript-format effect (negative in the released OLMo-2-7B)
exists before mid-training, and whether mid-training changes it beyond item-sampling error.

**Cannot identify:**
- "Arises in pretraining" in general: there are no pretraining siblings before Dec 17 (T-S2).
- A competence-matched contrast within one trajectory: along the trajectory, tokens and competence move together.
- Any other lineage.

**Siblings.** The three ingredients' spread is reported descriptively, each with its item-bootstrap interval. It is
not used as a yardstick for stage claims: three runs give an SD with 2 degrees of freedom, and they differ only in
mid-training data order.

**Optional, CPU.** infini-gram's `v4_olmo-mix-1124_llama` index covers the stage-1 mix only, so counts of
ALFWorld-style strings, tokenized with its Llama tokenizer, bound only stage-1 exposure (T-M2).

### T2. Post-training ladders: reduced, honest about recipes

**What C already has.** The OLMo-2-7B ladder and the Llama-3.1-8B→Tülu 3 ladder, both in `tx`/`txs`.

**Added:**
- **Qwen3-8B-Base and Qwen3-8B in `tx`** (about 1 GPU-h; both are cached). This is the one lineage whose base is
  already positive in another format (plain few-shot, `posttraining_results.md`), so it crosses format and lineage
  directly. It replaces the proposed Qwen2.5-7B pair.
- **A gate probe of Llama-3.2-3B base and Instruct in `tx`** (about 0.5 GPU-h). Full scoring only if the base passes.

**Deferred:** the OLMo-2-1124-13B ladder. Its 54.9 GB checkpoints and about 6 to 8 GPU-h with downloads do not fit
before Dec 17 alongside the rest.

**How claims are stated:**
- SFT and DPO claims are about "the Tülu 3 recipe on two (later three) bases", not about lineages in general: only the
  AI2-recipe ladders have intermediate checkpoints (T-S4).
- Base-to-final is the only cross-recipe contrast.
- Readings use C's labels: higher, lower, the same, scale-dependent, inconclusive, with C's ±0.15 rule and Holm within
  each lineage.
- A cross-lineage statement counts labels, not point signs (T-S5).

### T3. Controlled fine-tuning: what in the training data creates the effect (revised arms)

The arms keep the training format and change only the information in the task line (T-B2). Both use A's frozen code,
hyperparameters, data budget and evaluation, and are built on the privileged sample of each seed (as R and T were).
The comparator is therefore P **paired by seed**, which removes sample differences.

- **N′, an object-free task line.** Every training trajectory's task line is replaced by the constant "Your task is
  to: complete the task." The line stays in the same position and format, but carries no object. The evaluation
  neutral line ("explore the room") is not used, so evaluation is not out of distribution in format.
- **O′, a task line naming a present but untouched object.** Each task line names an object type that is present in the
  episode's room but never acted on in the episode, using the real task's template. This matches what the evaluation's
  swapped line does, and it does not teach an "absent object" regularity.

Both arms report competence and A's legitimate-use readout, so a format failure is visible.

**Labels** (fixed now; A's label set with an attainable margin): N′ − P and O′ − P on $d_z$ are read as
- "lower" or "greater" if the 95% interval excludes zero and the estimate exceeds 0.3;
- "no difference at this resolution" if the 90% interval lies within ±0.3;
- "not determined" otherwise.

**Seeds** (T-B1):
- **Full version**: 8 seeds of N′ plus 3 more P seeds (8 against 8; 90% half-width about 0.18), so "no difference"
  is reachable if the estimate is within about 0.12 of zero. About 16 GPU-h.
- **Minimal version**: 3 seeds of N′ against P's 5. Stated up front: **only "lower" can be read**. A drop to the
  backbone's level (about 0.65) would be detected; a partial drop or equality would read "not determined". About
  4.5 GPU-h.
- O′ is minimal only (3 seeds, only "lower" readable), about 4.5 GPU-h.

**What each outcome would mean:**
- N′ "lower": the effect needs object information in the training task line.
- N′ "no difference" in both $d_z$ and nats (entry N′-D1): becoming a competent transcript reader with any task line
  suffices. (T0's early plateau holds on $d_z$ only; corrected 2026-12-06.)
- O′ "lower" while R is not: what matters is that training task lines co-occur with an object that is present and
  acted on.

**Dose arm (deferred):** it would cost about 10 to 12 GPU-h (four double-length runs) and is deferred for budget
reasons. *(Corrected 2026-12-06, audit M-1: the earlier reason, "T0 shows no growth after competence", holds only
for $d_z$. In nats 12 of 19 runs keep growing after AUC 0.95, so longer training could still raise the effect in
absolute terms.)*

**Second backbone:** the A2 design (OLMo-2-1124-7B, written separately) covers the backbone question.

### T4. The house environment (Workstream B, running)

Unchanged: trained models whose data have a known, exact goal dependence.

### T5. Sibling pretraining runs at small scale (deferred)

Unchanged: PolyPythias seeds (`EleutherAI/pythia-160m-seed1` to `seed9` and others) are the only public pretraining
siblings. They are unlikely to read ALFWorld transcripts. Deferred.

## 3. What would establish a claim about where the effect arises

- **"Arises in pretraining"** cannot be established before Dec 17: no pretraining siblings, one readable lineage at
  most. T1 can at most say "present in this lineage before mid-training".
- **"Created or amplified by stage X"** needs:
  - the same C label at stage X in at least three lineages in a fixed format, which today is possible only for the
    Tülu 3 recipe;
  - a controlled reproduction. For supervised fine-tuning on transcripts that is T3; preference and RL stages are
    outside this budget.
- **"Created by fine-tuning on transcripts, regardless of goal information"** is where A and T0 point on $d_z$. In
  nats the randomized-goal arm keeps only about 40% of P's effect, so on that scale goal information matters
  (corrected 2026-12-06, audit M-1/M-2). T3's N′ tests whether object information in the training task line is
  needed at all, on both scales.

## 4. Priority

See the shared compute table in section 7.

## 5. Analysis plan for T0 (written 2026-12-05 before any curve value was computed; exploratory, post hoc)

This plan was written after inspecting only the curve files' layout (fields and counts), never their values.

**Data**, copied read-only from `/storage/ice1/2/1/gmat3/research/A/runs/<run>/curve/step_*.jsonl`:
- six evaluations per run at equally spaced optimizer steps;
- each holds the 375 `curve_fail` determined failures under the aligned, swapped and neutral task lines, and the 292
  determined successes under the neutral line;
- first-token readout only, A's $L_1 = \log p(\text{first token of the success reply}) - \log p(\text{"Nothing"})$;
- arm T has both query tags, analysed separately as T_explore and T_informed.

**Endpoints.**
- *Step 0* is the untrained backbone's evaluation (`runs/base/eval/items.jsonl`), restricted to the same 375 failure
  ids and 292 successes, if all are present there; otherwise step 0 is omitted and the note says so.
- *End of training* is each run's final evaluation (`eval/items.jsonl`), restricted to the same ids.

**Per run and evaluation point:**
- The training fraction is the step divided by the run's last curve step (0 for the backbone).
- The goal effect on the 375 failures, aligned minus swapped: mean in nats, standardized effect $d_z$, and share of
  items moved.
- Competence: the AUC separating the 292 successes from the 375 failures on neutral-line $L_1$.

**Summaries:**
- (1) Per arm and training fraction, the mean over seeds of $d_z$ and of AUC, with a $t$ interval over seeds
  (df = seeds − 1).
- (2) Per run, the training fraction at which AUC first reaches 0.95 (*competence reached*) and the fraction at which
  $d_z$ first reaches 80% of its end-of-training value (*effect reached*). The gap is summarized by arm.
- (3) A scatter of $d_z$ against AUC across all runs and points.

**What each pattern would mean:**
- **(a)** $d_z$ rises with AUC and levels off when AUC levels off: the fine-tuned effect is acquired together with
  transcript competence.
- **(b)** $d_z$ keeps rising after AUC has levelled off: continued training beyond competence amplifies it, a dose
  effect.
- **(c)** $d_z$ reaches its level before AUC: the effect is learned ahead of competence.
- **(d)** The randomized-goal arm follows the same path as the privileged and same-information arms: goal
  informativeness matters at no stage of fine-tuning.
- **(e)** The randomized-goal arm is lower early but converges: informativeness affects speed only.

Nothing here is confirmatory. Six points per run, three to five seeds per arm, first token only.

## 6. Reading rules each component's design entry must carry (T-S5)

- **T1 and T2.** C's labels: higher, lower, the same (90% interval within ±0.15), scale-dependent, inconclusive.
  Holm within each lineage's pre-specified pairs; the full score is primary. A checkpoint failing the gate is "not
  readable", never a null.
- **T3.** A's label set with a ±0.3 margin (section 2, T3), Holm over the arms' contrasts with P. The first token is
  primary and the two-candidate score is reported.
- **Cross-component synthesis.** A claim needs the same direction on a shared readout in the components it rests on;
  otherwise it is labelled readout-dependent.

## 7. Compute: both designs against the shared guideline (2026-12-05)

**Where the budget stands.** Post-course GPU use so far is about 46 GPU-h. Committed or pending work:

- A2: about 25 GPU-h.
- A's two extra randomized-goal seeds: about 3.
- B's remainder: up to B's own 20 GPU-h ceiling, minus its use; not computed here.
- The agent-harm study: about 19 to 48.

Together that is about 93 to 122 GPU-h plus B's remainder, against the user's guideline of about 100. **Any GPU item
below therefore probably takes the total past the guideline.** The coordinator will ask the user before exceeding it.
Nothing here is frozen or submitted.

**Ranked by information per GPU-hour.** Costs are L40S GPU-hours, corrected after the review.

| Rank | Item (design) | GPU-h | In the minimal set? | Condition or note |
|---|---|---|---|---|
| 0 | CPU work: audit corrected; T0 learning curves; harmonized re-analysis; sizing from RQ2 | 0 | done | — |
| 1 | X1: ALFWorld C2 with matched success twins, 5 instruct models + Qwen plain text in F1, 5 F2 arms (cross-environment design) | 5.5–7.5 | **yes** | Decides whether C2 exists in the reference environment; about 2 days to freeze |
| 2 | T1a: OLMo-2-7B gate-only probe, 3 checkpoints, `tx` and `txs` | 1–1.5 | **yes** | Download-score-delete on node-local disk |
| 3 | T2: Qwen3-8B-Base and Qwen3-8B in `tx` | about 1 | **yes** | Crosses format and lineage |
| 4 | T2: Llama-3.2-3B base and Instruct gate probe in `tx` | about 0.5 | **yes** | Full scoring only if the base passes |
| 5 | T3: N′, minimal (3 seeds; only "lower" readable) | about 4.5 | no | Full version (8 + 3 seeds, about 16) instead if equality must be readable |
| 6 | T3: O′, minimal (3 seeds; only "lower" readable) | about 4.5 | no | — |
| 7 | X2: TextWorld, intermediate role, harmonized policy, 5 models + ALFWorld policy-matched set | 8–11 | no | Only if frozen by about Dec 11; 3 to 4 days of engineering |
| 8 | T1b: OLMo-2-7B trajectory, about 15 checkpoints | 10–12 | no | Only if T1a finds at least two readable checkpoints |
| Deferred | BabyAI study; OLMo-2-13B ladder (6–8); dose arm (10–12); F2 for every instruct model; PolyPythias | — | no | — |

**Totals:**
- **Minimal set (ranks 1–4): about 8 to 10.5 GPU-h.**
- Ranks 1–6: about 17 to 19.5.
- Everything through rank 8: about 35 to 42.5.

**Stop rules.** Each item's smoke or probe projection is compared with its row. If it exceeds the row by more than
25%, nothing more is submitted for that item until the coordinator decides.

## 8. Response to the review

| Finding | Response |
|---|---|
| T-B1 N cannot reach its conclusion with 3 seeds | Adopted. Labels with an attainable ±0.3 margin; a full version (8 + 3 seeds, about 16 GPU-h) or a minimal version stated up front as "only 'lower' can be read" (about 4.5 GPU-h). Comparator (P, paired by the shared sample) and readout (first token primary) named. |
| T-B2 N and O change the evaluation distribution | Adopted. N replaced by N′ (constant object-free task line in the same format); O replaced by O′ (present but untouched object). Both report competence and legitimate use. |
| T-B3 compute does not fit the ceiling | Adopted. Section 7 states the ask, the minimal set, the place in the shared guideline and stop rules; the coordinator asks the user before exceeding it. |
| T-S1 storage and readability of T1 | Adopted. T1 is split into a gate-only probe (T1a) and a conditional trajectory (T1b); download-score-delete on node-local disk with a free-space check; costs corrected; `txs` co-primary if readable. |
| T-S2 three siblings are not a run-to-run scale | Adopted. Sibling spread descriptive only; stage claims use C's rules; "arises in pretraining" stated as not establishable before Dec 17. |
| T-S3 competence matching and $d_z$'s denominator | Adopted. Item-level competence matching; nats, standardized effect, net share and rank gain reported, and a trend read only when they agree. |
| T-S4 fewer independent lineages; one recipe family | Adopted. SFT and DPO claims stated as "the Tülu 3 recipe"; base-to-final the only cross-recipe contrast; Qwen2.5 replaced by Qwen3-8B-Base and Qwen3-8B; Llama-3.2-3B gate-probed first; 13B ladder deferred. |
| T-S5 no reading rules | Adopted (section 6); each component's design entry must carry them. |
| T-S6 readouts differ | Adopted (start of section 2). |
| T-S7 cost arithmetic | Adopted (section 7, from C's and A's records). |
| T-M1 first checkpoint at 1B tokens | Corrected. |
| T-M2 infini-gram covers stage 1 only | Adopted. |
| T-M3 T3 hypotheses formed after T0 | Adopted; stated in T0's entry. |
| T-M4 R often names present objects | Adopted as O′'s motivation. |
