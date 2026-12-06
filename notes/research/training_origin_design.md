# Where in training does the goal effect arise? What a comprehensive study needs (design proposal, 2026-12-05)

**Status.** Proposal, not frozen, nothing submitted. Each part below needs its own design entry, one independent review
and a freeze tag before any score, under the research branches' shared rules.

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
   effect for that reason alone.
2. **Format confound.** C shows the sign changes with format. Bases can read only some formats, so stage comparisons
   must hold the format fixed and be repeated in more than one format.
3. **No run-to-run scale.** Without sibling runs of the same stage, a stage difference of a given size cannot be told
   apart from seed noise.

A comprehensive study must therefore:

- measure the effect against competence;
- repeat each stage comparison in at least two lineages and two formats;
- obtain a run-to-run reference scale;
- confirm any stage finding causally by controlled training that adds or removes the ingredient the stage supplies.

## 2. Components

### T0. Learning curves inside existing fine-tuning runs (CPU only)

Workstream A evaluated every run at intermediate steps on `curve_fail` (375 failures) and the successes. Plotting each
arm's standardized effect against its AUC over training shows whether the effect rises with competence, after it, or
independently, and whether the randomized-goal arm follows the same path.

Descriptive and post hoc, since the frozen A design reports curves without a rule. Cost: 0 GPU-h.

### T1. The pretraining trajectory of one open lineage, with sibling mid-training runs

OLMo-2-1124-7B publishes 928 stage-1 pretraining checkpoints (every 1,000 steps, 5B to about 3.9T tokens) and three
stage-2 mid-training "ingredient" runs with 12 checkpoints each. The three ingredients are siblings: same parent,
different data orders, averaged into the released base (Hugging Face refs, checked 2026-12-05). OLMo-2-1124-13B
publishes 646 stage-1 and 71 stage-2 checkpoints across four ingredients.

**Design.** Score, with Workstream C's frozen scorer, items and C-D2 gate:
- about 12 stage-1 checkpoints spaced logarithmically in tokens;
- the final checkpoint of each of the three stage-2 ingredients;
- the released base;
- formats `tx` and `txs`.

**Estimands.**
- The goal effect against tokens and against full-score AUC.
- The step at which competence first passes the gate.
- The sign and size of the effect at matched competence (checkpoints binned by AUC).
- The spread among the three stage-2 siblings, as a run-to-run reference for stage differences.

**Can identify:** when in pretraining the transcript-format effect appears relative to competence; whether mid-training
changes it beyond sibling spread.

**Cannot identify:** which data cause it; whether other lineages behave alike.

**Cost.** C measured about 0.4 GPU-h per 7B checkpoint for both formats with floors. 16 checkpoints is about 7 GPU-h;
a minimal 8 checkpoints is about 3.5 GPU-h. Early checkpoints will fail competence, which is itself a result.

**Optional, CPU.** OLMo's pretraining data are public. An n-gram count service over that corpus (for example
infini-gram) could count ALFWorld-style transcript strings ("Nothing happens.", "You arrive at") to bound how much
in-domain text the base saw. These are generic strings and carry no private information.

### T2. Post-training ladders across lineages and formats

**Checkpoints.**
- OLMo-2-1124-13B: base, SFT, DPO, Instruct (all public).
- Qwen2.5-7B base and Instruct.
- Llama-3.2-3B base and Instruct.

Added to C's OLMo-2-7B and Tülu ladders, this gives four lineages.

**Formats.** Each checkpoint is scored in `tx`. Each post-trained checkpoint is also scored in its own chat template
with RQ2's instruction prompt. That separates "the stage changed the effect" (same format) from "the format changed it"
(same checkpoint).

**Reading.** A stage direction counts as general only if it has the same sign in at least three of four lineages in the
same format, and exceeds the T1 sibling spread.

**Cost.**
- About 0.5 GPU-h per 7B checkpoint per two formats; 13B about twice that.
- About 8 checkpoints in all, about 6 GPU-h, plus 13B premium: about 8 GPU-h.

**Can identify:** whether the stage pattern is lineage-specific.

**Cannot identify:** whether a stage's objective or its data is responsible.

### T3. Controlled fine-tuning: what in the training data creates the effect

A has already shown that fine-tuning on transcripts raises the effect whether or not the goal is informative. The next
contrasts separate the remaining candidates. Each uses A's frozen code, hyperparameters, data budget and evaluation,
with 3 seeds per arm.

- **N, no task line in training.** Trajectories with the task line removed; the task line appears only at evaluation.
  If N reaches the same effect, the effect comes from becoming a competent transcript reader plus the pretrained
  prior, not from learning to condition on task lines.
- **O, task line naming absent objects.** The task line is kept but always names an object type not present in the
  episode's room. This separates "the task line co-occurs with objects that exist" from mere presence of a task line.
  R randomized task lines across episodes, but a random task often still names an object present in the room.
- **Dose.** A's curve evaluations (T0) plus one longer-training arm (four passes instead of two) for P and S, testing
  whether the effect keeps growing after competence saturates.

**Second backbone.** The same arms on OLMo-2-1124-7B (design A2, being written separately) test whether the
fine-tuning amplification holds in a lineage whose untrained transcript effect is negative.

**Cost.** About 1.5 GPU-h per Llama run (measured in A). N and O at 3 seeds each is about 9 GPU-h; the dose arm at 2
seeds each for P and S is about 9 GPU-h at double length.

**Detectability.** With 3 seeds per arm and run-to-run SD about 0.2, only differences of about 0.45 in $d_z$ or more are
reliably detected. N or O near zero (against about 1.0 in the other arms) would be detected easily; a partial
reduction might not be.

### T4. The house environment (Workstream B, running)

Trained models whose data have a known, exact goal dependence. B asks whether models learn that amount, more, or
generalize it to settled cases. It is the only component with a computable "correct" answer, and it complements T3:
B controls the data-generating process exactly, T3 uses natural ALFWorld transcripts.

### T5. Sibling pretraining runs at small scale (deferred)

The PolyPythias release gives ten pretraining seeds of Pythia models from 14M to 410M parameters (for example
`EleutherAI/pythia-160m-seed1` to `seed9`), each with intermediate checkpoints. That is the only public source of true
pretraining run-to-run variation. Models this small are unlikely to pass competence on ALFWorld transcripts. They could
be read only in a much simpler format, such as the house environment's short targets, after a competence probe.

Deferred: low expected information per GPU-hour before Dec 17.

## 3. What would establish a claim about where the effect arises

- **"Arises in pretraining"** needs all of:
  - the effect present at matched competence in base checkpoints of at least two lineages, in a format the base can
    read;
  - its emergence located on a pretraining trajectory (T1);
  - stability across sibling runs.
- **"Created or amplified by stage X"** needs all of:
  - the same signed change at stage X in at least three of four lineages in a fixed format (T2);
  - a change larger than the sibling spread (T1);
  - a controlled reproduction in which adding the stage's ingredient to a fixed checkpoint produces the change (T3 for
    supervised fine-tuning on transcripts; preference and RL stages would need their own controlled runs, which are
    outside this budget).
- **"Created by fine-tuning on transcripts, regardless of goal information"** is where A already points. T3's N arm
  decides whether a task line in training is needed at all.

## 4. Priority and cost before ICE access ends (Dec 17)

Costs are L40S GPU-hours, from measured rates in Workstreams A and C.

| Component | GPU-h | Engineering | Information gain per GPU-h | Recommendation |
|---|---|---|---|---|
| T0 learning curves in A | 0 | Hours | High: within-run trajectory, competence vs effect, already computed | Do now |
| T3 arm N (no task line), Llama, 3 seeds | about 4.5 | Small: one data transform in A's arms | High: decides whether a task line in training is needed | First GPU item |
| T1 OLMo-2-7B pretraining trajectory + stage-2 siblings, minimal 8 checkpoints | about 3.5 (7 for 16) | Small: C's code, new revision list | High: cheap; gives the run-to-run scale every stage claim needs | Second |
| T3 arm O (absent-object task lines), 3 seeds | about 4.5 | Small | Medium-high | Third |
| T2 four-lineage ladders, two formats | about 8 | Small-medium: templates for new lineages | Medium: replication of stage direction | Fourth, if budget allows |
| T3 dose arm | about 9 | Small | Medium | Optional |
| T5 PolyPythias | uncertain | Medium | Low before Dec 17 | Defer |

The harmonized cross-environment test (`notes/research/xenv_harmonized_design.md`; about 14 GPU-h minimal, 32 full,
with 4 to 6 days of engineering) answers a different question, generality across environments. It competes for the
same days and queue.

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
