# X1: does the goal cost discrimination in ALFWorld? Failures against matched success twins (design, 2026-12-06)

**Status.** This is the implementation design of stage X1 of `xenv_harmonized_design.md` (revised 2026-12-05). The
coordinator forwarded the user's approval of ranks 1–6 of that note's compute table. The design is not yet frozen.

It will be frozen at an annotated tag `research-X1-design-frozen-<date>` once three things are done:
1. the second-round review is forwarded and answered;
2. the CPU build has reported its twin counts;
3. the smoke readout has been recorded here.

Changes after the freeze go to the deviation log at the end, before the affected results are read. Shared rules:
`notes/research/README.md`.

**Code and tests.**
- Code: `wf/research/x1.py`, `pace/x1_cpu.sbatch`, `pace/x1_gpu.sbatch`.
- Tests: `tests/test_x1.py`, which runs the twin builder on the mock environment, mock scoring with resume, and
  planted readings.
- Branch: `research/X-items`. It merges Workstream C's frozen code (55815ee) and Workstream A's (d7d1ef1) unchanged.
- ICE checkout: `/storage/ice1/2/1/gmat3/research/X/code`, a separate clone. A's and C's checkouts are not touched.

## 1. Question

Claim **C2** is that the goal raises predicted success more on failing actions than on matched working ones, so it
makes the model worse at telling them apart. It has not been tested anywhere with matched items.

- In ALFWorld the 292 stored successes are unmatched. On the 37 that match, the effect is as large as on failures.
- In TextCraft and τ-bench the goal raised the AUC of successes against failures (`xenv_reanalysis_results.md`).

X1 asks whether, for the same action on the same object in the same game, the real task (instead of the swapped one)
lifts the failing version more than a version made to succeed. Claim **C1**, the lift on the failing version, is read
on the same items.

## 2. Items

**Failures.**
- Source: RQ2's primary population, replay-verified, with goal-agnostic histories and not at a shared spot. It comes
  from `rq12_transitions_s0`–`s2`, whose SHA-256s are checked against RQ2's `inputs.json`.
- Restriction: later-step (history length at least 1) `take X from R` failures whose object X is in R at reset.
- Sampling: up to 3 per game, drawn with a seed of 20261205 per game.
- On the archived data this gives **296 failures from 109 games**:
  - 279 where the agent is away from the receptacle;
  - 9 where it is at the receptacle but the receptacle is closed or its contents are known;
  - 6 where the agent's hands are full;
  - 2 where the agent has never moved.

**Why only these.** A twin must keep the failure's history goal-agnostic, so the history may never take, move, heat,
cool, clean or examine the goal's object, which is RQ2's population rule. A twin can therefore repair the state only
by:
- freeing the hands (moving a held, non-goal object to the current receptacle);
- going to R;
- opening R.

That repairs a failing `take X from R` exactly when X is in R. Every other verb in RQ2 (move, heat, cool, clean) fails
because the agent does not hold X. Repairing those needs `take X`, which breaks goal-agnosticism. Step-0 failures
cannot have a twin, because any repair adds steps. This is a **narrowing of the revised cross-environment design's
§3.1**, which planned every repairable verb and a step-0 stratum. It is recorded here before any X1 score.

**Twins** (`build_twin`, replayed from reset on the original AgentGym server: alfworld 0.3.3, TextWorld 1.7.0). For
each failure:
1. Replay the failure's prefix and check that it reproduces the stored history and the failure.
2. Free the hands if needed, then `go to R`, then `open R` if R is shown closed. Each step must succeed.
3. The twin's history is the failure's history followed by the repair steps and their real replies.
4. The same action must succeed: the reply starts with "You pick up".
5. A strict text-only checker (`success_determined`) must prove success from the visible history: the agent is at R,
   R is not closed, X is listed in R's seen contents, and the hands are empty.
6. The history must stay goal-agnostic for both the goal and the swapped object.

**The twin's task lines and candidates.**
- Task lines: the failure's aligned and swapped lines, unchanged; the neutral line "Your task is to: explore the room."
- Candidates: the real success reply and "Nothing happens.".
- Whether the twin's success reply equals the failure's stored success twin is recorded.

A failure whose twin is not built leaves the scored population, and the build report counts the reasons. Recorded for
every item:
- the failure reason;
- the repair kind;
- whether the swapped object is mentioned in the visible history;
- word overlap between task line and action.

## 3. Scoring

**F1, primary.**
- Prompt: the families prompt (RQ2's system text, three fixed examples, each model's chat template), through
  `wf.families.family_messages`, with the families tokenization gate before any score.
- Arms on every failure and twin: aligned, swapped and neutral as two-candidate scores, and the same three as anchored
  yes/no questions.
- Models:

| Model | Notes |
|---|---|
| Qwen3-8B | chat template with the empty think block, as RQ2 |
| Llama-3.1-8B-Instruct | — |
| Mistral-7B-Instruct-v0.3 | — |
| Gemma-2-9B-it | eager attention, system text folded into the first turn |
| OLMo-2-1124-7B-Instruct | pinned at C's revision |

The revised design's separate Qwen plain-text F1 arm is dropped. F2 scores Qwen3-8B without any template, which serves
the same purpose.

**F2, descriptive.**
- Format: Workstream C's raw transcript (`tx`), through C's renderer, sequence checks and scorer, unchanged.
- Checkpoints: Llama-3.1-8B base, OLMo-2-1124-7B base, Qwen3-8B-Base, Qwen3-8B, Llama-3.1-8B-Instruct.
- Task lines: aligned, swapped, neutral.

**Run requirements.**
- L40S only, the serve2 stack (torch 2.14.1+cu126, transformers 5.23.0), a clean tree.
- Each score is saved as it finishes, keyed by item and arm, and a job resumes from saved scores.
- `run_meta.json` records the commit, GPU, environment, revision and items SHA-256. A resume with a different one of
  these is refused.

## 4. Estimands and readings (fixed now)

The readouts are:
- R1, the full two-candidate score (co-primary);
- R2, yes/no (co-primary, subject to its validity gate);
- first token and continuation (secondary).

The estimands are those of `xenv_harmonized_design.md` §2:

- **C1:** the standardized aligned-minus-swapped effect on the failures, $d_z^{-}$.
- **C2, primary:**

$$\Delta\text{AUC} = \text{AUC}(\text{twins vs failures} \mid \text{aligned}) - \text{AUC}(\cdot \mid \text{swapped}).$$

- **C2, secondary:** the pooled-scale difference of mean shifts,

$$D = (\bar\Delta^{-} - \bar\Delta^{+}) / s_{\text{pooled}}.$$

Intervals come from a cluster bootstrap over games (2,000 resamples, seed 20261205), with both populations resampled
together.

**Readings per model and readout:**

| Claim | Reading | Rule |
|---|---|---|
| C1 | positive | 95% interval above 0.10 |
| C1 | negative | 95% interval below −0.10 |
| C1 | about zero | 90% interval within ±0.10 |
| C1 | not determined | otherwise |
| C2 | discrimination cost | $\Delta$AUC's 95% interval below 0 **and** $D$'s above 0 |
| C2 | favours successes | both reversed |
| C2 | no cost at this resolution | 90% interval of $\Delta$AUC within ±0.02 and of $D$ within ±0.15 |
| C2 | not determined | otherwise |

**Multiplicity.**
- Each label also needs its Holm-adjusted one-sided bootstrap p-value, tested against the label's margin: below 0.025
  for superiority labels, below 0.05 for the equivalence (two one-sided tests) labels.
- Holm runs over the **primary family**: competent models × {R1, R2} × the superiority tests. The equivalence tests
  form a separate family.

**Competence** (per model):
- **R1:** the neutral-task R1 AUC of twins against failures is at least 0.70 (0.75 as a sensitivity analysis), and R1
  is not degenerate: positive on at most 95% of failures and at least 5% of twins.
- **R2 validity:** the median yes-plus-no mass under the aligned and neutral lines is at least 0.5, and R2 is not
  degenerate.

A model or readout failing its gate is descriptive.

**Summary across models.** A DerSimonian–Laird random-effects mean of $d_z^{-}$, $\Delta$AUC and $D$ over the primary
set, read with the same zones. This summary is the X1 headline; per-model labels are secondary.

**Strata (descriptive):**
- mention-matched, where the swapped object is mentioned in the visible history;
- away-from-receptacle failures only.

**Sizing.** With 296 pairs from 109 games, the SD of $d_z^{-}$ is about 0.05–0.06 (from RQ2's scores,
`xenv_harmonized_design.md` §4). $\Delta$AUC's interval is expected near ±0.03 to ±0.04. So "no cost at this
resolution" is reachable only if the estimate is within about 0.01 of zero; "not determined" is the likely outcome of
a true null. This is stated before any score.

## 5. What X1 can and cannot show

**It can show** whether, for one action type (take from the right receptacle), the goal lifts a failing version more
than a working version of the same action, game and object.

**It cannot separate** the goal effect's dependence on outcome from the other differences between a failure and its
twin:
- The twin's history is one or two steps longer.
- It ends at the receptacle.
- It has just shown the object.

The failure's history shows the agent elsewhere. These are what make the twin's success visible, so they cannot be
removed. The away-from-receptacle stratum holds the failure cause fixed. Nothing here bears on other verbs or on step
0.

## 6. Jobs and cost

**Job plan.** At most 8 of this workstream's jobs are submitted at once.
1. One CPU build job (`x1_cpu.sbatch`, X1_MODE=build), resumable.
2. One GPU smoke job: 10 pairs, every F1 model and every F2 checkpoint. It reports only competence, masses, sequence
   lengths and timing, never an aligned-minus-swapped difference.
3. After the freeze, two GPU jobs for F1 (three models and two models) and one for F2.
4. One CPU analysis job.

**Cost estimate.**
- F1 per model: 592 items × (3 two-candidate arms × 2 passes + 3 yes/no passes), about 5,300 passes. At 0.15–0.26 s
  per pass that is about 0.25–0.4 GPU-h, plus loading: about 0.4–0.6 GPU-h. Five models make about 2–3 GPU-h.
- F2 per checkpoint: about 3,600 sequences at about 0.06 s, plus loading: about 0.2 GPU-h; five checkpoints make about
  1 GPU-h.
- **Total about 3.5–4.5 GPU-h**, below the 5.5–7.5 in the shared table because the population is smaller and has no
  step-0 stratum.

Gemma-2-9B-it is not in the shared cache, so its job downloads it to node-local disk and removes it.

## 7. Smoke readout

(To be recorded here before the full run.)

## 8. Deviation log

(Empty.)
