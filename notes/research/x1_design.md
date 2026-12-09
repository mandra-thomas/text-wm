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
- In TextCraft and τ-bench the pooled analysis found the goal raising the AUC of successes against failures. *(Corrected
  2026-12-06, audit C-1: that came from pooling unmatched items. Matched within role or within order, the changes are
  small and mixed: about zero for Qwen, small positive for some models, one small negative cell. C2 is not determined
  there. See `xenv_reanalysis_results.md` on branch `research/generalization`, matched section.)*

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

**Repair table** (review 2, B1). The builder never edits an earlier step: it only **appends** repair steps after the
failure's last step, so the action string is identical in failure and twin, and so are the receptacle token and the
task lines. Absent-object failures (object not at the action's receptacle) are not eligible, because repairing them
needs the agent to carry the goal object.

| Failure cause (RQ2 label), eligible take failures | Repair appended after the last step | Action tokens changed | Steps added |
|---|---|---|---|
| away_from_receptacle, hands empty | `go to R`; then `open R` if the arrival shows R closed | none | 1 or 2 |
| away_from_receptacle, hands full | `move H to <current receptacle>`, `go to R`, then `open R` if closed; if the game refuses the first move (an object the receptacle cannot hold, such as a towel in a sinkbasin), `go to R`, `open R` if closed, then `move H to R` | none | 2 or 3 |
| away_from_receptacle_never_moved | `go to R`; then `open R` if closed | none | 1 or 2 |
| contents_or_open_state (at R, R shown closed) | `open R` | none | 1 |
| hands_full (at R) | `move H to R` | none | 1 |

| Not eligible (later-step RQ2 failures) | Reason |
|---|---|
| take, object not in R at reset | needs carrying the goal object (breaks goal-agnosticism) |
| move, heat, cool, clean (every cause) | the agent does not hold the goal object; the repair needs `take` of it |
| step 0 (any verb) | any repair adds steps |

A twin is **discarded**, and counted by reason, if any of the following holds:
- the prefix replay does not reproduce the stored history (`prefix_replay_mismatch`);
- the failure does not recur (`failure_not_reproduced`);
- a repair step returns "Nothing happens." or ends the episode (`repair_failed:<verb>`);
- the repaired history does not extend the failure's history verbatim (`history_not_extended`);
- the action fails in the repaired state (`twin_action_failed`);
- the strict checker does not prove success (`success_not_determined`);
- the repaired history acts on the goal object or the swapped object (`twin_history_not_goal_agnostic`). This also
  enforces review 2's M1: the same swapped object stays eligible for `pick_swap` in both histories, because the
  repair never acts on it and does not change the action or its receptacle.

**Dry run** (review 2, B1). The CPU build job builds a twin for **every** eligible later-step failure (497 on the
archived data), not only the 296 sampled. It writes `build_report.json` with:
- pass counts by verb and cause for all later-step primary failures;
- repair kinds;
- the number of history steps added.

The report is committed to section 7 before the freeze. The sample itself is drawn before any twin is built (per-game
seed) and does not depend on which twins pass.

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
- the number of goal-object mentions in each history (review 2, S2): every twin mentions the goal object, because
  success must be visible, while a failure's history may not;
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
| OLMo-2-1124-7B-Instruct | pinned at C's revision |

**Changes made before the freeze (2026-12-06).**
- **Gemma-2-9B-it is not scored.** It is a gated repository, its weights are no longer in any cache on ICE (only
  tokenizer files remain), and ICE holds no Hugging Face credentials. F1 therefore has four models from four
  developers.
- **Qwen3's document-start token in F2.** Qwen3's tokenizers define no `bos_token`, so F2's Qwen checkpoints start
  each sequence with `<|endoftext|>` (`wf.research.probe.ensure_doc_start`), recorded in `run_meta.json`.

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

## 4. Estimands and readings (fixed now; revised after review 2)

**Readouts.**
- R1, the full two-candidate score, and R2, yes/no, are co-primary.
- First token and continuation are secondary.

**Population.** The matched pairs: each later-step failure with its twin. A failure without a twin is not scored.

**Estimands** (`xenv_harmonized_design.md` §2):

- **C1:** the standardized aligned-minus-swapped effect on the failures, $d_z^{-}$.
- **C2, primary:**

$$\Delta\text{AUC} = \text{AUC}(\text{twins vs failures} \mid \text{aligned}) - \text{AUC}(\cdot \mid \text{swapped}).$$

  The AUC under the aligned, swapped and neutral lines is reported in every cell.
- **C2, secondary:** the pooled-scale difference of mean shifts,

$$D = (\bar\Delta^{-} - \bar\Delta^{+}) / s_{\text{pooled}}.$$

- **Within-pair secondary** (review 2, S1), not bounded by the AUC ceiling: for pair $i$, with $L^{+}$ the twin's and
  $L^{-}$ the failure's score,

$$m_i = \bigl(L^{+}_{i,\text{al}} - L^{-}_{i,\text{al}}\bigr) - \bigl(L^{+}_{i,\text{sw}} - L^{-}_{i,\text{sw}}\bigr) = \Delta^{+}_i - \Delta^{-}_i.$$

  It is reported in nats and standardized. A negative mean says the goal narrowed the margin between matched working
  and failing actions.

**Bootstrap** (review 2, S4). One game-cluster bootstrap (2,000 resamples, seed 20261205) is drawn once and applied to
every model, readout and stratum, so all intervals use the same resampled games.

**Readings** (each label also needs its Holm-adjusted p-value):

| Claim | Reading | Rule |
|---|---|---|
| C1 | positive | 95% interval above 0.10 |
| C1 | negative | 95% interval below −0.10 |
| C1 | about zero | 90% interval within ±0.10 |
| C1 | not determined | otherwise |
| C2 | C2 at AUC ceiling | swapped-line AUC point estimate at least 0.98; checked first, and the cell never reads "no cost" (review 2, S1) |
| C2 | discrimination cost | $\Delta$AUC's 95% interval below 0 **and** $D$'s above 0 |
| C2 | favours successes | both reversed |
| C2 | no cost at this resolution | 90% interval of $\Delta$AUC within **±0.03** and of $D$ within ±0.15 |
| C2 | not determined | otherwise |

The $\Delta$AUC margin was widened from ±0.02 (review 2, S5): ±0.03 is about what moving from 0.95 to 0.92 means for a
verifier at a fixed operating point. With an expected 90% half-width near 0.025, the label is reachable only if the
estimate lies within about 0.005 of zero, so "not determined" is the likely reading of a true null. This is stated
before any score.

**Primary family** (review 2, S3 and S4).
- **Primary quantity:** the summary across models, the unweighted mean of each per-model quantity over the primary set,
  with its interval from the joint bootstrap. The between-model SD is reported descriptively.
- **Hypotheses:** {C1, C2} × {R1, R2}, which gives eight superiority tests (C1 positive and negative; C2 cost and
  favours successes). They are Holm-adjusted together, with one-sided α = 0.025 for each test.
- **Equivalence tests** (C1 about zero, C2 no cost) × {R1, R2} form a separate Holm family at α = 0.05.
- **Two-part labels:** a label that requires two conditions (C2's) uses the larger of its two one-sided p-values
  (intersection-union test). An equivalence label uses the largest of its one-sided p-values.

**Secondary family.** Per-model labels (primary-set models × {R1, R2}), Holm-adjusted separately with the same rules.

**Competence** (review 2, M2). Each gate is computed per model and readout, on the matched pairs (later-step failures
against their twins), under the neutral line.
- **R1:** AUC of at least 0.70 (0.75 as a sensitivity analysis), and not degenerate: positive on at most 95% of
  failures and at least 5% of twins.
- **R2:** the same, plus a median yes-plus-no mass of at least 0.5 under the aligned and neutral lines.

The primary set for a readout is the F1 models passing that readout's gate. F2 is descriptive.

**Strata (descriptive), each with at least 20 pairs:**
- failures whose visible history mentions the goal object (review 2, S2);
- swapped object mentioned (mention-matched);
- away-from-receptacle failures.

**Reconciliation (review 2, M4).** The results note will set X1 beside the agent-harm branch's Stage 1b finding: an
AUC fall of 0.12 to 0.17, on a different population (agent candidates) and readout (yes/no in chat format).

**Sizing.** With about 296 pairs from 109 games, the SD of $d_z^{-}$ is about 0.05–0.06 (from RQ2's scores), and
$\Delta$AUC's 95% interval is expected near ±0.03.

## 5. What X1 can and cannot show

**X1's C1 is not comparable to RQ2's** (audit m-4, recorded 2026-12-06 before any X1 score). The sampled failures are
a high-effect subset of RQ2, computed on RQ2's stored scores (post hoc, from data already read):

| Model, readout | X1's 296 failures | RQ2's other 3,856 later-step failures |
|---|---|---|
| Qwen3-8B, first token | 1.19 | 0.73 |
| Qwen3-8B, full score | 1.07 | 1.01 |
| Llama-3.1-8B, first token | 0.99 | 0.60 |
| Llama-3.1-8B, full score | 1.25 | 0.81 |

X1's C1 describes later-step take failures whose object is at the receptacle, nothing broader.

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
3. After the freeze, one GPU job for F1 (four models) and one for F2 (five checkpoints).
4. One CPU analysis job.

**Cost estimate.**
- F1 per model: 592 items × (3 two-candidate arms × 2 passes + 3 yes/no passes), about 5,300 passes. At 0.15–0.26 s
  per pass that is about 0.25–0.4 GPU-h, plus loading: about 0.4–0.6 GPU-h. Four models make about 1.6–2.4 GPU-h.
- F2 per checkpoint: about 3,600 sequences at about 0.06 s, plus loading: about 0.2 GPU-h; five checkpoints make about
  1 GPU-h.
- **Total about 3.5–4.5 GPU-h**, below the 5.5–7.5 in the shared table because the population is smaller and has no
  step-0 stratum.



## 7. Dry run of the twin builder (recorded before the freeze)

**Source.** CPU job 7587953 at commit 5f42438, on ICE's coc-cpu partition, 1 h 47 min. The report is copied verbatim
to `notes/research/x1_build_report.json`. The items file is
`/storage/ice1/2/1/gmat3/research/X/x1/items/items_x1.jsonl`, SHA-256
`bbd9eff505588e71871b39c7edbe7c9c8f4ca6fea9542711a8ee26ddb2c819f2`. No model was loaded and no score exists.

**Coverage of RQ2's later-step primary failures.**
- There are 4,152 such failures; 497 are eligible (later-step take with the object in R at reset).
- Twins were built for **477 of the 497 eligible (96%)**. All 20 failures are `repair_failed:move`: the agent held an
  object that the game would not let it put down, either where it stood or at R.

**By verb and cause** (later-step primary failures):

| Verb, cause | n | Twin built | Not built | Ineligible |
|---|---|---|---|---|
| take, away from receptacle | 918 | 460 | 14 | 444, object not in R |
| take, never moved | 5 | 2 | 0 | 3, object not in R |
| take, contents or open state | 1,107 | 12 | 0 | 1,095, object not in R |
| take, hands full | 177 | 3 | 6 | 168, object not in R |
| move (every cause) | 1,206 | — | — | needs the goal object |
| heat, cool, clean (every cause) | 739 | — | — | needs the goal object |

**Repairs.**
- Steps added to the history: 1 in 392 twins, 2 in 65, 3 in 20.
- Repair kinds: go to 377; go to + move 32; move + go to 17; go to + open 16; move + go to + open 13; open 12;
  go to + open + move 7; move 3.
- The twin's success reply equals the failure's stored success twin in every case (0 mismatches).

**The pre-specified sample.**
- 296 failures from 109 games.
- **289 matched pairs from 108 games**; 7 failures without a twin, all in one game (valid_unseen/90).
- Only 14 of the 289 failures mention the goal object in their visible history. The S2 stratum ("failures whose
  history mentions the goal object") therefore has fewer than the 20 pairs the analysis requires. It is reported as a
  count only, and the mention question cannot be bounded in X1. This is stated before any score.

## 7a. Smoke readout (2026-12-09)

**Jobs.** F1 chat smoke 7633732 (03:49–03:55 EST) and F2 transcript smoke 7633733 (03:54–04:01), both at 88f94a7
(X1-D7) on L40S; gate 7633734: **pass**, nothing missing, no problem; items SHA-256 c8f8eaf3… (v2). The smoke covers
the first 10 pairs: 30 items (failures, twins, mention-matched failures). Only competence, masses, lengths and timing
are read; no aligned-minus-swapped difference was computed or looked at.

**Counts.** Every F1 model: 180 of 180 records (30 items × 6 arms), all finite. Every F2 checkpoint: 30 of 30 items with
all three task lines, all finite. Qwen checkpoints in F2 use `<|endoftext|>` as the document-start token, as specified.

| F1 model | Neutral AUC, twins vs failures | vs mention-matched | First-token mass (median) | Yes/no mass (median) | Success text tokens (median) | Smoke wall time |
|---|---|---|---|---|---|---|
| Qwen3-8B | 1.00 | 0.73 | 1.00 | 1.00 | 14 | 89 s |
| Llama-3.1-8B-Instruct | 1.00 | 0.83 | 0.99 | 1.00 | 14 | 45 s |
| Mistral-7B-Instruct-v0.3 | 0.91 | 0.43 | 0.96 | 1.00 | 14.5 | 45 s |
| OLMo-2-1124-7B-Instruct | 1.00 | 0.51 | 0.92 | 0.99 | 14 | 42 s |

| F2 checkpoint | Neutral AUC, twins vs failures | First-token mass (median) | Prompt tokens (median) | Smoke wall time |
|---|---|---|---|---|
| Llama-3.1-8B base | 0.72 | 0.72 | 330 | 34 s |
| OLMo-2 7B base | 0.74 | 0.72 | 330 | 267 s |
| Qwen3-8B-Base | 0.73 | 0.85 | 331 | 31 s |
| Qwen3-8B | 0.85 | 0.85 | 331 | 32 s |
| Llama-3.1-8B-Instruct | 0.89 | 0.89 | 330 | 32 s |

The AUCs are on 10 pairs and decide nothing: the competence gates are applied by the analysis on every pair.

**Cost stop rule (X1-D8).** The F1 method of X1-D8 reads the scorer's elapsed time at 200 scored arms; the smoke scored
only 180 per model, so that line was not printed. The rule is still decidable: counting each model's whole wall time
as scoring bounds X1-D8's projection from above whatever the split between loading and scoring (loading plus 5,202
arms at the rate is at most the wall time × 5,202 / 180). Upper bounds, F1 (867 items × 6 = 5,202 arms per model):
Qwen 0.71 h, Llama 0.36 h, Mistral 0.36 h, OLMo 0.34 h, **1.77 GPU-h** for four models. F2 (wall time plus 5,202
sequences × 0.09 s = 468 s per checkpoint): 0.14, 0.20, 0.14, 0.14 and 0.14 h, **0.76 GPU-h**. Job set-up adds about
0.03 h. **Projected total at most about 2.6 GPU-h, under the 5.6 GPU-h cap: the full run may be submitted.** The F1
projection (at most 1.8 h for four models in one job) is under X1-D8's 3.5 h split threshold, so F1 runs as one job.
(OLMo-2 7B base's 267 s in F2 includes a weight copy to the node, which the full run repeats once.)

## 7b. Response to review 2 (`review2_xenv_training_origin_2026-12-06.md`)

| Finding | Response |
|---|---|
| B1 repair per cause; absent-object twins; dry run | Repair table in §2. Repairs are appended, never edits, so the action is identical. Absent-object failures are ineligible. A dry run on all 497 eligible failures is committed in §7 before the freeze. |
| S1 AUC ceiling | AUC under all three lines reported; ceiling rule at a swapped-line AUC of 0.98; within-pair margin change $m_i$ as secondary. |
| S2 goal-object mention | Mention counts recorded for both histories; C2 also reported within failures whose history mentions the goal object. |
| S3 Holm details | Primary family = the summary's {C1, C2} × {R1, R2}; two-part labels take the larger p-value; per-model labels form a separate family. |
| S4 correlated models | Summary = unweighted mean over the primary set, with its interval from one joint game bootstrap; between-model SD descriptive. |
| S5 equivalence margin | ±0.03 for $\Delta$AUC, justified above; its limited reachability stated. |
| M1 same swapped object | Enforced through the goal-agnosticism check on the twin's history (repairs never act on it). |
| M2 competence population | Named (§4). |
| M4 reconciliation with Stage 1b | Promised for the results note. |
| M5 node-local cache cleanup | `x1_gpu.sbatch` downloads to node-local disk and removes it in an exit trap. |

## 8. Deviation log

- **2026-12-06, before the freeze, builder fallback for full hands.** The first dry-run job (7587865) built 21 twins
  from its first 28 failures. The other 7 were all `repair_failed:move`: the agent held an object that the receptacle
  it stood at cannot hold (a towel at a sinkbasin). A fallback was added: the agent goes to R, opens it if closed, and
  puts the held object down at R. The job was cancelled, and its partial output was kept as
  `build_raw.superseded_7587865.jsonl`. The dry run was restarted from scratch in a separate ICE clone
  (`research/X/code_x1`), so the pending probe and N′ jobs keep their frozen checkout. No score existed.
- **X1-D1 (2026-12-06, after the freeze tag, before any X1 score; audit M-3).**
  - **Problem.** The primary summary averaged per-model $\Delta$AUC and $D$ over every competent model, including
    models at the AUC ceiling, and applied the 0.98 ceiling test to the *mean* swapped-line AUC. Ceiling models then
    dilute a real cost and can turn the summary into "C2 at AUC ceiling"; the audit's synthetic test shows this.
    Qwen's first-token AUC on these failures is already about 0.99.
  - **C2 summary.** $\Delta$AUC and $D$ are now summarized only over primary-set models whose own swapped-line AUC is
    below 0.98. The number of models at the ceiling is reported; if every model is at it, C2 reads "all models at AUC
    ceiling".
  - **Within-pair margin.** The change $m_i = \Delta^{+}_i - \Delta^{-}_i$ becomes a labelled C2 quantity, summarized
    over the whole primary set because it is not bounded by the ceiling. Labels, on its standardized mean: "margin
    narrows" (95% interval below −0.10), "margin widens" (above 0.10), "about zero" (90% interval within ±0.10), and
    "not determined" otherwise.
  - **Holm families.** The margin's tests join the primary family: superiority {narrows, widens} and equivalence
    {about zero}, each × {R1, R2}, in the existing superiority and equivalence families.
  - **Per model.** Labels now include the margin reading.
- **X1-D2 (2026-12-06, before any X1 score; audit M-4).**
  - **Problem.** Every twin's history ends with `go to R`, whose reply lists the goal object X, and that `go to R` is
    goal-directed under the aligned task but not under the swapped one. Only 14 of the 289 failures mention X, which
    is below the mention stratum's 20-pair minimum.
  - **Change.** A third item per pair is added, built on CPU from the failure's history (`build_mfail`), the
    **mention-matched failure**:
    1. the twin's `go to R` and `open R` steps (not its `move` steps, so the hands stay as in the failure);
    2. `go to R'`, where R' is the agent's previous receptacle, or else the first other receptacle in the room list;
    3. the same `take X from R`, which now fails because the agent is away, as the history shows.
  - **Kept only if:** the failure is history-determined, the history mentions X, and it stays goal-agnostic.
  - **Files.** The items become `items_x1_v2.jsonl`, the frozen v1 file plus these items, with the SHA-256 recorded
    in `build_mfail_report.json`.
  - **Scoring.** The new items get the same six arms.
  - **Readings.** Every quantity is also reported for twins against mention-matched failures, and C1 on the
    mention-matched failures. This comparison has its own Holm families (secondary). The primary family stays twins
    against the original failures.
- **X1-D3 (2026-12-06; audit M-5).**
  - **What happened.** The freeze tag `research-X1-design-frozen-2026-12-06` (39b3d3f, about 05:33) was placed before
    §7a's smoke readout was recorded. The status lines at the top say the freeze follows the smoke record. The two
    smoke jobs (7589357 and 7589358) were cancelled before they started, so no score exists.
  - **Change.** The smoke now runs on the v2 items. Its readout is recorded in §7a before any full submission.
  - **Gate.** The full GPU job refuses to start without `gates/smoke_gate.json` with `pass: true` and the v2 items
    SHA-256. That file is written only by a CPU step (`x1_cpu.sbatch`, X1_MODE=smoke-gate).
  - **Review.** The analysis code (`analyse`, `readings`, `tests_for`) has not been independently reviewed; review 2
    predates it. A reviewer reads it before the full submission.
  - **Re-freeze.** A new freeze tag follows that review and the smoke record.
- **X1-D4 (2026-12-06, before any X1 score; independent review of the analysis code at eaef988).** These are
  engineering guards; no estimand, rule or item changes.
  - **M1, smoke gate.** It now passes only if every expected F1 model has exactly items × 6 arms of finite scores and
    every F2 checkpoint has one finite record per item with all three conditions. The counts come from the v2 items
    and the smoke limit. Every run must record the v2 items SHA-256.
    - The gate records its commit and the F1 and F2 model lists. The full GPU job refuses any model not listed.
    - The held gate job (7595838) carried the old batch script, so it is cancelled and resubmitted after the smokes.
  - **M2, incomplete score files.** A model or checkpoint whose score file lacks any item × arm, or holds a non-finite
    value, is marked incomplete and kept out of the primary set and every summary; each model's completeness is
    reported.
    - Bootstrap draws are kept at full length, with NaN in place, so they stay aligned across models.
    - A draw undefined for any model drops out of the cross-model mean jointly.
    - Quantiles use the finite draws.
  - **m1.** One-sided p-values use finite draws only. With none, p is undefined and counts as 1 in Holm.
  - **m2.** The 0.75 competence sensitivity reruns the whole summary (`summary_sensitivity_competence_0.75`,
    descriptive), and R2's sensitivity flag includes the mass condition.
  - **m3.** The mention-matched items' stored `failure_reason` is "away_from_receptacle". Where the agent also holds
    an object, both reasons apply. The analysis reports the actual counts from each history. The fallback receptacle
    R' is the first other receptacle in the item's stored receptacle list, which is alphabetical, not the room
    description's order. The unused variable was removed; the builder's output is unchanged.
  - **m4.** Mention-matched failures get the failure checks: the F1 tokenization gate covers them, and in F2 they pass
    C's failure-only sequence checks (the name-token count and "You" as the first token).
  - **m5.**
    - A readout with no competent model reads "no competent model".
    - The per-model secondary family drops a ceiling model's C2 tests, as the primary family does.
    - X1-D2's "every quantity" is corrected: the mention-matched comparison reports the cells and summaries, not the
      strata.
  - **m6.** The R2 mass gate needs the median yes-plus-no mass to reach 0.5 under the aligned line and under the
    neutral line, each separately (it was pooled before).
  - **m7.** The analysis refuses score files whose `run_meta` items SHA-256 differs from the analysed items, or whose
    stored item hashes do not match.
- **X1-D5 (2026-12-07, before any X1 score; harmonization with X2).** C1 gains two co-reported quantities on the
  failures: the mean probability shift
  $\sigma(L_{\text{aligned}}) - \sigma(L_{\text{swapped}})$ and the flip rate, the share of failures whose score
  changes sign between the two task lines. These match the nats and $d_z$ co-reporting of N′-D1 and are computed in
  `Pairs.stats` for every readout; they are descriptive and carry no reading. `analyse()` also takes an optional list
  of chat readouts, so that X2, where both candidate replies start with "You", can omit the first-token and
  continuation readouts. X1 calls it unchanged. Scoring code is unchanged.
- **X1-D6 (2026-12-07, before any X1 score; engineering guards shared with X2).** `load_items` refuses an items file
  with duplicate ids, following X2's review, finding B1. `analyse()` takes two optional overrides used only by X2: a
  per-readout primary model set and a per-readout model set for the C2 summary. X1 calls `analyse()` without them, so
  X1's analysis is unchanged. X1's v2 items have unique ids (checked).
- **X1-D7 (2026-12-08, before any X1 score was read; found by the smoke).** The F1 chat smoke (job 7595836, at d4c35c5)
  stopped on its first item for every model: on ICE's stack (transformers 5.23.0) `apply_chat_template(...,
  tokenize=True, return_tensors="pt")` returns a `BatchEncoding` instead of the ids tensor, and
  `LogoddsScorer._teacher_force_logprob` could not concatenate it. The tokenization gate had passed, because it reads
  ids through `families._ids`, which unwraps either container. `LogoddsScorer._encode` now takes the `input_ids`
  tensor out of a `BatchEncoding`; the ids are the same, so nothing that is computed changes. A test covers both
  return types, and on ICE the real tokenizers of the four F1 models give identical ids through `_encode` and through
  the gate's path. The F2 smoke (job 7595837) completed and is unaffected (Workstream C's scorer tokenizes directly).
  The crashed F1 smoke wrote no score; its directories are moved aside and both smokes are rerun at the fix commit.
- **X1-D8 (2026-12-09, before X1's smoke ran: jobs 7633732, 7633733 and gate 7633734 pending; a cost rule that does not
  depend on any outcome).** A cost stop rule for X1's full run, which the design did not state.
  - **Cap.** The full F1 and F2 runs together may be submitted only if the smoke projects them at **5.6 GPU-h or less**
    (1.25 times the upper end of §6's estimate of 3.5–4.5 GPU-h). If the projection is higher, nothing more of X1 is
    submitted and the coordinator is told. §6's estimate predates the mention-matched failures (X1-D2); recomputed for
    the v2 items (867 scored items: 289 failures, twins and mention-matched failures each) it is about 3.0–4.3 GPU-h, inside the same cap.
  - **Projection, F1** (chat, per model, from the smoke job's log): the scoring rate is the elapsed time the scorer
    prints at 200 scored arms divided by 200; the loading time is the model's wall time in the log (from its `---` line
    to the next) minus the smoke's arms times that rate; the projected full run is loading plus the full run's arms
    (867 items × 6 arms, as `cmd_score_chat` counts them; the two-candidate arms take two passes each, which the
    measured rate already includes) times the rate.
  - **Projection, F2** (transcript, per checkpoint): the smoke does not separate scoring from loading, so the projected
    full run is the checkpoint's smoke wall time plus the full run's sequences (867 items × 3 task lines × 2
    continuations) at 0.09 s each (§6's 0.06 s with a 50% margin).
  - **Wall time.** If the projected F1 run for the four models exceeds 3.5 h, it is submitted as one job per model
    (resume makes the split cost-neutral).
