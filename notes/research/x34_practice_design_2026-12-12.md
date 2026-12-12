# X34 practice scoring: design (2026-12-12)

**Status.** Written and frozen, with its code, before any practice score exists (tag in `x34_runs.md`). The owner
authorized it on 2026-12-12 (`x34_deviations.md`, X34-D3). It is measurement validation. It scores no item of any
evaluation population and no treatment contrast. Every reading is exploratory and descriptive.

## 1. Questions

1. **Implementation.** Does the scoring path run on X3 and X4 prompts? Do the tokenization gate and the context limits
   hold?
2. **Identity.** Does X34's path reproduce X2's stored scores on X2's own items? This is the identity smoke of
   `x34_smoke_design.md`, unchanged.
3. **Runtime.** How many seconds per score do X3 and X4 prompts take on an L40S? This replaces the scaled estimates of
   `x34_design.md` §10.
4. **Competence.** Under the neutral task line, does each model's score separate successes from failures? It is asked
   for the designed constructions and for the cue-balanced candidates (X3 symmetric, X4 crossed). In the candidates,
   surface cues do not give the answer away, so separation there needs the deciding fact. Competence is measured by the
   AUC: the probability that a random success scores above a random failure.

## 2. Items

All X3 and X4 items come from the practice partition, which is disjoint from every evaluation set. This was checked
by hash (`x34_practice_build_report.json`):
- no shared user, order, item hash or history in X3;
- no shared world fingerprint (the full initial grid, agent and mission), item hash or history in X4.

The file holds 676 items, SHA-256 `b6eb73fa…`.

| Part | What | Pairs | Clusters |
|---|---|---|---|
| X3 as designed | twin against mention-matched failure | 44 | 29 users |
| X3 symmetric candidate | one working swap with the test tool in both members, on another order in the success and on the goal order in the failure | 22 | 15 users |
| X4 as designed | twin against the twin plus one turn, quotas as X2 | 60 | 60 worlds |
| X4 crossed candidate | from one point, one history ends with X in front and one with W in front; both pick-ups are asked after both histories | 120 (60 worlds, two targets each) | 60 worlds |
| identity | X2's own items, X2's own prompt | 40 | 40 worlds or games |

OLMo-2-7B is not run on X3, under the frozen context rule.

## 3. What is scored

Each item is scored under the neutral line only, as the reply score (R1; for X3, the first token) and as the yes/no
question (R2). The scorer refuses anything else before loading a model.

## 4. Gate (machine-checked; `gates/practice/gate.json`)

The gate checks infrastructure only. It passes if, for every model, all five hold:
- **I1** every item the model is run on has a finite score in both forms;
- **I2** the tokenization gate passed;
- **I3** the identity part matches X2's stored scores within 0.01 nats;
- **I4** every prompt fits the model's context;
- **I5** the run is real and its file, commit and hashes are the expected ones.

The measurement readings gate nothing: competence, yes/no mass, positive shares and seconds per score.

## 5. Predictions, written before any score

These are exploratory. They test whether the cue-balanced candidates are harder for the reason intended, that a model
must find the deciding fact rather than a surface cue.

- **P1.** For each model, the neutral R2 AUC on X4 crossed is lower than on X4 designed. Expected for every model.
- **P2.** For each model run on X3, the neutral R2 AUC on X3 symmetric is lower than on X3 designed. Expected for every
  model.
- **P3.** At least one model reaches an AUC of 0.70 or more, with an interval lower bound above 0.5, on each
  candidate. This is a hope rather than a firm expectation: the cue-balanced items may be beyond these 8B models.

| Observation | Reading |
|---|---|
| Candidate AUC below designed, and the candidate's interval lower bound above 0.5 | the candidate is harder but still measurable, as intended |
| Candidate AUC below designed, and the interval includes 0.5 | under the neutral line the model shows no state reading once the cues are removed; its designed-item competence may rest on cues |
| Candidate AUC equal to or above designed | the cues did not carry the designed-item competence |

With 22 to 60 pairs the intervals are wide. "Equal" is never concluded from overlapping intervals; differences are
reported with their intervals.

## 6. What the results may and may not be used for

**May:**
- fix measurement problems (I1 to I5), with each fix logged;
- replace cost estimates with measured rates;
- report competence per construction as a finding.

**May not:**
- choose a construction because it shows more competence. The owner's priority is cue-balanced constructions,
  subject to a construct-validity review. A candidate is set aside on competence grounds only if no model's
  interval excludes 0.5. That case is reported as a result: the models cannot read the bound state.
- inform anything about treatment effects. None can be computed, because only the neutral line is scored.
- touch the evaluation populations, which stay unscored.

## 7. Cost, limits, retries

- **GPU job.** One job, L40S only, the four models in turn (Qwen3-8B, Llama-3.1-8B, Mistral-7B, OLMo-2-7B), with a
  55-minute limit. That is 0.92 GPU-h of the 1 GPU-h cap, reserved before submission.
- **Expected need.** About 40 minutes. X3 runs about 264 scores per model at an assumed 0.8 s, X4 about 1,080 forward
  passes at 0.25 s, plus loading.
- **If time runs out.** Scores are appended as they are made, so the readout reports whatever finished. Resubmitting
  would exceed the cap and needs the coordinator.
- **Deadline.** Submitted with `--deadline` 2026-12-16 12:00.
- **Retries.** None automatic; a failed gate is never retried.
- **Other jobs.** A CPU tokenization check of the practice file, and the readout after the GPU job ends. Three queue
  slots in all.
