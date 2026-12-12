# X34 practice scoring: design (2026-12-12)

**Status.** Written and frozen, with its code, before any practice score exists (tag in `x34_runs.md`). It was revised
after an independent method-and-code review (`review_x34_practice_2026-12-12.md`; responses in
`x34_practice_review_responses_2026-12-12.md`). The owner
authorized it on 2026-12-12 (`x34_deviations.md`, X34-D3). It is measurement validation. It scores no item of any
evaluation population and no treatment contrast. Every reading is exploratory and descriptive.

## 1. Questions

1. **Implementation.** Does the scoring path run on X3 and X4 prompts? Do the tokenization gate and the context limits
   hold?
2. **Identity.** Does X34's path reproduce X2's stored scores on X2's own items? This is the identity check of
   `x34_smoke_design.md`. That smoke was cancelled before it started, so this is the check's first run.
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

The file holds 676 items, SHA-256 `78974324…`. The evaluation files it was checked against are named, with their
SHA-256, in the build report and in `x34_runs.md`.

| Part | What | Pairs | Clusters |
|---|---|---|---|
| X3 as designed | twin against mention-matched failure | 44 | 29 users |
| X3 symmetric candidate | one working swap with the test tool in both members, on another order in the success and on the goal order in the failure | 22 | 15 users |
| X4 as designed | twin against the twin plus one turn, quotas as X2 | 60 | 60 worlds |
| X4 crossed candidate | from one point, one history ends with X in front and one with W in front; both pick-ups are asked after both histories | 120 (60 worlds, two targets each) | 60 worlds; nearly all histories are long (6 or more prior steps), unlike the designed set |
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

These are exploratory, and they are scored on the difference intervals, not on point estimates. Each difference is an
AUC difference between the designed construction and its candidate: X3 users are resampled jointly, since the two
parts share users, and X4 worlds independently.

- **P1.** For each model, the neutral R2 AUC is lower on X4 crossed than on X4 designed, with the difference interval
  above 0.
- **P2.** For each model run on X3, the neutral R2 AUC is lower on X3 symmetric than on X3 designed, with the
  difference interval above 0.
- **P3.** On the crossed X4 part, at least one model scores the success above the failure for the same history in
  more than half the histories, with the interval above 0.5. This within-history statistic is free of every
  history-level cue.

**What a difference can and cannot show.** A difference is not identified as cue removal. The designed and candidate
sets also differ in history length: crossed X4 histories are longer, with a median of 18 steps against 6. They differ
in whether the failure's front cell is empty (designed) or holds an object (crossed). In X3 they differ in family mix
and users: symmetric has 16 pending and 6 delivered pairs from 15 users, designed 26 and 18 from 29. Readings are
therefore descriptive and are reported with these differences beside them.

**Power, stated in advance** (the reviewer's simulation on these cluster structures). The AUC interval's lower bound
exceeds 0.5 for a model whose true AUC is 0.70:
- X3 symmetric (22 pairs, 15 users): in about 68% of runs, with a median width of about 0.27;
- X3 designed: in 94%;
- X4 crossed: in about 100%.

The intervals are approximate percentile bootstraps, and with 15 clusters they may undercover.

## 6. What the results may and may not be used for

**The practice readings are sealed.** The readout writes competence, mass and positive shares to
`gates/practice/sealed/practice_readings.json`. `gate.json` and `readout.md` carry only the infrastructure criteria
and the seconds per score. The sealed file is opened only after the owner records the choice of primary construction,
or decides to open it, with that record dated in `x34_deviations.md`. Until the sealed file is opened, no one computes
success-against-failure statistics from `smoke/<model>/scores.jsonl`; debugging I1 to I5 uses counts, finiteness and
identity differences only. The construct-validity review
(`review_x34_constructions_2026-12-12.md`) was completed before any practice score existed.

**May:**
- fix measurement problems shown by I1 to I5, each logged;
- replace cost estimates with the measured seconds per score;
- report competence per construction as a finding, once the file is opened.

**May not:**
- change models, prompts, examples, readouts, thresholds or construction parameters in response to practice
  competence, yes/no mass or positive shares. Only an I1 to I5 failure licenses a change.
- choose a construction because it shows more competence. A candidate may be set aside on competence grounds only on
  positive evidence of incompetence: every model's interval upper bound below 0.70. If a model's interval includes
  0.5 but its upper bound reaches 0.70, the reading is "not determined (practice set too small)" and is referred to
  the owner.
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
- **Other jobs.** The CPU tokenization check of the practice file runs first. The GPU job starts only if it passes
  (`afterok`), so a prompt too long for OLMo-2 is caught before GPU time is spent. The readout runs after the GPU job
  ends, whatever its outcome. Three queue slots in all.
- **Prompts.** X3 and X4 practice prompts carry the frozen τ and BabyAI action-rules paragraphs, as the design
  intends. The engine audits that the frozen rules require ran on every practice item: no mismatch and no uncovered
  step. "No rules-stated prompt" in X34-D2 refers to the rules-stated arm on X2's items, which is not scored.
