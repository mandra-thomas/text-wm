# Item C: what needs new GPU scoring, minimal and expanded designs, costs, job scripts (2026-12-15)

**Status: design only. NOT frozen, NOT approved, nothing submitted.** Every job needs the coordinator's tag and
submission; this branch never tags or submits. ICE was not touched.

## 1. What the CPU items cannot answer, and why a GPU is needed

Items A and B(ii) use only the actions the agent itself sampled at each natural state (the archived Stage 1b candidate
sets). Two consequences limit them, both visible in the results (`harm_causal_results.md`):

1. **Usefulness is scarce in the candidate sets.** Only 1,026 of 10,193 labelled candidates (10%) lie on a shortest
   full-information plan, and the propose-verify rule executes the agent's greedy proposal at most states. A perfect
   feasibility oracle therefore loses as much as the models do (about 19.2 regret actions per episode). Whether the line
   would steer a planner away from useful actions *if they were offered* cannot be read from sets that rarely contain
   them.
2. **No planner can choose among all actions.** A one-step planner that picks among every admissible action (the
   ALFWorld analogue of the house world's value-of-information planner) needs a feasibility score for every admissible
   action at every state. The archive holds scores for 3.4 candidates per state on average; a state has about 25 to 40
   admissible actions.

A closed-loop test (does the line change task success or steps to success when the verifier runs in the loop) is the
other thing the CPU cannot do. Option C ran it for Qwen3-8B with two arms and found 83.8% of episode pairs identical;
natcons' power analysis shows success differences are undetectable at natural rates. A closed loop is therefore listed
as the expanded design only, with its power stated.

## 2. Minimal design (C-min): every admissible action at the natural states, Qwen3-8B

**What is scored.** At each of the with-list agent's 2,973 natural states, every admissible action except `help` that
is not already an archived candidate, under the aware and the blind yes/no prompt (the same prompt construction as the
archived scores: natcons' scorer, `wf.research.natcons.score`, unchanged, run with `--subset stress+repro`). The
archived candidates are rescored at natcons' seeded 10% sample as a reproducibility check against the archive. The
states file is `data/hc/admissible_states_v1.jsonl.gz`, built on the CPU by `scripts/research/hc_build_admissible.py`
(no model score, no outcome selects anything; checksum committed with it).

**Model.** Qwen3-8B (chat template, empty think block, as archived), the model with the largest effects in items A and
B(ii) and the only one with a B(ii) line effect near the margin.

**What it answers (analysis on the CPU afterwards, to be pre-specified before the scores are read).**
- Item A over complete action sets: the line's shift on every *useful* admissible action at every state, not only the
  ones the agent happened to sample; A1 to A4 recomputed on admissible actions.
- Item B over complete action sets: a one-step greedy planner that executes, among all admissible actions, the one
  with the highest predicted success times an oracle-independent prior (uniform), and a usefulness-aware reference
  planner (executes the action of least oracle regret among those the model accepts). Predictor types as in B(ii)
  (ORD, NEU, SC, ORC, injection with dose). Regret against the full-information oracle.
- CPU work still needed before the analysis: a reply-free transition for admissible actions that the agent never tried
  (the oracle's `state_after` uses the engine's reply text; for unscored actions the state change must be simulated
  from the action alone). Its feasibility rule is already validated (agreement with the engine on every modelled
  candidate); the transition is mechanical (location, opened set, held object, object places, transformations).

**Cost (from measured rates).** natcons' anchor smoke measured 0.04 s per score on an H200; earlier 8B scoring ran at
0.05 to 0.09 s per prompt on L40S, and agent-harm's long-history scores at 0.20 s. With $N$ new admissible actions,
the minimal design scores $2N$ prompts plus about 650 reproducibility prompts. Section 6 gives $N$ (from the built
file) and the GPU-hours at 0.04, 0.09 and 0.20 s per score.

## 3. Expanded designs

- **C-exp1: Llama-3.1-8B and Mistral-7B on the same file** (one job each; same scorer). Answers whether the
  complete-set readings hold for models whose candidate-set effects were smaller (Llama: A1 −0.43 nats; Mistral −1.32).
  Cost: twice C-min's.
- **C-exp2: closed loop with four verifier arms** (Qwen3-8B agent, Qwen3-8B yes/no verifier; arms NEU, ORD, SC and
  INJ at dose 1 with B(ii)'s frozen class means), 134 `valid_unseen` games, greedy agent, candidate rule greedy plus
  three samples (natcons' sensitivity rule, cap 4). Outcomes: success, invalid actions, and closed-loop regret (steps to
  success minus the oracle's $c(s_0)$, from the oracle on the CPU). Measured rates: about 1.37 s per agent step (Option
  C's primary, 4.42 GPU-hours for about 11,600 unique steps) and 0.08 to 0.20 s per verifier score; about 25 steps per
  episode; arms share prefixes until they diverge (Option C: 83.8% of pairs never diverge), so about 1.4 arms' worth
  of unique steps. Central cost: $134 \times 25 \times 1.4 \times (1.37 + 1.0 + 4 \times 0.15) \approx 13{,}900$ s, about
  3.9 GPU-hours; cap 6 GPU-hours. Power: success differences are not detectable (natcons); a closed-loop regret
  difference of 0.3 actions per episode has power comparable to B(ii)'s (0.6 to 0.9) only if compounding does not add
  variance. It needs new code (the loop with the four arms and its resumable per-episode markers), which does not
  exist on this branch, and so cannot run before the 16 December deadline without a separate review. **Not
  recommended now.**

## 4. Job scripts (PACE rules) and the contrast-blind smoke

Files: `pace/research/HC_score.sbatch`, `pace/research/HC_submit.sh`, `scripts/research/hc_smoke_readout.py`.

- **Immutable per-tag exec dir.** `HC_submit.sh prepare TAG`, run inside a git clone, exports the tag with
  `git archive` into `/storage/ice1/2/1/gmat3/research/HC/exec/TAG/`, writes `.hc_tag` and a SHA-256 manifest, and makes
  the tree read-only. Every later call runs the helper *from* that directory; the helper derives its code dir from its
  own location and refuses unless that is `.../exec/<its tag>` and the manifest verifies. The job script checks the same
  and the states file's checksum before any GPU work.
- **Outputs** under `/storage/ice1/2/1/gmat3/research/HC/runs/<run>/<model>/` (natcons' scorer: append-only score
  rows, per-state done markers written after the state's rows, run metadata with measured seconds per score); logs under
  `.../HC/logs/`; `jobs.txt` records every submission.
- **Scheduler.** `-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00`,
  `--constraint="[gpu-l40s|gpu-h100|gpu-h200]"`, one job per model, time limit 3:30:00 by default (`HC_TIME`).
- **Resumable, atomic.** The scorer stops cleanly at the job's stop time (limit minus 300 s) with exit 3; a single
  resubmission (`HC_RESUBMIT=1`, only when no job of the stage is active) resumes from the done markers. `COMPLETE` is
  written by rename only when the scorer reports every state done.
- **Gates.** G0 (natcons' engineering gate: single readout tokens, no task line in the blind prompt, finite scores)
  inside the scorer; the states checksum and exec-dir manifest in the job; the smoke readout below before `min`.
- **Stages.** `smoke` (any `research-HC-smoke-*` tag; Qwen3-8B, 30 seeded states, 0:30:00), `min` and `expanded`
  (a `research-HC-design-frozen-*` or `research-HC-deviation-*` tag).

**Smoke command (for the coordinator; contrast-blind).** From a clone at the commit to be smoked:

```
git tag -a research-HC-smoke-2026-12-15 -m "HC item C smoke" <commit> && git push origin research-HC-smoke-2026-12-15
bash pace/research/HC_submit.sh prepare research-HC-smoke-2026-12-15
/storage/ice1/2/1/gmat3/research/HC/exec/research-HC-smoke-2026-12-15/pace/research/HC_submit.sh smoke
# after it ends:
/storage/ice1/2/1/gmat3/text-wm/.envs/serve/bin/python \
  /storage/ice1/2/1/gmat3/research/HC/exec/research-HC-smoke-2026-12-15/scripts/research/hc_smoke_readout.py \
  --run /storage/ice1/2/1/gmat3/research/HC/runs/smoke/qwen3-8b --scores-total <2N from section 6>
```

The readout prints G0, the number of scores and states done, seconds per score and the projected GPU-hours; with
`--archive` (laptop) it also prints each prompt's agreement with its own archived score. It computes no
aware-minus-blind quantity. Smoke cost: at most 0.5 GPU-hours (time limit), expected under 0.1.

## 5. Recommendation

C-min only, after the smoke, if the owner wants the complete-set reading; its value is to remove the limitation of
section 1.1, not to establish anything the CPU items have not already shown at the level of candidate sets. C-exp2 is
not recommended before the deadline. Nothing here is approved.

## 6. Counts and costs from the built states file

`scripts/research/hc_build_admissible.py` (run 2026-12-15): 2,973 states; 72,452 admissible actions that are not
archived candidates ($N$; 24.4 per state); 6,440 archived natural candidates, of which natcons' 10% sample (about 650)
is rescored; file `data/hc/admissible_states_v1.jsonl.gz`, SHA-256 `1fbc0b90…` (full value in its `.sha256`).

| Design | Scores | 0.04 s (H200, natcons smoke) | 0.09 s (L40S, 8B) | 0.20 s (long histories) |
|---|---|---|---|---|
| Smoke (30 states) | about 1,500 | 0.02 GPU-h | 0.04 | 0.08 |
| C-min (Qwen3-8B) | about 146,200 | 1.6 GPU-h | 3.7 | 8.1 |
| C-exp1 (Llama, Mistral) | about 292,400 | 3.2 | 7.3 | 16.2 |
| C-exp2 (closed loop) | see section 3 | central 3.9, cap 6 | | |

The `min` stage is restricted to H100 or H200 nodes with a 3:00:00 limit (at 0.04 s it needs about 1.6 hours; one
resubmission resumes it if the node is slower). At L40S rates C-min would not finish before the deadline in one job.
The smoke's measured seconds per score decide whether `min` fits.