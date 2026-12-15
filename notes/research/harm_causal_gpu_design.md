# Item C: what needs new GPU scoring, minimal and expanded designs, costs, job scripts (2026-12-15)

**Status: design only. NOT frozen, NOT approved, nothing submitted. Revised after the independent review
(`review_harm_causal_2026-12-15.md`, finding 1 blocking, findings 13 and 14).** Every job needs the coordinator's tag and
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

## 2. Minimal design (C-min): every admissible action at the natural states, Llama-3.1-8B

**Revised after the review (finding 1, blocking).** The first version named Qwen3-8B "as archived". natcons' scorer
scores Qwen3-8B in plain text with the observation first-token readout and no think block
(`wf/research/natcons/wm_models.py`), which is not the archived Stage 1b format (chat template, empty think block,
yes/no). Only Llama-3.1-8B and Mistral-7B are scored by natcons with prompts byte-identical to the archived Stage 1b
scores (`natcons_design.md` section 11.6). C-min therefore uses Llama-3.1-8B; Qwen moves to C-exp1 as a separate,
self-contained readout.

**What is scored.** At each of the with-list agent's 2,973 natural states, every admissible action except `help` that
is not an archived labelled Stage 1b candidate, under the aware and the blind yes/no prompt, with natcons' scorer
unchanged (`wf.research.natcons.score --subset stress+repro`). The archived candidates of natcons' seeded 10% of
states are rescored as a reproducibility check against the archive. The states file is
`data/hc/admissible_states_v1.jsonl.gz`, built on the CPU by `scripts/research/hc_build_admissible.py` (no model score,
no outcome selects anything; checksum committed with it).

**Model.** Llama-3.1-8B (chat template, yes/no; byte-identical to its archived scores). Its candidate-set effects were
small (A1 −0.43 nats) and its B(ii) line effect was "no difference", so C-min asks whether that holds over complete
action sets. It is the one model for which complete-set scores can be joined to the archived ones without a format
change.

**What it answers (analysis on the CPU afterwards, to be pre-specified before the scores are read).**
- Item A over complete action sets: the line's shift on every *useful* admissible action at every state, not only the
  ones the agent happened to sample; A1 to A4 recomputed on admissible actions, with A4 within states (review finding 5).
- Item B over complete action sets: a one-step planner that executes, among all admissible actions, the accepted
  action of least oracle regret (a usefulness-aware reference), and one that executes the highest-scored action; the
  predictor types of B(ii). Regret against the full-information oracle.
- CPU work still needed before the analysis: a reply-free transition for admissible actions that the agent never tried
  (the oracle's `state_after` uses the engine's reply text; for unscored actions the state change must be simulated
  from the action alone). Its feasibility rule is validated (`hc_oracle_validation.json`); the transition is mechanical.

**Gate before the analysis.** Reproducibility over the run's sampled archived candidates: per prompt, median absolute
difference from the archived score at most 0.05 nats and 95th percentile at most 0.5 nats; otherwise the analysis
stops and says so.

**Cost (from measured rates).** natcons' anchor smoke measured 0.04 s per score on an H200; earlier 8B scoring ran at
0.05 to 0.09 s per prompt on L40S, and agent-harm's long-history scores at 0.20 s. Section 6 gives the counts and
GPU-hours.

## 3. Expanded designs

- **C-exp1: Mistral-7B (archive-consistent, `stress+repro`) and Qwen3-8B (natcons' plain-text observation readout,
  `--subset all`: every archived candidate is rescored too, so Qwen's complete-set analysis compares Qwen only with
  itself, in a format different from items A and B(ii)).** Mistral costs about C-min's; Qwen about C-min's plus the
  12,880 rescored candidate prompts.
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
- **Scheduler.** `-A coc -q coc-ice -p ice-gpu --nice=0 --deadline=2026-12-16T21:00:00`; the smoke may run on
  `--constraint="[gpu-l40s|gpu-h100|gpu-h200]"`, `min` and `expanded` on `--constraint=[gpu-h100|gpu-h200]` only; one
  job per model; time limit 3:00:00 by default (`HC_TIME`).
- **Outputs keyed by tag.** `runs/<tag>/<run>/<model>/` (with a `TAG` file holding the tag and its commit, since a
  `git archive` has no `.git`); the submission guard counts submissions per stage *and tag*, so a corrected re-smoke
  under a new tag neither uses up the resubmission nor appends to the old tag's folder.
- **Resumable, atomic.** The scorer stops cleanly at the job's stop time (limit minus 300 s) with exit 3; a single
  resubmission (`HC_RESUBMIT=1`, only when no job of the stage is active) resumes from the done markers. `COMPLETE` is
  written by rename only when the scorer reports every state done.
- **Gates.** G0 (natcons' engineering gate: single readout tokens, no task line in the blind prompt, finite scores)
  inside the scorer; the states checksum and exec-dir manifest in the job; the smoke readout below before `min`.
- **Stages.** `smoke` (any `research-HC-smoke-*` tag; Llama-3.1-8B, 30 seeded states, 0:30:00), `min` (Llama-3.1-8B)
  and `expanded` (Mistral-7B, Qwen3-8B) need a `research-HC-design-frozen-*` or `research-HC-deviation-*` tag.

**Smoke command (for the coordinator; contrast-blind).** From a clone at the commit to be smoked:

```
git tag -a research-HC-smoke-2026-12-15 -m "HC item C smoke" <commit> && git push origin research-HC-smoke-2026-12-15
bash pace/research/HC_submit.sh prepare research-HC-smoke-2026-12-15
/storage/ice1/2/1/gmat3/research/HC/exec/research-HC-smoke-2026-12-15/pace/research/HC_submit.sh smoke
# after it ends, on the laptop (copy the smoke folder read-only, then):
python scripts/research/hc_smoke_readout.py --run <copy of runs/research-HC-smoke-2026-12-15/smoke/llama3.1-8b> \
  --archive ../text-wm-runs-archive --model llama3.1-8b --scores-total <2N from section 6>
```

The readout prints G0, the number of scores and states done, seconds per score, the projected GPU-hours, each prompt's
agreement with its own archived score, and `smoke_pass`. It computes no aware-minus-blind quantity. **Pass criterion
(written now, before any smoke):** G0 passed, every score finite, at least one reproducibility pair per prompt with a
median absolute difference of at most 0.10 nats, and a projected time for the whole run of at most 2.5 GPU-hours. A
failed smoke stops item C. Smoke cost: at most 0.5 GPU-hours (time limit), expected under 0.1.

## 5. Recommendation

C-min (Llama-3.1-8B) only, after the smoke passes, if the owner wants the complete-set reading; its value is to remove the limitation of
section 1.1, not to establish anything the CPU items have not already shown at the level of candidate sets. C-exp2 is
not recommended before the deadline. Nothing here is approved.

## 6. Counts and costs from the built states file

`scripts/research/hc_build_admissible.py` (rebuilt 2026-12-15 after the review, excluding every labelled Stage 1b
candidate): 2,973 states; 69,234 admissible actions that are not archived labelled candidates ($N$; 23.3 per state);
6,440 archived natural candidates in natcons' sets, of which natcons' 10% sample (about 625) is rescored; file
`data/hc/admissible_states_v1.jsonl.gz`, SHA-256 `f84d6647…` (full value in its `.sha256`).

| Design | Scores | 0.04 s (H200, natcons smoke) | 0.09 s (L40S, 8B) | 0.20 s (long histories) |
|---|---|---|---|---|
| Smoke (30 states, Llama) | about 1,400 | 0.02 GPU-h | 0.04 | 0.08 |
| C-min (Llama-3.1-8B) | about 139,700 | 1.6 GPU-h | 3.5 | 7.8 |
| C-exp1 (Mistral-7B; Qwen3-8B with every candidate) | about 139,700 and 151,300 | 3.2 together | 7.3 | 16.2 |
| C-exp2 (closed loop) | see section 3 | central 3.9, cap 6 | | |

The `min` stage is restricted to H100 or H200 nodes with a 3:00:00 limit (at 0.04 s it needs about 1.6 hours; one
resubmission resumes it if the node is slower). At L40S rates C-min would not finish before the deadline in one job.
The smoke's measured seconds per score decide whether `min` fits.