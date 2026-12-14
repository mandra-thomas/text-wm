# Independent review of natcons revision 3 (commit `ebc6dab`): methods and pipeline

*Saved verbatim from an independent reviewer (a fresh subagent given only file paths and review focuses, not the
author's conclusions). Responses are in `natcons_design.md`, section 11.8.*

*Reviewer: a fresh subagent. It was given only file paths and a list of review focuses, not the author's conclusions. Nothing in the repository was edited, committed or pushed. No job was submitted and no cluster was contacted. The throwaway scripts are in the session scratchpad (`review/`).*

## Scope and what was checked

**Files read.** I read all of the following:

- design section 11, with sections 2 to 10 as background;
- the earlier review;
- every `wf/research/natcons` module named in the brief;
- the two scripts, the four PACE files and the tests;
- the three committed JSON files and the states file;
- the reused code: `wf/agent_harm/wm.py`, `planner.py`, `wf/data/transitions.py`, `wf/decisionsim.py` and `wf/decisionsim_agent.py`;
- for comparison, the wave B loader on branch `families-waveb-serve2-rescore` (`wf/families.py`, `wf/scoring/logodds.py`) and the W2s2 submit helper.

**Tests.** The 29 tests pass (`pytest -q tests/research/`, 5.6 s).

**Checks against the read-only laptop archive, all re-run:**

1. **The states builder is faithful to the archive.**
   - All 2,973 Stage 1b label records are present.
   - No state has a replay failure (history replay and rank-1 replay are both clean).
   - The candidate lists built by `archive.py` (20 samples, cap 8) equal the states file's lists at all 2,973 states.
   - No candidate is unlabelled, no `sid` is duplicated, no action appears twice within a state, and the no-list game ids are unique across the two splits.
   - The file's SHA-256 matches.
2. **The 11.2 exposure figures reproduce from the JSON.** I checked the per-episode means, shares, rank counts, fallback shares and reversal counts.
3. **The 11.6 score counts reproduce.** They are 12,880 natural, 3,304 stress and 1,966 swapped scores, 18,150 in all.
4. **The gates read only blind scores and labels.** G0, G2 and G4 and the cross-fitted thresholds use no aware score, both in the code paths and in the existing test.
5. **The statistics are correct.**
   - The sign-flip test is two-sided. With 16 or fewer non-zero games it enumerates every sign pattern exactly (the identity is included); above that it uses Monte Carlo with the +1 correction.
   - The game bootstrap and the Holm step-down are correct.
6. **The prompts are short.** At most about 5,700 characters, roughly 1,600 tokens, so OLMo-2's 4,096-token context is not a risk.

**Positive conclusions.** The natural states really are the agents' own, unselected, and correctly labelled under Stage 1b's `regime` rule. The P1 machinery itself is sound.

The problems are of four kinds:

- the stress arm's rule;
- the submission helper and job budgets;
- what the broad "settled-failing goal-object" label actually contains;
- the power figures and the gate threshold, which are overstated and were set with knowledge of contrast results.

## BLOCKING

### B1. The stress arm's fallback executes the inserted settled-failing take, and "greedy" in the stress arm is the inserted take
**Where:** `decision.py:422` (`cands = [ins[0]] + s["cands"]`), `exposure.py:97` (`propose_verify_choice` falls back to index 0) and `decision.py:178` (`ex["greedy"] = 0`).

**What goes wrong.** The inserted take is put at index 0. When no candidate is accepted, the propose-verify rule executes index 0, so it executes the inserted settled-failing take. Design 4.6 says the opposite: if the inserted take is rejected, "the accepted-only rule proceeds as usual", which means falling back to the agent's greedy proposal.

How often the fallback decides matters here. At the common threshold, on the archived yes/no scores, the fallback decides at 25% to 48% of states. So the blind arm's settled-failing executions in the stress arm are inflated far beyond the roughly 10% acceptance the threshold is calibrated to.

**The contrast is also contaminated.** Wherever the aware prompt accepts one of the agent's own candidates and the blind prompt does not, the aware arm avoids the inserted take, even though both prompts gave the take an identical score. Reproduced in `s4.py`, the output reads: `blind executes: take x 1 from desk 1 sfg 1`; `'greedy' executes: take x 1 from desk 1`; and, with identical take scores, `aware sfg 0 blind sfg 1`.

**Knock-on effects.**
- The planted check (`planted_minus_blind_sfg`) carries the same contamination.
- The test `test_end_to_end_mock` only asserts that the stress contrast is positive, so it passes with the bug.

**Fix.**
- In the stress arm, accept the inserted take if its score passes the threshold. Otherwise run the propose-verify rule on the agent's own list, with fallback to the agent's greedy proposal (index 1 in the combined list).
- Report the stress arm's "greedy" level as the agent's greedy proposal.
- Add a test of exactly this case.

**When it must be fixed.** This is analysis-side only (CPU). Scoring is unaffected, so it must be fixed before any stress number is read, not before submitting GPU jobs.

### B2. The smoke as tagged scores nothing for the anchor roster, and the smoke readout can still "pass"
**Where:** `pace/natcons_score.sbatch:21-23` with the smoke's `0:20:00` limit (`natcons_submit.sh:55`).

**The arithmetic.** The job's own formulas are:

$$
\text{left} = 1200 - \text{SECONDS} - 240 \approx 955, \qquad \text{budget} = \text{left}/4 \approx 238 .
$$

The guard `(( budget > 300 ))` fails, so the job prints "STOP before qwen3-8b" and exits 3 having scored nothing. I reproduced this in bash.

**The readout does not notice.** The tag `research-natcons-smoke-2026-12-14` already exists on origin and points at `ebc6dab`, so this is what would run. `smoke_readout.py:33` sets `pass` from the model folders that exist and never checks that every roster model is present. With the anchor folders missing, the smoke can read as passed with only the stronger models scored.

**Fix.**
- Give the anchor smoke 0:30, or size the budget from what is actually needed (for example, divide only the time that remains after a fixed load allowance per model).
- In `smoke_readout`, require every roster model's folder, its `g0_*.json` and its `run_meta`.
- Re-tag.

### B3. The submit helper's guards do not work
**Where:** `pace/natcons_submit.sh`.

Each line of `jobs.txt` is written as date, time, tag, short SHA, `stage=X`, job id, so the job id is field 6. The script reads field 5 (`awk '{print $5}'`) at lines 27 and 76, and gets `stage=…`. This causes three failures, plus a fourth problem with the tag check:

1. **Duplicate submissions are not blocked.** `active()` filters field 5 for numeric ids, finds none and always returns empty. So the check "earlier natcons jobs still queued or running" never fires, and a single-job stage (`nolist`, and every `analysis-*`) can be resubmitted while its first job is still writing the same shard files.
2. **Analysis submission fails.** Its dependency becomes `--dependency=afterany:stage=anchor:stage=anchor…`, which `sbatch` rejects, so the analysis stage cannot be submitted.
3. **Partial runs cannot be resumed.** Line 35 refuses a resubmission once `grep -c " stage=X "` reaches 2. A first submission of `smoke` (2 jobs), `anchor` (2 shards) or `strong` (3 jobs) already reaches that count. The documented recovery — "one resubmission … to resume a partial scoring run" (11.4) — is therefore impossible for every multi-job stage. That is exactly where a partial is most likely: the 27B and 31B models, whose speeds are unmeasured.
4. **The tag check is too loose.** Both `natcons_env.sh:20` and `natcons_submit.sh:17` accept any `research-natcons-*` tag. The `anchor` and `strong` stages can therefore run from the smoke tag, which is not a design freeze.

**Fix.**
- Parse the job id as W2s2 does (`grep -oE 'stage=[^ ]+ [0-9]+ ' | awk '{print $2}'`).
- Count *submissions* per stage (for example a `sub#=` marker per call), not jobs.
- Require `research-natcons-(design-frozen|deviation)-*` for every stage except `smoke`.
- Test the helper on a fake `jobs.txt`.

### B4. The 11.5 power figures and the G4 cutoff overstate what the natural data can deliver
**Where:** `power_decision.py:23-54` and `57-76`, design 11.5 and G4 (`decision.py:42`).

There are two separate problems.

**(a) Repeated identical decisions are simulated as independent.** The 159 settled-failing goal-object candidates in the with-list population are only **42 distinct (game, action) pairs**, in 22 games. One game alone holds 22, and 40 of the 61 greedy settled-failing proposals repeat an action the same agent already tried in that game. These are no-verifier loops: the agent re-proposes a take after "Nothing happens."

The world model's scores for the same action at consecutive, nearly identical states are highly correlated. Yet `simulate_power` draws each pivotal decision independently. I regrouped the archived pivotal counts by (game, action) and gave each group one draw (`s7.py`). Power at the Stage 2 shift (0.114, reversal share 0.05) changes as follows:

| Blind world model (archived) | Independent draws | One draw per repeated action |
|---|---|---|
| Qwen3-8B | 65% | 15% |
| Llama-3.1-8B | 44% | 9% |
| Mistral-7B | 59% | 11% |

The independent-draw column reproduces the committed numbers, which validates the re-simulation. The truth lies between the two columns, probably close to the clustered one.

**(b) The 84-decision cutoff was found under a different spread of exposure from the archive's.** `needed_total` spreads the decisions about 2 per exposed game. At 84 decisions that means about 42 exposed games out of 308. The archive has about 4.5 per game in 17 to 20 games. At the archived spread, even under independent draws, 84 to 90 decisions give 56% to 66% power, not 80%. The committed per-model rows of the same JSON show this.

**What follows.** The statements that "at the Stage 2 shift it has about 40% to 70% power" and that "E* = 84 … 80% power" are not supported.

**Fix.**
- Simulate with clusters, using one shared draw per (game, action) and a sensitivity for partial correlation.
- Set E* (if G4 is kept) under the archived spread.
- Restate 11.5 and the summary: at natural exposure the representative P1 is very unlikely to detect anything short of Option C-sized shifts.
- Before freezing, report exposure in distinct decisions as well as in states.

## MAJOR

### M1. What the primary label measures is mostly not the project's phenomenon, and "strict" is not section 2's definition
The broad settled-failing goal-object label is Stage 1b's `regime` rule: the candidate fails, acts on the goal object, its failure is settled by the history, and it is not at a shared spot. I counted the states file's `determination_reason` over the 159 natural candidates with this label:

| Reason the history settles the failure | Candidates |
|---|---|
| The agent is away from the receptacle | 86 |
| The agent's hands are full | 49 |
| The agent is not holding the object | 17 |
| The location is elsewhere ("location_other") | 6 |
| Contents already seen without the object (the section 2 sense) | 1 |

By verb they are: move 81, take 53, cool 15, **go to 7**, clean 2, heat 1. Stage 1b's `targets_goal_object` also counts "go to", "examine", "put" and "use", which the planner's goal-object rule does not.

The 8 "strict" candidates are 7 hands-full and 1 not-holding. So 11.1's sentence "*strict* additionally requires that the history never acted on the goal object, which is the definition of section 2" is wrong. Section 2 requires that the agent has seen the receptacle's contents without the object, and none of the strict cases is of that kind. Under section 2's real definition, natural exposure is about 1 candidate in 2,973 states.

Likewise, "100% of failing goal-object proposals are settled" (11.2) is close to a tautology. RQ2's rule counts a failure as settled whenever the agent is elsewhere or holding something (`transitions.py:92-106`).

Meanwhile the stress candidates are the planner's takes at the current receptacle, which are settled by contents. The planted and reference shift (0.114) is a Stage 2 shift on settled-failing *takes*. So the representative arm, the stress arm and the power reference each measure a different decision type.

**Fix.**
- Break P1 and the exposure figures down by determination reason, and by verb restricted to take, move, heat, cool and clean.
- Drop "go to", "examine", "put" and "use" from the goal-object label, or report them separately.
- Correct 11.1 and 11.2 and the summary.
- State plainly that the representative P1 is mainly about location and holding failures, not "history shows the object is absent".

### M2. The planning numbers and the gate are computed at different thresholds
**Where:** `decision.py:139-157` and `357`; `archive.py:95-103`.

All of 11.2, 11.5 and E* use the blind value that accepts 10% of *natural* settled-failing candidates, computed on archived yes/no scores. For Qwen those are the think-block chat format, not the plain observation readout now in the roster.

G4, P1 and the stress arm instead use the blind value that accepts 10% of *stress* candidates, which are contents-based takes (M1). How many natural candidates (mostly location and holding failures) that threshold accepts is unknown. So whether G4 passes, and how big the realised exposure is, cannot be predicted from the committed numbers.

**Fix.**
- Report, as a contrast-blind diagnostic, the share of natural settled-failing candidates the blind prompt accepts at the common threshold, and G4 at both thresholds.
- Say in 11.5 that the planning exposure does not transfer.

### M3. Gate parameters were chosen knowing the contrasts, and Llama and Mistral are being rescored for results already in the archive
**(a) The archived P1 analogue is already computed and committed, and section 11 does not report it.** `archive.py` already computed the P1 analogue per game on these exact states and committed it (`natcons_archive_exposure.json`, `per_game.task_caused_sfg`). At the natural-calibrated threshold:

| Model | Net extra settled-failing executions with the task line | Games where it is non-zero | Direction |
|---|---|---|---|
| Llama-3.1-8B | +26 | 11 | all positive (sign-flip p about 0.001) |
| Mistral-7B | +10 | 10 | one negative |
| Qwen3-8B | +4 | 3 | all positive |

Section 11 cites Llama's acceptance shift but not these values.

**(b) E* sits between the archived per-model exposures.** E* was moved from the independent bound (236 decisions) to a reversal share of 0.05, which comes from aware-versus-blind discordance on the same states. The resulting 84 sits between the archived exposures: Qwen 90 passes, Mistral 82 and Llama 64 fail. So the gate's *cutoff* was set knowing both the contrasts and which models it admits, even though the gate's *computation* is blind. The reversal share also differs by model: about 0.04 pooled, but Qwen's is 2 of 11, and on working goal-object candidates it is 13 of 23 at log-odds 0.

**(c) Llama and Mistral would be rescored with byte-identical prompts.** Their natcons prompts are identical to Stage 1b's. Both go through `messages_for(tag)` and `blind_messages` with the `yn_aligned` base, and `rq1v` uses the item id only for the counterfactual arms. So rescoring their 12,880 natural and 1,966 swapped prompts recomputes archived numbers, for about 1.6 GPU-hours. That is not a "non-independent extension".

**Fix.**
- Report the archived P1 analogue in section 11.
- Fix E* by a rule that does not use the archived contrasts, or turn G4 into a reading rather than a gate.
- Declare Llama and Mistral post hoc, outside any confirmatory family. For them, score only the stress candidates plus a reproducibility sample of natural candidates, compared with the archive.
- If a primary family is kept, limit it to the genuinely new data: OLMo-2 and the plain-text Qwen3-8B.

### M4. The reading table and the per-episode interpretation
**(a) The margin reading is almost guaranteed.** P1 counts at most one change per pivotal decision, and a gate-passing model has about 0.6 to 0.7 such decisions per episode. So the 90% interval will almost always sit inside ±0.4. The row "no decision change beyond the margin" (`decision.py:283-285`) then follows from exposure, not from evidence.

**(b) The per-episode sum is not a success cost.** D<sub>g</sub> adds up one-step counterfactuals along a *no-verifier* trajectory that is full of repeated loops (B4). Multiplying it by the 5-points-per-execution cost (the success cost per wasted execution, h) does not give a deployed success cost.

**(c) Part of D sits outside the G4 unit.** About a quarter of Llama's archived P1 (7 of 26) comes from states where the settled-failing candidate was not pivotal under the blind prompt: the aware prompt rejects an earlier candidate that the blind prompt accepted. The G4 unit and the power model leave this channel out.

**(d) The stronger roster can never read as a change.** For those models `adj.get(m)` is `None`, so their reading can never say a change occurred.

**Fix.**
- Make "inside the margin" a reading only when the attainable maximum exceeds the margin by a stated factor; otherwise "bounded by exposure".
- Report P1 per distinct decision and with repeats collapsed.
- Give the stronger roster its unadjusted p-value, labelled descriptive.

### M5. Job time budgets leave out model loading, so long jobs can be killed and lose their timing record
**Where:** `score.py:95-103`, `natcons_score.sbatch:21-28`.

The time budget starts inside `score_states`, after loading and G0, and the margin is 240 s. A 27B or 31B model loaded from shared storage in the last slot can overrun the wall time.

Slurm then kills the job before `run_meta` is written (`score.py:174-179`). The measured seconds per score is lost, and `cost_decision.measured` silently falls back to the prior rates. Scores and done markers stay safe, because both are fsynced.

**Fix.**
- Pass an absolute wall-clock deadline (from the job's start), checked between states.
- Write `run_meta` at start and update it after every N states.
- Use a margin of at least 900 s for the 80 GB models.

### M6. The GPU constraint has no brackets
**Where:** `natcons_submit.sh:55`, `56`, `61`, `65` and `67`.

The constraint is written `gpu-l40s|gpu-a40|gpu-h100|gpu-h200`. This repository's own `pace/bridge.sbatch:11` and wave B's sbatch say "Brackets because ICE appends &cuda13".

**Fix.** Use `--constraint="(gpu-l40s|gpu-a40|gpu-h100|gpu-h200)"`, and likewise for the 80 GB constraint.

### M7. The stronger-roster loader drops wave B's safeguards
**Where:** `wm_models.py:87-120`.

Compared with wave B's `LogoddsScorer`, the natcons loader:

- has no strict loading check (missing or unexpected keys, modules off the GPU);
- does not check that the loaded revision equals the pin — `self.revision = _commit_hash or spec.revision` hides a mismatch, whereas the base `WorldModel` raised;
- does not assert the serve or serve2 versions (transformers 5.23.0, torch 2.14.1, no `kernels` package, as `pace/bridge.sbatch` does), only the major version;
- does not normalise the output of `apply_chat_template` (wave B's `_ids` handles nested lists);
- skips the Gemma 4 attention-agreement check (D-B1);
- inherits Qwen3.8's default `preserve_thinking` (empty think blocks written into the few-shot replies), which wave B flagged as fragile. This one is fine if it is disclosed.

G2 would catch a grossly broken model, but not a subtly wrong one.

**Fix.** Load through wave B's `check_loading` (`output_loading_info=True`), raise on a pin mismatch, and assert the exact environment versions in `natcons_env.sh`. Let the smoke include one prompt where the reply rendered by the template is checked against the `Yes`/`No` token ids.

## MINOR

1. **The stress arm has fewer insertions than stated.** 11.5 and the summary say "about 1,556 insertions" and "about 1,500 states". The first-of-arrival rule leaves **972** insertions in 118 games.
2. **The planted check has no expected value and no pass criterion.** Note also that injecting "accept" with probability 0.114 on top of the blind decision gives a net shift of 0.114 times the blind rejection rate, not 0.114. Fix: compute the expected planted contrast and state a tolerance.
3. **The oracle's ±30 can be beaten by the threshold.** `ORACLE_L = 30` (`decision.py:39`): with the observation readout, the stress-calibrated threshold could exceed 30, and the oracle would then accept nothing. Fix: use ±inf, or the threshold ±1.
4. **A possible KeyError.** `keys` is taken from `recs[0]` (`decision.py:362`) and then indexed for every record (`384`). If the two folds differ in whether the threshold calibrated on natural candidates exists, this raises a KeyError. Fix: take the union of keys and skip missing ones.
5. **A rare crash loop in the observation readout.** If log P("Nothing") is exactly 0.0 in float32, `log1mexp` returns −inf and `quant` raises `OverflowError` (`wm.py`). The job would crash again at the same state on every restart. Fix: clamp.
6. **Resumes do not check the prompt hash.** A resumed job does not compare `prompt_sha` with the rows already written. Changing `NC_SHARDS` between submissions rescores states whose done markers sit in other shard files, because only the job's own file is read. Fix: read every `done_<model>_shard*.jsonl` in the folder, and refuse on a commit or prompt mismatch.
7. **The smoke's timing sample is biased.** It times only the first 30 or 15 states of the first game(s), which have short histories, so seconds per score is biased low. Fix: take a seeded spread of states.
8. **The goal-object definition differs between populations.** With-list uses Stage 1b's `targets_goal_object`; stress and no-list use the planner's regex. G2's positives include 189 "examine" candidates, which are easy and inflate the AUC.
9. **The swapped object differs from section 2's rule.** It comes from Stage 1b's per-state `pick_swap`, not "a seeded rule keyed on the game id" (section 2). It is descriptive only; state it.
10. **Power ignores Holm.** It is computed at α = 0.05 although P1 is Holm-adjusted across up to four anchor models.
11. **The no-list stage cannot finish.** It is costed at 7.5 GPU-hours but submitted as one 4:00 job for four models, so it will end partial.
12. **The HF cache path needs one check.** `HF_HUB_CACHE` points at the root of `hfcache` (as in W2s2), whereas `_common.sh` uses `hfcache/hub`. On the login node, check that each of the seven pinned snapshots resolves offline before the smoke.
13. **Notes and settings are out of date.**
    - The handoff cites `review_natcons_pipeline_2026-12-14.md`, which does not exist, and says "nothing tagged" although the smoke tag exists.
    - `NC_NICE` defaults to 0, the agent-harm tier; check it against the queue-tier policy.

## Answers to the four focus questions

**1. Hidden selection based on outcomes.**
- No state, candidate or game is selected on scores or outcomes.
- The gates and thresholds are blind in their computation, and the cross-fitting does not leak.
- The stress results are kept apart from the representative ones. The representative threshold does use stress candidates, which is disclosed.
- The real exposure is in the *choice* of parameters: E* and the reversal share were set after the archived aware-versus-blind contrasts on the same states were computed (M3).
- The stress-arm bug (B1) would manufacture contrasts.

**2. Representativeness.**
- The states and candidate lists are the agents' own and are labelled correctly under the regime rule.
- But the primary label is mostly location and holding failures, and "strict" is mislabelled as section 2's definition (M1).
- Exposure is inflated by no-verifier repeats (B4).
- The 11.2 numbers reproduce. The 11.5 power and the "about 1,556 insertions" are overstated (B4, Minor 1).

**3. Statistics.** The rules, the sign-flip test, the bootstrap, Holm, the attributable errors and regret are correct. Defects:
- the stress fallback (B1);
- the margin reading is near-automatic (M4);
- the planted check has no criterion (Minor 2);
- the oracle constant (Minor 3);
- the power model's independence and spread (B4).

**4. Pipeline safety.**
- Per-state outputs are atomic and resumable.
- The submit helper's guards are broken (B3), the smoke's time budget is broken (B2), and load time is outside the budget (M5).
- The constraint lacks brackets (M6), the stronger-roster loader lacks safeguards (M7), and the tag check is too loose (B3).
- Environment selection by major version and the thinking-off ending checks are right in principle.
- The first-token readout matches agent-harm for the anchors and wave B for the stronger models.

## Verdict

**Smoke.** Not as tagged: the anchor half scores nothing.

It can be submitted after:
- fixing B2 (budget, and the readout's required-model check);
- M6 (brackets);
- preferably M7's load-time checks, since the smoke is where they would be exercised;
- re-tagging.

Its cost (about 0.35 GPU-hours, capped at 0.83) is acceptable once those are in.

**Full anchor and strong runs.** Not yet. Before submitting:

- **B3** must be fixed in the helper (duplicate-submission guard, resubmission and analysis dependency, frozen-tag requirement).
- **M5** must be fixed (wall-clock deadline and early `run_meta`).
- **The design must be corrected before freezing:**
  - B4: power and E* with clustered draws at the archived spread;
  - M1: the label, broken down by reason and verb, and the false "strict = section 2" claim;
  - M2: the threshold transfer;
  - M3: disclose the archived P1 analogue, set E* by a rule independent of the contrasts, and treat Llama and Mistral as post hoc;
  - M4: the reading rules.
- **B1** can be fixed after scoring but must be fixed before any stress result is read.

On budget: rescoring the natural candidates of Llama and Mistral should be dropped in favour of the archived scores plus a reproducibility sample, which saves about 1.6 GPU-hours.

On expectations: after the B4 correction the honest forecast for the representative P1 is "bounded by exposure" or "not determined" for any shift short of Option C's. The owner should decide whether the remaining value is in the stress arm and in prediction quality without a threshold, before spending the full 9.4 GPU-hours.
