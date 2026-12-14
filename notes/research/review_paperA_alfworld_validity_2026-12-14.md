# Independent review of Paper A ALFWorld studies 6 and 7 at 05cf4fa (2026-12-14), saved verbatim

One fresh reviewer (general-purpose agent, no part in the design), read-only, given the files and the binding requirements but not the author's conclusions. Its report follows unchanged. The fixes are listed in the design note, section 10.

---

# Adversarial review: Paper A ALFWorld Studies 6 and 7 (branch research/paperA-alfworld-validity, commit 05cf4fa)

## Verdict

**Not ready to freeze.** Most of the machinery is solid. It has atomic markers, item-hash checks on resume, a contrast-blind practice partition and smoke, RQ2's verdict function and Holm, a weighted permutation that matches the weighted mean, and the predictions hash test. The 18 tests pass. Two defects must be fixed before the tag, because the tag fixes the item builder and the hashed predictions:

- **The swapped object breaks RQ2's swap rule.** The design and gap-audit flag 2 promise RQ2's rule. On a 40-game mock build, about 7% of the primary C items have the swapped object sitting in the action's receptacle.
- **The "cue-balanced" pair is not cue-balanced.** The `inventory` step only moves the success cue back one observation. One step back, it separates S2 from M2 perfectly, and M2 is always exactly one step longer than S2. The design calls the cue "at chance by construction", and the analysis reports only the literal last-observation baseline, which will read about 0.5. So the analysis would publish a falsely reassuring number.

Several MAJOR problems also change hashed predictions or pre-specified analyses, so they should be fixed in the same pass:

- Several predictions have no analysis that computes them.
- The parser audit samples only neutral-line practice generations.
- Gap-audit flag 5's per-arm agreement between the score and the generation is missing.
- The practice scoring gate can void a co-primary model on as few as 8 successes.
- The build has no per-game error handling.
- The expanded tier and its reasoning condition cannot run as written, because of a race on the base model's gate and reuse of DONE markers across tiers.

The minimal-tier GPU path (Qwen3-8B and Llama-3.1-8B) looks runnable on ICE as written, apart from findings 9, 13 and 14.

**What I checked.** I read every file in scope plus the reused code: build, composition, run, classify, gates, parser_audit, analysis, cost, the sbatch, env and submit scripts, families (open_scorer, _gate, rescore_spec, tokenization and wave-B checks), logodds (score_pair, free_generate, _encode, _stop_tokens), rq1/rq1v arm_messages, prompts.world_model_prompt, transitions (history_facts, _failure_determined, determination_reason), goals.swapped_goal, candidates._find_success_obs, scene.scan_scene, env/server.py, replay.py and _common.sh. I compared the submit helper with `origin/research/W2s2:pace/W2s2_submit.sh` and the X1 sbatch files on `origin/research/X-items`.

I ran:
- `pytest tests/test_paperA_alfworld.py`: 18 passed.
- A mock build (WF_MOCK_ENV=1) of 6 practice games and 40 evaluation games into the scratchpad, then a script checking the swap rule, the cue structure and history lengths. The scripts are `/private/tmp/claude-501/s/713173697456/scratchpad/pa_review/mockbuild.py` and `/private/tmp/claude-501/s/713173697456/scratchpad/pa_review/inspect.py`.
- `python -m wf.paperA.cost --planned`, which reproduces the design table exactly: minimal 2.38 GPU-h central (4.43 upper), preferred 16.09 (29.63), expanded 26.97 (49.98).

---

## Findings

### 1. BLOCKING: the swapped object z breaks RQ2's swap rule for every C action whose receptacle is not x's home

**Evidence.** RQ2's rule bars any object type located at reset in the action's own receptacle, meaning the receptacle after "from", "to" or "with" in the action (`wf/data/goals.py:50-52`, called by `wf/data/transitions.py:147-166` with `receptacle_in_question=_receptacle(action)`).

Paper A picks z once per game and bars only types at x's home (`wf/paperA/build.py:141`, `z_opts = [... t not in _types_at(scene, x_home)]`). The C kind, however, also contains `take x from <where the agent stands>`, `move x to <where the agent stands>`, `move x to <target>` and `heat/cool/clean x with <tool>` (`build.py:306-314`). For those actions z can be sitting in the action's receptacle.

The design says z "follows RQ2's swap rule (... no instance in the action's receptacle)" (design line 65). Gap-audit flag 2 binds "the frozen RQ2 swap rule".

**Verified.** In the 40-game mock build, 16 of 224 C items (7%) have z in the action's receptacle at reset. No other kind is affected, because twin actions use x's home, which is excluded.

**Why it matters.** Under the swapped line, the agent then stands at, or acts on, the receptacle that holds the swapped goal's object. That is the situation RQ2's rule was written to avoid. It is a silent change to the primary item population of a "replication".

**Fix.** In `candidate_failures`, drop any action whose receptacle (computed the same way as `transitions._receptacle`) holds a z-type instance at reset, using `scene.locations`. Then add a data-gate assertion and a test that no item has z in its action's receptacle.

### 2. BLOCKING: the "cue-balanced" pair S2/M2 is cue-balanced only for the literal last observation

**Evidence.** S2 is S plus `inventory`, and M2 is M plus `inventory` (`build.py:365-379, 469-473`). S's last informative observation is the arrival at, or opening of, the receptacle where x is seen. M's is "go to <other receptacle>", whose observation never names x's instance (`build.py:266-282`).

So the observation one step back names the action's object in every S2 and in no M2. M2's history is also always exactly one action longer than S2's, because M is S's repair (minus any `move`) plus one `go to`.

**Verified on the mock.**
- "Observation one step back names the object" gives success 26 of 26 and failure 0 of 26, so its AUC is 1.0.
- History lengths: S2 is {4, 5, …, 12} and M2 is exactly the same set shifted by +1.
- The last-observation flag is False for every S2 and M2, so the reported baseline `cue_baseline_last_obs_mentions_object.S2_vs_M2` (`analysis.py:266-270`) will be 0.5.

Design line 95 says the C5 cue "is at chance here by construction". That is true only for that literal rule. The same shallow heuristic shifted by one step ("the latest informative observation names the object") is perfect.

The assessability gate (neutral-line AUC of S2 against M2 of at least 0.70, `analysis.py:272`) can therefore be passed by that cue. A reviewer will dismiss the failure-specificity reading, which answers gap-audit objection 1b and flag 4, as C5 moved one line up.

**Fix.**
- **Equalise what the two histories show.** In S2, insert a location-preserving step after x is seen whose observation does not name x. For example, add `look` (its reply names the receptacle, not the object), or examine the receptacle and verify on the server that the reply omits x. Then both S2 and M2 have x named two steps back, and only the location fact differs, which is the inference you want to test.
- **Equalise length** by the same step.
- **Check the replies on the server first.** Both `look` and `examine` replies must be checked before the builder relies on either.
- **Report several contrast-blind cue baselines.** Report "object named in the last k non-inventory observations" for k = 1, 2, 3, "the last arrival line names the action's receptacle", and history length. Make assessability require the shallow baselines to be near chance.
- **Correct design line 95.**

### 3. MAJOR: several hashed predictions have no computation or decision rule in the analysis

The predictions are frozen by hash, so each one needs an exact estimand and criterion before the tag.

- **P6.2** (step 0 exceeds later steps for Qwen): `study6_model` computes the two effects separately (`analysis.py:218-219`) but no difference with an interval.
- **P6.3** ("near zero (absolute value below 0.5 nats)"): it does not say whether this means the point estimate or the whole interval inside ±0.5. Only `kind_WF` is computed. Without an equivalence rule, a low-power result will "confirm" it.
- **P6.4, second clause** (cue-balanced specificity "not determined" for at least one model): this predicts a null that a study with at least 30 pairs (the gate minimum) will almost surely produce whatever the truth is, so it carries no information. See finding 8.
- **P7.3, first clause** (aligned accepts more failing C items): this is the same quantity as primary P7.1. The per-arm `false_accept_greedy` covers all failures, not C, and has no paired interval (`analysis.py:425`).
- **P7.4** (Brier of the sampled frequency worse under aligned "on failures"): `brier_aligned_minus_swapped_f` pools failures and successes of the validity subset (`analysis.py:437-441`).
- **P7.2, second clause** ("larger for Qwen than Llama"): no between-model contrast is computed.

**Fix.** Add one line per prediction to the predictions file naming the exact metrics key, the population and the decision rule. Add the missing computations: a step-0 minus later difference with a game bootstrap; Brier on failures only; a between-model Spearman difference, or drop that clause. Replace P6.3's wording with an explicit point or interval rule.

Also pre-specify that the coherence conclusion in design section 9 ("removes the objection that RQ2's effect needs goal-consistent histories") is read on items with history length above zero. Step-0 items have no history in either study, yet carry about 11% of RQ2's weight and Qwen's largest effect.

### 4. MAJOR: the parser audit cannot detect a classifier error that differs between the aligned and swapped lines

**Evidence.** `parser_audit.export` samples only practice generations under the neutral line, stratified by true outcome (`parser_audit.py:42-50`). Practice items are mostly failures, whose generations are presumably "Nothing happens.", which is trivially classified. The Study 7 primaries are differences between aligned and swapped generations on evaluation C items, where the text distribution can differ. For example, the model may describe the goal action, write a plan, or name the goal object with a different index.

An audit that passes on easy neutral text says nothing about misclassification that differs by arm. Such misclassification is exactly what would bias the generated-outcome shift and the linkage.

The certification also is not tied to models: `certified()` checks only the key hash (`parser_audit.py:101-107`). After a minimal-tier audit, Study 7 would be read for preferred-tier models whose outputs were never audited.

**Fix.**
- Add an arm-blind evaluation stratum to the export: aligned and swapped greedy generations on C items, arm hidden from the labeller, nobody computing per-arm summaries.
- Stratify by classifier class as well as true outcome, so that "other" and paraphrases are represented.
- Record the audited model list in `parser_audit.json`, and read Study 7 only for those models.

### 5. MAJOR: gap-audit flag 5's per-arm agreement between the score and the generation is not computed, and primary (b) is close to mechanical

**Evidence.** Flag 5 asks for "item-level agreement with the log-odds", and the gap table cites Pilot A's sign agreement (91% and 65% against a 90% bar). `study7_model` never computes, per arm, the agreement between "L above zero" and the greedy class.

Primary (b), the Spearman correlation between the item's log-odds change and its change in generated outcome (`analysis.py:448-455`), measures something different. The generated change is mostly 0 and otherwise ±1. A flip depends mainly on where the swapped L sits relative to the first-token decision boundary, not on the size of the shift. Greedy output and L also read the same next-token distribution, so a positive correlation is close to guaranteed whenever primary (a) is positive. The design already makes this point for the sampled frequency (lines 246-247).

**Fix.** Pre-specify per-model, per-arm agreement on failures and successes: the agreement rate between "L above zero" and greedy success, Cohen's kappa, and the same for first-token L, with Pilot A's 0.90 bar as the stated criterion. Either make it a primary in place of (b), or keep (b) and say explicitly that it tests internal consistency, not external validity.

### 6. MAJOR: the scoring gate can declare a co-primary model "not interpretable" on very few successes

**Evidence.** The practice partition is 16 games. The data gate needs only 8 practice successes (`build.py:50`). The mock gave about 2 successes (S, S2, WS) per game, so roughly 30 would be expected on 16 games. The scoring gate is an AUC of at least 0.70 (`gates.py:40-56`) with no interval and no minimum success count. With 8 to 30 positives, the AUC's standard error is about 0.08 to 0.15. A model with a true AUC near the threshold, plausibly Llama, could fail by chance. If Llama fails, it enters Holm as p = 1 and becomes "not interpretable".

**Fix.** Raise the minimum practice successes to at least 40, either with more practice games (cheap, CPU only) or by also taking practice twin chains from more failure states per game. Record the AUC's bootstrap interval, and state what happens when the interval straddles 0.70.

### 7. MAJOR: the build has no per-game error handling, so one server exception stops it for good

**Evidence.** `cmd_build` calls `build_game` with no try/except (`build.py:520-528`). Any `RuntimeError` from `reset`/`step` (`server.py:252-253, 273-274`), an HTTP timeout (120 s) or a non-200 reply ends the process with rc 1. The sbatch then exits ("build … failed", `paperA_build.sbatch:33`). A rerun hits the same game again. Over 213 games, about 40 resets per game, and a server known to leak memory, this is a realistic stop with the deadline on Dec 16.

**Fix.**
- Catch transient errors (connection, timeout), restart the server (exit 3 already does this), and retry the game once.
- Record a game that fails deterministically as `status: "error:<type>"` in `build_raw` and continue. That exclusion is recorded before any score.
- Log the elapsed time per game. The 6-hour limit has not been measured: a rough estimate of about 40 resets × 1–3 s × 213 games gives 2.5–7 h.

### 8. MAJOR: no power analysis, and the failure-specificity contrast is probably too weak to read

**Evidence.** The design has no power calculation; neither design file mentions power. The cue-balanced readout needs only 30 pairs (`analysis.py:272`; data gate `build.py:48`). Within-pair differences in Qwen's two-candidate effect are several nats wide (RQ2's per-item SD for Qwen is about 6 nats; standardized effect 1.02 at 6.12 nats). With 30 to 60 pairs, the interval half-width is about 1.5 to 2 nats.

So the contrast cannot distinguish "uniform goal-object prior" from strong specificity, which is gap-audit objection 1b's question. P6.4 then predicts the uninformative outcome (finding 3).

**Fix.** Simulate power from X1's twin variances. Raise the number of chains per game: several failure states per game, chains on a second x instance, and using both strata. Pre-specify a smallest effect size of interest, so that a null can be reported as "excludes specificity larger than Δ" rather than "not determined".

### 9. MAJOR: tier handling is broken for the expanded tier, and time limits do not match the projected costs

**(a) DONE markers are reused across tiers.** `cmd_full` returns "already DONE" before looking at the tier (`run.py:258-260`, before `run_meta` at 265). After a minimal or preferred run, an expanded-tier job for the same model never scores games 101–197. It also never reruns the validity samples at 8 instead of 4, because units are keyed by item and arm only (`run.py:164`). The analysis's completeness check then marks the model "not interpretable".

**(b) The reasoning condition races its base model's gate.** `chain` submits every model in parallel with no dependency (`paperA_submit.sh:49-52`). The reasoning job reads `gates/qwen3.8-27b.json` as soon as it has loaded, and if the file is missing it writes `DONE` with status `base_model_gates_not_passed` (`run.py:270-274`). The resubmission then skips models that have DONE (`paperA_submit.sh:71`). Both jobs download a 27B model first, so the reasoning job will usually check before the base model writes its gates. The reasoning condition would then never run.

**(c) Time limits and the one-resubmission rule do not fit the cost projection.** The 27–31B jobs get 6 h (`paperA_submit.sh:42`), but their projected upper cost is 9.23 GPU-h (preferred) and 15.31 (expanded); central is 5.02 and 8.22. One resubmission cannot finish the expanded tier.

**(d) The smoke cannot measure the preferred tier.** The `smoke` stage refuses once `smoke/qwen3-8b/timing.json` exists. `PA_MODELS` defaults to the minimal pair, and the smoke sbatch is fixed to L40S (`paperA_smoke.sbatch:11,23`), which cannot hold a 27B model. So preferred-tier rates can never be measured, yet the design says the measured projection sizes the reservation.

**Fix.**
- Store the tier in DONE, and refuse or extend when the tier differs. Key validity samples by the sample count, or by the tier's games.
- Make the reasoning job `afterok` on the base model's job, or exit without DONE when the base gates are absent.
- Derive `-t` from `cost.json` (upper × 1.2), or split the large models into shards.
- Make the smoke tier-aware, with a GPU constraint per model and a guard per model.

### 10. MAJOR: the expanded tier's reasoning cost is underestimated by about 10×, and 8-sample units are not scaled

**Evidence.** `THINK_TRACE_S = 0.8 * 3.8 * 1.5` gives 4.6 s for a 4-sample unit of up to 1,536 new tokens on a 27B model (`cost.py:30`). Decoding a 27B model in bf16 on an A100-80GB is bandwidth-bound at roughly 30–40 tokens/s per step, so a long reasoning unit is about 40–50 s. The 240 units are then about 3 h, not the projected 0.65 GPU-h.

Expanded-tier sample units use the 4-sample rate although the expanded tier uses 8 samples (`cost.py:23, 51`; `common.py:35`).

**Fix.** Scale the reasoning cost by the expected trace length, cap it with a measured smoke, and multiply the sampling unit cost by the sample count divided by 4.

### 11. MAJOR: "fresh games" has not been checked against train trials, and the AgentGym reset index has not been checked against the mapping

**Evidence.** Freshness is established only by index scans. `used_games.json` holds split-local indices; the note records that the targeted `valid_train` scan was stopped by its timeout. The data gate's "practice and evaluation share no game" compares id strings such as `train/…` against `valid_train/…`, so it can never fire (`build.py:593-595`).

ALFWorld's `valid_train` is drawn from the training scene pool; the design itself notes shared floorplans. If any `valid_train` trial directory duplicates a `train` trial, two leaks are possible:
- Example set 1 (`train/700`, `train/270`, `train/2332`) would put the very same game into the prompt as an example.
- Pilot A and Tier 0's 50 train games would make some evaluation games not fresh for these two models.

Separately, `reset` uses the global index `2420 + k` (`server.py:31-36`), while `object_traits` reads the k-th mapping entry's PDDL (`server.py:213-231`). `valid_train` has never been reset in any study, so the alignment between the two is assumed, not tested. A mismatch would silently give wrong traits and therefore wrong swap feasibility.

**Fix.**
- In the data gate, compare `task_type/task_id` (the trial directories) of every evaluation game against all barred train games, including the 11 prompt-example games, and against the practice games.
- In `build_game`, assert that the reset's task line matches the mapping's task (from the game directory's `traj_data.json` or the PDDL goal).

### 12. MINOR: the strata are not balanced after drops, and real-minus-assigned compares different game populations

`strata` alternates over all games (`build.py:499-501`), but the two strata fail for different reasons (`real_goal_not_available` against `no_assignable_object`/`no_swap_object`). In the mock, 19 real games against 9 assigned games produced items. Design line 65's "each stratum has half" is false for the analysed sample, and P6.5 compares strata that differ in which games survived.

**Fix.** Decide eligibility for both strata first, alternate only among games eligible for both, and report the drop counts per stratum.

### 13. MINOR: the scoring environment differs from RQ2's, and the design does not say so

RQ2 scored in transformers 4.51.3. This study scores in serve2 (transformers 5.23; `models.py`, design line 195). The families amendment records a 0.248-nat per-score difference on yes/no for Qwen3-8B between the two environments (`families.py` RESCORE_AMENDMENT). It is the same scorer as X1, not as RQ2.

**Fix.** State this in design sections 1 and 9, and call the study a conceptual replication with a different stack, floorplans and history policy.

### 14. MINOR: Slurm and submit details

- **ALFWORLD_DATA path.** `paperA_env.sh:11` sets `${HOME}/.cache/alfworld`. Every other job uses `${WORD2WORLD_ROOT}/data/alfworld` (`_common.sh:31`; `notes/reproducing.md:59`, "the home cache is intentionally not required"). The AgentGym server reads this variable (prepare_alfworld patches it to `setdefault`), so the build depends on the symlink that `fix_env.sbatch` created. Use the documented path, and set `WORD2WORLD_ROOT` before sourcing `_common.sh`, as `x1_cpu.sbatch` does.
- **Smoke cap not enforced.** The smoke's time limit is 0:40 (`paperA_smoke.sbatch:8`), which allows 0.67 GPU-h against the binding cap of 0.3. Set `--time=0:18:00`. The smoke's 24 items are the first 24 practice items (`run.py:331`), i.e. one or two games; sample them across games for representative prompt lengths. `cmd_smoke` also does not check the items' SHA-256 against the data gate.
- **Login-shell variables leak into jobs.** `sub()` unsets only the dev and mock variables (`paperA_submit.sh:22`). A `WF_WEIGHTS=local` or `WF_WEIGHTS_RECORD` left in the login shell would make the families gate demand a weights record for the anchor models, and `PA_MODELS` would leak into the smoke. Unset these too, as W2s2's helper does for its own variables.
- **`resubmit` does not handle a failed submission.** It appends an empty id when `model_job` fails, and it does not cancel jobs already submitted (`paperA_submit.sh:72`).
- **Running `analysis` blocks `resubmit`.** `n_chain` counts `analysis`-stage submissions too (`paperA_submit.sh:57`), so running `analysis` before a needed resubmission blocks it.
- **The audit export can be frozen incomplete.** It runs once, guarded by `export.json` (`paperA_analysis.sbatch:19`). If a model job died before its practice generations, the export is frozen with one model and can never certify (fewer than 200 rows). Require every tier model's `gates/<model>.json` before exporting.
- **The reasoning model's weights record is never checked.** The reasoning job skips the families gate, so `weights_check` never runs on its node-local download. Rely on prefetch's exit status explicitly, or call `weights_check`.

### 15. MINOR: weights and composition

There is no rule for sparse cells. A cell with few items and a large RQ2 share gets a large weight (`composition.py:62-76`). Pre-specify a minimum cell count (for example, merge or drop cells with fewer than 5 items) or a cap on weights, and gate on effective n as well as coverage.

There is also no fallback if the data gate fails, for example fewer than 500 C items in 100 games. Pre-specify whether the next games in the seeded order are added.

### 16. MINOR: smaller code and documentation issues

- **Docstring count.** The `build.py` docstring says practice is "24 train games" (`build.py:10`); the code and design say 16.
- **Substring match.** `last_obs_mentions_object` uses substring matching, so "apple 1" matches "apple 10" (`build.py:358`). Use a word-boundary regex.
- **Shared spots in M items.** M/M2 do not apply `at_shared_spot` to the "away" receptacle (`build_mfail`, `build.py:268-282`), whereas C and Ft do. A model cannot tell from the history that the agent is "away".
- **Partial units on resume.** A unit is greedy plus several samples written in one append (`run.py:179`). A kill mid-write on network storage can leave some sample lines, and the (item, arm) key then counts as done. Store `n_samples` per unit and require it on resume.
- **Reasoning-condition output.** Samples are decoded with special tokens kept (`run.py:108`), so the answer line carries `<|im_end|><|endoftext|>…` padding. The `exact` readout will always fail for that condition. Strip trailing special tokens after splitting off the think block.
- **Resume after a deviation tag.** `run_meta` refuses to resume under a different commit (`run.py:117-119`), so any deviation re-tag after partial data means deleting runs. Document this in the deviation procedure.
- **Classification before certification.** Generation records already carry `cls` and `success` (`run.py:176-178`), so the Study 7 contrasts can be computed from the raw files before certification. Note in the runs procedure that nobody inspects `eval_greedy.jsonl` until certification.
- **"Replicated" rule.** "Replicated if supported for at least one model" is RQ2's rule, but P6.1 predicts both. Report both readings prominently, so that a Qwen-only result is not headlined as a replication.

---

## Checked and found sound

- History reconstruction against the server: `prefix_history` matches `history_text_from_state`, and C and Ft items are kept only on an exact match.
- Determination labels: the drawn cell and the recorded cell use the same `determination_reason` inputs. Success determination uses X1's strict checker. o_plus comes from the engine through RQ2's `_find_success_obs`, and a twin's reply must equal it.
- Item ids are unique by construction. The item hash covers the prompt and label fields.
- Resume refuses records with a mismatched hash. The gate is written atomically and checked for consistency.
- Practice, gates and smoke use the neutral line only (confirmed by the mock end-to-end test). The families tokenization gate scores no contrast.
- The AUC mid-rank formula is correct. The permutation on weight × difference equals the weighted mean. Holm treats a missing model as p = 1. `prereg_rq2_verdict` is RQ2's.
- The weighted estimator's bootstrap holds the weights fixed, as the design states.
- Every job carries `-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00`. No script creates or pushes a tag. Tag and dirty-tree checks run in both the submit helper and the job preamble.
- The cost helper reproduces the design table, and its pass, greedy and sample counts per item and arm match `run.py`.
- The `inventory` reply "You are not carrying anything." is enforced at build time, so a mismatch on the real server only drops pairs, which the data gate would catch.
