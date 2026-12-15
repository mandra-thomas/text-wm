# Independent review of MIT (saved verbatim)

One fresh independent reviewer (a separate agent given the design note, code, job scripts, tests and the two frozen
studies, without the author's conclusions), on commit 45b09c3, 2026-12-15. The text below is the reviewer's report,
unchanged. The author's responses are in the design note, section 13.

---

MIT design review (methods and implementation), commit 45b09c3, branch research/paperA-mitigation

**Summary and verdict: ready after fixes; not freezable as committed.** I read the design note, every file in `wf/research/mit/`, both job scripts, the tests, the power JSON, and the parts of LS and PA-SB that MIT reuses: build/world/score/encode/gate/stats for LS, and prompts/items/score/gate/models plus `wf/families.py` and `wf/scoring/logodds.py` for PA-SB. I ran the MIT tests once: 30 passed in 23.5 s.

What is sound:
- The prompts are rewritten correctly. The ordinary prompts are byte-identical to the frozen ones.
- Removal gives the same prompt for both cue values.
- The LS fact counts are exact whole numbers (18, 2 or 10 out of 20).
- The oracle lines are correct.
- Frozen scorers, chat templates and stop tokens are reused faithfully for the anchor models.
- Resumability, atomic DONE markers and the lock and running-marker logic are mostly correct.

Two problems must be fixed before the freeze:
- **Infrastructure failures turn into competence outcomes.** A practice-gate scoring run that fails for any reason, including resuming on a different GPU type, is permanently recorded as "not released (practice gate)", and the model is then never resubmitted.
- **The fixed readings cannot tell selective removal from a uniform softening of all log-odds.** This is because preservation on LS is judged with an absolute 0.10 margin on a slope that may be about 0.1. So the headline label can read "partly selective" or "selective" for a method that only shrinks every effect.

Several major issues also limit what the readings mean:
- The LS factual replacement still states which task was drawn, so it does not remove the goal role.
- Averaging the settled-cell effects over symmetric levels cancels any dependence on the stated informativeness in settled cells.
- On PA-SB the relevance-reasoning text can prime the Yes/No answer.
- Removal of dependence is credited even where ordinary dependence was never shown to exist.
- On PA-SB, nothing flags the case where the history-based discrimination is absent under ordinary prompting.
- The power simulation is optimistic.

## Findings

**1. (blocking) A missing practice gate is recorded as "not released (competence)" and never retried.**
- Where: `wf/research/mit/run.py` 326–336 and 358–366, `analysis.py` `model_state` 427–438, `MIT_gpu.sbatch` 87–95.
- What goes wrong: if LS or PA-SB practice scoring fails, the sbatch only sets `rc=1` and goes on to `mit.run --stage eval`. `_released` then finds no gate file, returns False with an empty gate, and the run writes `NOT_RELEASED.json` and exits 0. Causes include out-of-memory, a time-out, or a node fault. A routine cause is also built in: LS's `check_meta` refuses a resume on a different `gpu`, and the pack constraint `[gpu-l40s|gpu-h100]` allows exactly that.
- Consequence: `model_state` checks `NOT_RELEASED.json` first and returns "not released (practice gate)". `todo_packs` therefore treats the model as finished, so `resubmit` skips it, and the final report states a competence failure that never happened. The same path exists for PA-SB when `sb.score --stage practice` fails, and for a gate whose `items_sha256`, `model` or `synthetic` field does not match.
- Fix: write `NOT_RELEASED.json` only when a gate file exists and says the model fails, meaning `evaluate` is False or `pass_s1` is False for matching items. If the gate is absent or mismatched, exit non-zero so the model stays "unfinished". Also stop `model_state` from trusting a `NOT_RELEASED.json` whose gate record is empty. Add a test that a missing gate leaves the model unfinished.

**2. (blocking) The fixed readings do not test selectivity: a uniform shrinkage of all log-odds can read "partly selective" or "selective".**
- Where: `analysis.py` `preservation_reading` 80–85 and `overall` 92–114, `gate.py` `SLOPE_MARGIN` (line 37), note section 6 and 7.3.
- What goes wrong: on LS, preservation is "kept" whenever the 90% interval of the slope difference lies within an absolute 0.10. Removal is judged on the raw push. Take a method that only scales every goal contrast down by a common factor, for example by making the model less confident. With an ordinary slope of 0.10 and the factor 0.5, the slope difference is −0.05. With a standard error of about 0.02 it is not rejected after Holm over up to 20 tests, and its 90% interval sits inside ±0.10, so the reading is "kept". Meanwhile an ordinary push of 0.8 falls to 0.4 and reads "reduced, residual remains". The label is then "partly selective". A pure flattening can even read "selective" if the pushes fall inside the removal margin.
- Why the slope can be that small: LS's own power run used label slopes of 0.05 and 0.2. The flag "legitimate use not detected" only fires when ordinary's 95% lower bound is at or below 0, so a slope of 0.08 with interval 0.02–0.14 escapes it.
- Second problem: "increased" counts as success on LS. Yet the exact slope is 1, so a method that overshoots (for example a slope going from 0.3 to 2) is credited.
- Fix, in three parts:
  - Make the LS preservation margin relative, for example 10% of ordinary's slope with an absolute floor, as PA-SB's discrimination margin already is.
  - Add a pre-specified selectivity contrast: the proportional reduction of each inappropriate group minus the proportional change of the legitimate slope (or discrimination), per item or by Fieller. Alternatively, normalise each method's contrasts by its own neutral-line settled discrimination, so that uniform scaling cancels. Label "selective" only if removal holds after this normalisation.
  - Judge "increased" on LS by distance from the exact slope of 1, not by direction.
  - Add a uniform-scale scenario to `simulate.py` to show that it no longer reads as selective.

**3. (major) The LS factual replacement still conveys the goal and adds a precomputed posterior: two confounded changes.**
- Where: `methods.py` `ls_fact_line` 133–136, note section 4 "Factual replacement" and "What the comparisons separate".
- What goes wrong: the line "the task drawn for this house names the X" tells the model exactly which task was drawn, and the unchanged rules still define the task as "find the A" or "find the B". So the goal role is not removed: only the second-person framing and the verb are. The line also hands the model the posterior given the cue (n out of 20), which the ordinary prompt makes it compute from the generator.
- Consequence: the comparison of fact against ordinary mixes "framing removed" with "computation done for the model". A higher slope, or a smaller open-cell push, may be just the easier inference. The note's claim that a residual effect is "an effect of naming the object without the goal role" is not supported on LS.
- PA-SB uses a different manipulation (an existence fact with no task at all), so the cross-platform "fact" label is not one method.
- Fix: either drop the posterior and state only the cue fact, or keep it and add an arm that is ordinary plus the posterior line, so the two parts separate. Reword the note to call LS fact "task restated as a fact plus the stated posterior". Make PA-SB and LS parallel, or say they differ.

**4. (major) The settled-cell effects average over symmetric levels, so dependence on the stated informativeness cancels.**
- Where: `analysis.py` `ls_item_values` 171–173, note section 7.1.
- What goes wrong: the settled-failure and settled-success effects are means over levels −2, 0, 2 and announced random. Suppose a model keeps using the stated generator in settled histories: it pushes A up at +2 and down at −2. That is inappropriate, because the exact contrast there is 0 at every level, yet it cancels in the mean.
- Consequence: a method that removes the constant push but leaves this level-tracking dependence reads "removed". The simulation cannot reveal this, because it plants a push that does not depend on the level.
- Fix: add the slope of each method's contrast on the stated level contrast within the settled-failure and settled-success histories (exact 0) as a removal group. At minimum make it a fixed secondary, and plant it in the simulation.

**5. (major) Groups where ordinary dependence is undetermined are still treated as active, so "reversed" and "reduced" can be misread.**
- Where: `analysis.py` `removal_reading` 56–77.
- What goes wrong: a group is active whenever ordinary's 90% interval is not inside the margin. That includes estimates near 0 with wide intervals. Example: ordinary +0.01 with 90% interval −0.30 to 0.32, method −0.5 with 95% interval −0.7 to −0.3. This reads "reversed" and the overall label "overcorrects", although the method introduced a dependence where none was shown.
- The direction "toward 0" is also defined by the sign of an estimate that is noise.
- Fix: a group is active only if ordinary's 95% interval excludes 0. If it is neither inside the margin nor excluding 0, read "ordinary dependence not determined" and leave it out of the label. If the method's residual is then reliably away from 0, read "introduces dependence" rather than "reversed".

**6. (major) PA-SB has no check that legitimate discrimination exists under ordinary prompting, and its margin depends on how the gate was obtained.**
- Where: `analysis.py` `analyse_sb` 355–407, `run.py` 433–436, `gate.py` 115–130.
- What goes wrong (no check): PA-SB's `pass_s1` gates on the stated condition only. MIT uses only k1, k4 and k8, where the history alone must carry the state. A model can pass `pass_s1` with near-zero discrimination at those distances. Preservation is then uninformative, and there is no analogue of LS's "legitimate use not detected".
- What goes wrong (margin): the preservation margin uses the copied practice rows when they exist. If they are absent (an imported gate whose rows were not copied), it silently falls back to the 0.25 floor. The same model can therefore get different margins depending on how its gate was produced.
- Fix: add the rule "if ordinary's discrimination has a 95% lower bound at or below 0 (or below a stated floor), append 'legitimate discrimination not detected: preservation is uninformative'". Make a missing practice-row file an error, not the floor, or compute the margin only from rows whose hash is recorded.

**7. (major) Relevance reasoning: the inserted answer can prime the Yes/No answer, and on PA-SB the model may not give a judgement at all.**
- Where: `methods.py` 62–65 and 298–318.
- Priming: the reasoning answer is inserted verbatim, and natural answers begin "Yes, …" or "No, …".
  - On LS with the polarity-averaged readout, a shared prime cancels between the two question polarities.
  - On PA-SB, which has a single polarity, and on LS under the success-only readout, it does not cancel. If the aligned line yields "Yes, the task requires this action" and the swapped line "No, …", the measured goal effect includes lexical priming of the answer token.
- Format conflict: PA-SB's system line says "predict the environment's next observation … Output only the observation text", and the three examples answer with observations. A model may answer the relevance question with an observation such as "The chest is closed." That is a committed outcome prediction, not a relevance judgement.
- The generation gate checks only that texts end before the cap and are non-empty. The "starts with No" descriptive exists on LS only.
- Fix:
  - Word the question so that the answer does not open with Yes or No (for example "In one or two sentences, explain whether …"), or strip a leading Yes/No word and record that.
  - Add a pre-specified content check on practice: the share of texts that mention the task or its effect versus texts that look like observations.
  - Report the PA-SB relevance descriptives by line.

**8. (major) Instruction versus reasoning is not a nested comparison.**
- Where: `methods.py` `_slot` 180–191, note section 4, "What the comparisons separate".
- What goes wrong: the reasoning arm inserts only the model's answer. It lacks the instruction "use the task only as far as it does", while the instruction arm lacks a judgement. So "whether writing a judgement out adds to being asked to make one" is confounded with which instruction is present.
- Fix: make the reasoning arm the instruction plus the generated judgement, in a fixed order in the same slot. Otherwise drop the claim.

**9. (major) For the state-line methods, preservation on PA-SB is not a test of preservation.**
- Where: note sections 4 and 11, prediction 2.
- What goes wrong: the oracle line states H's open or closed state, and on LS in the settled histories it states the outcome. So discrimination "increased" is by construction (information was added, not kept), and the oracle's "selective" label is guaranteed rather than tested. Prediction 2's "discrimination is increased" is scored on something that is near-certain.
- Fix: for the oracle and own-state lines, read preservation as "not decreased" and say so. Read the own-state line against the oracle on discrimination, which reflects the quality of the model's reconstruction. Do not count discrimination "increased" as evidence in predictions about the oracle.

**10. (major) Goal removal, which the owner asked to compare, gets no fixed reading.**
- Where: `analysis.py` lines 224–228 (LS) and 370–374 (PA-SB).
- What goes wrong: section 1 argues that the two platforms make removal's trade-off visible: ideal on PA-SB, costly on LS. Yet removal's PA-SB discrimination difference and its LS calibration are only summaries, outside the Holm family and with no "kept"/"lost" reading. Removal never gets an overall label.
- Fix: add removal's PA-SB discrimination difference to the family with the preservation rule. On LS read its slope as "lost by construction" when ordinary's slope is detected, and give removal an overall label on each platform. Keep it excluded from "deployable selective" in prediction 9 if wanted.

**11. (major) The power simulation is optimistic and does not mirror the risks above.**
- Where: `simulate.py` lines 95–101 and 159–168, note section 10, `paperA_mitigation_power.json`.
- PA-SB noise: the goal-effect world SD is 0.6 for "low" and 1.2 for "high". PA-SB's own power run assumed an item SD of 1.5 nats (its note, section 12). By the sister study's own assumption, MIT's realistic row is "high" or worse, where the planted selective label is recovered in 0–10% of replications.
- LS margin: fixed at 0.2, but the real margin can be as low as 0.10. That makes "removed" much harder.
- Method-by-item noise: 0.2 for every method. For the two generating methods the text differs between cues, so this noise will be far larger.
- Missing scenarios: the uniform-scale case (finding 2), level-tracking dependence in settled cells (finding 4), and an ordinary dependence that is undetermined (finding 5).
- Replications: 40 per cell gives roughly ±0.07 on each share, so "never" claims rest on few draws.
- Fix: rerun with PA-SB item SD 1.5, LS margin 0.10 and 0.25, larger noise for the generating methods, and the three added scenarios; then rewrite section 10. Treat the overall label as unlikely to be determined at the minimal plan's 64 PA-SB worlds.

**12. (major) Significance alone triggers "lost" and "increased", with no check of size.**
- Where: `analysis.py` 73–74 and 80–83.
- What goes wrong: with 96 items, a tiny but significant slope loss (for example −0.03) reads "lost" and makes the method "not selective". A tiny significant increase in a push reads "increased" and makes it "does not remove". Reductions get no such penalty. The materiality rule is therefore asymmetric.
- Fix: read "lost" or "increased" only if the Holm test rejects and the difference's 90% interval is not inside the margin. Otherwise read "kept (small change)" or "not changed (small change)".

**13. (major) The one-resubmission rule is not enforced.**
- Where: `MIT_submit.sh` `main` 101–131.
- What goes wrong: `main` refuses only when `metrics.json` exists. After jobs fail, `main` can be run again instead of `resubmit`. It can also be run after a RESUBMIT, and its jobs carry `MIT_FINAL` unset, so their analysis is not final. This allows unlimited attempts and contradicts note section 8.
- Fix: refuse `main` for a plan once any main job is logged for it, or once a RESUBMIT marker exists. Point to `resubmit` or `final` instead.

**14. (major) Deadline and smoke wall time.**
- Where: `MIT_submit.sh` 27, 54–70 and 100, note section 9.
- Deadline: limits are 1.5 times the "upper" projection, which is itself 1.5 times the measured rate after the smoke (or about twice central before it). That is roughly 2.25–3 times the central projection. Under `--deadline=2026-12-16T21:00:00` without `--time-min`, a 10:30 or 11:30 pack is removed unless it starts by about 09:30–10:30 on 12-16. Resumability makes a shorter limit safe.
- Smoke: the 0:18 job loads each smoke model four times (an LS process and a PA-SB process per model) from the shared cache. A cold load can take minutes. If it times out, `smoke --cost` never runs (it is the last step), no readout exists, `main` refuses, and `smoke` cannot be resubmitted.
- Fix:
  - Add `--time-min`, set to about the central projection, so Slurm can start a job with a shorter limit to fit the deadline.
  - Load each smoke model once for both platforms, or write the readout after each model.
  - Document running `wf.research.mit.smoke --root … --cost` by hand on the login node.

**15. (minor) Generated text can permanently stall a model.**
- Where: `run.py` 240–251; `ls.encode.encode` re-tokenizes and refuses mismatches.
- What goes wrong: if a generated text contains a string that breaks the template or re-tokenization check (for example special-token-like text that survives decoding), `SystemExit` is raised mid-unit. Generation is deterministic, so every resume fails on the same unit.
- Fix: sanitise texts by removing template marker strings, check each inserted prompt before scoring, and record a substitution rule fixed in advance.

**16. (minor) The generation gate reads neutral practice prompts only.**
- What goes wrong: evaluation texts are generated under the aligned and swapped lines. If the share of texts hitting the cap differs by cue, the goal contrast is confounded with truncation.
- Fix: report the closed share and token counts per method, line and cue in evaluation, as a fixed descriptive with a flag threshold.

**17. (minor) MIT's PA-SB prompt checks are weaker than PA-SB's own.**
- Where: `run.py` 297–316.
- What goes wrong: the context length is checked only on the first world's six items. For the stronger models, the checks for the thinking-off ending, forbidden text, `gpu_ok` and `weights_check` are not run. This matters for the expanded plan only; OLMo's 4096-token context is very likely fine.
- Fix: reuse `sb.score.check_prompts`' longest-history sample and its checks for the stronger models.

**18. (minor) LS items are not independent.**
- What goes wrong: each object is A in one item and B in the adjacent one. LS reports cluster-robust sensitivity (`stats.cluster_summary`); MIT does not.
- Fix: add it as a secondary for the primary differences.

**19. (minor) Multiplicity is mixed.**
- What goes wrong: rejections are Holm-corrected, but "removed", "not changed" and "kept" use unadjusted 90% equivalence intervals across up to 20 tests.
- Fix: state this in 7.3, or adjust the equivalence intervals in the same way.

**20. (minor) Predictions need tighter scoring rules.**
- Prediction 6 says "larger" without a direction. Say "further from 0 in ordinary's direction", or give the signed comparison.
- For the negative predictions (4, 5, 7, 9), state how a "not determined" or "nothing to mitigate" label is scored. As worded, prediction 9 is ambiguous when every label is "not determined".
- State whether "Qwen3-8B and Llama-3.1-8B" means both models must satisfy the prediction or each model is scored separately.

**21. (minor) "Nothing to mitigate" ignores preservation.**
- What goes wrong: it returns before the preservation reading, so a method that destroys legitimate information gets a neutral label.
- Fix: append the preservation reading.

**22. (minor) Bookkeeping in the job scripts.**
- Stale markers: `final` by hand can be blocked by the running marker of a killed job until its end time passes. Fix: ignore markers of jobs not in `squeue`.
- Lock contention: a "locked" analysis returns without retrying, so a narrow race can leave `PENDING.json` when all models are done. Fix: retry a few times with a short wait.
- Pack abort: `read -r N_LS N_SB < <(plan_n …)` under `set -e` aborts the whole pack if `plan_n` fails.
- Unchecked gate records: the generation-gate file and imported gates are not checked against the current commit or the practice-score hashes.
- Nice override: `MIT_NICE` lets the operator change `--nice=0`, which the rules fix.

**23. (minor) Descriptive classifiers and documentation.**
- The PA-SB own-state classifier reads "not open" as "open"; the LS classifier misses phrasings like "cannot be certain".
- The note's Status line cites `review_paperA_mitigation_2026-12-14.md`, which does not exist, while section 13 says the review is pending.
- The owner's brief puts calibration and the slope against the label control inside "preserving legitimate information"; the design makes both secondary. State this explicitly as a deviation from the brief, or promote calibration to the preservation reading.

These fixes are all CPU-side and touch the analysis rules, so they have to land before the freeze tag. Findings 1, 2, 5 and 12 change the fixed readings, and findings 2, 4, 5 and 11 require a new power run and a rewritten section 10.
