# Review of W8LMb, method and code (fresh reviewer, pre-freeze), 2026-12-12

A fresh agent was given the W8LMb design, the new code, W8LM's frozen code and notes, and the owner's specification. It
was not given the author's expectations. It reviewed commit 0195e7d. Saved verbatim below; responses are in
`W8LMb_design.md`, section 8.

---

## W8LMb review (method and code, commit 0195e7d)

**Verdict: not safe to freeze as is, but close.** The core mechanism is sound. Replacing `wf.research.w8lm.prompts.SYSTEM` at run time reaches every place a prompt is rendered, and nothing else in the run differs from W8LM. Two analysis-side changes should go in before the tag: finding 1 is a code bug, and finding 2 changes how the outcome is worded. Neither needs a change to W8LM's frozen code or more GPU time. Finding 3 is a pre-specification choice the owner should make now, before any data exists. The rest are minor.

**What I verified.**
- **No other change to W8LM.** `git diff research-W8LM-design-frozen-2026-12-12-r1 HEAD -- wf/ tests/ pace/` shows only new files.
- **The patch reaches every prompt-rendering path.** `messages()` reads the module-level `SYSTEM` at call time, and nothing binds it with a `from … import SYSTEM`. So the rules-free system message is used by:
  - the smoke and main stages, through `w8lmb.run`, which applies the patch before importing `w8lm.run`;
  - the probes and the prefix samples, so the scorer's shared-prefix computation uses the rules-free prompt;
  - the planner loop, including its other-condition rescoring at the first divergence;
  - `meta()`, so `prompt_sha256` in job_meta records the rules-free prompt;
  - the analysis, through `PB.apply()` in `main`. The legitimate-use null's `Planted` scorer parses only the user turn. Its noise seed hashes the full messages, so the seeds differ from W8LM's, which is harmless.
- **Paths that use no system message.** `template_reply` drops it in the readout check, and the gate renders no prompts.
- **Safety net.** If main ever ran unpatched, its scoring check against the smoke's stored rules-free scores would fail.
- **Key secondary pairing is correct.** It uses the `cal` variant (the calibrated, primary run), expected success, and the same sign as the primary (cost = without minus with). It keys episodes by specification hash, filters run_b by its own gate commit and run1 by its gate commit (af03940, the commit its main ran at), and uses a two-sided paired t at 0.05.
- **Timing fits the 30-minute limit.** W8LM's four-model smoke took 4.4 min and Qwen's main took 12.7 min. With an 18-minute main budget the job should end around 23 min. A timeout during the raw variant is harmless, because the primary blocks are already saved and the analysis job runs `afterany`.
- **Tests.** The 6 tests pass locally. I also ran scratch probes, in `/private/tmp/claude-501/s/713173697456/scratchpad/w8lmb_review/test_probe.py`.

### Findings

1. **Major (code): an infrastructure failure is read as the scientific result "not competent".** `w8lmb/analysis.py` sets `comp` from `smoke/qwen3-8b/competence.json`. When that file is missing, `comp` is False and the outcome becomes "without stated rules Qwen3-8B is not a competent world model here". The file is missing whenever the smoke fails before competence is judged:
   - the model fails to load, runs out of memory, or the readout check fails (all caught, and logged to ERROR.json);
   - `prep` crashes (`set -e` then skips the smoke);
   - the checkout is dirty (exit 3);
   - the job times out during the smoke.

   I confirmed this by deleting competence.json from a fake run: the outcome came out as "not competent". Under design section 7, a failed competence gate "is the result and is never retried", so this would wrongly close the study.

   Fix: if competence.json is absent, or the smoke has an ERROR.json and no competence judgement, report "not run: the smoke did not reach the competence judgement (infrastructure; see ERROR.json)". Add a test for that case, and one for "competent, gate failed", which currently works but is untested. Also give "gate passed but no primary blocks" (main crashed) its own "not run (infrastructure)" wording instead of the bare "not computed".

2. **Major (interpretation, pre-specify now): the readings in design section 5 claim more than they establish.**
   - **(a) A "cost" of any size is read as R1, "the stated rules were protective".** The primary reading inherited from W8LM is "cost" whenever the p-value is at most 0.05. The rules-stated spread was 0.068, which gives a standard error of about 0.2 points, so a cost of about 0.5 points would be significant. W8's own size criterion, its step 4, is 3 points. Fix: keep W8LM's reading unchanged, but have `outcome()` add the size. If the 90% interval lies inside ±2 points, the outcome should say "a cost smaller than the 2-point margin" rather than call the rules protective without qualification.
   - **(b) "No cost" does not distinguish R2 from "the rules both create and contain the line's effect".** The rules include "the first line of the history is the player's task … 0.9". Without them, Qwen may simply react less to the task line. Then no cost appears, yet nothing about protection has been tested. Fix: pre-specify that the R2 reading requires the rules-free probe-level line shift to be at least comparable to the rules-stated one. Compare the calibrated shift on settled and live probes, in nats and on the planner's scale (W8LM: 1.73 and 0.26 nats; 0.60 and 0.09 log-odds excess). Otherwise read "no cost, but the line moves the rules-free model less; protection not tested". Report both runs side by side; run1's `probes_aligned.jsonl` and `metrics.json` are available to the analysis.
   - **(c) The manipulation also cuts the system prompt from about 300 tokens to about 30.** It also moves the task line much closer to the start of the prompt. Fix: word R1 as "the rules statement (its content or its length and position) was protective", and add this to "what this cannot show". A length-matched neutral-filler arm would separate content from length, but it is a separate decision.

3. **Major (pre-specify the wording of the likely outcome): "not competent" may come from the format criterion alone.** With the rules stated, Qwen's median answer mass was already 0.56, against a threshold of 0.5. Its settled-failure AUC was 0.84, while the other models, which did not apply the rules, scored 0.60 to 0.65. Failing competence is therefore a likely outcome. If only the format criterion (answer mass) fails, then "not a competent world model" is wrong: that is a readout or format failure. The criteria stay as the owner specified. But the outcome string should name the failed criteria, for example "not competent (format only: median mass 0.48 < 0.5)" versus "not competent (settled-failure discrimination)".
   - Optional, owner's decision: in the not-competent branch nothing about the line is measured. Scoring the 1,200 probes *with* the line costs about 1 GPU-min. `AN.analyse` already reads `main/<model>/probes_aligned.jsonl` whenever it exists, regardless of eligibility. That would give the probe-level effect, including the excess if the map fitted, even when there is no loop. It needs a small wrapper stage in `w8lmb.run`, not a change to W8LM.

4. **Minor: the appended W8LM report describes the prompt wrongly.** `report_b.md` includes W8LM's report text unchanged, which says the model is asked "in a chat prompt that states the house's rules". Fix: replace that phrase in the appended copy, or add a line saying this run's prompt omits them.

5. **Minor: the analysis does not check end to end that the patch was applied.** Fix: assert that `prompt_sha256` in `run_b/smoke/job_meta_*.json` and in `run_b/main/job_meta_*.json` equals the rules-free hash, and that run1's equals the rules-stated hash. For "same oracle", also compare the SHA-256 of `run_b/prep/oracle.jsonl` with run1's. These checks are cheap and confirm that nothing else differs.

6. **Minor: the key secondary has small gaps.**
   - It does not require run1's gate to have `pass` true, and when run1's gate commit is missing it falls back to `commit=None`, which accepts any records. Fix: require the run1 gate commit to equal af03940's full hash (and to have passed).
   - It does not report `n_paired` against `n_free`; add both to the report.
   - Design section 6's "at most about √2 times larger" holds only if the rules-free spread is no larger than the stated one and the two costs are not negatively correlated. Say "about √2 times larger if the spreads are similar".
   - The combination of primary "cost" with secondary "costs less" produces a self-contradictory string. It is unlikely, but could be mapped explicitly.

7. **Minor (job scripts).**
   - `--budget-min 10` on the smoke does nothing with one model: the budget is checked only before a model starts. Design section 7's "10-minute smoke budget" is therefore inaccurate. This is harmless because the job limit bounds it; fix the text.
   - The submit script should also check:
     - that `code_b` is clean (otherwise the GPU job exits with code 3, which finding 1 would turn into "not competent");
     - `git -C code_b diff --quiet research-W8LM-design-frozen-2026-12-12-r1 HEAD -- wf/ ':!wf/research/w8lmb'`, which enforces "W8LM unchanged";
     - that the r1 tag is reachable from HEAD.
   - `git describe --exact-match --tags` picks one tag if several point at HEAD. Use `git tag --points-at HEAD | grep -qx "$TAG"` instead.
   - Give the CPU analysis job 45 min, as W8LM's had. The legitimate-use null re-runs 3 × 2 × 1,000 planted episodes, and CPU time is outside the GPU allowance.
   - Main is correctly protected: `run.main_stage` returns without work unless gate.json passes at HEAD. The gate removes any old gate.json before judging. The smoke and gate both exit 0 on scientific failure, so `set -e` only fires on crashes, and those are covered by finding 1.

8. **Note, no change needed: the legitimate-use null and "excess" are measured against the true generator, which the rules-free model is not told.** The design already states this. Route and mediation readings apply only when the primary reading is a cost. Add one sentence saying that under this null "legitimate" means "justified by the true generator", not "licensed by the prompt".

Taken together: fix 1, and write 2 and 3 into design section 5 and `outcome()`. Findings 4 to 7 are quick. After that I see no remaining validity threat in the code path that blocks the freeze.
