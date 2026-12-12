# FAM: independent review (method and code), 2026-12-12

Fresh reviewer agent (general-purpose), briefed with the design note, the code paths and the constraints, not with the author's conclusions. Reviewed commit f391ae6. Saved verbatim below. The response is in `FAM_design.md`, section 18.

---

# FAM pre-freeze review (adversarial; method and code)

**Overall verdict: fatal flaw: do not freeze.** Most of the code is careful. The 26 CPU tests pass. The frozen-module check passes against the B2 tag. The calibration really cannot see an arm contrast, and the dissociation metric matches the shared definition. The problem is the replication verdict. I ran FAM's own `verdict()` pipeline on OLMo-2-1B's B2 reference data, restricted to FAM's planned seeds. On seeds 3 to 8 it says **"partly replicated"**, not "replicated", and it says the same on seeds 3 to 10. So a backbone that behaves exactly like OLMo would almost never be called "replicated" by FAM's own rules, and the power section's "detected with high probability" is wrong for the verdict that matters. This can be fixed before the freeze, but the fix changes the pre-specified verdict rules and the power statement, so it needs a short re-review.

Several major problems remain after that one:
- the "not replicated" branches use thresholds in nats, which do not carry across backbones;
- resuming after a job is resubmitted is broken by a snapshot path that contains the job id;
- the calibration gate mislabels infrastructure failures as competence failures;
- whether the learning-rate robustness subset finishes depends on a throughput margin of about 4%;
- the verdict ignores S's competence.

Everything I ran is in `/private/tmp/claude-501/s/713173697456/scratchpad/fam_review/`: `olmo_as_fam.py`, `subsets.py`, `planted.py`, `verdict_sim.py`, `reg.py`.

---

## Fatal

### 1. The verdict cannot reach "replicated" for a backbone identical to OLMo at FAM's seeds (verified)

**Where.** `FAM_analysis.verdict` together with B2's `spread_claims`, which FAM reuses unchanged. Design sections 6 and 13.

**What I ran.** `olmo_as_fam.py` applies `arm_status`, `primary`, `spread_claims`, `joint_retry`, `key_control` and `verdict` to `FAM_b2_reference.json`.

- **Seeds 3 to 8.** F1 = +1.89 (difference) and F2 = +1.77 (difference). B2 test 1 nevertheless fails two of its four spread conditions:
  - "holds in competent seeds": only 2 of the 6 seeds have all four P and PR runs competent, and the condition needs 4;
  - "registered by both arms": PR's registration interval is 0.63 to 1.97, so its lower end is below ln 2.

  The joint reading is "combined difference against S", and the verdict is **partly replicated**.
- **Seeds 3 to 10.** Still **partly replicated**: 3 competent seeds.
- **All 12 seeds.** **replicated**, which is B2's own result.

**How often an OLMo-like backbone would be called "replicated" (`subsets.py`).** I took every 6-of-12 and 8-of-12 subset of OLMo's seeds and forced the key control to agree. With 6 seeds, "replicated" comes out in 21% of subsets and "partly replicated" in 79%; "holds in competent seeds" fails in 72% of subsets. With 8 seeds, "replicated" comes out in 69%.

**Why FAM's seeds make this worse.** FAM's seeds 3 to 8 are the worst of B2's seeds for PR competence: PR learned the dynamics at LR1 in only seed 4 and seed 5. FAM deliberately reuses the same episodes. If PR's failures are driven by the data, which B2's seed-dependence suggests, Qwen will inherit the same pattern.

**Why it matters.**
- The primary positive outcome is unreachable at the effect size the study is built to detect.
- The design's bullet "if the new backbone's effects are about OLMo's size, six seeds detect them with high probability" describes F1's significance, not the verdict.
- A "partly replicated" result would be read as evidence of a family difference, when it is mostly a property of the conditions at six seeds.

**Fix.** Choose and pre-specify one of the following.
- (a) For FAM's verdict, replace the competent-seed condition, which needs at least 4 seeds with all four runs competent, with a version that is assessable at six seeds. Two options: a per-world competent-run estimate, or report-only status. Similarly, require PR's registration only where it is assessable.
- (b) Define "replicated" as meeting every condition that OLMo's own data meet on the same seeds. This makes the comparison like for like.
- (c) Change the seed set, within the cap.

Whichever is chosen:
- add a unit test asserting that `verdict(OLMo reference on FAM's seeds)` gives the intended label (this is the positive control the planted tests lack);
- recompute section 13 by simulating the whole verdict (resampling OLMo's runs as in `subsets.py`), not only F1's power;
- state the probability that PR fails the per-arm competence rule. OLMo's PR passed 7 of 12 on seeds 3 to 8, which only just meets "at least half".

---

## Major

### 2. The "not replicated" labels depend on the nats scale, so a uniformly smaller replication can be mislabelled (verified)

**Where.** `verdict` rules 9 and 10; design sections 6 and 7.

**What is wrong.** Rule 9 compares F1's 95% upper bound with half of OLMo's F1 in nats, and counts the shortcut as "acquired" if F3 is any positive Holm difference. The design itself says nats are not comparable across backbones whose overall confidence differs.

**What I ran.** `verdict_sim.py` with every effect at 0.25 of OLMo's, so the ratio of F1 to F3 is OLMo's (about 1.43), using OLMo's seed SDs and 6 seeds. It returns **"not replicated: acquired but not spread" in 19% of simulations**, a label the design interprets as favouring an OLMo-specific spread. At a scale of 0.35 the rate is 10%.

**Fix.** Before "acquired but not spread" is allowed, require that acquisition is comparable to OLMo's, for example F3's 95% lower bound at least half of OLMo's F3. Better, pre-specify a scale-free spread measure, compared with OLMo's on the same seeds, as the criterion. Candidates are P's retry goal effect relative to its twin goal effect (about 0.75 in OLMo), or F1 relative to F3. Add a planted test of a scaled-down replication.

### 3. A resubmitted job cannot resume an interrupted run (verified by trace)

**Where.** `FAM_runs.sbatch` lines 23 and 39 to 52, with `wf/research/b2/run.py` lines 143 to 148.

**What is wrong.** `--base "$SNAP"` is recorded in each run's `config.json`. `SNAP` is under `/tmp/fam_${SLURM_JOB_ID}/hub/...`, so it differs in every job. On resubmission, `b2.run` sees a different config and exits ("refusing to mix runs") for every run directory that has `config.json` but no `DONE`. B2 used a stable shared-cache path, so its resume path did not have this problem.

**Consequences.**
- **Main job.** The interrupted run fails twice, is counted as failed, and can never finish without manually deleting files.
- **Calibration job.** An interrupted smoke run aborts the job under `set -e`. An interrupted calibration run is swallowed by `|| echo`, so that rate silently drops out of the grid. The gate then picks a rate from the remaining ones, or reports a competence failure.

**Fix.** Give the snapshot a stable path, for example a fixed `/tmp/fam_Qwen3-1.7B-Base_ea980cb0` (with its own trap cleanup) or a stable symlink. Add a smoke check that resumes a run from a different `LOCAL`.

### 4. The calibration gate treats infrastructure failures as competence failures (verified)

**Where.** `FAM_calibrate.gate` (a rate without `DONE` simply fails); `FAM_analysis.chain_state`.

**What is wrong.**
- If calibration runs crash, or the calibration job times out, the outcome is labelled "the S model did not learn the house world (competence)".
- If the gate file is missing, the analysis gives the same competence wording, plus "or missing".
- The analysis then writes `SHA256SUMS`, which blocks any later analysis (see finding 15).

**Fix.** Record unfinished calibration runs separately. If any rate is unfinished, the gate status should be "incomplete (infrastructure)": exit 75, no competence wording, and resubmission allowed within the cap. `chain_state` should distinguish "gate missing" from "gate failed".

### 5. The calibration job puts exploratory work and an unguarded lookup before its gate (verified for `set -e`; timing is a suspicion)

**Where.** `FAM_runs.sbatch` lines 92 to 99.

**The unguarded lookup.** `OPATH=$("$PY" -c ...olmo_revisions.json...)` is a bare assignment under `set -e`. If it fails, the job dies before `FAM_calibrate.py` runs, and the whole study is lost to an exploratory step. Only the `FAM_score_base` calls are guarded.

**The timing.** My rough estimate of the 0:40 job:
- smoke: about 7 to 10 minutes (B2's OLMo smoke took 7 minutes, and Qwen scores about twice as slowly);
- three full calibration runs: about 18 to 19 minutes;
- two untrained backbones scored on 18,720 rows each, plus loading: about 3 to 4 minutes;
- fetch and startup.

That is about 30 to 35 minutes. One in-place retry of a calibration run (about 6 minutes) can exceed the limit before the gate runs.

**Fix.** Run the calibration gate immediately after the three calibration runs. Score the untrained backbones afterwards, guarded (`OPATH=$(...) || OPATH=""`).

### 6. Whether the learning-rate robustness subset finishes rests on a margin of about 4% (computed)

**Where.** Design sections 11 and 15; the time-budget loop in `FAM_runs.sbatch`; `plan.py` ordering.

**The arithmetic.** With the 6:15 limit, about 30 seconds of fetch, and the start rule (the time left must be at least 1.3 times the estimated run time plus 60 seconds), the 60th run (the last run of the subset) starts only if the mean run time is at most about 370 seconds. If the estimate (the longest run so far) is 5% above the mean, the limit is about 366 seconds.

**Why the projection is shaky.** The 354-second figure was extrapolated from a 2,000-episode, one-epoch run. It underestimates the overhead of building and tokenizing data for 20,000 episodes. For comparison, B2's non-training, non-scoring overhead was about 17 seconds per run.

**What a shortfall does.** Seed 5 of the subset is left unfinished, `lr_robustness` prints "fewer than three seeds: no wording", and a "not replicated" verdict can no longer be separated from a learning-rate problem. That separation is a stated requirement.

**Fix.**
- Use the calibration runs' measured full-run time, not the 420-second prior, as the estimate.
- Pre-specify a reordering if that measured time times 60 does not fit: for example, run the subset immediately after seeds 3 to 5, or ahead of seed 8.
- Or shrink the subset to fit.

### 7. The robustness subset never checks acquisition (F3) (verified)

**Where.** `lr_robustness`, which looks only at `G_retry`. Design section 6: "the second rate ... says whether optimisation explains it" for "not replicated: not acquired".

**Fix.** Apply the same per-seed rule to F3 (P − PR excess on uncertain outcomes, against half of OLMo's F3) at the second rate, and print both.

### 8. The verdict ignores S's competence and stability (verified)

**Where.** `verdict` rules 3 and 4 check only P and PR.

**What I ran.** `planted.py` plants a full replication but makes S incompetent. F2 becomes "not read: S ...", the joint reading becomes "PR only", and the verdict is **"partly replicated"**. That is a substantive label caused by a comparator failure.

**Fix.** Include S in rules 3 and 4, or make "partly replicated" require that both F1 and F2 were read.

---

## Minor

### 9. A generator-dependent F1 is not handled (verified by trace)

`positive_difference` is false for a generator-dependent F1, so it can fall through to "not replicated" if its averaged upper bound is below 1.16. B2's rule says only the per-world values are reported. Add a rule that stops the verdict in this case.

### 10. "Not replicated" ignores a positive F2

If F2 is a positive difference that fails the spread conditions, the verdict still says "not replicated". At least name F2 in the stated reason.

### 11. The half-of-OLMo threshold does not use the paired seeds

The threshold of 1.16 comes from all 12 of OLMo's seeds. On FAM's seeds 3 to 8, OLMo's F1 is 1.89, so half of it is 0.95. The cross-family tests (X tests) use same-seed pairing. Choose one convention and justify it before data, because this choice sets how easily rule 9 is reached.

### 12. The design overstates how far the cross-family tests can go

The design says the X tests "can say only difference or not determined". That holds for X1 and X2, but not for X3: F3's seed SD is about 0.21, which makes the 90% interval narrow enough to sit inside ±0.5 nats. Correct the text.

### 13. The robustness-subset wording claims more than three point values support

Two phrases need rewording:
- "so the null at the selected rate is not a property of the backbone" is a learning-rate-by-backbone interaction, not a backbone property;
- "absent at the second rate", from three point values, reads absence without an interval.

Use descriptive wording instead, for example "all three seeds below the margin (no test)".

### 14. The registration comparison is not pre-specified

The "stronger reader" account is supposed to be separated from the "OLMo-specific" account by registration size, but no comparison is specified. Pre-specify P's retry registration, this backbone minus OLMo, seed-paired, with an interval, as descriptive.

### 15. There is no room in the cap for a resubmission

The sum of limits is 6.95 GPU-h, counting the engineering probe's 0.03 h used. That leaves 0.05 h, so no job can be resubmitted within the cap, despite section 11's provision. If the cap counts the probe's 0.25-h limit rather than its use, the total is 7.17 GPU-h, which is over. Confirm the ledger convention, and state plainly that no resubmission is possible.

The analysis job's early exit when `SHA256SUMS` exists would also block re-analysis after a stopped-chain report.

### 16. The analysis does not check its inputs' provenance

It does not check that the main runs' `--lr` equals the gate's `lr`, nor that the subset runs used `alt_lr`; it only prints them. `FAM_analysis.sbatch` does not check the freeze tag or that the tree is clean. Add both checks.

### 17. A retry inflates the time estimate

When a run is retried in place, `DUR` includes both attempts. That inflates the estimate and can stop the main job early. Time only the successful attempt.

### 18. The calibration does not test PR, the fragile arm

Calibration is on S only. PR's competence (OLMo LR1: 6 of 12) is what triggers rule 3 and the competent-seed condition. A PR, LR1 run per rate, read for sighting on the neutral line only, would still be contrast-blind. This is optional and costs cap time.

### 19. Backbone confounds deserve a sentence

The choice of backbone is defensible and was made before data. But "family" also bundles depth (28 layers against 16) and total size (2.03B against 1.48B). It may also include Qwen base pretraining with a large synthetic or reasoning component, which is my suspicion, not checked. Say so in sections 3 and 17.

The learning-rate rule is also only nominally matched. OLMo's 1e-3 sat at the edge of B's grid, while Qwen's grid extends to 3e-3.

### 20. Smaller report gaps

- Per-item quantiles of registration and goal effect are stored but not printed.
- The joint-distribution cells are pooled over runs, with no per-seed spread.
- The power section omits the probability of a competence stop.

---

## Checked and found sound

- **The calibration cannot compute a treatment contrast.** It reads S, LR9, seed 900 only, keeps neutral rows only, and refuses any other configuration.
- **No contrast is computed while training could still follow.** The refusal logic is correct for the reasons "complete", "time budget", "failures", a missing end record, and a stopped chain. The final self-submission is single.
- **The private copy of B2's module changes nothing else.** The four overridden names alter no computation besides the run directory and arm lists. Test 7 (Q) appears only in unread `run_family` calls, and per-seed values equal B2's.
- **The dissociation metric matches the shared definition.** Pair ids are unique per world and type.
- **Arm names and directories line up.** The `lr` directory names match between the shell script and Python, and the plan's order and counts are as described.
- **The fetch is pinned and verified.** It downloads to node-local `/tmp` and checks the revision and SHA-256.
- **The shell scripts are mostly safe.** The `set -e` handling in the main loop and the stdin redirect are fine, and `--kill-on-invalid-dep` with `afterany` lets the analysis run after a gate failure.
- **The power numbers reproduce.** FAM_power's figures follow from the reference data, though they describe F1's significance, not the verdict (finding 1).
