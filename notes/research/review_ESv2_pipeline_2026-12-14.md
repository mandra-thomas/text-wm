# Independent review of the ES-v2 pipeline and the revised method (2026-12-14)

Saved verbatim. One fresh reviewer (a subagent given only the file paths, the cluster's package versions and how to run
the tests, not the author's conclusions) reviewed the working tree of the pipeline pass before its first commit. Its
check scripts and outputs are in `review_ESv2_pipeline_2026-12-14_checks/`. The responses are in
`ESv2_pipeline.md` section 12.

---

**Verdict: ready after fixes.** Freeze only after the fixes below. Finding 1 alone could leave the main study unanalysable after all its GPU time is spent. Findings 2 to 5 break safeguards or leave the coordinator with no allowed next step. The smoke (the contrast-blind pilot) is close to ready. It should still not be frozen before the main-path fixes, because a fix after the freeze would need a re-tag once pilot data exist.

Scope: I reviewed the design and pipeline notes, all ES-v2 code, the reused DR3/B2/house/fam code, the Slurm scripts and helpers, the tests, and the regenerated `ESv2_power.json` (finished, 2,000 replicates, with `reps_note`). Check scripts and their outputs are in `notes/research/review_ESv2_pipeline_2026-12-14_checks/` (c1 to c10). No existing file was edited. Nothing touched the cluster.

---

## Findings

### 1. BLOCKING (main study): the reproduction check reuses a Pearson criterion that ESp showed fails for rounding reasons, on a low-spread probe set, and one failure drops a whole seed

**Where:**
- `wf/research/esv2/score.py`, `GoalScorer.one`, lines 184 to 197.
- `wf/research/esv2/config.py`, lines 59 to 61 (`REPRO_N = 60`, `REPRO_TOL` with Pearson at least 0.99).
- `study.full_record` and `cmd_analysis` line 476 (a failed run removes its seed from every arm).

**What is wrong.** Before goal-line scoring, each run re-scores its first 60 probes on the neutral line with the kept bfloat16 adapter. The scores are compared with the end-of-training scores under W8's tolerance. Those 60 probes are the base, s60 and s30 cells. Their neutral log-odds differ only by cell: exact values −2.40, −2.91 and −3.60, an SD of 0.44 nats over the 60.

ESp (`ESp_results.md` section 2.3, on `origin/research/ESp`) established two things:
- Qwen rescoring moves a value by one bfloat16 grid step (0.125 to 0.25 nats) for 1.4 to 1.8% of per-line values in most DR3 arms, and for 17% in the LR9 arm r0_LR9.
- The Pearson criterion fails whenever the compared spread is not large next to that step, even though behaviour is unchanged. ESp dropped 8 of 23 r0_LR9 models this way, and ESp's per-line spread was about 5 nats, ten times ES-v2's.

ES-v2's legitimate and "both" arms are LR9, as r0_LR9 was. ESp's approximation for the correlation, with stored spread $\sigma_s$ and rescoring noise $\sigma_e$, is

$$r \approx \sqrt{\frac{\sigma_s^2}{\sigma_s^2+\sigma_e^2}},$$

so at $\sigma_s \approx 0.45$ even $\sigma_e \approx 0.09$ (r0_LR9's level) gives $r \approx 0.98$, a failure.

**Evidence (c10).** I planted exact cell means and quantized them to a 0.25 grid as ESp observed, then applied the real `score.agreement`. The per-model pass rate depends on how many values change on rescoring:

| Share of values that change by 0.25 | Pass rate per model |
|---|---|
| 1.5% (most DR3 arms) | 0.93 to 1.00 |
| 5% | 0.41 to 0.81 |
| 10% | 0.05 to 0.28 |
| 17% (r0_LR9's level) | 0.00 to 0.02 |

With 3 or 4 arms per seed and a seed-wide drop, seed survival is the product of the arms' pass rates. The power simulation does not model this attrition at all. The dropped seeds are also not random: the lowest spread belongs to the weakest readers. The pilot never exercises the path either, because its adapters are deleted.

**Why it matters.** At the end of the main study, a large share of seeds could be dropped for reasons unrelated to the models, after all main GPU time is spent. The surviving seeds would be selected by reading strength.

**Fix (before the freeze):**
- Drop the Pearson criterion and keep median, 95th percentile and |mean|. Alternatively, compute Pearson over all 204 neutral probes, whose settled and seen cells spread over more than 10 nats.
- Drop only the failing run's arm-level record, or pre-specify that one failure drops one seed only after a per-arm count threshold.
- Better, remove the mismatch at its source:
  - at the end of training, convert to bfloat16 first and score the neutral line with the reloaded kept adapter, so that the neutral levels (N) and the goal effects (G) come from the same artifact;
  - make the goal job's check a hash plus a loose tolerance.
- Make the smoke keep one pilot adapter and run the round-trip neutral rescore. This is contrast-blind and costs about a minute of GPU, and it measures the statistic on ES-v2 probes before any main run.

### 2. MAJOR: the analysis recomputes Gate E on the analysed seeds instead of reading the frozen, hashed gate

**Where:**
- `wf/research/esv2/analysis.py`, `route`, line 296 (`ge = gate_E(null)`); its result drives I.1a, I.1c and testability.
- `study.cmd_analysis`, line 483, passes only the seeds that survived goal-line scoring.

**What is wrong.** The design (section 5 and the response to review finding 10) and pipeline section 4 say Gate E is computed once from the null arm's neutral files, hashed and never recomputed. The routing silently recomputes it on a different seed set. In c2(b), at a true reading slope of 0.76, 32 seeds were gated and 4 were dropped afterwards. Part 1 flipped in 24 of 400 studies: for example, the frozen 95% lower bound was 0.703 (pass) and the recomputed one 0.687 (fail). The analysis would then read I.1a after goal lines were scored. Part 2 and 3 flips change I.1c in the same way. This interacts with finding 1, whose drops are non-random.

**Fix.** Pass the frozen `gate_E.json` dict into `route` and use its part 1, 2 and 3. Report the recomputed values only as descriptive. Add a test with a dropped seed where the two disagree.

### 3. MAJOR: parallel main shards on one node break each other's base-model path

**Where:** `pace/research/ESv2_env.sh`, line 9 (`STABLE=/tmp/esv2_model_Qwen3-1.7B-Base_ea980cb0`, fixed per node) and `fetch_base`, lines 34 and 47.

**What is wrong.** Every job `ln -sfn`'s the same node-local path to its own `$LOCAL`. Its EXIT trap removes that path if it points into its own `$LOCAL`. Every run is a fresh process that loads the model from `$STABLE`. Suppose two shards land on the same node (up to 8 shards are allowed; ICE GPU nodes hold several GPUs) and the later one ends first. Then the earlier shard's next run finds no model: the retry fails, and three such failures stop the shard. c4 reproduces this exactly: "after B exited, A's next run loads: No such file or directory".

DR3 never ran concurrent jobs, so the pattern was never exposed. Nothing needs a fixed path: `run.py`'s `config.json` records `base_id`, not the path.

**Fix.** Use a per-job path (`STABLE=/tmp/esv2_model_${SLURM_JOB_ID}`), or pass the snapshot path itself.

### 4. MAJOR: no allowed path after an infrastructure failure or time-guard stop in the smoke chain or the 80,000 pilot

**Where:**
- `pace/research/ESv2_submit.sh`, lines 88 to 101.
- `study.cmd_pilot`, lines 264 to 267.

**What is wrong.** All of the following leave no `pilot.json` and make `smoke` (and `pilot80`) permanently refused, because the stage is already in `jobs.txt`:
- a failed prep (a test failure on ICE's environment, or the probe-hash check in finding 5);
- a fetch failure;
- a node failure;
- a pilot time-guard stop. c3: with the 0:55 limit, the pilot starts only 3 of 4 runs if a run takes more than about 650 s, 1.28 times the 508 s projection. DR3's measured rates suggest about 430 to 510 s, so this is unlikely but possible.

`continue` exists only for the main chain. The only way out is hand-editing the submission log, which is undocumented and defeats the duplicate guard. The design's own rule (section 8) grants every job one continuation for infrastructure failures.

**Fix.** Add one `pilot-retry SIZE` stage, allowed once per size, only when `pilot_n<SIZE>.json` is absent or "incomplete" and no ES-v2 job is active; the runner already skips finished runs. Allow one `smoke` re-submission when `data_pilot.json` is absent or failed. Consider a 1:05 pilot limit (about 0.17 GPU-h more reserved, nothing more used).

### 5. MAJOR: the probe-file hash must be generated where it will be checked

**Where:**
- `notes/research/ESv2_probes.sha256` (absent).
- `ESv2_prep.sbatch`, lines 23 to 26.
- `probes.py` (nine-significant-digit rounding).

**What is right.** The rounding itself is robust. In c1, none of the 3,787 interior exact probabilities changes its nine-digit string under a relative perturbation of $10^{-11}$, and the 0 and 1 values are exact. My laptop build (numpy 2.4.2, arm64) gives SHA-256 `6c73ee2b2d4f981c8bae1680d7267408a75969c214d1e8ff48235fb5543284fc` for 13,872 rows and 23,087,488 bytes.

**What remains.** The file also depends on numpy Generator streams (`seed_design`'s uniform, integers and permutation, and the filler shuffles). NumPy does not promise stream stability across versions, and ICE has 2.3.5. A mismatch fails the prep job, which runs into the dead end of finding 4.

**Fix.** Before tagging, build the file with ICE's Python (login node, CPU, about 10 s) and commit that hash, or confirm it equals the laptop's. Record both versions in the freeze note.

### 6. MAJOR (value for GPU; an owner decision, stated plainly): the "minimal" version cannot deliver the design's decisive reading

**Where:** `ESv2_pipeline.md` section 6 (example command `ESV2_PLAN=minimal`) and design section 7.

**What the regenerated JSON shows** (c5, 2,000 replicates):
- Counteraction reads I.2 in 0.355 of runs at 32 seeds. Under the pessimistic inputs that falls to 0.051 (settled SD 1.14) and 0.022 (open SDs also times 1.25).
- Legitimate use kept reads II.1 in 0.61 at 32 seeds.
- Every data-limited learner with a constant up to 2 (the design's "default expectation"), every accelerating learner and the collapse learner reach the "drop, mechanism not separated" rows in 0.78 to 1.00 of runs at every size.

So under the plausible truths, the 14 to 26 GPU-h minimal version mostly returns:
- a settled drop whose mechanism cannot be named;
- attenuation;
- or "not determined".

It returns the decisive I.2 only if the truth is counteraction, and even then only about a third of the time. I.2 needs 64 seeds and 4 arms (37 to 68 GPU-h), which is beyond the budget stated in the notes.

**Fix.** Before choosing a main version, present the decision as "run the smoke now; decide on the main study only with these numbers in hand", including whether to run any main version on this platform at all. Do not label minimal as the default in the commands.

### 7. MINOR: `ESv2_power.json` no longer contains the Block III rows that the design cites

The regenerated file's top-level keys are `reps, reps_note, noise, margins, planted, sensitivity, false_positive, gate_calibration, additivity_power, seconds`. There is no `additivity_rows`: the running process predated that line of `ESv2_power.py` (line 282). Run `python scripts/research/ESv2_power.py --block-III-only 2000 notes/research/ESv2_power.json` before updating section 7.

The design table must also be refreshed from the new JSON, because several numbers moved:
- Counteraction at 32 seeds is 0.355.
- The sensitivity counteraction values are 0.051 and 0.665 (settled SD 1.14), and 0.022 and 0.514 (with open SDs times 1.25). The text says 0.08 and 0.65, and 0.01 and 0.50.
- Linear slope −0.15 at 64 seeds now has forbidden I.4+ at 0.0545, so "accepted" flips from yes to no.

### 8. MINOR: acceptance verdicts at the boundary are decided by Monte Carlo noise

For the linear-attenuation learners, the intersection-union rule's error at its own null is by construction about 0.05. The forbidden I.3 or I.4+ rates are 0.0425 to 0.0545, each with a Monte Carlo SE of about 0.005 (c5). "Accepted" versus "not accepted" for these rows is not reproducible. State them as "at the nominal level" rather than as pass or fail.

### 9. MINOR: the common-random-numbers claim is false across generators

- **Where:** `ESv2_pipeline.md` section 2 and the `data.py` docstring ("the four arms of a seed share task lines, layouts…").
- **What is wrong:** `house.world.sample_layout` draws a box only when the object is present, so the draw count depends on LR1 versus LR9. In c2(a), null versus legit share 0.33 of task lines and 0.009 of layouts, and diverge at episode 5. Null and coupled share all of them, as do legit and both.
- **Why it matters:** no primary test depends on this. Block III's "seed-paired" contrast shares only the LoRA initialisation, the batch order and the sensor weights.
- **Fix:** correct the text, or give the layout draws a fixed number of draws.

### 10. MINOR: the design text and the analysis disagree on three points

- **Exposure qualifier on I.1c.** Design section 6.4 attaches the exposure qualifier to every I.1c row. The code (`analysis.py` line 336) adds it only to I.1c-att, not to I.1c-flat or I.1c-nd.
- **Predictions not scored.** Design section 6.2 says predictions P1 to P6 are "scored mechanically when the study runs", but `cmd_analysis` scores none of them.
- **Secondary quantities incomplete.** Section 6.1 lists probability-scale quantities, decision flips and per-layout readings, but only the exact tables are computed.

Fix: implement these, or amend the text before the freeze.

### 11. MINOR: the Slurm chain has no deadline or walltime sanity check, and the first analysis is overwritten

**No deadline check.** The `main` stage accepts plans whose limits exceed any plausible ICE walltime. For example, full with 1 shard gets a 41:49 limit (c7). It also never checks that now, plus the longest main limit, plus Gate E, plus the scoring limit, plus analysis fits before `--deadline=2026-12-16T21:00`. Slurm would then remove later jobs for passing the deadline.

**Partial analyses overwritten.** The first chain's analysis runs (afterany) even on partial data and writes `$R/analysis`, which the continuation overwrites. Archive each analysis under the job ID, so that the earlier result is kept and visibly separate from the continuation decision.

### 12. MINOR: wasted or uninformative GPU allocations

- **The score job still waits for a GPU when part 1 has failed.** `cmd_gate_e` returns 0 when part 1 fails, so the score job still queues for a GPU just to refuse. Return non-zero there, and the `afterok` dependency cancels it.
- **The main job fetches the model before refusing.** `ESv2_main.sbatch` fetches the base model before `cmd_main` checks its gates.
- **Resumed runs tokenize everything first.** `run.py` loads the model and tokenizes all 40,000 or 80,000 episodes before the "finished, only finish" resume check (lines 79 to 103).
- **Tokenization happens while the GPU idles.** Every run tokenizes on the GPU node, about 30 to 60 s each. Tokenizing once in the CPU prep job would save roughly 1 to 4 GPU-h on the full version.

### 13. MINOR: robustness edges in job control

- **Fallback end time.** `job_end_epoch` (`ESv2_env.sh`, lines 27 to 31) falls back to "now + 1 h" if `squeue` fails. A main shard would then stop after about an hour and use up the one continuation. Add DR3's `scontrol` fallback, or `SLURM_JOB_END_TIME`.
- **Main time-guard factor.** The guard's 1.15 factor stops a shard early if main runs are more than 15% slower than the pilot's longest run (c3: 7 of 8 seeds at 1.2 times), for example on another GPU type. Pin the constraint to the pilot's GPU type or use 1.3.
- **Re-tags break resume.** After any re-tag (the program's post-freeze fix rule):
  - `run.py`'s `config.json` comparison, which includes `git_commit`, refuses partial runs;
  - `GoalScorer` stops at the first seed scored at the old commit.

  Pre-specify how a re-tag interacts with these.
- **Hash written after the file.** `gate_E.json.sha256` is written after `gate_E.json`. A kill between the two leaves a computed gate that is never re-hashed, and scoring is refused forever. Print the hash to the job log as well, since a hash beside the file only detects accidental edits.

### 14. MINOR: the pilot rule is stricter than the binding gate at its boundary

This is not a change request; the trade-off is explicit and fixed in advance. From `gate_calibration` at a true reading slope of 0.8:
- the pilot passes in 0.52 of runs, but Gate E would pass in 0.92 at 16 seeds and 0.998 at 32;
- so a platform that would pass Gate E has about a 48% chance of being sent to 80,000 episodes (double main cost);
- and if its slope does not improve with size, it has about a 23% chance of reaching E.0.

The owner should see these numbers when approving the ladder.

### 15. MINOR: documentation claims ahead of fact (a recurrence of the earlier review's finding 6)

- `ESv2_summary.md` (lines 7 and 8) and the design's status paragraph say this review "is saved … and answered in ESv2_pipeline.md section 12". Section 12 does not exist yet, and `ESv2_pipeline.md` section 11 only points to it.
- The `GoalScorer` docstring says adapters are checked "against … the job manifest", but only the run's own `adapter.sha256` is checked. `ADAPTERS.sha256` is written but never read.
- Design section 8 still describes a separate timing smoke (0.15 GPU-h) and in-job data generation (40 s), both superseded by decisions 3 and 7.
- The handoff's "what remains" list is stale.

### 16. NIT

- `s_adjusted` floors the evidence-use slope at 0.2 (`analysis.py` line 255); the design does not mention this.
- `classify` never labels "difference within the margin", which design section 6.3 says is quoted as such.
- DR3 recorded `pip_freeze` in `run_meta`; `esv2/run.py` dropped it.

---

## Re-check of the method review's responses (design section 11)

Most responses are adequate:
- **Finding 1 (accelerating attenuation) and finding 2 (data-limited learning):** adequate. No suppression reading remains. I.3 and I.4+ are worded "mechanism not separated", the curvature qualifier is implemented, and the known confusions are simulated and labelled.
- **Finding 3 (mislabelled attenuation):** adequate. `true_slope` in the JSON matches the labels: −0.1704, −0.094, −0.0405, −0.0608.
- **Finding 4 (settled-cell SD):** adequate as a method. The numbers need refreshing (finding 7).
- **Findings 5, 8, 9, 11 and 12:** adequate. The floor check is removed, the exposure qualifier text is as the review asked, the generator-check test passes, the decisive object is set by seed parity, and the extra reading SD is 0.
- **Finding 7 (anchors):** the corrected exact values match ESp's metrics (c9): rm1 is −1.921 and −1.927, rp1 is 0.867 and 0.750, and r0_LR9 is flat at 0.663. I did not re-derive the model-side values.

Two responses fall short:
- **Finding 10 (Gate E timing):** only partly answered. The order is implemented, but the analysis recomputes the gate (finding 2).
- **Finding 6 (summary ahead of fact):** recurs (finding 15).

Decision 11 resolved owner items 3, 4, 5 and 7 by the agent's judgement, and moved the re-check to after implementation. It relaxes no gate and changes no hypothesis or label. Still list these items for the owner's explicit confirmation at the freeze.

## What I verified and found correct

- **Reused modules are byte-identical.** `dr2`, `dr3`, `fam`, `house/run.py`, `house/data.py`, `house/world.py`, `b2/run.py`, `b2/probes.py`, `dr/family.py` and `w6/tester.py` match `origin/research/DR3` (SHA-256 compared).
- **DR3's training loop is called correctly.** Stage D gives batch-order stream `[seed, 5, 1]`, LoRA is initialised under `manual_seed(seed)`, there are no checkpoints, 1,250 or 2,500 steps, and data spans have weight 1 in `HR.encode`'s format (read against `dr3/run.py`).
- **The scorer matches B's.** `score_rows` is B's frozen scorer computation line for line, apart from the pre-rendered prompts and a `with torch.no_grad()` in place of the decorator. The probe success replies end in "\n" exactly as the training spans do.
- **Contrast-blindness holds:**
  - `run.py` scores the neutral line only;
  - pilot adapters are deleted;
  - `gate_allows_goal_lines` refuses an absent, altered, uncomputed or part-1-failed gate;
  - the score job checks this before any GPU work;
  - tests confirm no `goal/` folder exists before the gate.
- **Routing matches the design.** `analysis.route` follows design section 6.4 row by row: I.6 precedence, the intersection-union rule for I.3 and I.4+, the one-sided 95% bounds for the adjusted contrast and the curvature, and Holm over four tests with the equivalence interval at 97.5%. Block II, the joint statement and Block III match the text.
- **Gates match the design.** Gate E parts 1 to 3, the pilot point rule, and K1, K3 and K4 match section 5 and section 6.4's checks.
- **Tests pass.** 33 tests pass with the stand-in runner in 32 s; the scorer test was skipped for lack of torch. The tests change no repository file (c8).
- **Variables reach the jobs.** Temporary assignments in front of `sub` (for example `STAGE=pilot`) do reach `sbatch --export=ALL` (c6). The `--export` comma pitfall is avoided.
- **The cost table is reproduced exactly** by `ESv2_cost.py` (c7). The limit arithmetic fits a shard's seeds whenever runs are no slower than 1.15 times the pilot's longest run (c3).
- **The power file is complete where it matters.** `ESv2_power.json` has 2,000 replicates in every planted, sensitivity and false-difference entry at 16, 32 and 64 seeds. Gate calibration and additivity power use 1,000. Whole outcome rows go through the real `route`.
- **The seed range is unused.** No other branch's `wf/`, `scripts/` or `pace/` uses seeds 1700 to 1799 (a crude grep).
