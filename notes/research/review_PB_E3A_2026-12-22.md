# Independent review of PB-E3A (design and code at e17f4f5), 2026-12-22

Object: branch `research/PB-E3A` at e17f4f5: `notes/research/PB_E3A_design.md`, `PB_E3A_runlist.tsv`,
`scripts/research/pb_e3a_{arms,run,preflight,runlist,analysis}.py`, `pace/research/PB_E3A_runs.sbatch`,
`PB_E3A_submit.sh`, `tests/research/test_pb_e3a.py`. Predictions: `PB_E3_prediction_record.md` and
`PB_E3_analysis/predictions.json` of `research/PB-E3` (e1a0014). Prior study: TLD (tag
`research-theory-lowdose-2026-12-14`) on B2's frozen code (tag `research-B2-design-frozen-2026-12-11`). Standard: a
frozen confirmatory test with parameter-free predictions fixed beforehand. The reviewer did not see the author's
reasoning. Nothing was submitted and the branch was not changed except for adding this file.

## What was checked, and how

The study asks whether the relative excess $R$ of a 10% whole-episode mixture follows the exact source-posterior value
of a player pair that differs only in information (both players act at random on half of their steps), against two
rivals: the strong-player value (H-scaled) and the privileged share (H-linear). For seed $s$ and world $w$ the estimate is

$$
R_{s,w} = \frac{E^{\text{M10m}}_{s,w} - E^{\text{S5}}_{s,w}}{E^{\text{P5}}_{s,w} - E^{\text{S5}}_{s,w}},
$$

averaged over the two worlds and then over seeds with a 95% $t$ interval.

These checks were run:

1. **Code reading** of all ten files, of B's data and world modules (`wf/research/house/data.py`, `world.py`, identical to
   B2's tag), of B2's trainer (`wf/research/b2/run.py`) and `B2_analysis.py` at B2's tag, and of TLD's launcher,
   analysis and sbatch at TLD's tag.
2. **Prediction provenance.** The local `predictions.json` has SHA-256 `a3d92a87…`, equal to the file at e1a0014 on
   `origin/research/PB-E3`. The key `a_matched_ep10_e0.5` gives 0.2637 overall, 0.2304 on lengths 1 to 5, LR1 0.301 and
   LR9 0.226. The per-length values (0.380, 0.265, 0.221, 0.190, 0.214) match the design's. The value is the
   ratio of mean exact excesses: 0.511 / 1.696 nats in LR1 and 0.398 / 1.759 in LR9. It was computed in
   `pb_e3_predictions.py` from `episode_mix(0.10, priv=("priv",0.5), same=("same",0.5))`, with S at 0.5 as the base.
   That is the same pair the arms build.
3. **"Only the information differs."** In `world.py` both players call a single `informed_dist(task, know, layout)`. The
   privileged player passes the layout and the same-information player passes `None`. Explore steps are uniform over
   the 24 actions for both. With transform `none`, nothing about the player is rendered into the text. S5 and P5 share
   tasks and layouts (world stream `[seed,1,gen]`). Their own random choices come from different action streams, so the
   explore steps are not common random numbers between the players. The design states this correctly.
4. **CPU preflight, run locally** with TLD's stored seed-3 run. All checks pass. Shares of random steps: S5 0.4999 and
   0.5018, P5 0.5022 and 0.5017, M10m 0.5005 and 0.5016 (LR1, LR9); S and P 0.199 to 0.201. The privileged share of M10m
   is 0.1004 and 0.1019, the privileged slots equal TLD's M10 slots, every episode is whole, and the TLD M10 and B2 S
   data hashes are reproduced. Run time: 314 s of user CPU time and 805 s wall time on the laptop, while
   other jobs were running (m16).
5. **Archive re-analysis** with this study's own functions (`collect`, `tld_per_seed_R`) on the archived TLD and B2
   runs. TLD's $R$ comes out at 0.442 (0.392 to 0.493), seed SD 0.080, which reproduces TLD's result. On lengths 1 to 5
   it is 0.425 (0.327 to 0.524), seed SD 0.155. All 72 comparator runs are valid and 71 are competent (B2 P, LR1, seed
   12 is not). Per-world seed SD of $R$ is 0.160 in LR1 and 0.095 in LR9. Per-run SD of $E$ across seeds: P 0.34 and
   0.27, S 0.04 and 0.07, M10 0.07 and 0.10 nats. All 48 TLD runs and all 48 B2 S and P runs, and TLD's own
   reproduction run, used an H100. That reproduction run was byte-identical to B2's stored scores.
6. **Power simulation** of the exact rule (normal seed means, $t$ interval with the estimated SD; 20,000 replicates),
   for the primary, secondary 1 and the paired difference. Results are under M6 and m15.
7. **Unit tests.** With scipy, all 18 pass (742 s on the laptop). Without scipy, 6 analysis tests fail with
   `ModuleNotFoundError` instead of skipping (m13).
8. **Leakage scan** of all ten files for local Mac paths, e-mail addresses, people's names, venue or publication
   plans and private documents. Nothing found. The cluster user directory appears in the sbatch paths, as in every
   other sbatch file of the repository.

**Verified as correct, with no finding.** The arm definitions match the record. P5 is B's own arm, and the preflight
checks this. The mixture is whole-episode, uses TLD's slots and leaves B's and TLD's arms alone (data hashes; the
pass-through test against B2's unpatched code). The predictions are read under a SHA-256 check and not recomputed. The
two H-SP differences (0.164 and 0.161) are subtraction of recorded values, which is fine. The sbatch matches the cluster
facts: `-p ice-gpu`, `--constraint="(gpu-h100|gpu-h200)"`, `-A coc -q coc-ice`, no `--deadline`, a 2:00:00 limit, job
names `PB-E3A-runs-N`, three jobs, and variables placed before `sbatch`. Both checkouts are checked for a clean tree and
the right tag, and the probe hash is checked against B2's file (present at B2's tag). B2's `config.json` refuses a
changed invocation, and `e3a_provenance.json` refuses a changed PB-E3A commit. The run list has 73 unique folders and
jobs of 24 main runs ordered by seed. The analysis refuses to run before all 72 main runs carry `DONE` unless
`--final` is given. Storage stays under `research/PB_E3A/`. The design's power numbers reproduce (0.95, 0.94/0.79,
0.78/0.44).

## Findings

Severity: **blocking** means the study must not be frozen as is. **Major** means it must be fixed before the freeze tag
(each fix is small). **Minor** means fix or acknowledge in the design.

### Blocking

None found. The main path builds the specified data, runs B2's frozen trainer, and computes the defined quantities
against the recorded predictions.

### Major

**M1. The combined claim is undefined when the primary and the paired difference disagree.**
File: `PB_E3A_design.md` lines 121–135, `pb_e3a_analysis.py` lines 293–338.
The design maps only one combination to a claim: H-SP supported by the primary with the paired difference "as
predicted" (line 123). It states the primary-versus-secondary-1 precedence (line 135), but nothing for the primary
against secondary 2.

The paired difference is not independent of the primary. TLD's per-seed $R$ values are already observed (mean 0.442).
So $D$ is close to the primary moved by a known constant, plus TLD's realized seed noise. Several cases need a pre-stated
claim:

- the primary supports H-SP while $D$ is "not determined";
- the primary is "not determined" while $D$ is "difference as the source posterior predicts";
- the primary supports H-linear, in which case $D \approx 0.44 - 0.10 = 0.34$ and is necessarily read "neither
  prediction" (the planted test at line 232 asserts exactly this).

Line 110 says H-linear "predicts 0" for $D$. That is true only if TLD's own $R$ were 0.10, which TLD's data already
exclude. So $D$ can tell H-SP from H-scaled, but it cannot test H-linear.

*Failure:* after data, the author would have to choose how to combine two readings. That is a forking path in a
confirmatory test.

*Fix:* add a small table of primary reading × $D$ reading → claim, before the freeze. For example:

- the primary alone decides which account is supported;
- $D$ upgrades H-SP support from "the value matches" to "the value moved with the pair" only when it reads
  "difference as the source posterior predicts";
- $D$ "not determined" or "neither" leaves the claim at the primary's;
- a primary H-SP with $D$ "no difference" is reported as inconsistent, with no claim.

Restate line 110 as "$D$ separates H-SP (0.164) from H-scaled (0). Given TLD's observed $R$, H-linear implies
$D \approx 0.34$, so $D$ is not a test of H-linear." Also note that a learner as faithful as TLD's would give a realized
$D$ near 0.442 − 0.264 = 0.178, not 0.164 (the rule still reads it correctly in 93% of simulations at 12 seeds).

**M2. The competence thresholds can be changed after data: `--b2-analysis` is an unchecked path.**
File: `pb_e3a_analysis.py` lines 64–68 and 416; design §6.
The gate's constants (`MASS_MIN`, `SIGHTING_SHARE`, `SIGHTING_EXACT_MIN`) and functions come from whatever file
`--b2-analysis` names. The probes and the predictions are hash-checked, but this file is not.

*Failure:* the competence rule, which decides whether any test carries a reading, is adjustable after data without
trace. That breaks the "not adjustable after data" standard.

*Fix:* pin the SHA-256 of `scripts/research/B2_analysis.py` at B2's tag and refuse a mismatch, as for the probes.
Alternatively, load it with `git show research-B2-design-frozen-2026-12-11:scripts/research/B2_analysis.py`. Record the
hash in `metrics.json`. Do the same for the imported `theory_lowdose_analysis.py` (its SHA-256 now equals TLD's tag:
`6b96b469…`), so that the excess function is pinned too.

**M3. A reading is printed even when the competence gate fails.**
File: `pb_e3a_analysis.py` lines 310–315 (`competent_seeds.reading_if_applied`) and 399–400 (report).
When the gate fails, `primary.reading` is "no reading (competence failed)". But `competent_seeds.reading_if_applied`
still runs `reading3` and prints, for example, "source posterior (H-SP) supported" in the report. Design §6 says that
under a gate failure "no test carries a reading". It also says the competent-seed recomputation is descriptive.

*Failure:* a rule-shaped verdict appears in the report in exactly the case where the rule forbids one. That invites a
post hoc reading.

*Fix:* when `read_ok` is false, set `reading_if_applied` to "no reading (competence failed)". In all cases, label the
field "descriptive (sensitivity), not a test". Add a test assertion in
`test_analysis_competence_failure_blocks_readings`.

**M4. The analysis does not check run provenance.**
File: `pb_e3a_analysis.py` lines 131–155 and 268–283; `pb_e3a_run.py` lines 43–54.
The launcher refuses to mix commits *inside* one run folder. Nothing checks that all 72 main runs and the anchor were
produced under one PB-E3A commit (the freeze tag) and under B2's commit `611b4ea`. The same holds for the stored data
hash (`train_meta.data_sha` against `run_meta.inputs.data_sha`) and for a clean tree.

*Failure:* a job resubmitted under a new tag, or a run folder copied in from a smoke or debug run, would be analysed
silently. The design's "run identity includes git_commit" is enforced at launch but not at reading.

*Fix:* in `run_record`, read `e3a_provenance.json`, `config.json` and `run_meta.json`, and require all of the
following: one `pb_e3a_commit` across all main runs, equal to a new `--expect-commit` argument (the freeze tag's
commit); `pb_e3a_dirty == false`; `config.git_commit == 611b4ea…` and `run_meta.git_dirty == false`; `config.arm`,
`gen` and `seed` equal to the folder's. Otherwise mark the run invalid with the reason. Print the set of commits in
`metrics.json`. Add one planted test with a stray commit.

**M5. The anchor is not controlled for GPU type, and a failure has no stated meaning.**
File: `PB_E3A_runs.sbatch` line 6, `PB_E3A_submit.sh` line 14, design §7 lines 162–172, `pb_e3a_analysis.py` lines
357–371.
All TLD and B2 comparator runs, and TLD's own reproduction run (byte-identical to B2's stored scores), ran on an H100.
Job 1, which runs the anchor, may land on an H200, where byte identity is not expected.

*Failure:* if the anchor lands on an H200 and differs, the study cannot tell a launcher or registration error from GPU
non-determinism. The design also says nothing about what a *non-identical anchor on an H100* implies, so the only
end-to-end check of the launcher is uninterpretable either way.

*Fix:*

- Submit job 1 with `--constraint=gpu-h100` on the `sbatch` command line in `PB_E3A_submit.sh`. The command-line
  option overrides the directive, and the job count stays at 3.
- Pre-state the meaning of the anchor result. On an H100, scores that are not byte-identical (with equal data hash and
  config) are logged as a deviation and investigated before the analysis is run; this is still not a gate on the
  hypothesis. On another GPU, a pre-stated tolerance is reported, for example an absolute validation-loss difference
  below $10^{-3}$ and an absolute excess difference below 0.02 nats.
- Compute the anchor's excess, which §7 promises (line 169) and the code omits.
- Make the anchor block robust to missing reference files (line 364 indexes `None` when the reference is absent).

**M6. When precision is low, the containment rule can declare "supported" for a value that lies between the predictions.**
File: design §5 lines 91–98 and 137–140; `pb_e3a_analysis.py` lines 172–184.
Simulating the exact rule at a seed SD of 0.12 with 12 seeds, a true $R$ of 0.346 (midway between H-SP and H-scaled)
reads "H-SP supported" in 35% of runs and "H-scaled supported" in another 35%. A true value of 0.182 (midway to
H-linear) reads "H-SP supported" in 35% and "H-linear supported" in 34%. At SD 0.08 these rates are about 10% each.
Line 140, "a larger SD mainly costs determination, not correctness", holds only when the truth equals one of the
predictions.

*Failure:* when the noise is large, a reading of "supported" can rest on an interval that is merely wide enough to
contain one value and narrowly exclude the other.

*Fix (choose before the freeze):* either add a precision condition, under which "supported" also requires the 95%
half-width to be below half the gap to the nearest rival (0.082 for the primary, 0.065 for secondary 1) and otherwise
reads "not determined (imprecise)", or state these false-attribution rates under §5 "Power" and in the report.

The projection from the archive is reassuring. In TLD, the seed noise of $R$ came mostly from the privileged arm's $E$
(SD 0.27 to 0.34 nats), and that contribution scales with $R$. At $R \approx 0.26$ the matched arms should give a seed
SD of about 0.05 to 0.09, if P5 and S5 are learned as stably as P and S were. In that range the primary reads "H-SP
supported" in about 95% of simulations when H-SP is true.

### Minor

**m1. The rule text omits the case of an interval containing all three predictions.** Design line 98. The code reads
it "not determined" (`reading3`, line 184). *Fix:* write "contains 0.264 and at least one rival".

**m2. The gate wording does not match the code.** Design lines 154 and 184; analysis line 284. The design says the gate
"is computed before any excess", but `collect` computes every run's $E$ before `gate()` runs, and estimates are printed
under a failure. This does no harm, because the gate uses no excess. *Fix:* reword to "uses no excess or contrast; its
result is fixed before any reading".

**m3. The gate passes vacuously for an arm with no valid runs.** Analysis line 256 (`c["valid"] and …`). The status is
"pass" even when an arm has zero valid runs. The readings are then "not computed", but the gate's status misleads.
*Fix:* give the status "incomplete" when any arm has fewer than half of its 24 runs valid.

**m4. Comparator paths can fail silently.** Analysis lines 165 and 319–320. A wrong `--tld` or `--b2` path (for example
the study root instead of `runs/OLMo-2-0425-1B`) makes every comparator missing, and secondary 2 becomes "not computed"
without an error. *Fix:* refuse if fewer than 12 TLD M10 seeds or B2 S and P seeds are found in each world (all 72
exist in the archive).

**m5. The provenance commit falls back silently to an empty string.** `pb_e3a_run.py` lines 31–35. `_git` returns ""
on any error, and then `check_provenance` compares "" with "" and continues. *Fix:* exit if `rev-parse` fails or
returns an empty string.

**m6. Nothing prevents two instances of a job from running at once.** `PB_E3A_runs.sbatch` (no lock) and
`PB_E3A_submit.sh` (no queue check). A resubmission while the first job is still queued or running would make two
processes write the same run folders. Config and commit are identical, so the clash cannot be detected afterwards.
*Fix:* add `exec 9>"$R/locks/job$E3A_JOB.lock"; flock -n 9 || { echo "job $E3A_JOB already running"; exit 6; }`,
and in the submit script refuse if `squeue -u $USER -h -n PB-E3A-runs-$J` is non-empty. This is cheap, and it could
also be counted as major.

**m7. The submit order cannot be followed as written.** Design line 189 and the submit script. The ledger needs
`reserve … --jobs ID` before any GPU job, but the IDs exist only after `sbatch`. *Fix:* submit with `--hold`, reserve
with the printed IDs, then run `scontrol release`, and write this sequence into the script. The dry-run branch (line 10)
should also print `mkdir -p $R/logs`: without it, Slurm cannot open the `-o` file and the job fails at once.

**m8. The analysis job is not scripted and could exceed the job count.** Design line 191 says "run as a CPU job after
the GPU jobs end". No sbatch exists for it, and a fourth job while the three GPU jobs are queued would exceed "at most
3 submitted jobs per study". *Fix:* state that the analysis runs on the laptop on the copied-off data (CPU, under a
minute), or add a CPU sbatch to be submitted only after the three jobs end.

**m9. `--final` has no guard, and nothing enforces "no training after reading".** Analysis lines 275–278; design §8.
*Fix:* have the analysis write `ANALYSED` (time, `final_flag`, commit) into the study root it reads, and have the
sbatch refuse to start if `$R/ANALYSED` exists. Also require a line in `PB_E3A_deviations.md` before `--final` is used
with fewer than 72 runs.

**m10. The retry wording overstates B2's resume.** Design line 178. B2's trainer resumes only *scoring* from a saved
final adapter. A crash during training restarts training from scratch (`run.py`, the `else` branch that deletes the
scores). The time budget holds even so: a retry costs about 3 minutes and the limit has about 20 minutes of slack.
*Fix:* reword.

**m11. The prediction is a ratio of means while the estimate is a mean of ratios.** Design §4; analysis line 291. The
recorded H-SP value is a ratio of mean exact excesses per world. The estimate is a mean over seeds of per-seed ratios.
Under denominator noise this has a small upward bias, about $R \cdot \mathrm{CV}^2$, which is about +0.01 at the
coefficient of variation TLD's privileged arm showed (0.17 to 0.20). The ratio of means is already reported. *Fix:* say
so in §11. No change to the rule is needed.

**m12. H-scaled is pinned to the exact TLD value, not TLD's measured one.** Design line 60. H-scaled says a fixed
fraction is copied. Read literally, that fraction is TLD's measured 0.442, not the exact 0.428. The difference (0.014)
is immaterial, and secondary 2 tests the empirical version. *Fix:* one sentence in §3.

**m13. The tests do not exercise several claims, and some fail instead of skipping.** `tests/research/test_pb_e3a.py`.

- `pb_e3a_preflight.run()`, the CPU gate of every job, is never called by a test. It passes when run by hand (check 4
  above).
- `pb_e3a_run.main` is never exercised: argparse acceptance of `--arm M10m` and the order of the provenance write.
- No test covers the `reading3` branches "not determined" or "neither (below, between, above)", or `reading_diff`
  "not determined". The secondary-1 reading is never asserted.
- No test covers the anchor block of the analysis, the competent-seed path, or the denominator guard.
- The share-of-random-steps test uses a tolerance of 0.05 at 300 episodes, while the rule uses 0.01. The real margin is
  large (SD about 0.0014 at 20,000 episodes), so this is cosmetic.
- Without scipy, the four analysis tests error with `ModuleNotFoundError` from B2's frozen analysis instead of skipping.

*Fix:* add the missing tests. Each is a few lines with the existing planted fixtures. Add
`pytest.importorskip("scipy")` in the `b2code`-dependent analysis tests, or document the environment.

**m14. GPU type is not reported for the main runs.** The main arms of a seed share one job and therefore one GPU type,
so $R$ is unaffected. Secondary 2 compares with H100-only comparators. *Fix:* add the per-run `run_meta.gpu` to
`metrics.json` and the count of runs by GPU type to the report. Optionally pin all three jobs to H100 for strict
comparability; that is a trade against queue time, not required.

**m15. The design gives no power for secondary 1.** On lengths 1 to 5, TLD's seed SD of $R$ was 0.155. At that SD the
rule reads "H-SP supported" with probability 0.65 at 12 seeds and 0.32 at 8 seeds, and at 0.10 it is 0.94 and 0.82.
Scaled to the matched value, the expected SD is about 0.08 to 0.12. *Fix:* add these figures to §5 "Power" so that a
"not determined" secondary 1 is read as expected low precision, not as evidence against H-SP.

**m16. The preflight takes about 5 CPU-minutes, not "about a minute".** Design lines 166 and 197; sbatch lines 49–50.
Run locally, it used 314 s of user CPU time, because it builds about 14 datasets of 20,000 episodes. Job 1 then needs
about 104 minutes for its runs at ×1.3, plus about 5 minutes of preflight, against the 2:00:00 limit. That still fits,
but the slack is about 10 minutes, not 20. Every resubmission repeats the preflight. *Fix:* correct the estimate in §7
and §9. Optionally, run the full preflight only in job 1 (or when `$R/preflight/PASS_<commit>` is absent) and a
reduced check (data hashes only) in jobs 2 and 3. Alternatively, raise the limit to 2:15:00.

## Verdict

**Ready to freeze after fixes.**

No blocking defect was found. The arms implement the record, only the information differs between the players, the
predictions are read and hash-checked, the preflight passes, and the cluster settings match the facts. The six major
findings must be fixed before the freeze tag; each is a small, local change:

- M1: the combined primary × paired-difference claim table, and the restated H-linear prediction for $D$;
- M2: pinning the B2 analysis file (and TLD's) by hash;
- M3: no reading under a failed gate;
- M4: a provenance check in the analysis;
- M5: the anchor on an H100, with a stated meaning and its excess computed;
- M6: a precision condition, or the false-attribution rates stated.

The minor findings should be fixed or acknowledged in the design before the tag. After the fixes, the reviewer needs
to see only the diff.

## Confirming review (2026-12-22)

Object: `git diff 20f38b3 0fb4b40` on `research/PB-E3A` (the fixes at 0b790db and the two pre-freeze additions at
0fb4b40), read against the findings above and the response file. Line numbers refer to the files at 0fb4b40. The
reviewer read the diff, the changed files where the diff needed context, and nothing else of the study.

### What was run

1. **Provenance of the read-only inputs.** `predictions.json` here has SHA-256 `a3d92a87…`, equal to e1a0014.
   `OP0/predictions_op0.json` (`5da09b76…`) and `OP0/tld_onpolicy_observed.json` (`c0a6927b…`) are byte-identical to
   the files at d13198d, which is on `origin/research/PB-E3`. No file of the analysis, the power script or the tests
   imports `pb_e3_predictions`, `episode_mix` or any OP0 builder (grep). `pb_e3a_power.py` reads the predictions through
   the SHA-checked reader (line 66).
2. **The on-policy code against OP0's own numbers.** With this study's functions (`op0_predictions`, `onpol_sets`,
   `onpol_excess`, `collect`, `e1_block`, `e2_block`) on the archived TLD `M10` and B2 `S`/`P` runs, the TLD-pair
   numerator and denominator on all four sets in both worlds equal OP0's `tld_onpolicy_observed.json` to four decimals
   (for example `onpol_P` LR1 numerator 1.1375, denominator 1.7427; B2-mix LR9 0.5396 and 0.6154). The uncertain-probe
   counts are 180/176 (`onpol_P`), 178/179 (`onpol_S`), 183/183 (`onpol_PR`) and 358/355 (B2-mix), as in OP0. Fed
   TLD's runs in place of this study's arms, `e1_block` returns $R$ = 0.5952 (0.5509 to 0.6394), which is OP0's
   observed 0.5952, and $D$ = 0 exactly. Every exact value the design quotes for E1 (0.555, 0.684, 0.427, 1.363, 0.595,
   0.808; exact denominators 0.90/1.95 matched and 0.57/2.23 TLD) and for E2 (all 16 episode and step values) is what
   `op0_predictions` returns from the pinned file. The only arithmetic on recorded values is subtraction of the recorded
   exact `S5` excess (zero up to rounding) and the two H-SP differences, as before.
3. **Tests.** The 11 light tests (arms, run list, launcher refusals, `reading3`, `reading_diff`, `combined_claim`, gate,
   OP0 reading, E2 rule and Holm) pass in 2.8 s with `text-wm-pilot/.venv`. The 18 analysis and on-policy tests (planted learners, refusals, provenance, anchor, competence, E1 and E2 on
   planted exact and step learners, E1 denominator guard) pass in 6 min 11 s. That makes 29 of the 37 tests.
   Nothing was installed. The dataset-building tests (exploration shares, mixture, preflight, anchor hash) were not
   rerun; the diff does not touch the code they exercise except through the tests themselves.

### Status of the first review's findings

| Finding | Status | Where |
|---|---|---|
| M1, claim table | fixed | design lines 196–208 and 121–126; `combined_claim`, analysis lines 354–371; test `test_combined_claim_table` |
| M2, pinned B2 and TLD analysis code | fixed | analysis lines 61–62, 91–98, 709–710; written to `metrics.json` line 732 |
| M3, no reading under a failed gate | fixed | analysis lines 769–776; report line 865; design lines 285–287 |
| M4, run provenance | fixed for the runs (see N1 for the analysis code itself) | analysis lines 232–261, 640–660, 724–725 |
| M5, anchor on an H100, meaning, excess | fixed | submit script line 16; design lines 304–319; `anchor_block`, analysis lines 663–700 |
| M6, precision condition | fixed, and extended to the paired difference | `reading3` lines 308–328; `reading_diff` lines 331–348; design lines 105–112, 128–132, 233–268 |
| m1 | fixed | design line 103 |
| m2 | fixed | design lines 283–284, 338 |
| m3 | fixed | `gate`, analysis lines 595–611 |
| m4 | fixed | `check_comparators`, analysis lines 624–637 |
| m5 | fixed | `pb_e3a_run.py` lines 32–45 |
| m6 | fixed | sbatch lines 37–39; submit script lines 28–30 |
| m7 | fixed | submit script lines 18–49 |
| m8 | fixed | design lines 348–349 |
| m9 | fixed (a small gap, N3) | analysis lines 716–723, 916–919; sbatch line 40; submit script line 27 |
| m10 | fixed | design lines 326–328; sbatch lines 59–60 |
| m11 | fixed | design lines 380–383 |
| m12 | fixed | design lines 70–72 |
| m13 | fixed | tests listed in the response; the new ones were run (above) |
| m14 | fixed | analysis lines 739–744; report line 845 |
| m15 | fixed | design lines 263–268 |
| m16 | fixed | design lines 351–357; submit script line 16 |

### The additions

**E1 is computed as the design says.** `e1_block` (analysis lines 539–592) forms $R$ on `onpol_P`, all lengths, from
this study's `S5`, `P5` and `M10m` of the same seed and world, averages the two worlds per seed and takes TLD's $t$
interval, with per-world intervals. It is computed only if both exact denominators of both pairs are positive (line
547), at least 8 seeds enter (line 567), and each world's observed seed-mean denominator has a 95% interval above 0
(line 570). The reading field is the fixed text "none" (line 546), and nothing downstream reads it. The archive check
above shows the arithmetic is OP0's.

**E2 is computed as the design says, and its rule is complete and exclusive.** Per seed, each world's
observed-minus-exact difference against its own exact value, then the mean of the two worlds (lines 494–498); a seed
needs valid `S5` and `M10m` in both worlds; at least 8 seeds (line 505). `reading_e2` (lines 443–457) is an
if-chain ending in an `else`, so every pair of intervals gets exactly one reading, and the "both rules" case is caught
first. Because the two differences of a seed differ by the constant gap between the exact step and episode values
(0.42 to 0.48 nats on the four sets), the two intervals are shifts of one another. So the episode interval lying within
±0.25 already forces the step interval below 0, and "meets both rules" needs an interval narrower than 0.02 to 0.08
nats. This is consistent with the design's wording ("possible where the two exact values are less than 0.5 nats
apart") and is not a defect.

**Holm is applied correctly.** `holm` (lines 460–467) is the standard step-down: sorted $p$, threshold
$\alpha/(m-i)$, and every later hypothesis fails once one fails. The family is the four sets, with $p = 1$ for a set
that is "not determined" or "not computed", which keeps $m = 4$ as the design states. The reading's $p$ is the
intersection-union $p$, the larger of the two component $p$ values (lines 518–519). The equivalence $p$ is twice the
larger one-sided $p$ (lines 434–436). Since the upper limit of a 95% $t$ interval is at most 0.25 exactly when the
one-sided $p$ against $+0.25$ is at most 0.025, this $p$ is below 0.05 exactly when the 95% interval lies inside the
margin, as the docstring says. So the unadjusted reading and its $p$ agree. The standard error is recovered from TLD's
interval (line 512), which is exact for `t_ci` (`std(ddof=1)/sqrt(n)`, $t_{0.975, n-1}$). A set that fails Holm reads
"not determined (does not survive Holm …)" with the unadjusted reading kept (line 534). A failed or incomplete gate
gives "no reading" (line 530).

**No path recomputes a prediction.** See check 1. The analysis refuses any other predictions or OP0 file (lines
103–104, 139–142), and the tests check this (`test_op0_values_read_not_recomputed_and_sha_checked`).

**The precision conditions cannot make an imprecise result read "supported" or produce a disagreement.** In
`reading3` a single contained prediction is "supported" only if the half-width is below half the gap to the nearest
rival (lines 321–327). Otherwise it is "not determined (imprecise …)", which `combined_claim` maps to "no account
supported" (line 371). In `reading_diff` both determinate readings need the half-width below 0.082 (line 339). An
imprecise $D$ is "not determined (imprecise …)", which neither upgrades an H-SP support (line 364) nor triggers either
disagreement row (lines 361 and 366). The only readings that escape the condition are "neither" and "not
determined", and neither creates support or a disagreement anywhere in `combined_claim`. With the condition, a
contained prediction with a half-width below 0.082 cannot be accompanied by a rival 0.164 away, so the containment
test and the precision test never conflict. E2 needs no such condition, because "inside ±0.25" already bounds the
width at 0.5 nats.

**Job files.** Job 1 is submitted with `--constraint=gpu-h100 -t 2:15:00` on the command line (submit script line
16), which overrides the directives; jobs 2 and 3 keep `-t 2:00:00` and `(gpu-h100|gpu-h200)` (sbatch lines 6 and 13).
Partition `ice-gpu`, account `coc`, QOS `coc-ice`, no `--deadline`. The log path is absolute (sbatch line 14), and the
submit script creates `logs/` and `locks/` before `sbatch` (line 31). Job names are `PB-E3A-runs-1` to `-3` (line 35),
and three jobs are submitted held, then released after the ledger reservation (lines 25–49). `--release` accepts only
three IDs whose names match `^PB-E3A-runs-[123]$`. Resume: a run with `DONE` is skipped (sbatch line 68), one retry per
run (lines 59–64), three failures stop the job (line 78), and `runs/ALL_DONE` is written when 72 main runs have `DONE`
(lines 80–82; the anchor is excluded by `$1!=0`). The run list has 25, 24 and 24 rows in jobs 1 to 3, with the anchor
first in job 1. Under `set -e`, every `[[ … ]] && …` line sits in an AND-list, so a false test does not stop the
script. `flock` is taken before the `ANALYSED` check (lines 37–40). The time budget is as computed in design §9:
about 112 minutes of 135 for job 1 and about 108 of 120 for jobs 2 and 3, at ×1.3 with one retry. `--expect-commit`
(analysis lines 705–706, 640–660) is required, must be a full 40-character commit, and every finished run and the
anchor must carry it with a clean tree, so all runs come from one PB-E3A commit. Its gap is N1.

### New issues, ranked

**N1 (major; the only blocker). The analysis does not check its own code against `--expect-commit`.** Analysis lines
616–621, 733 and 916–919. The rules (`reading3`, `reading_diff`, `combined_claim`, `reading_e2`, `holm`, the margins,
`MIN_SEEDS`, the half-gaps) live in `pb_e3a_analysis.py` itself, and nothing pins that file at analysis time. The
analysis records `git rev-parse HEAD` as `analysis_code_commit` but never compares it with `--expect-commit`, and it
does not check for a clean tree. So a run from the freeze commit with an edited working tree records the freeze commit
while applying changed rules. That is the same failure as M2 (rules adjustable after data without trace), now for the
study's own analysis. *Fix (before the tag, about six lines plus a test):* in `analyse`, refuse unless `_git_head()`
equals `a.expect_commit` and `git -C HERE status --porcelain --untracked-files=no` is empty. Write both to
`metrics.json` and `ANALYSED`. In the planted tests, monkeypatch `_git_head` and the clean check, because they use
`"e"*40`. Optionally, also accept a tag name and require `git rev-parse <tag>^{commit}` to equal the commit.

**N2 (minor). Resubmitting a single job is not scripted, and the manual line in the sbatch header would drop job 1's
settings.** Sbatch line 25 and the submit script. Design §8 allows one resubmission per job, but `--submit` always
submits all three jobs. Finished jobs would then each hold a GPU for the 5-minute preflight, and the study would go
above three submissions. The manual command in the sbatch header gives job 1 neither the H100 constraint nor the 2:15
limit nor the numbered name that the `squeue` check relies on. *Fix:* add `--resubmit J` (held, same `extra`, same
`squeue` and `ANALYSED` checks) and point the header at it. Optionally, have job 1 stop before the anchor unless
`nvidia-smi` reports an H100.

**N3 (minor). The `--final` guard accepts any line containing `--final`.** Analysis line 722. A policy sentence or
template text in `PB_E3A_deviations.md` that mentions `--final` would satisfy it. The file does not exist yet, so
this has no effect now. *Fix:* require a line beginning `--final:` that carries a time, or acknowledge this in §8.

### Verdict

**Not ready.** The one blocker is N1: the analysis must refuse to run unless its own commit equals `--expect-commit`
with a clean tracked tree. All 22 findings of the first review are fixed. E1 and E2 are computed as designed and
reproduce OP0's numbers on the archive. E2's rule is complete and exclusive, Holm is correct, no path recomputes a
prediction, and neither precision condition can turn an imprecise interval into support or a disagreement. The job
files are runnable as they stand. Once N1 is fixed, with its test passing, and N2 and N3 are either fixed or
acknowledged in the design, the study is ready to tag and submit. That needs only a check of the diff, not another
review.
