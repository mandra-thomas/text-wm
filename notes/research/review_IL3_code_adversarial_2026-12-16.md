# PB-IL3 adversarial code review, 2026-12-16

Reviewer: independent adversarial review (code, plans, Slurm scripts, ICE outputs). I did not change study code.
Reviewed: `wf/research/il3/{world,measure,learner,run,population}.py`, `scripts/research/IL3_{plans,analysis}.py`,
`pace/research/PB_IL3_*.sbatch`, `PB_IL3_env.sh`, `PB_IL3_main.jsonl`, `tests/research/test_il3*.py`, and on ICE
`calibration/`, `population/`, `main*/runs` (metadata only) and the job logs. LoRA code is not covered because the CPU main does not use it.

State when I finished: tag `research-PB-IL3-frozen-2026-12-16` exists, HEAD `c4868ba`, and all 860 of 860 main runs are
finished and analysed (`notes/research/PB_IL3_analysis/main/metrics.json`). This review is therefore partly post hoc.

## Summary verdict: ship with notes (no blocking bug found)

I found no bug that invalidates the scores that exist. The gate logic was applied correctly: the hub's same-information
own-data gate passes 0.88 of model-rounds, below the 0.90 rule, so P1 and P2 are "not interpretable". P3 is blocked by
`no_rehearsal` (0.62) and P4 by `continued_no_rehearsal` (0.37). All four primary contrasts read "not interpretable",
which is the correct outcome under the frozen rules. No path in the code gives a primary contrast a reading when its gate has failed.
The problems below concern provenance, latent hazards and documentation. Several must be stated in the results note
(see the Major section). None of them changes a primary reading.

## Blocking

None.

## Major (state in the results note or fix before the code is reused)

1. **Eight main runs have no recorded commit, and they came from a job script outside the repository.** On ICE, 8 runs
   have `"commit": ""`: `bigger_model` × {same, informed} × {feedback, frozen_policy} × seeds {1, 7}, all from job 7798424.
   Its submit line was `sbatch .../PB_IL3/logs/PB_IL3_shard1_resume.sbatch`, which is not in the repository. Its log header reads
   "DEVIATION no 06:50 cap". The header prints commit 1991c51, but `COMMIT` was evidently not exported into the Python
   process (`run.py:206` reads `os.environ["COMMIT"]`). Nothing in `IL3_analysis.py` checks that runs share one commit or one
   `probe_sha` (`IL3_analysis.py:49-50, 105-112`). Probe sha is uniform (e4fa253e, checked on all 1,720 run directories,
   symlinks included). Action: record the resume script, its exact contents and the removed time cap in
   `deviations.md`. Add a commit and probe-sha uniformity check to `load()`.
2. **Calibration selection had a winner's-curse risk, and it showed up in the main run.** 72 reference cells × 4 seeds × 2 rounds
   were screened, and the rule took the first cell at 8 of 8 passes (`IL3_analysis.py:90-91`). The chosen cell
   (320k / 0.25 / 1000 / 1e-3) had near-threshold worst values: probe ratio 0.130 against a limit of 0.15, own-data AUC 0.922 against 0.90.
   Its neighbours fail (2000 steps: G2 0.75; rate 3e-4: G2 0.62). In the main run, the hub's G1 is 0.88. This is not a code
   bug, and the rule was fixed beforehand. The results note should still say that the calibration pass came from the best of 72 cells on 8 units,
   so a main pass rate below 1 was expected.
3. **The bigger model ran at a setting that was never calibrated.** `IL3_plans.py:52` gives `bigger_model` `{**hub,
   "config": "big"}`, which is n_pre 320,000 and steps_pre 16,000 (all 32 lines of `PB_IL3_main.jsonl` confirm this). The
   calibration tested `big` only at 160,000 / 8,000 (`IL3_plans.py:24-26`), where share 0.1 failed and 0.25 passed. The main
   `bigger_model` arm happened to pass (G1 0.97, G2 0.90), but the setting departs from the calibration and must be named as such.
4. **The analysis never checks completeness.** `Data.seeds`/`diff` (`IL3_analysis.py:114-122`) use whatever seeds are
   present. Nothing asserts 24 seeds for each primary cell or 12 for each gate arm. The sharded path skips the analysis, and the
   merge is a manual symlink step (`PB_IL3_main.sbatch` comments). I checked the outputs: `n_runs` = 860, every primary n = 24,
   and the gate units are 204 for hub and no_rehearsal and 108 or 72 for the others, which matches 12 × (1 + 8 + 8) and similar. So the
   outputs are complete, but only because the runs finished, not because the code guards it. The calibration analysis has
   the same gap: `ok` at `IL3_analysis.py:90` does not require `seeds == 4`, and `PB_IL3_calibration.sbatch:14` runs the
   analysis after `|| echo "INCOMPLETE"`. A partial calibration could therefore have chosen a cell passed by one seed. In this
   calibration all 296 runs finished (`ALL_DONE`, chosen cell seeds 4, units 8), so the gap is latent.
5. **A temporary run directory can be loaded as a run.** `write_run` writes `DONE` inside `key.PID.tmp` before
   `os.rename` (`run.py:208-216`). `load()` accepts any directory under `runs/` that contains `DONE`, including `*.tmp`
   (`IL3_analysis.py:50`). Two cases leave such a directory behind: the job is killed between those two lines, or two jobs race on
   the same key, in which case `rename` onto a non-empty directory fails and the tmp directory remains. In the calibration analysis that adds
   a phantom seed. I checked: there are 0 `*.tmp` directories in `main*/runs` on ICE, so the main is unaffected. Fix: write `DONE` after the
   rename, or skip names ending in `.tmp`.

## Minor

6. The probe KL denominator is taken against the interventional probability. `kl_blind = kl(pi, pi.mean())` at `measure.py:97,106`,
   while the numerator is `kl(po, p)`, and the design (section 6) says "ratio to the model's own logged conditional". For the
   same-information collector `po == pi` (state-independent policy), so the gate is unaffected. For informed, anti and
   privileged cells, `kl_obs / kl_blind` is a mixed ratio and should not be reported as the gate ratio.
7. Where support is exactly zero, `p_obs` falls back to `p_int` (`measure.py:93`, `measure.py:141`, `world.py:463`). This sets the selection error to
   0 there and gives all error to the learner. With eps > 0 this happens only for impossible histories, so the practical effect is
   negligible. It should still be documented.
8. When every paired difference is identical, `se == 0` and `interval()` returns `p = float(m == 0)` (`IL3_analysis.py:61`). A constant nonzero
   difference then gives p = 0 and the reading "prediction holds". This is unlikely with neural noise. `dz` divides by zero in the same case.
9. The plan omits one frozen-data cell named in the design. `no_rehearsal` frozen data covers {same, informed} only (`IL3_plans.py:40`), but design
   section 4 says "frozen-data runs exist for the hub and for no rehearsal", which by the arm table includes anti. This is a small gap between design and plan, and it does not affect any primary test.
10. The anti-informed component also takes from boxes already tried or known locked (`world.py:267-273`, matching
    `prob_given_state`, `world.py:225-226`). It therefore generates settled-failure retries in its data. This is consistent between the
    sampler and the exact reference, but design section 3 does not say it. It matters for reading the settled error in anti cells.
11. The size check runs only when `n_done % 50 == 0` (`run.py:278`), and runs already started are never stopped. At `--stop-at`, a long
    `big` run can be killed by Slurm and its work lost. This cannot corrupt anything (rename is atomic), and the main used about 82 MB per shard. No storage risk.
12. `holm()` with NaN p-values (n < 2) relies on Python's `min(1.0, nan) == 1.0` (`IL3_analysis.py:66-70`). It works by accident.
13. `population.py` computes `continue` arms as `retrain` and skips frozen data. This is documented in the docstring and correct for an
    unlimited learner. `n_x` is a float in population and rounded in `run.py:135`, a difference of under one episode.
14. `IL3_plans.py:74` parses hub values with `isdigit`, so a typo such as `steps_pre=1.6e4` silently becomes a float. The `Cfg` defaults
    (`run.py:43-49`: n_pre 80,000, steps_pre 4,000, share 0.25) differ from the chosen hub, and nothing ties steps_pre to n_pre. I verified the
    frozen plan: all 860 lines carry n_pre 320,000, steps_pre 16,000, steps 1,000, lr 0.001; share is 0.25 (516 lines), 0 (240) or 0.5 (72, all
    `more_rehearsal`); 0.5 is the next grid share at least twice 0.25. The plan is seed-major and has `save_model` on 122 lines (seeds 0 and 1, reference model). So the defaults did no harm, but nothing in the code prevents them from doing so.

## Questions for the owner

- **Gate arm for P4.** `continued_no_rehearsal` starts from the pretrained model, while P4's runs start from the planted
  optimistic model. Is "the same training procedure" (design section 6) meant to ignore the start? The point is moot now, because both gates fail.
- **Hub gate units.** The hub gate pools frozen-data rounds (8 per seed) with frozen-policy and feedback round 0
  (`IL3_analysis.py:133`). Frozen-data rounds re-train on identical data, so the units are not independent and the 90% share is
  effectively weighted toward one dataset per seed. This matches the design text ("every round of the two controls"). Was that intended?
- **Resume script.** Why was the 06:50 cap removed in `PB_IL3_shard1_resume.sbatch`? Did the outage window change, and is that recorded?

## What I checked

- Gate integrity. The calibration analysis prints only gate quantities (verified the ICE `calibration.md`). The primary readings
  require `gate` (`IL3_analysis.py:174-175`). Planted arms are excluded from the gates (`:129`). Later failures are counted and never excluded.
  Holm is taken over all four contrasts.
- Leakage and arm separation. COLL gives lam 0 for same and 0.5 for informed and anti, so the collectors are distinct. The privileged sampler
  (`world.py:260-279`) matches its exact probabilities (`world.py:205-227`). The world, action, rehearsal, play, training and evaluation RNG streams
  do not overlap: [s,100+k,·], [s,200+k], [s,300+k,·], [s,400+k,5], [s,500+k,·], [s,9001], [s,9002]; calibration seeds 900 to 903 and smoke seeds 990 and 991 are disjoint from main seeds 0 to 23.
  The pretrained start is loaded from disk for each run. `new_model(…, 0)` reseeds torch before each copy, and TinyGPT has no dropout.
  The shared `P.trie._memo` is cleared each round before use (`run.py:179,195`), so I found no shared state between arms.
- Pairing. Feedback, frozen-policy and frozen-data runs share worlds per (seed, round) and are identical at round 0. `test_round_loop_controls` asserts this, and the code confirms it (`run.py:150-153,170`).
  After round 0 the actions differ by design. Frozen data reuses round 0's episodes and rehearsal subset, with a new training seed each round.
- Exact references. Support = Σ_c n_c/3 Σ_s P_c(s,h,a|g) (`world.py:382-383`) matches the design. The interventional prior is task-independent under
  LR1 (`house/world.py:36`). The settled kinds and the decomposition identity are tested against the scalar modules.
- Storage: ROOT was 121 MB after calibration, and the main used about 82 MB per shard. The finalize step is atomic.

## What I could not check

- I could not run the unit tests to completion locally. The run of `test_il3.py`, `test_il3_analysis.py` and `test_il3_neural.py` was interrupted after 15 minutes
  (the neural and collect tests are slow on a laptop). I did not read the smoke job's test output on ICE.
- I did not recompute any stored metric from saved items, and I did not re-derive `best_value` or the deployment tree beyond reading them. They have tests.
- `wf/research/il3/lora.py` and its job are out of scope.
- What the tests do not cover: sharding (`shard_lines`), concurrent `write_run`, analysis completeness or commit uniformity, the calibration rule with
  missing seeds, plan parameter consistency (`test_plan_is_complete_and_unique` uses `{"share": 0.25}` only), and the stop and size rules.
  There is a perfect-learner check (`test_decomposition_is_exact_and_exact_learner_has_no_learner_error`), but only on 40 probes
  with an informed collector. No test feeds a perfect learner through the gate functions.
