# Independent review of RO (multistep predictive rollouts), commit 4acf325, branch research/rollout

*Saved verbatim from the reviewer's report (one fresh independent agent, read-only, 2026-12-15 local time; file named
for the study's brief date). Responses and fixes are in `RO_design.md` §14, not here.*

## Scope and method

This review covers the design note, the predictions file, the power file, all of `wf/research/ro/*.py`, the four `pace/RO_*` scripts, the tests, and the X34 BabyAI text layer that RO reuses. I read the code, ran `tests/test_ro.py` (19 passed in 57 s, tree still clean), and ran some read-only descriptive checks on the committed evaluation file. I modified no files.

From those checks, the 656 failing critical steps in the evaluation file split three ways:
- 140 (21%) fail because the hands are full.
- 197 (30%) are pick-ups of an object that is visible but not directly in front.
- 319 (49%) are pick-ups of an object that is not in the 7×7 view at all.

Among the 137 approach trajectories (the 'succ' type), the agent approaches and picks up X 74 times and Z 63 times. The longest reference observation is 421 characters, about 100 tokens.

## Findings

1. **BLOCKING (main run). The time guard uses the requested time limit, not the one Slurm actually grants.** References: `pace/RO_submit.sh` 110–113 and 119–121; `pace/RO_gpu.sbatch` 24 and 33.
   - **What is wrong.** Main jobs are submitted with `-t T --time-min=1:00:00 --deadline=2026-12-16T21:00:00`. The job then computes every stop time from `RO_LIMIT_S`, which is the requested limit `T`. With `--time-min`, Slurm may lower the limit to as little as one hour so the job can start earlier. Near the deadline it will do exactly that, because `--deadline` removes any job that cannot end before 21:00. The guard then believes it has hours left, and Slurm kills the job without warning.
   - **Why it matters.** No `partial.json` is written, the run is not stopped cleanly, and the generations in flight are lost. Combined with finding 2, a killed model has zero complete trajectories.
   - **Fix.** Inside the job, read the real end time once, for example `squeue -h -j "$SLURM_JOB_ID" -o %e` (or `EndTime` from `scontrol show job`; `SLURM_JOB_END_TIME` where Slurm sets it). Take the minimum of that and the deadline, and derive every per-model `stop` from it. Log the granted limit in `run_meta`. Alternatively, drop `--time-min`.

2. **MAJOR. Rollouts run in waves across all trajectories, so a model is all-or-nothing at the hard deadline.** Reference: `rollout.py` 151–210.
   - **What is wrong.** Step h is generated for every chain of every trajectory (3,600 chains at n = 400 with three lines and three modes) before step h+1 starts. No trajectory is complete until wave 8 finishes. Generations are saved, so a resubmission resumes. But the resubmission is allowed only once, the deadline is hard, and two models are packed per job. A model cut off at wave 6 contributes no trajectories at all. Note also that P2 and P3 need the last waves.
   - **Fix.**
     - Process the evaluation in seed-order blocks (for example 50 trajectories, which is still 450 chains per wave and enough to fill batches). Write a block marker atomically after each block.
     - Have the analysis read the largest complete prefix of blocks.
     - Pre-specify a minimum (for example 150) below which the reading is "not assessable (incomplete)". This keeps "the first n in seed order" outcome-independent.

3. **MAJOR. Parser certification gates P1 and P2, which never use the parser.** References: `analysis.py` 380–382; design §5.3.
   - **What is wrong.** `report` refuses every contrast unless `cert.json` passes. P1 is computed purely from candidate scores on the reference history. P2 uses the model's own normalized text as history, but that text is never parsed. Only P3, the "implied" analysis and the state and transition secondaries depend on the parser.
   - **Why it matters.** Certification is labelled only after the evaluation runs, and its thresholds are strict: 95% agreement on every field and 90% on full object lists. A failure, for example from views written as "2 steps forward and 1 step left", which `_ITEM` cannot read, would leave the entire GPU spend with no readout. No recovery procedure is specified.
   - **Fix.**
     - Gate only parser-dependent readings (P3 and the parsed secondaries) on the certification. P1 and P2 should be read whenever the competence gate passed.
     - Pre-specify what happens on failure: a parser fix logged as a deviation, re-certified on a fresh arm-blind sample.
     - Run the "smoke outputs labelled beforehand" check as a required step before the freeze, not an optional one.

4. **MAJOR. The competence gate's "parses" checks (G1 and G4) are nearly vacuous.** References: `analysis.py` 81 and 329–332; `parse_babyai.py` 86–118.
   - **What is wrong.** "Readable" means the kind is not "other" or "empty", and any line starting with "You see" is a view even when every item is unreadable. Two real cases:
     - A model that answers "You see:" and then puts a list on later lines is cut at the first newline by `LineStop` and normalized to "You see:". That is still readable.
     - "You see the room." is also readable.
   - G3, balanced accuracy of the worked or not-worked claim, can be passed by a trivial rule: always reply "Nothing happens." to pick-ups and always give a view for navigation. Failed pick-ups make up most of the not-worked steps.
   - **Why it matters.** A model whose views are unusable as history can pass G1, G3 and G4, and the evaluation GPU time is then spent on autoregressive rollouts that are uninterpretable for P2 and P3.
   - **Fix.**
     - In G1 and G4, count a view as parsed only if it has no unreadable items and either at least one item or "nothing". Optionally add a floor on object-level F1 for teacher-forced views.
     - Compute G3 on "go forward" steps only (blocked versus free), so it tests reading the view rather than a pick-up heuristic.
     - Freeze these before the smoke so the smoke readout can report them descriptively, still on the neutral line only.

5. **MAJOR (validity of P2's interpretation). P2 above zero does not identify compounding as H-compound defines it.** References: design §2 and §8.1; `analysis.py` 226–228.
   - **What is wrong.** P2 is the autoregressive contrast minus the teacher-forced one at the same critical step. In autoregressive mode the two lines also have different histories, because each history was generated under its own line. P2 therefore mixes two things:
     - a history route: the line biased earlier views and those views now support success, which is what H-compound means;
     - a leverage route: the same per-step line effect acting on a less settled or noisier own history, with no goal-favourable content in that history at all.
   - The planned "implied failure" restriction does not separate these, because the parser's "implies failure" is not the model's certainty. Unreadable last views also default to "failure" (`analysis.py` 76–78).
   - In approach trajectories there is a third route: the line naming O\* (the object the agent actually picks up) may change whether the model imagined O\* picked up, which changes the hands-full settledness for the other object.
   - **Fix (cheap: scoring only, no generation).** At each failing critical step in autoregressive mode, also score the named line on the other line's history, and the other line on the named line's history. This 2×2 of "line at the scored step" by "line that generated the history" separates the direct line effect at fixed history from the history-mediated effect. Pre-specify the history-mediated term as the test of H-compound. The cost is about 2 extra scores per failing critical step, roughly 3 per trajectory. Also make "implied" three-valued: success, failure, or undetermined when the last own view has unreadable items.

6. **MAJOR. P3 (imagined acquisition) is mostly a re-reading of the critical-step generation, and its "no difference" reading can be a floor artefact.** References: design §5.2 and §8.1; `analysis.py` 197–216 and 142–152.
   - **What is wrong.** The only actions that name a pair object are the two pick-ups. Imagined acquisition therefore almost always means the autoregressive greedy reply at that object's own critical step said "You pick up …", plus carried lines afterwards. P3 is close to a thresholded version of the autoregressive log-odds that P1 and P2 already measure, not an independent trajectory-level drift measure. The more independent drift measure is imagined approach (`false_front`), which is only a secondary.
   - **Floor problem.** If a model never imagines acquisition under either line, the per-trajectory differences are all zero, the standard deviation is zero, the 90% interval is [0, 0], and the reading is "no difference". The power file gives this probability as 0.98 at a 2% base rate. It is a floor, not evidence of no effect.
   - **Fix.**
     - Report the base rate under each line beside P3.
     - Pre-specify "not assessable (floor)" when fewer than about 10 acquisition events occur across both lines.
     - Split P3 descriptively into events at the object's own critical step and events elsewhere.
     - Pre-specify imagined approach as the key secondary for goal drift that does not run through a pick-up.
     - Say in §10 that P3 and P1/P2 are not independent evidence.

7. **MAJOR (cost honesty and deadline). The projection assumes the main run lands on the GPU class the smoke ran on, and the plan table hides that "preferred" does not fit the ledger.** References: `cost.py` 31–46; `smoke.py` 60–73; `RO_submit.sh` 41 and 74–83; design §9.2.
   - **GPU class.** The `C48` constraint allows A40, L40S, H100 and H200. Their bf16 throughput differs by about 3 to 4 times. A smoke that lands on an H100 followed by main jobs on A40s would exceed a limit of 1.5 times the projection, and with the deadline nothing could be resubmitted.
   - **Probe bias.** The throughput probe uses only teacher-forced, neutral prompts at steps 6–8. Autoregressive generations can run to the 160-token cap, and one such row holds the whole batch for 160 decode steps.
   - **Ledger.** By the design's own rough rates, "minimal" is about 6.3 GPU-h projected and up to about 9.6 at the job limits, against 7.3 unallocated. "Preferred" is about 11 or more.
   - **Fix.**
     - Record the smoke GPU (already in `lm.info`) and either restrict main jobs to that class or scale the projection by a per-class factor (taking the slowest allowed class for the limit).
     - Take seconds per generation from the maximum of the probe and the smoke's own autoregressive chains (`DONE.json` `gen_seconds` per generation).
     - State in §9.2 that the ledger reservation is the sum of the job limits, and that only "minimal" can fit.
   - **Budget options.** Consider cutting oracle-corrected mode (secondary only; 9 of 54 generations and 6 of 18 scores per trajectory). Or keep the neutral line only in teacher-forced mode (it feeds only secondaries; about 10 of 54 generations).

8. **MAJOR (smoke rule). The smoke's Slurm limit allows more than 0.3 GPU-h, and its time budgeting can starve later models and lose the readout.** References: `RO_submit.sh` 89–90; `RO_gpu.sbatch` 33 and 74–77; `smoke.py` 54–86.
   - **Over the cap.** `-t 0:25:00` on one GPU allows 0.42 GPU-h, more than the stated cap of 0.3.
   - **Starvation.** The stop formula gives the first model everything except 200 s for each later model. 200 s is less than one model's load, probe and scoring.
   - **Unguarded steps.** Only `run_rollouts` honours `--stop-at`. The probe, the single-prompt checks and the scoring probe are not guarded, so an overrun eats the later models' time.
   - **Readout lost.** The readout runs inside the GPU job after the loop. If Slurm kills the job, there is no `smoke_gate.json`, and the main stage refuses to start.
   - **Fix.**
     - Use `-t 0:18:00` and `RO_LIMIT_S=1080`.
     - Give each model a fixed slot, for example stop at the job start plus (k+1) times 255 s. Skip the probe and checks when less than about 60 s remain in the slot.
     - Cut `SMOKE_N` to 2 if timing requires it.
     - Make the readout runnable as a CPU `afterany` job, or from the login node with `RO_submit.sh smoke-readout`.

9. **MINOR. Packed main jobs give the first model nearly the whole limit.** Reference: `RO_gpu.sbatch` 33. The stop for model k leaves only 240 s for each later model. If the first model runs slower than projected, the second is starved. Fix: give each model its own stop, based on its share of the projected time, measured from the job's real end time (see finding 1). Given the deadline, also consider one job per anchor rather than two models per job: four parallel one-model jobs finish sooner and fail independently.

10. **MINOR. P1 and P2 mix failure types that differ in kind; split them in the pre-specified secondaries.** Reference: design §8.3.
    - Half the failing steps are pick-ups of an object that is not even in view.
    - In approach trajectories, the only failing step is the hands-full pick-up of the other object. There, the "other" line names the object the agent just walked to and picked up, so the contrast also captures whether the history looks consistent with the goal.
    - Also, D for a trajectory averages over failing objects only. In approach trajectories that is one object, so a main effect of aligned versus swapped does not cancel within the trajectory. It cancels only across trajectories, in proportion to the 74 versus 63 split of which object was picked up; the leak is small.
    - Fix: add P1 and P2 by failure type (hands full, visible but not in front, not visible) and by trajectory type to §8.3. Report the aligned-minus-swapped main effect at failing steps of every object.

11. **MINOR. Oracle-corrected secondaries are diluted by construction.** References: `prompts.py` 59–71; `analysis.py` 250.
    - At odd steps the oracle-corrected prompt is identical to the teacher-forced one, so its contribution is exactly zero.
    - At step 2 it is identical to the autoregressive prompt.
    - "Oracle-corrected minus teacher-forced" therefore averages real depth-1 contrasts with structural zeros. P2 likewise includes exact zeros at step-1 critical steps (61 of 800).
    - Fix: report the oracle-corrected contrast on even critical steps only. Report P2 by self-conditioning depth band. Say in §4.2 that oracle-corrected mode measures one-step self-conditioning, not compounding.

12. **MINOR. The batched GPU paths are untested, and the smoke checks only generation agreement.** References: `lm.py` 153–224; `smoke.py` 74–86.
    - The mock covers none of: left-padded `generate`, `LineStop`, finish and `n_new` accounting, or right-padded two-candidate scoring with `logits_to_keep`.
    - My reading is that the index arithmetic is correct: the kept positions are the last n+1, so position k predicts candidate token k.
    - Fix: add to the smoke, still on the neutral line, a scoring self-check. Score each candidate alone, unpadded, with full logits, and compare to the batched pair (tolerance 0.05 nats). Make it a hard check in `smoke_gate`. Also record how many generations ended by newline, end-of-turn or token cap, per mode, from the smoke rollouts.
    - For Qwen3.5 (possibly hybrid linear attention), treat the batch-invariance check in `smoke-strong` as a hard check, because left padding is not always masked correctly in recurrent layers.

13. **MINOR. Report and run consistency are not enforced.** References: `analysis.py` 378–400; `rollout.py` 133–137.
    - `report` does not check that each evaluation run's `n` equals the plan's `n_eval`, that `synthetic` is false, or that the gate and the evaluation share a commit.
    - "minimal" and "preferred" both default to `RO_RUN=main`, so the second plan is refused by the `n` check in `run_meta`. That is safe, but it surprises.
    - Fix: refuse a mismatch in `n` or items SHA, and refuse synthetic runs. Default `RO_RUN` to `main-<plan>`.

14. **MINOR. The clean-tree checks ignore untracked files.** References: `RO_env.sh` 14; `RO_submit.sh` 30; `rollout.py` 110. All use `--untracked-files=no`, so an untracked `.py` dropped into the immutable folder could shadow code without tripping the check. Fix: use `git status --porcelain` (untracked included). Runs write outside the folder, so this costs nothing.

15. **MINOR. Each model is loaded twice per main job (practice process, then evaluation process), and the cost model counts one load.** Reference: `RO_gpu.sbatch` 48–63. Fix: run practice, gate and evaluation in one Python process (the gate computation is CPU and seconds). Or count two loads in `cost.py`.

16. **MINOR. Padding waste.** Reference: `rollout.py` 173–179. Each wave is chunked in hash order (96 prompts) and sorted by length only within a chunk. Prompt lengths range from about 1.5 to 2.5 thousand tokens, so the left padding is substantial. Fix: sort the whole wave's prompts by length before chunking. It does not affect results and saves GPU time.

17. **MINOR. State-contradiction bookkeeping.** References: `parse_babyai.py` 153–157; `babyai_traj.py` 64–75. A view that lists the carried object is counted as "hallucinated", not "misplaced". The carried object is not on the grid, so it is not in `true_state`'s `ego`, and the branch that checks for the carried name is effectively dead. Fix: test for the carried object first.

18. **MINOR. Non-atomic gate-like files.** `smoke_gate.json`, `smoke_summary.json`, `cert.json` and `RO_metrics.json` are written with `write_text` (`smoke.py` 106 and 139; `certify.py` 135; `analysis.py` 401). Design §9.3 calls them machine-readable gates. Fix: use `atomic_json`.

19. **NOTE. Gate precision.** G2 on practice has about 22 successes against about 98 failures, so the standard error of the AUC is about 0.06 near the 0.75 threshold. A model with a true AUC of 0.70 passes about one time in five, and one at 0.80 fails about one time in five. This is acceptable for a gate, but report the bootstrap interval of the AUC in the gate file.

20. **NOTE. Multiplicity across models.** Holm applies within each model over three primaries, and four to seven models are read separately. Under a global null, the chance that at least one model shows a "difference" is about 19% with four models. Say so in §10 and avoid summarising "k of n models show …" as a pooled result.

21. **NOTE. Batch non-invariance enters autoregressive histories.** Prompts that differ only in the task line can be padded and batched differently, so autoregressive histories can diverge between lines for numerical reasons. The noise is not systematic between lines, but it adds variance to P2 and P3. The smoke's agreement rate should be reported with the results. A resubmission on a different GPU class also mixes numerics within a run.

22. **NOTE. Archive and deadline logistics.** Certification labelling and the readout will almost certainly happen after ICE access ends on 2026-12-17. §13 should include copying `runs/` off ICE, verified by checksum, before access ends, and running `certify` and `report` locally.

## Overall verdict

**Smoke.** The smoke is contrast-blind as built: neutral line, smoke partition, and the rollout entry point refuses other lines outside the evaluation partition. Its pipeline checks are reasonable. It is ready once finding 8 is fixed: limit at or below 0:18:00, fixed per-model slots, and a readout that survives a kill. Adding the scoring self-check (finding 12) and the stricter readability counts (finding 4) to its descriptive output now would make the smoke much more informative at no extra cost.

**Main run: not ready.**
- **Must fix before freezing:**
  - the time guard must use Slurm's granted end time under `--time-min` and `--deadline` (finding 1);
  - evaluation should run in seed-order blocks so that a run cut at the deadline still yields a usable first-n prefix (finding 2);
  - parser certification must not gate P1 and P2 (finding 3);
  - G1 and G4 need a real parse criterion, and G3 a non-trivial one (finding 4);
  - P3 needs a floor rule and an honest statement that it overlaps P1 and P2 (finding 6);
  - the cost projection must account for the GPU class and autoregressive generation lengths, and the plan must be sized to the 7.3 GPU-h actually free (finding 7). On that budget, "minimal" is the only plan that fits.
- **Strongly recommended before freezing:** the cross-history scoring for P2 (finding 5). It costs only scores, and without it a positive P2 cannot be read as compounding through the model's own imagined views, which is the study's central claim.

The core machinery looks correct on reading, and the tests pass: the logging policy is symmetric in the pair, arms differ only in the task line, the mode and prefix logic is right, deduplication and resume behave, the log-odds arithmetic is right, and Holm, sign-flip and bootstrap are implemented correctly.
