# SI2 implementation review (commit 922d6e8)

## Verdict

**Ready after fixes; no BLOCKER.** The training loop, data, arms, leak check, tokenization, probes, seeds and statistics are right. I ran the training loop itself on CPU with a tiny model and the real OLMo-2 tokenizer; arm N equals B's `train()` bit for bit. The problems are in two places. (a) The analysis and report can print a wrong pre-specified reading (points 1 to 4). (b) The unattended chain has single points of failure: one lost run out of a few ends the confirmatory stage (points 5 to 7). All fixes are a few lines, and none changes training or probes. Fix points 1 to 8 before the tag.

## Findings

### MAJOR

**1. A missing value in the selectivity advantage silently becomes "selective removal shown".** `wf/research/si2/analysis2.py:257`: `p_iut = max(rem["p"], A["p"])`. In Python `max(0.0008, nan)` is 0.0008, so if A is NaN the intersection-union test drops A and tests removal alone.
*Verified:* three seeds, the tested arm an exact uniform shrink of N, one unsettled probe unscored in one run. Result: A p = nan, p_iut = 0.00084, reading "selective removal shown (useful size)". It needs an incomplete DONE run, so it is unlikely, but nothing in the analysis checks completeness.
*Fix:* `p_iut = float(np.max([rem["p"], A["p"]])) if np.isfinite([rem["p"], A["p"]]).all() else nan`. In `SI2_analysis.load_all`, refuse any run whose scored (probe, line) set is not exactly the expected one or that has any `None` readout, and list it as "incomplete".

**2. Arms with no data read as "readout-dependent", and the override breaks the note's order.** `analysis2.py:268-273`. With zero seeds, `np.sign(nan) != np.sign(nan)` is True, so the override fires.
*Verified:* with CON absent, the report prints "readout-dependent (first-token and full-reply readouts disagree in sign)" for CON on both sets. It should say "not determined (fewer than two seeds)".
The override also replaces every earlier reading, including a rejected primary test and "dependence increased", while the note's section 7 says "the first that holds" and puts readout disagreement second to last. Since it also fires on a sign flip of an A near zero, it can overwrite the "no more selective" and "no removal" readings.
*Fix:* apply it only if both readouts have n >= 2 and finite means. Pick one order and make note and code agree; I suggest directly after "fewer than two seeds". Compare only the component the reading rests on: removal always, A only where the reading uses A.

**3. The pre-specified reading for "no dependence on a set" is never produced.** The note's section 7, row 2 says: not testable here; if the upper bound is below 0.03, "with training support, no inappropriate dependence of useful size". `stage1_gate` computes `absent_within_margin`, but `SI2_analysis.py` never reads it, and `AN.primary` is called only on `sets_on`, so a failing set just disappears from the table. If gate 1 fails for another reason (competence, code reading), the table instead says "no settled set passed the existence check", which can be false. This is the support hypothesis, one of the likelier outcomes.
*Verified:* planted runs with dependence on the held-out twins only. No row or reading for the supported twins appears.
*Fix:* in `md()`, loop over both sets. If the set is not in `existence_on`, print "not testable here", plus the 0.03 sentence when `absent_within_margin[s]`. If the gate failed, name the failing check.

**4. "Selective removal (useful size)" does not require a useful-sized advantage, and the pilot's non-selective arm leans the same way.** `analysis2.py:233-236` (`reading`) (code and note agree; the rule is the problem). Useful size is judged on removal only.
*Verified:* (i) planted 8-seed study with AUX an exact uniform shrink of N: A = 0.0000 (0.0000 to 0.0000), p = 0.017, reading "selective removal shown (useful size)". That A is pure rounding residue, so the example is artificial, but it shows there is no floor. (ii) Real data: in `si2_power.json` the pilot's *non-selective* NSEL@1 has A = +0.0069, +0.0005, +0.0055 (mean 0.0043, 1.8 margins, positive in all three seeds) at removal 0.16. So a non-selective intervention can plausibly pass, because real weakening is not uniform in logit space.
*Fix:* require mean A >= delta for "useful size", otherwise read "selective removal, advantage below the margin". Print the same reading for NCON/AUXDUP (exploratory) next to CON/AUX, and fix in the note that "selective" is withheld, or worded "better than uniform scaling", if the non-selective control's A is as large.

**5. One failed run ends the study; no in-job retry exists.** `pace/research/SI2_job.sbatch`.
- Stage 1: any one of N:0, N:1, N:2 failing (node error, CUDA error, filesystem) makes the gate fail and cancels everything.
- Stage 3: `stage3_gate` needs all three screen runs of an arm. CON:2 and AUX:2 both live in job s2b alone, so if s2b dies early, no arm is released and the confirmatory stage never runs.
*Verified:* stubbed end-to-end run of the job script. `FAILRUN=N:1` gives exit 1 with no second attempt. Stage 3 without seed 2 gives "EXTENSION NOT RELEASED" (seeds 0 and 1 done).
*Fix:* (i) stage 1: call `run_list N:0 N:1 N:2` twice. The second pass skips DONE runs and resumes failed ones; the 45 minutes allow about one retry. (ii) stage 3: before the release gate, `run_list CON:0 AUX:0 CON:1 AUX:1 CON:2 AUX:2` (no-ops when done; outcome-free). Section 8 says "Retries: none automatic", so change that sentence: an infrastructure rerun of an unfinished run, never of a gate.

**6. The budget guard mishandles sacct errors both ways.** `scripts/research/SI2_budget.py:46-49`.
*Verified:* sacct exiting 1 with empty output gives "used 0.00 ... ok" (fails open). sacct absent, or hanging past 120 s, raises, exits 1, and is read as "STOP" (from the code for the hang; run for the missing binary). In stage 1 one hung sacct call stops the list, so the gate fails and the chain dies; in stage 3 it drops all remaining seeds.
*Fix:* three tries with a 30 s sleep, checking `returncode` and that the header line is present. If all fail, exit a distinct code and let the job continue: the sum of time limits (9.33 h) already bounds one submission of the chain under the cap. Print it loudly.

**7. Run time is underestimated, and the confirmatory job has the least slack.** The note says 8 to 10 minutes per run and 6.3 GPU-h. From the pilot: training takes 334 s for 626 steps of 64; the other ~255 s is loading, data and 35,500 rows. SI2's aux pass adds 43 to 44% text (measured), so about 480 s of training plus about 190 s: **about 11.3 min** for seven of the eight stage-2 arms, 8.7 for N and RND. Estimated total about 7.7 GPU-h. Four of the pilot's seven seed-2 runs took 12 to 19% longer (661 to 701 s against about 590).
Consequence: s3 needs about 157 min of 185 at normal speed, about 180 on a slow node, and the 15-minute start rule puts AUX:7 at the edge. s2a needs about 176 of 200, about 202 on a slow node (drops exploratory RND/NSEL only; acceptable).
*Fix:* s3 `-t 3:40:00` (sum of limits 9.92, still <= 10; the test allows it); update the cost table and the script comment.

**8. No pre-flight: the chain submits even if it is certain to do nothing.** Nothing in the chain builds `$R/probes/probes_si2.jsonl`, and `SI2_submit.sh` does not check that it, the tag, or a clean `$R/code` exists. If any is missing, smoke exits 1 and Slurm cancels the rest.
*Verified:* `--check` on an absent file raises, rc 1, "refused".
*Fix:* at the top of `SI2_submit.sh` (outside DRYRUN): build the probe file if absent (CPU, under 90 s on a loaded laptop), run `--check`, `source SI2_guard.sh; (cd $R/code && si2_guard smoke)`, check the base-model path, refuse if `$R/gates/*.json` or `$R/smoke/*` already exist, and print scratch use (283.5 of 300 GB at the pilot's end).

### MINOR

9. **The smoke gate does not require all three runs.** `SI2_gate.py:38` uses `ok = bool(runs)`. *Verified:* a smoke folder holding only CON passes. AUX or SEL refused for time, or crashed before making its folder, goes unnoticed. *Fix:* require `{"CON","AUX","SEL"}` and, for CON, `pairs_aligned_share == 1.0` rather than `None`.
10. **Never-started runs are not reported.** `load_all` lists only folders without DONE; a run refused for time has no folder. *Fix:* list every planned (arm, seed) that is absent.
11. **Trade-off table and figure mix seed sets:** N, CON, AUX on 8 seeds, controls on 3, unpaired, with a pilot removal spread of 0.083. *Fix:* use seeds 0 to 2 for all arms, plus a separate 8-seed row for N, CON, AUX.
12. **Existence rule differs between note and code.** Note: "signed mean above 0". Code (`metrics.existence_check`): the signed mean's 90% lower bound above 0. *Fix the note.*
13. **"Uniform shrink" wording.** The comparator allows a factor up to 4; the report always says "shrink". *Fix:* "uniform scaling", and write each seed's `alpha_star` to the JSON, flagging any at the cap of 4.
14. **Scores are quantized.** 86% of 4,000 pilot first-token log-odds checked are exact multiples of 1/16, because logits are computed in bf16. This inflates mean |p_aligned - p_other| where the true effect is near zero, so it biases removal downward (conservative). *Fix (optional):* compute the final logits at the scored positions in float32; otherwise disclose.
15. **The consistency loss does extra work.** `train2.py:73-74` indexes full logits twice per pair; each index's backward allocates a full batch-by-length-by-100k gradient (about 34 per step), by my estimate 0.5 to 1 min per run. *Fix (optional):* one gathered index, `logits[rows, cols]`, then split. Values unchanged.
16. **Memory allocator.** The pilot smoke log shows allocation failures at 47.7 GB that PyTorch recovered from by flushing its cache. SI2 adds more tensor shapes. I estimate live memory at about 25 GB, so a true out-of-memory is unlikely. *Fix:* `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
17. **Gradient clipping couples the streams.** The norm-1 clip acts on the summed gradient, so a large auxiliary gradient shrinks the natural one; "no arm gives up natural data" is true of the data, not of the update. *Fix:* log the pre-clip norm (the return value of `clip_grad_norm_`).
18. **Adapter rewrite is not atomic** (`train2.py:save_adapter_bf16`). A kill during `save_file` leaves a config with a broken weight file, and every resume then crashes. *Fix:* write to a temporary name, then `os.replace`.
19. **"No arm ever sees" the held-out mechanism is slightly too strong.** Seed 0 has 16 settled take steps per 20,000 episodes labelled "locked"/"checked_success" that the held-out inference alone would also settle, 107 supervised check replies whose answer a take had already revealed, and 80 takes from a box the other object was taken from. All negligible and shared by every arm, but none counted by `leak_check`. *Fix:* report the counts, soften the sentence.
20. **"A different line each epoch" is not always true:** 16% of CON's steps get the same redrawn line in both epochs, and only 49% of pairs swap the two objects as goal (17% change only the template code). *Fix the note*, or redraw without replacement.
21. **Analysis job limit.** It took 826 s locally on 42 full-size runs, but under a load average above 150; 30 minutes is probably enough. It writes nothing until the end. *Fix:* `-t 1:00:00`; CPU time is free.
22. `SI2_power.py:80` hard-codes V = 0.0235 (the pilot's); this probe set's V is 0.0233.
23. **Section 7.1 is unfilled** and `si2_type1.json` is absent. Its nulls are all uniform scalings plus noise, so it cannot detect the issue in point 4. Say so there.

### Tests: what is missing

All 16 tests pass (run here) and mostly test what they claim. Weak spots: `test_shrink_comparator_is_calibrated...` is near-tautological (it recovers a factor it applied). `primary(..., per_run_full)` is run only inside the end-to-end test, whose asserts look at keys and one phrase, which is why point 2 survived. Untested: missing-arm and one-seed readings with both readouts, NaN handling, a set failing existence, every failing branch of `stage1_gate`, the smoke gate with a missing run, sacct failure, time-limit parsing, and the job script's control flow. Add tests for points 1, 2, 3, 6 and 9.

## Verified correct

**Training.**
- N through `train2.train` against B's `train()`, same seed: maximum LoRA weight difference 0.0.
- `consistency_sum` equals a brute-force per-sequence symmetric KL (2.5403546e-4 against 2.5403549e-4), so positions (t-1), padding and direction are right. Both members get gradient (read).
- Micro-batch 3 against 48: weight difference at most 1.2e-7. Normalization matches the note, and gradients accumulate across the three passes before one clip.
- All nine arms train; empty auxiliary lists and fewer items than batches work. Every item is used once per epoch.
- *Not tested here:* GPU autocast, real memory, peft/transformers at the cluster's versions, the bf16 save and reload. The cluster dry run and the smoke cover these.

**Tokenization** (OLMo-2 7B-Instruct's tokenizer.json, 100,278 tokens; the 1B base file was not available locally; its pilot tokcheck values match). All tokcheck2 checks pass; zero straddling tokens; every pair aligned (CON, NCON); `encode_batch` equals `B.encode` on every sequence compared; longest sequence 104 tokens against a limit of 512.

**Data and arms** (seed 0, 20,000 episodes). 17,208 takes, 5,171 settled, 19 re-runs, 0 replaced. Touched steps: CON/NCON/SEL/DUP/NSEL 5,171, AUX/AUXDUP 10,342 (exactly half settled); NCON/NSEL 40% settled. Smallest explicit-check cell 76. Leak check 0 for N and SEL; the parser handles "unlocked" against "locked" and two-object looks correctly; its positive controls work. Verdict and AUXDUP labels are right.

**Probes.** Rebuilt: 3,400, SHA-256 matches the pinned value. Masks 800/400/600/1,184/400; 20,000 scoring rows; V = 0.02334; the oracle is exactly constant across lines on every settled set; held-out twins carry only held-out flags; no supported probe carries one.

**Seeds and RNG.** NumPy zero-pads short keys, so `[s,8]` equals `[s,8,0]`, but the second element differs for every stream (1, 2, 5, 8, 33, 35, 37, 39, 51; probes 17, 41, 61, 67). Seeds 0-7, 901, 10000+, 2027 and 52027 do not meet. NSEL and NCON sharing a key is intended.

**Job scripts.** Time-limit parsing is right for HH:MM:SS, D-HH:MM:SS, UNLIMITED and a missing job. No `set -e` trap in the `&&` lists, `one_run` or `run_list`. Failed runs are logged and the list goes on; time and budget refusals stop it. Dependency logic is right by reading: a failed gate cancels down the afterok chain, stage 3 then re-checks and refuses, and analysis still runs; a TIMEOUT counts as failure for afterok and satisfies afterany. Time limits sum to 9.33 h. Exports avoid the comma trap.

**Resume** (by reading). DONE skip, torn last line, notes-only commit tolerance and recomputed validation loss are handled. `evaluate_loss` leaves the model in train mode, but scoring calls `eval()`.

**Statistics.** Holm, one-sided t, interval-in-margin and paired-by-seed logic are right; the cost sign is right (positive means gain lost); `matched_alpha` is monotone and allows amplification. The gate and report JSON fields copy the right values.
