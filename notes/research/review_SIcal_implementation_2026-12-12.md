# SIcal implementation review (branch research/SIcal at 3dbf839)

Independent reviewer (fresh agent, briefed with the design note and the code paths, not with the author's
conclusions). Saved verbatim. Responses: `SIcal_design.md`, section 12.

---

## Overall verdict: **fix first** (only minor fixes needed; no blocker or major bug found)

I found no bug that would make SIcal's primary verdict wrong, or that would break the claimed equivalence with SI2. Both central claims hold on reading:

- **Training path.** SIcal's training for R0 matches SI2's natural arm step for step.
- **Scorer.** The one-pass first-token scorer returns the same values as SI2's two-pass scorer by construction.

Several robustness and reporting gaps are cheap to fix before the freeze tag. Items 1, 2, 3 and 7 are the ones worth doing.

### What I checked and confirmed

- **CPU tests:** 22 pass. The task said 21; the count is 22 because the parametrised verdict test expands into 10 cases.
- **Frozen code untouched:** `git diff 1fe47e5 3dbf839` touches only SIcal files. Nothing under `wf/research/si*`, `wf/research/house` or `scripts/research/SI2_*`/`SI_*` changed.
- **Probe hashes reproduce.** I rebuilt F1 and F2 from scratch (seeds 3101 and 3102, written with SI's writer). Both SHA-256 and both coarse digests equal `probes_sical.expected.json`. `build_fresh(2027)` also gives exactly the expected S hash, 0752b5c4…, which is consistent with S being SI2's non-twin supported probes.
- **SI2's competence rule gives the same numbers on SIcal's files.**
  - I ran `analysis2.masks` on SI2's full supported set (2,600 probes). It gives 1,800 non-twin supported probes, 600 repeated-location failures and 1,200 unsettled probes.
  - The twins are all lock-family probes, so they enter neither the AUC nor the KL part.
  - So `competence_full` on a twin-dropped file is exactly SI2's `competence` on the full file. The AUC term also matches exactly, because a mean of booleans is computed exactly in float64.
- **Training path vs `run2.main --arm N`:**
  - The data build is the same, with the same validation seed (10,000 + seed).
  - The leak refusal, `encode_data` with its self-check, `encode_batch` for validation, `T.train`, the bf16 save and the validation loss are all the same calls.
  - `train2.train` reads only `args.seed`, `lora_r`, `lr`, `bs` and `epochs`, and the SimpleNamespace supplies all five.
  - Dropping `divergence_pairs` and `pair_divergence` cannot change training. They use their own numpy generators, and `train` calls `torch.manual_seed(seed)` itself.
  - For arm N the auxiliary stream is `[[],[]]`.
  - RT's first 20,000 episodes are R0's own: the episode generator and the name draws both take episodes in order from one random stream.
- **Scorer equivalence by construction:**
  - The context is `ids[:first]` from the joint tokenisation of prefix + reply, exactly as SI2 does it.
  - Padding is on the right with an attention mask, and the logit is read at `len-1 = first-1`.
  - log_softmax runs in float32 over the full vocabulary.
  - A token that straddles the prefix/reply boundary makes the two contexts differ, so each reply gets its own forward pass.
  - SI2's convention is kept: L_first is None when both replies start with the same token.
  - Batch memory: 64 contexts × about 150 tokens × 100,352 vocabulary × 4 bytes is about 4 GB of logits. That is no worse than SI2's batch of 64 full sequences.
- **The equivalence monkeypatch works.**
  - `data2.scoring_jobs` looks up `SCORE_LINES[rec["set"]]` at call time, so the patched `"sical_equiv": ("ne_U",)` takes effect, and it is removed afterwards.
  - `probe_prompt` does not read `set`.
  - `equiv_si2.jsonl` is deleted before re-scoring, so SI2's append-and-skip-done-rows logic cannot skip rows on a resume.
- **Firewall:** the only score rows written to disk are neutral-U rows: `scores_neU.jsonl`, plus `equiv_si2.jsonl`, which also holds neutral-U rows only.
- **Operating characteristics:** `SIcal_oc.py` reproduces the design's table in §5.2 exactly.
- **HISTORICAL AUCs:** all 12 match `SI2_results.md` and `si2c_analysis/SI2c_metrics.json`.
- **Bash scripts:**
  - The time-limit parser handles `HH:MM:SS` and `D-HH:MM:SS`.
  - `run_list` captures the return code safely under `set -e`.
  - The run lists are checked against `recipes.ORDER`.
  - Environment variables are passed as `VAR=… sbatch --export=ALL`; no comma form is used.
  - The report job depends on both workers with `afterany`.
  - The deadlines mean neither worker can start after noon on 16 December.
  - The worst case without a resubmission is 108 + 70 = 178 minutes, which is 2.97 GPU-hours.
  - The budget guard's prefix override works, because `gpu_hours` reads the module-level `PREFIX` at call time.

## Findings

**1. minor (report robustness): the report crashes on malformed run files.** `wf/research/sical/analysis_cal.py:47,53,81,84`

- **Problem.** The design requires that the report never crash on partial results. I reproduced two crashes with planted runs:
  - A `competence.json` whose F1 entry has `competent: true` but no `kl_ratio` gives `TypeError: '<=' not supported between NoneType and float` at line 84.
  - A truncated `val.json` (or any other truncated JSON) gives `JSONDecodeError` from the `j` lambda at line 47 or 81, and the whole report job dies.
- **How the second case can really happen.** `run_cal` only checks whether `val.json` *exists* before skipping the recomputation (`run_cal.py:109`). A write that was cut off, for example by the disk quota, would survive the retry and then end up in a run that has DONE written.
- **Fix.**
  - In `run_record`, make `j` catch exceptions and add a problem such as "unreadable <file>".
  - Compute `si2_competent` only when `kl_ratio` and `competent` are present and numeric; otherwise add a problem.
  - Wrap each `run_record` call in `load()` in a try/except that marks the run unusable with the exception text.
  - In `run_cal.py:109`, recompute `val.json` when it fails to parse, not only when it is missing.

**2. minor (reporting gap against the design): per-run readout mass and validation loss are not reported.** `analysis_cal.py:331-333`, `SIcal_analysis.py:86-94`

- **Problem.** Design §6 says "Validation loss, the KL ratio and readout mass are reported per run", and readout mass is part 1 of the primary verdict.
  - The `runs` section of the metrics drops `files`, which is where `median_mass` lives. Only the boolean `mass_ok` survives.
  - The "Every run" table in the report shows neither mass nor validation loss.
  - A seed that fails only on mass would be reported as "fails SI2's competence rule" with no number shown.
- **Fix.**
  - Add `median_mass_F1` (and the mass for each file) and `val_loss` to each entry of `runs` and as columns of the table.
  - In `verdict`, say which part failed for each seed: KL, AUC or mass.

**3. minor (equivalence coverage): the 120 equivalence probes are not stratified.** `run_cal.py:139`

- **Problem.** `recs[:120]` takes the first 120 probes in file order. On F1 these are 53 u_mid, 43 retry, 14 u_low, 5 elsewhere, 3 carried and 2 u_high (I counted them in the rebuilt file). So the check barely touches u_high, carried and elsewhere histories, or positive log-odds. Equivalence holds by construction, so this is a coverage weakness, not a bug.
- **Fix.** Use `PC.subset(recs, RC.EQUIV_N // 6)`: 20 per stratum, still 120 probes. In smoke mode, use the whole subset or about 4 per stratum.

**4. minor (doc/report text): RT trains for 1,250 steps, not 1,252.** `recipes.py:9,23`; `SIcal_design.md` §0/§4

- **Problem.** `ceil(40000/64) × 2 = 625 × 2 = 1,250`. R0's 626 comes from `ceil(312.5) = 313` per epoch. The wrong figure is printed in the generated report through `RC.WORDS`.
- **Fix.** Change "1,252" to "1,250" everywhere it appears.

**5. minor (provenance): runs scored from the reloaded bf16 adapter are not flagged in the analysis.** `run_cal.py:107-112`

- **Problem.** If a run crashes after its adapter was saved, the retry scores from the bf16-rounded adapter. An uninterrupted run scores from the float32 adapter in memory. SI2 behaves the same way, but SIcal records the fact only in `run_meta.json`, which the analysis never reads. One of the paired seeds could carry this small difference without anyone seeing it.
- **Fix.** Write `scored_from_reloaded_bf16_adapter` into `competence.json`, or have `run_record` read `run_meta.json`, and show it as a column in the report (as a note, not as unusability).

**6. minor (readout-mass definition): the mass median is taken over different rows than SI2's.** `run_cal.py:130`

- **Problem.** SI2's `median_mass` is the median over *every* scored row of its file: all sets (including held-out twins, near-misses and on-policy probes) and all lines. SIcal's is over F1's six lines on the 1,800 competence probes. In practice it makes no difference, since SI2/SI2c masses were at least 0.999, but "SI2's readout check" is not literally the same quantity.
- **Fix.** State the difference in the design and the report; no code change is needed.

**7. minor (budget): the 3.0 GPU-hour cap is not a hard bound if a worker is resubmitted.** `SIcal_job.sbatch:39-43`, `SI2_budget.py`

- **Problem.** The guard checks `used + next_est ≤ 3.0` at each run start. It counts elapsed time so far, but not what the other worker, running at the same time, will still use, and not overruns beyond the estimate. Without a resubmission the time limits bound the total at 2.97 hours, so this is fine. With the resubmission the design allows ("the coordinator may resubmit a worker once"), the total can exceed 3.0 by up to about one run (0.25 h) plus the reserve.
- **Fix.** Write a rule into the design or the submit script: a resubmitted worker gets `-t` no more than (3.0 − GPU-hours already used − the other worker's remaining limit). Alternatively, add a `RESUBMIT=1` mode that computes this.

**8. minor (E5 degenerate case): a perfect AUC is read as "not concentrated".** `analysis_cal.py:217-218`, `competence_cal.py:82`

- **Problem.** When `deficit == 0` (AUC exactly 1), dividing by `max(deficit, 1e-12)` gives shares of 0. `shortfall_readings` then says "not concentrated in u_low / not mainly retry" when there is no shortfall at all.
- **Fix.** Make the share NaN when the deficit is 0, so the reading becomes "not determined (no shortfall)".

**9. minor (analysis checks): three checks against the run's own record are missing.** `analysis_cal.py:44-86`

- **Problem.**
  - `run_record` does not check that `config.json`'s `probe_sha` matches the probe files being analysed.
  - It does not check that the full runs' `equivalence["n"]` equals `RC.EQUIV_N`. The smoke gate does check the smoke count.
  - The report job never re-checks the probe files against `probes_sical.expected.json`.
- **Fix.** Add all three checks; a mismatch is a problem, which makes the run unusable. Run `SIcal_build_probes.py --check-dir` at the start of `SIcal_report.sbatch`.

**10. minor (E6 reference set; methodological, flagged for the method reviewer).** `analysis_cal.py:27,271-286`

- **Problem.** The linkage check compares R0, which uses SI2's mixture, with all 12 published AUCs. Six of those (SI2c's L0 and L1 levels) come from other logging mixtures.
- **Fix.** Either keep this and say so explicitly, or also report the comparison against the six values from SI2's own mixture (SI2's three plus SI2c's L2).

**11. minor (tests): several important paths are untested, and some tests check less than they appear to.** `tests/research/test_sical.py`

- **Paths that could be tested on CPU:**
  - `score_cal._first`/`prepare` need no torch. Test them with a fake tokenizer that returns offsets: shared context between the two replies, a straddling token giving separate contexts, and context reuse across jobs.
  - `score_cal.equivalence` can be tested by monkeypatching `run2.score_probes`. `run2` imports torch only inside functions. Check that only `ne_U` jobs are generated for the patched set, that `SCORE_LINES` is restored afterwards, and that a pre-existing `equiv_si2.jsonl` is handled correctly.
  - `CC.competence_full` on the twin-dropped records should equal `AN.competence` on the full `build_sup(2027)`, twins included. That is the actual linkage claim. The current test compares only within SIcal's own file.
  - The crash paths in finding 1.
  - The awk time-limit parser on inputs like `01:48:00` and `1-00:00:00`.
- **Tests that check less than they appear to:**
  - `assert (108 + 70) / 60 <= 3.0` is a tautology. Parse the `-t` values from the dry-run output instead.
  - Worker B's deadline (`2026-12-16T13:10:00`) is not asserted.
  - "Config does not match the folder" is never tested.

**12. nit.**

- `score_cal.py` docstring cites "SIcal design, section 6"; it should be section 9.
- The budget guard prints "SI2 GPU-hours", a label inherited from the frozen SI2 script. Harmless, but confusing in SIcal logs.
- In `score_first`, calling `float(rows[k, t])` per element forces a GPU sync each time. Moving the gathered rows to the CPU once per batch would be cleaner; the effect on runtime is negligible.

## Run-time sanity check (no change needed)

- **Worker B (R0 and RL runs, 70-minute limit, 9-minute estimate per run).** It loses its last run, R0 seed 44, only if those runs average about 9.5 minutes or more. My estimate from SI2c's measured rates is about 8.3 minutes per run.
- **Worker A (six RT runs, 108-minute limit, 15-minute estimate per run).** It fits runs of up to about 17 minutes each. My estimate is about 14 minutes.

Both match the design's intended degradation: a time cut loses the least important run, and a cut on worker A gives "not determined", never a false "reliable".

## Scratch artefacts

All in `/private/tmp/claude-501/s/713173697456/scratchpad/sical_review_impl/`:
- `chk1.py`: the mask counts on SI2's supported set.
- `build.py` and `build.out`: the hash rebuild and the stratum counts of the first 120 probes.
- `crash.py`: the reproductions of the report crashes.
- `probes/`: the rebuilt probe files.
