# Independent implementation review of SYN version 3 (commit 77d5a1d), 2026-12-11

Reviewer: a fresh general-purpose agent, briefed with the design note and code paths only. Verbatim below; the response table is at the end.

---

# Implementation review of the synthetic transition-system study (SYN v3), commit 77d5a1d

Verdict: **no BLOCKING finding.** The generator, scoring plan, resume logic, gate logic and analysis arithmetic are correct as far as I could check. There are **six SHOULD-FIX** findings. They concern GPU type and time limits, the release-cost formula, the pilot gate not being run when a model fails, report/retry handling of incomplete runs, test coverage, and sbatch robustness. There are five MINOR findings. I made no edits to the repository; scratch work is in `/private/tmp/claude-501/s/713173697456/scratchpad/review_syn3_impl/`.

## What I did
- Read the spec and all code under review, plus X2/X2N's scorers and sbatch files for comparison.
- Ran the tests: 34 passed.
- Rebuilt all three item versions locally: the SHA-256 values match `frozen.json` exactly.
- Rendered every planned prompt (62,640 across the three versions) and checked each one.
- Ran the scorer in mock mode, and the gate on complete, incomplete and missing model runs.
- Ran the full main-size analysis (four simulated models, 10,000 draws): it takes 39 s and 350 MB.
- Recomputed F, D, N, U and Dd independently from raw simulated scores: they agree with `analysis.py` to about 1e-15.
- Ran 10 mutation tests against `tests/test_syn_analysis.py`.
- **Not done:** I could not run the real tokenization gate. transformers is not installed locally and no core tokenizer is on disk. The gate code is structurally the same as X2N's, which passed on ICE with the same four models and the same stack (torch 2.14.1+cu126, transformers 5.23.0).

## SHOULD-FIX

**S1. The time limits ignore GPU type, and the constraint string departs from the repository's ICE convention.**
- Evidence: the jobs accept L40S or A40 (`pace/research/syn_gpu.sbatch:10`; `score.py:31`). This project has recorded that an A40 takes about twice the L40S time (`notes/lexsem_design.md:344` and `:369`). The X2N rates of 0.063–0.097 s per record were measured on L40S.
- Consequence for the pilot: on an A40, scoring alone takes roughly 7–10.5 min per model, plus load and checks. Four models then plausibly exceed `-t 0:45`, and the gate, which runs at the end of the same job, never runs. The single allowed retry then absorbs this.
- Consequence for main: `gate.projection` (`gate.py:38-46`) uses the pilot's measured rate whatever GPU it ran on. If the pilot lands on an L40S and a main job lands on an A40, the main limits (about 105–175 min in my projections) become borderline timeouts.
- The constraint is written `gpu-l40s|gpu-a40` without brackets. Seventeen other sbatch files in `pace/` use brackets, with comments saying "brackets because ICE appends &cuda13 to the constraint" (for example `pace/rq2_score.sbatch:12`). Without brackets, the appended term may be parsed as `gpu-l40s | (gpu-a40 & cuda13)`, or the job may be rejected.
- Fix, simplest: `#SBATCH --constraint=gpu-l40s` and `GPU_TYPES = ("L40S",)`. This matches X1, X2 and X2N, matches the rate basis, and avoids cross-GPU numeric differences: `notes/deviations.md` "Scores across GPU types" measured an SD of 0.55 nats for Qwen in an item's aligned-minus-swapped score between GPU types.
- Fix, alternative if A40 must stay: use `--constraint=(gpu-l40s|gpu-a40)`, raise the pilot to about `-t 1:05` (still within the 1.5 cap), and have the gate multiply the limit by 2 when the pilot's recorded GPU is L40S.

**S2. The release-cost formula multiplies the fixed model-load time by the number of prompts.**
- Evidence: `score.py:179-187` times model loading and tokenization checks together as `load_and_checks_s`. `gate.py:57` then scales that whole value by `n_prompts / n_prompts_pilot`, which is 40,320 / 2,160, about 18.7 for main. Only the checks scale with prompts; loading is constant per job.
- Size of the error: running `gate.projection` with plausible pilot timings (90–180 s load-and-checks, 0.063–0.097 s per pass) gives main reservations of **7.0 to 11.7 GPU-h**, against the design's stated "about 5 to 8". Minimal comes out at 4.0–6.3 against "about 3 to 4.5".
- Why it matters: the release rule chooses main, minimal or nothing by comparing this reservation with the pool. An inflated number could wrongly downgrade the release.
- Fix: record `load_s` (after `LogoddsScorer(...)` returns) and `checks_s` separately. Then project `passes × rate + load_s + checks_s × prompt_ratio`. Section 8's sentence should be updated to match; this is before any score.

**S3. If any pilot model fails, the gate does not run and no `gate.json` is written.**
- Evidence: `syn_gpu.sbatch:47` runs the gate only `if [[ ${rc} -eq 0 ]]`.
- Why it matters: `gate.py` already handles missing and incomplete runs correctly. I tested it with one model missing and one killed halfway: it records each problem and writes `"pass": false`. As written, a deterministic failure in one model (for example a tokenization-gate failure) leaves the coordinator with no record at all.
- Fix: always run the gate after the scoring loop, and keep `rc=1` for the job's exit status. The main job's self-check already refuses on `pass: false`.

**S4. Incomplete runs and retries are not visible in the report, and a retry is not re-analysed.**
- Evidence: `report_md` (`analysis.py:830-972`) never mentions completeness; it is only in `metrics.json`. The analysis job runs `afterany` (`syn_submit_main.sh:36`). If a main job times out and is resubmitted under the retry policy, the analysis will already have run on partial data and produced a normal-looking report.
- `syn_submit_main.sh` can only submit all four models. It has no way to retry one model and re-run the analysis.
- The analysis also does not check that each model's `run_meta.json` has the analysis checkout's commit and the analysed items' SHA-256 (`analysis.py:1009-1012` only copies them).
- Fix: in `report.md`, print per-model completeness, with an "INCOMPLETE" banner at the top if any model is incomplete or its commit or items SHA differs. Add an optional model argument to `syn_submit_main.sh` that submits that one model and then the analysis with a dependency on it.

**S5. The planted-effect tests miss a swapped reference condition and three other mutations.** Results of 10 mutations of `analysis.py`:
- Caught (6): sign reversed; F numerator swapped; D|b numerator swapped; U computed from the desirable line; Dd computed against the swapped line; above/below p-values exchanged.
- **Survived (4):**
  - the goal effect computed as aligned minus **neutral** instead of minus swapped (the simulator gives swapped and neutral the same value, `simulate.py:52-53`);
  - effects read on **twins instead of failures** (the simulator's `twin_share` is 1);
  - the family/depth claim set requiring only the D0 cells;
  - the adversarial-pair test reversed.
- Fix:
  - plant a distinct neutral-line shift;
  - plant `twin_share` 0.3 and assert the C1 estimate in nats against the planted failure effect;
  - add a main-analysis test where a model fails only arbitrary D2;
  - add a direct unit test of `adversarial(s, f)`, or assert that the proximity model's AUC on non-adversarial pairs is high.

**S6. The sbatch scripts need three robustness guards.**
- **Log directory.** Both sbatch files write to `${R}/logs/`, and nothing creates that directory. If it does not exist, Slurm cannot open the output file and the job fails without a log. Add `mkdir -p "${R}/logs" "${R}/gates"` to both submit scripts before `sbatch`.
- **Deadline.** "No job is started after 2026-12-16 12:00 EST" (section 8) is not enforced. A queued job could start after it. Add a check at the top of `syn_gpu.sbatch` that exits 0 without work after that time (compare epoch seconds in `TZ=America/New_York`).
- **Environment.** The jobs use `--export=ALL` and call the environment's Python directly. Every other study sources `pace/_common.sh` and `activate_serve`, which repairs `LD_LIBRARY_PATH` for the "nvJitLink clash" with a module CUDA. A CUDA module loaded in the submitting shell would be inherited. The scorer would refuse ("this is cpu"), so this is not silent, but a retry would fail the same way. Either use `activate_serve`, or add `assert torch.cuda.is_available()` to the stack check on line 39.

## MINOR

**M1. Ratio draws with a non-positive denominator count in favour of "below".** In `label_ratio` (`analysis.py:272-279`), a draw with denominator ≤ 0 gives a negative ratio, which helps "below". The unstable rule allows up to 2.5% of such draws, which is the same size as the test level. Fix: set the ratio to NaN where the denominator is ≤ 0, so those draws count against every label.

**M2. Resume edge cases.**
- `run_meta.json` and `tokenization_checks.json` are written non-atomically. A kill mid-write leaves truncated JSON, and every later resume crashes on it. Write to a temporary file and rename.
- If `scores.jsonl` ends without a newline, the next append joins two records on one line, and both are lost from the final analysis. Have `x1._read_jsonl` rewrite the file when it does not end in a newline.
- Two jobs for the same model would interleave writes to one `scores.jsonl`. A lock file per model directory prevents this.

**M3. Reporting items promised in the design but not produced.**
- `ratio_scales` (`analysis.py:620`) returns the nats and probability-shift ratios but never sets the section 3.2 disagreement flag.
- The per-model "opposite sides" flag is computed but not printed in `report.md`.
- The section 3.7 "replicates/differs" verdict against X2N is not computed.
- `common_scale` silently falls back to all four cells when none is gated; its docstring says the caller flags this, but it does not.

**M4. Provenance and housekeeping.**
- `analysis.py` does not check its items against `frozen.json` or record numpy and scipy versions.
- The ICE item build is a manual step in no script.
- `syn_gpu.sbatch:15` refers to `syn_submit_chain.sh`, which does not exist.

**M5. Tokenization checks cost idle GPU time and come late for main-only prompts.**
- Each main job renders roughly 200,000 chat prompts before scoring (four renders per yes/no prompt), with the GPU idle: perhaps 10 min per model.
- Coloured-shape names, desirability lines and policy items are first tokenization-checked inside the main job.
- Both could be done on CPU before release with `LogoddsScorer.for_tokenizer`. The risk is low, because the Yes/No token does not depend on prompt content.

## Verified correct
- **Scoring plan.** Every block gets exactly the arms the design states, and passes per model are 3,240 / 22,770 / 45,540. Replication lines appear only on the replication block and on familiar/arbitrary household D0 items of skeletons 0–179.
- **Prompts.** Each prompt contains its requested task line exactly once and ends correctly ("Answer:" for yes/no, "Next observation:" for the two-candidate readout). No few-shot example contains the item's goal or swapped object. The anchor omits the rule block. Condition names round-trip.
- **Mistral placement.** Mistral's template moves the system text, including the rule block, into the last user turn, after the examples. This is inherited from X1/X2 and is not a bug, but worth stating in the results.
- **Scorer.** It matches X2/X2N's. Resume skips saved pairs, refuses foreign items, and requires the same commit, revision, version and items. The GPU is recorded per score.
- **Gate.** Pass conditions, cell AUCs, the adversarial subset, mass and degeneracy rules, and the main job's self-check all match section 8. Submission passes variables before `sbatch` with `--export=ALL`.
- **Analysis.** Bootstrap weighting, the variance formula, the common scale, pooled ratios, Holm, TOST-first labels, the unstable-denominator rule, D|b strata and shares, claim sets, gatekeeping, the reading table and the bridge match section 3.


---

# Response (2026-12-11, before the freeze; no score exists)

| Finding | Response |
|---|---|
| S1 GPU type and constraint | L40S only, in the constraint and the scorer (as X1, X2, X2N) |
| S2 release cost | Load and check times are recorded separately; only the checks scale with prompts |
| S3 gate not run when a model fails | The gate always runs after the scoring loop; the job still exits non-zero |
| S4 incomplete runs and retries | Banner in the report for an incomplete run, another commit or other items; `syn_submit_main.sh <size> --model <tag>` resubmits one model and the analysis |
| S5 test coverage | The simulator shifts the neutral line and gives twins 0.3 of the effect; new tests for the claim set at D2, the reference line and the adversarial rule. All four surviving mutants are now caught, as are the two new ones tried on the matching |
| S6 sbatch guards | Log and gate directories created before submission; no work after 2026-12-16 12:00 EST; `LD_LIBRARY_PATH` unset and CUDA asserted |
| M1 non-positive denominators | Such draws are NaN and count against every label |
| M2 resume edge cases | Atomic writes, newline repair, a lock file per model |
| M3 promised reporting | The scale-disagreement flag includes the common scale; opposite-side flag printed; the X2N comparison is by account status |
| M4 provenance | The analysis checks its items against `frozen.json` and records numpy and scipy versions; the wrong script name is corrected; the ICE item build is a setup step recorded in `synthetic_tsys_runs.md` |
| M5 tokenization checks | Kept on the GPU for the pilot (about a minute per model); the real-tokenizer check of a 200-item sample of every block was run on ICE on CPU before the freeze |
