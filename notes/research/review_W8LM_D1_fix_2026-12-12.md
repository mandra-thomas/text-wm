# Review of W8LM deviation D1 (fresh reviewer), 2026-12-12

A fresh agent, given the deviation note, the diff from 62a8381 to 8a9750d, the gate, run and scorer code, the job scripts
and the dry-run result, not the author's conclusions beyond the deviation note. Saved verbatim below; responses are in
`W8LM_deviations.md`, entry D1.

---

# Review of W8LM deviation D1 (gate scorer-agreement tolerance), fix commit 8a9750d against frozen 62a8381

**Verdict: safe to re-tag, yes, on two conditions.** Before tagging, add the text in finding 1 to the deviation note. Finding 2 is strongly recommended before the chain is submitted. No finding is fatal.

**How I checked this.** I read the full diff from 62a8381 to 8a9750d. I also read `run.py` (its smoke, main stage and `gate_ok`), W8's `agreement` and `CHECK_TOL`, `scorer.py`, the tiny-model torch test, both sbatch scripts, the submit and resubmit scripts, and design sections 5, 10 and 11.

I ran four checks locally:
- `changed_under_wf(62a8381, 8a9750d)` returns only `wf/research/w8lm/gate.py`, and `accepted_commits` accepts the smoke commit.
- `CHECK_TOL` was introduced in cb41673 on 2026-12-11, inside frozen W8 code, before any W8LM data existed.
- I probed what the tolerance cannot see (results in finding 3).
- The CPU suite passes: 29 tests in 83 s.

## Answers to the five questions

**1. Is the diagnosis supported?** Yes, mostly, but one of its arguments proves nothing (finding 3). The other evidence fits harmless bf16 rounding noise between two correct code paths:
- Differences are one to four bf16 grid steps.
- Mean differences are at most 0.04 nats.
- Correlations are 0.995 or higher.
- The fp32 test on tiny random models shows the cached and whole-prompt paths agree to 1e-4 nats on all four architectures, at explicit cache positions.

None of the reported numbers points to a cache or padding bug. One thing the evidence cannot rule out is a fault that hits only one or two of the 48 probes. Both the old and the new tolerance are blind to that (finding 3), and the deviation note does not report each model's largest single difference, which is the number that would show it.

**2. Is the replacement tolerance legitimate?** Yes. It already existed, it was set in W8 before any W8LM data, and the frozen W8LM main job already applies it to its cross-GPU check. So the design already treated differences inside it as "the same score".

Faults that make cached scores systematically wrong are still caught, mainly by the correlation-at-least-0.99 criterion: wrong positions, padding attended to, logits read at the wrong position, a stale prefix. The loosening matters little in practice, because calibration and the loop both use the cached path, so a small consistent offset between the cached and reference paths has no effect inside the study.

One caveat must be disclosed: Qwen, the only competent model, passes the median criterion with zero margin. Its median difference is 0.25 and the bound is "at most 0.25" (finding 1).

**3. Is the rule "accept 62a8381 outputs only if nothing under `wf/` but the gate changed" correct and sufficient?** Correctly implemented, and sufficient for code provenance:
- The smoke commit must be an ancestor of HEAD and git must succeed; otherwise nothing extra is accepted.
- `DONE` and `prep.json` must carry the full commit hash.
- No other module imports the gate.
- Nothing outside `wf/` that the smoke or main jobs use has changed: the GPU sbatch and the probes file are untouched.
- Any git failure or short hash fails safe: no extra commit is accepted.

It does not prove the bytes are the ones job 7702741 wrote. The hash in the resubmission script is taken at resubmission time, not when the smoke ended (finding 5). I found no realistic route for stale or foreign outputs: run1 was created fresh by the submit script, only one smoke job wrote into it, and the dry run used a copy.

**4. Is the resubmission and analysis job scripting correct?** Broadly yes:
- The first gate and the first report are preserved.
- `test ... || cp/mv` fails correctly under `set -e`.
- Variables are passed before `sbatch` (no `--export` comma problem).
- The main job depends `afterok` on the gate, and the analysis job `afterany` on both.
- The main job's own check that `gate.json` passes at its commit is consistent: the gate and main jobs run from the same checkout.
- The gate job exits 0 on a failed gate. The main job then takes a GPU and exits within seconds, which matches the design.

There are small hardening gaps (finding 5).

**5. Anything else that makes the re-tag unsafe?** The main risk is operational rather than a validity problem: the main job's own cross-GPU check may stop Qwen's run (finding 2).

## Findings

1. **Major (documentation; fix before re-tag).** The deviation note does not deal with two design rules, nor with what was known when the fix was chosen.
   - Section 11 says "A gate failure is never retried", and section 10 says "A failed scientific gate is never bypassed". D1 re-judges a failed gate. The note should cite both rules and argue the exception: `agreement` is a pipeline criterion that checks the measurement apparatus, not a scientific or competence criterion, and the gate is re-judged on unchanged outputs rather than retried.
   - It should say plainly that the change was chosen knowing that Qwen is the only competent model, so the practical effect of D1 is to let Qwen run.
   - It should state that Qwen's median difference sits exactly on the bound, so the pass depends on the bound being "at most" rather than "less than".
   - Section 10's control table still lists the old tolerance (median 0.10, 95th percentile 0.35, mean 0.10, correlation 0.99). Annotate it with "superseded by D1", or reference D1 from the design note.

2. **Major (operational risk to the only run; recommended before submission).** The frozen main job rescores 64 probes with the cached scorer and compares them with the smoke's stored scores, using the same tolerance (the median must stay at or below 0.25). The main job may run on any of five GPU types, and its batches differ from the smoke's. If that check fails, Qwen is not run, and under the design's rules that is not a retryable infrastructure failure.
   - Qwen's own same-GPU comparison already has a median of exactly one grid step (0.25), so failing this check is a real possibility.
   - Suggested fix: pin the main job to the smoke's GPU type. Add `--constraint=gpu-l40s` to the main `sbatch` line in `W8LM_resubmit_D1.sh`; the command-line option overrides the `#SBATCH` directive. Record this in D1. No code under `wf/` changes.
   - If you choose not to pin, state the risk in D1.

3. **Minor (diagnosis wording and missing numbers).**
   - "Every observed difference is an exact multiple of 1/16 nat" proves nothing. Each score is the difference of two bf16 logits, and once the logits are about 8 or larger in magnitude every score lies on that grid, so a buggy computation would also give whole grid steps. Drop it as evidence or say it is only consistent with the explanation.
   - "Logit quantisation" understates the cause. Rounding the final logit alone moves each logit by at most one grid step. Qwen's −1 nat difference is four steps at its grid of 0.25, so the accurate cause is bf16 arithmetic through the whole network under different batch shapes and kernels, which shows up on the logit grid.
   - Add each model's largest difference (`max_abs`, already stored in `agreement.json`) and the number of probes that differ by more than two grid steps. With 48 probes, numpy's 95th-percentile interpolation leaves the two largest differences free. I confirmed that two errors of ±3 nats pass both the new tolerance and the old smoke one, so this blind spot is not new to D1.
   - Optional and decisive, if wanted: an fp32 agreement run for Qwen on one GPU takes minutes and should agree to about 1e-4 nats. It is not required.

4. **Minor (gate code).**
   - `agreement_pass` accepts any stored score list with at least three entries. Require exactly 48 (`N_AGREE`), so a truncated file cannot pass.
   - `--smoke-commit` with a short hash is reported as accepted (`accepted: true`) while every `DONE` check then fails, because `DONE` stores the full hash. This fails safe but is confusing; require a 40-character hash.

5. **Minor (scripts).**
   - `W8LM_resubmit_D1.sh` does not check that `code` is at the r1 tag. Add a check such as `git -C code describe --exact-match --tags` equal to the r1 tag.
   - Rerunning the script overwrites `smoke_sha256_before_D1.txt`. Guard it with `test ! -e`.
   - Print the SHA-256 of `smoke_sha256_before_D1.txt` at submission and copy it into `W8LM_runs.md`, so the reference list itself is anchored somewhere committed.
   - The before-hash shows nothing changed during the new chain, not that the files came from job 7702741. Cheap provenance: check that `smoke/job_meta_7702741.json` is the only `job_meta` file in `smoke/` and that it records commit 62a8381 with `git_dirty` false; record file modification times against 7702741's end time from `sacct`.
   - `sha256sum -c` does not notice files added to `smoke/` or `prep/`. Also compare the sorted file lists.
   - In `MODE=analysis`, if the analysis Python step fails, `set -e` exits before the hash check runs. Run the check first, or make the analysis step non-fatal for that block.

6. **Minor (noted, no change needed).** The gate job exits 0 on a failed gate, so the main job briefly takes a GPU and then exits without work. This matches the design.
