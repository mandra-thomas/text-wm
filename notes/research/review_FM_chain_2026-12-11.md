<!-- Last confirming check of FM: the job chain, at commit 4da3fd1, verbatim. Response: FM_design.md section 13.3. -->

# FM job chain, confirming check (4da3fd1)

**Verdict: no double submission found, and no path bypasses a failed gate. One BLOCKING item is a check to run on ICE, not a code change.** N1–N7 are resolved.

**Basis:** reading, plus stubbed sbatch/squeue/sacct. `pace/fm_lib.sh` was edited while I worked, so the stubs ran on the uncommitted version (failed attempts pooled per job). Four cases behaved correctly: success, cap full then free, lost answer (adopted, one sbatch call) and permanent failure. No Slurm job was run.

## Findings

1. **BLOCKING until checked: can an ICE CPU compute node run `sbatch`, `squeue` and `sacct`?** The chain now depends on it. I found no record that it was tested and no earlier job script here that does it. If not, the chain dies after the smoke. **Fix:** before tagging, run one ice-cpu job that calls all three (`sbatch --test-only` suffices) and record it in section 13.

2. **SHOULD-FIX: retry settings leak into the child jobs.** `fm_lib.sh:41-42`. `--export=ALL` passes on any exported `FM_RETRY_MAX` or `FM_RETRY_S`; the stub confirmed it. `FM_RETRY_MAX=1 bash pace/fm_submit.sh` would give gate and analyse1 one attempt each. **Fix:** `unset FM_RETRY_MAX FM_RETRY_S` in the subshell that drops `SLURM_*`.

3. **SHOULD-FIX: 7.5 h does not hold two 6 h retries.** At 4da3fd1 the job could be killed after submitting main, leaving no analyse1 and no SUBMIT_FAILED. The uncommitted pooling fixes this; commit it. If `.waited_*` cannot be written, its counter never advances, so test for that.

4. **SHOULD-FIX: rerunning can submit nothing yet look successful.** `fm_lib.sh:26-38`.
   - Markers have no commit in their name. After a re-tag with `chain/` left in place, `fm_submit.sh` prints the old ids. **Fix:** name markers with `${full}`.
   - Adoption takes cancelled or failed jobs of the same name, so a same-tag smoke retry re-adopts the dead job. The log says "adopted"; the final line does not. **Fix:** log the sacct state, print "adopted" in the final line, and add the direct-`sbatch` smoke retry to section 10.

5. **MINOR: resubmitting the gate deletes `gate.json` first** (`fm_cpu.sbatch:40`). If main is already queued and starts in that window, it does no work and exits 0. **Fix:** write to a temporary file, then `mv`.

6. **MINOR: some crashes leave only a log.** A wrong tag, or a crash in `complete`, `analysis` or `report`, writes no note. **Fix:** an ERR trap writing `analysis/CRASHED_<stage>.md`.

7. **MINOR: `USER` unset** causes six hours of refusals, then SUBMIT_FAILED: loud, not harmful. Use `${USER:-$(id -un)}`.

8. **MINOR: id parsing** (`fm_lib.sh:44`) accepts any merged line starting with digits. Use `grep -xE '[0-9]+(;.*)?'`.

9. **MINOR: a stale SUBMIT_FAILED.md** survives a later success. Remove it on submission.

10. **MINOR: two copies of a submitting step run at once could both submit** between check and marker. Only a person can cause this; `flock` closes it.

## Checked and sound

- `set -e` being off inside `$( )` is harmless: every call ends in `|| exit 1`.
- Log text goes to stderr; only the id reaches stdout.
- The child's `SLURM_*` variables are dropped except `SLURM_CONF`; `FM_STAGE` and `FM_MODELS` are overwritten.
- Never more than three jobs: smoke + gate; gate + main + analyse1; analyse1 + expand + analyse2.
- Partial failure is visible: if main goes in and analyse1 does not, SUBMIT_FAILED is written and the gate job exits 1.
- `main` passes the projection up to 0.072 s per unit, against my estimate of about 0.063.

