<!-- Final check of FM's job chain (head 0a04f11 and the then-uncommitted edits, which the freeze tag contains), verbatim. Response: FM_runs.md. -->

# FM job chain, final check

**Verdict: the new submission logic is sound. I found no double submission and no bypass of a failed gate. One item still blocks tagging: evidence that ICE compute nodes can submit jobs.**

**Version judged.** I read `pace/fm_lib.sh` at head (0a04f11). The worktree also holds uncommitted edits to `fm_lib.sh`, `fm_cpu.sbatch` and the design that answer my last review; I read those too. My run of a copy of your 16 stub cases plus the marker checks used the **uncommitted** files. All gave the intended result. No Slurm job was run.

## The three changes

1. **Job states: correct.** In the stubs, cancelled-unstarted jobs were resubmitted; pending, running and completed jobs were adopted; failed, timed-out, node-failure and cancelled-while-running jobs stopped the chain with SUBMIT_FAILED and exit 1. The marker file follows the same rule. A job cancelled on purpose is not revived by the chain itself: nothing looks it up again after submission unless a person reruns the step.
2. **Shared 6 h budget: correct.** It fits 7.5 h as long as each attempt's squeue, sacct and sbatch calls average under about a minute.
3. **`|| exit 1`: correct** at every call.

## Findings

1. **BLOCKING until checked (unchanged):** the design still records no test that an ice-cpu compute node can run `sbatch`, `squeue` and `sacct`. If it cannot, everything after the smoke is lost. Run one short job (`sbatch --test-only` is enough), record it in section 13, then tag.

2. **SHOULD-FIX: commit the uncommitted edits before tagging.** At 0a04f11 two problems from my last review remain:
   - exported `FM_RETRY_MAX` or `FM_RETRY_S` leak into child jobs;
   - a marker from an earlier commit is adopted silently after a re-tag: `fm_lib.sh:48` treats an id sacct does not list under the new name as live.

   The edits fix both. They also add the error note, the smoke retry, stricter id parsing and the safer `gate.json` write.

3. **MINOR: an unwritable marker returns an empty id with success** (`fm_lib.sh:82-85` at head), by reading. ICE scratch is nearly full, so this can happen: analyse1 would get `afterany:` with no id and be rejected until SUBMIT_FAILED. Print `${id}` instead of `cat "${mark}"`. Likewise, if `.waited_*` cannot be written, the counter stays at 1 and retries run to the wall limit.

4. **MINOR: a gate crash can show stale contents** (uncommitted `fm_cpu.sbatch`). If the gate is rerun and crashes before writing `gate.new.json`, `STOPPED_gate.md` quotes the previous `gate.json`, possibly `"pass": true`. The chain still stops. Quote `gate.new.json` only.

5. **MINOR: recovery text.** If main fails while analyse1 is still waiting for a slot, rerunning the gate stops on main, and section 10 then points to a GPU resubmission. If only Llama or Mistral units are missing, that is unnecessary: submit the CPU job with FM_STAGE=1.

## Also checked

Never more than three jobs at once on any automatic path. The EXIT trap does not fire inside `$( )`, does not change the exit code, and stays silent on success.

I removed my stub directory and changed nothing in the worktree.

