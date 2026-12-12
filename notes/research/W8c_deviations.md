# W8c: deviations from the frozen design

Append-only, dated. Each entry is written before any affected result is read.

## W8c-D1 (2026-12-12, about 12:00 EST): the OLMo smoke and the gate move from the prepare job to the start of the GPU job

**What happened.** The first chain (`research-W8c-design-frozen-2026-12-12`, 24a8909; jobs 7704427 to 7704429) stopped
in the prepare job. Its tests passed (50) and the B2 references were written, but the OLMo CPU smoke, scored in float32
on 24 CPU cores, took 1,903 s for its first unit alone (P seed 3, W8's configuration, 10 episodes; the job also pins MKL
to one thread). The job hit its 1 h 30 min limit at 11:41 (TIMEOUT), so the GPU job 7704428 and the symbolic job 7704429
were cancelled by their dependency before starting. This is an infrastructure failure; the coordinator authorised the one
allowed resubmission.

**What was and was not read.** No closed-loop unit of the main run exists. The smoke's outputs (P seed 3: W8's
configuration on 10 episodes, and part of the paired configuration on 4) exist on ICE but were not read; the only lines
seen were the job log's scoring and observation checks for P seed 3 (both passed) and run times. No planner outcome of
any trained model has been read.

**The change (job scripts only; no module in `wf/` or `tests/` changed).**
- `W8c_cpu.sbatch`, prepare: tests and B2 references only; time limit 45 minutes.
- `W8c_gpu.sbatch`: first the same smoke (P then PR seed 3, both configurations, adapter swap, the same episode counts and
  checks) on the GPU in bfloat16, then `wf.research.w8c.gate` with the same criteria, then, only if `gate.json` passes at
  the commit, the closed loops as before, then the analysis. If the gate fails, the job exits after a few minutes and the
  symbolic job's analysis reports.
- `W8c_submit_chain.sh`: `RESUME=1` lets the chain reuse `run1/`. The B2 reference units written by the first prepare job
  are reused; the modules that compute them (`core.py`, `sim.py`) are unchanged, and `refs_b2.json` is rewritten at the
  new commit.

**What this changes in the design.** Nothing in the hypotheses, tests, estimands, models, episodes, gates or readings.
The smoke's scoring check now compares bf16 GPU scores with B2's stored scores (the setting of the main run; the
pre-freeze check 7703994 found median difference 0). The symbolic job no longer waits for an OLMo smoke. The GPU job's
first few minutes are the smoke, inside the same 5-hour limit and stop time. Re-tagged
`research-W8c-design-frozen-2026-12-12-r1`.
