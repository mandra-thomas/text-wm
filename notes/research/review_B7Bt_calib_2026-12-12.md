# B7Bt stage A (learning-rate calibration): independent review before freeze

**Scope.** This review covers stage A only. I read `notes/research/B7Bt_design.md`, `scripts/research/B7Bt_gate.py`, `pace/research/B7Bt_calib.sbatch`, `tests/research/test_B7Bt_calib.py`, the reused runner (`wf/research/b2/run.py`, `wf/research/b2/arms.py`) and the frozen `wf/research/house/run.py`. For context I read B2 design sections 4 to 10, `B2_results.md`, the competence code in `B2_analysis.py`, and the 7B section of `B_runs.md` on `origin/research/B-house`.

On the cluster I only read files. I read B's 1B learning-rate grid logs (`B/hp/lr*`) and the twelve 7B run folders (training logs, `val.json`, `run_meta.json`). I checked the probe file's hash and its LR9 count, the model path in `olmo_revisions.json`, the partition defaults, and the H200 node features. Nothing was written or submitted, and nothing was run locally beyond reading files.

**Facts these findings rest on:**

- **B's 7B runs.** All ran at a learning rate of 1e-3, the rate B chose for 1B. In the two smooth runs (T and M50, seed 1), the largest logged loss from step 60 on was 0.066 and 0.089. In the ten collapsed runs it was 2.50 to 5.15. The spikes began at step 100 or later and lasted many logged points. Both S runs collapsed, with maxima of 3.03 and 3.80. One run took about 10 to 15 minutes from start to end, of which about 420 to 500 s was training, with 12,600 rows scored.
- **B's 1B grid.** On arm S the validation losses were 0.0782 at 1e-4, 0.0776 at 3e-4 and 0.0771 at 1e-3. The rates differ by at most 1.3%, and "lowest validation loss" chose the top of the grid. That rate then failed at 7B. At 1e-4, the loss logged at step 20 was already 0.098.
- **The probe file.** On ICE its hash begins `39bb76e7`, as the design requires. It has 3,120 LR9 probes, so each run scores 9,360 rows.
- **The partition.** `ice-gpu` has a default time limit of 1:00:00. H200 nodes carry the feature `gpu-h200`.
- **The code folder.** `$R/code` does not exist yet; only `$R/code_test` exists, at 5bcb4ec. No `research-B7Bt*` tag exists in the local repository.

---

## 1. Grid and choice rule

### MAJOR 1: the gate chooses a rate even when part of the grid is missing

**Where:** the `gate()` function in `B7Bt_gate.py` (line 98 on), and §5 of the design.

**Why it matters.** The gate passes, and names a rate, as soon as any finished rate passes all four criteria. Rates that did not finish are simply left out. The most likely infrastructure failure is the last run in the loop, 3e-4, hitting the time limit. In that case the gate picks between 3e-5 and 1e-4 and writes a passing `gate.json`.

The design allows one resubmission for infrastructure failure, and on that resubmission finished rates are skipped. A resubmission would therefore run 3e-4 and the gate a second time, and the second `gate.json` could name a different rate. That leaves two gate results and an unplanned choice between them. Pre-set means the rule is applied to the complete grid, or to whatever exists after the one allowed retry, and not to whatever exists after the first attempt.

**Fix.**

- If any rate in the grid lacks `DONE`, the gate writes `"complete": false`, writes no `lr`, and exits with its own code (for example 2, meaning "incomplete").
- A `--final` flag, used only after the single resubmission (or after the decision not to resubmit), lets the gate choose among the finished rates. The flag is recorded in `gate.json`.
- One added test: one rate unfinished gives exit code 2 and no `lr`.

### MAJOR 2: the choice rule picks the edge of stability on the evidence of one run (a design judgement)

**Where:** the choice rule in §5 of the design (`min(ok, key=val_loss)` in the gate).

**Why it matters.** Validation losses for different rates of the same seed differ by about 1% (B's 1B grid above). The rule therefore tends to pick the highest rate that ran smoothly once. That is the selection which produced B's 7B failure.

Smoothness is not a fixed property of a learning rate. At 1e-3, two of B's twelve 7B runs were smooth and ten collapsed, and the collapsed ones included both S runs. One smooth S run at 3e-4, a single seed and a single arm, says little about the 20 or more stage-B runs of P and PR. PR in particular had the highest early losses (0.465 at step 20 for seed 0).

The rule is fully pre-set and involves no treatment outcome. The concern is that it is the wrong rule for the purpose of B7Bt, which is to avoid repeating B's failure.

**Fix (pre-set now, no extra GPU time).** Choose the lowest passing rate whose validation loss is within 1% of the best passing rate's. Optionally, also require some headroom on the chosen rate: its largest loss from step 60 on is at most twice its own median loss over the same steps. Under the 1% rule, B's 1B grid would have given 3e-4 rather than 1e-3.

If the owner prefers to keep the current rule, record the risk in the design. Stage B should then carry its own stop or flag rule for instability; its analysis wrapper already reports unstable runs.

### The grid itself

The grid (3e-5, 1e-4, 3e-4) is sensible and fixed in advance:

- the top rate is a third of the rate that failed;
- the rates are spaced by factors of about three;
- the seed (900) is used by no main run;
- if no rate passes, no other rate is tried automatically.

No treatment outcome enters the grid or the rule.

---

## 2. The four criteria

**Smooth (every logged training loss from step 60 on at most 0.25, and a finite validation loss): sound.** B's 7B smooth runs peaked at 0.066 to 0.089 after step 60, and the collapsed runs at 2.50 or more. The threshold sits well inside that gap, so a collapse of B's kind cannot pass and a good run will not fail it through ordinary batch-to-batch noise.

Warm-up ends at step 18 of 626, so step 60 is well past it. Failing a slow but healthy run at 3e-5 is unlikely: at 1B, 1e-4 had already reached 0.098 by step 20.

Two caveats:

- The logged value is the loss of one batch, recorded every 20 steps, so a spike shorter than 20 steps could fall between log points. B's spikes lasted far longer. This is acceptable because the runner is frozen.
- *MINOR:* a NaN training loss would pass the check `max(late) > 0.25`, because comparisons with NaN are false. In practice it is caught anyway, since a NaN step makes the weights NaN and so the validation loss non-finite. Fix: test explicitly that every value is finite and at most the threshold.

**Competent ("learned the dynamics"): identical to B2's rule.** I compared the gate's code with `B2_analysis.competence_metrics`. The probes, the filter (unsettled `int` probes, neutral task line, exact success probability at least 0.7) and the share (half the exact value) are the same. B2's S runs passed 12 of 12.

*MINOR:* the gate computes the probability as `1/(1+math.exp(-L))`. This raises an overflow error, and crashes the gate, if a log-odds score is below about −709, which a broken run could produce. Use a numerically stable sigmoid.

**Not task-blind: correctly implemented, with sound thresholds.** The check is S's mean task-line difference on unsettled LR9 `int` probes. It must be at least half the exact value, and the exact value is computed over the same probes. That exact value is LR9-only and equals B2's 0.476 nats, because the exact value in LR1 is zero.

At 1B, S's excess over the legitimate effect stayed within ±0.12 nats, so S's own effect was about 0.36 to 0.60 nats against a threshold of 0.238. B's collapsed runs scored about 0. The criterion therefore binds only when a run has genuinely failed.

**Is this criterion a problem under the owner's rule? MINOR, but state it in the design.**

- **What it is not.** It is not a treatment contrast. It reads one arm. It uses unsettled probes, whereas the primary family uses settled ones. It compares S with the exact value, not with another arm. Seed 900 is not a stage-B seed, so the printed number enters no stage-B estimate. It is a floor, not something maximised, and the choice among passing rates uses validation loss only.
- **Why it still needs saying.** It is a task-line difference. B2's screening gate excluded task-line differences on principle: its competence code says "No task-line difference … enters". Stage B also reports S's legitimate use and each arm's excess over the legitimate effect. So the gate prints a quantity of the same kind, for the comparator arm, before stage B is frozen.
- **Is it needed?** It is largely redundant for B's failure mode, because every collapsed run in B would already fail "smooth". Its distinct job is to catch a smooth run that has underfit.
- **Fix.** Section 3 of the design should say plainly that the gate computes this one task-line difference, on S, on unsettled probes, at a non-main seed, as task competence in LR9, and why that is allowed. Otherwise drop the criterion and rely on smooth, competent and readable. Either choice is defensible; leaving it undeclared is not.

**Readable (median probability on the two candidate replies at least 0.90, and no non-finite score): matches B2.** At 1B the median was 0.9995.

*MINOR:* `(median_mass or 0) < 0.90` treats a NaN median as passing, where B2's version treats it as failing. The non-finite count catches this case in practice. Match B2's form, `not (x or 0) >= 0.90`.

---

## 3. Can anything compute or print a P-versus-PR or P-versus-S quantity?

**No. No finding.**

- The job trains arm S only.
- The gate reads only `$R/calib/lr{3e-5,1e-4,3e-4}`.
- It exits if a `config.json` names any arm other than S.
- It imports nothing beyond the standard library.
- It filters out settled probes (`determined`), so no settled goal effect is touched.
- It prints S-only quantities.
- No P or PR data exist under `$R`. The analysis scripts are present in the checkout but are never invoked.

The string test is crude, but adequate together with the arm check.

*MINOR (robustness):* the gate does not check that each run's `config.json` matches its folder: generator LR9, seed 900, the learning rate in the folder name, the 7B base, and the probe hash. Add an assertion, so that a misplaced run can never be graded.

---

## 4. Job script

**GPU and memory: fine.** The training code, batch size of 64 and maximum length are the same as in B's 7B runs, which completed on H200s. Without midpoint scoring there is no extra memory peak. `--constraint=gpu-h200` with `--gres=gpu:1` is what B's retries used, and 64 GB of host memory is what B used.

**Time limit.**

- *MINOR:* the script has no `#SBATCH --time`. The partition default is 1:00:00, so it would match by coincidence. Freeze it in the script.
- *MINOR:* the expected time is about 36 to 42 minutes: three runs of 10 to 14 minutes, with about 25% fewer scored rows than B. The worst case is 3 × 971 s, or about 49 minutes, which leaves about 10 minutes for a cold model load and job start-up. Set `--time=1:15:00`. That costs at most 0.25 GPU-hour more against a 12 GPU-hour cap, and makes the timeout behind MAJOR 1 unlikely.

**Other job settings.** *MINOR:* add an absolute `--output` path into `$R/logs`. Record the partition, account, QoS and `--nice` used at submission in the run record.

**Resume: correct.**

- A run with `DONE` is skipped.
- A run killed during training has no adapter, so it retrains from scratch and its score files are deleted first.
- A run killed during scoring resumes from the saved adapter, and scoring skips rows already written.
- `config.json` includes the git commit, so a resubmission from a different commit refuses to mix runs. That run fails and shows up as "not finished", which is acceptable.

**Failure handling under `set -euo pipefail`: correct.** `... || echo "FAILED lr $LR"` keeps the loop going, and the gate is the last command, so the job's exit code is the gate's. A missing model key would stop the script during the `BPATH` assignment, which is also correct.

*MINOR:* the exit codes are ambiguous. "Not an S run" (`sys.exit` with a message gives exit code 1) is indistinguishable from "no rate passes" (also 1). Use distinct codes, and add "incomplete" (2) as in MAJOR 1.

**`--mid-sets ""`: behaves as intended.** Bash passes an empty argument and argparse takes it as the value. Then `mid_sets` is an empty set, `mid_probes` is an empty list, and the midpoint condition `step == total // 2 and mid_probes` is never true. No `scores_mid.jsonl` is written.

**Probe hash check: correct.** `cut -d' ' -f1` on the `sha256sum` line and on `B2_probes.sha256` yields the bare hash in both cases. The path is resolved relative to `$CODE` after `cd`. The file on ICE matches.

**Clean-tree check: fine.** `__pycache__/` is ignored, and `PYTHONDONTWRITEBYTECODE=1` is set.

---

## 5. Anything else that would waste the run or the GPU hour

- **MINOR (checklist before submitting):**
  - `$R/code` must be created as a clean clone at the freeze tag. Only `code_test` exists now.
  - The tag `research-B7Bt-calib-frozen-2026-12-12` must be created and pushed after the fixes.
  - Re-run the four tests plus the new incomplete-grid test on ICE CPU before tagging.
- **MINOR (scope note):** calibration uses LR9 only, while B2's analysis averages LR1 and LR9. Stage B should state that LR1's stability at the chosen rate is untested and is checked by its own stability report.

---

## Verdict

**Freeze after the listed fixes.**

Nothing is FATAL. The owner's rule is respected: no code path can compute or print a P-versus-PR or P-versus-S quantity.

Two MAJOR items should be fixed before the tag. Both are CPU-only edits to the gate and the design note.

1. **The gate must not choose a rate from an incomplete grid.** Without this, an infrastructure failure of one rate, plus the permitted resubmission, can produce two different gate results.
2. **The choice rule should not default to the edge of stability on the evidence of one run.** A 1% tolerance favouring the lower rate is the suggested fix. If the owner keeps the current rule, record that decision and the risk explicitly.

The MINOR items are cheap and worth doing in the same edit, in this order of priority:

1. state the not-task-blind criterion explicitly in design §3, or drop it;
2. put an explicit 1:15 time limit in the script;
3. check each run's config against its folder;
4. make the NaN and overflow handling explicit;
5. use distinct exit codes;
6. add the `--output` path;
7. create `$R/code` at the tag.
