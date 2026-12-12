# B7Bt: does B2's settled-retry result hold at 7B? (stage A: learning-rate calibration)

**Status.** Post hoc study, approved by the owner on 2026-12-12 and motivated by the collapse of Workstream B's 7B runs (`B_runs.md` on `research/B-house`, 2026-12-12): 10 of 12 runs trained unstably at the learning rate chosen for 1B. It has two frozen stages.

- **Stage A** (this text, frozen at `research-B7Bt-calib-frozen-2026-12-12`) chooses the learning rate.
- **Stage B**, the main runs and their analysis, is designed and frozen separately before its jobs are submitted. Its jobs are released only by stage A's gate.

Branch `research/B7Bt`, cut from `research/B2-replication` (B2 results at 0c51768). Ledger cap 12 GPU-h.

## 1. Question

At 1B, B2 found that a model trained on a better-informed player's episodes still leans toward success on a failed attempt when the task names the object, against both comparators. A control matched for retry exposure kept 88% of the effect. Does this hold for OLMo 2 7B? Before that can be asked, 7B needs a learning rate at which it trains stably and learns the world.

## 2. What is reused from B2, unchanged

- B2's probe file: SHA-256 `39bb76e7…`, on ICE in `research/B2/probes/`.
- B2's runner `wf/research/b2/run.py`, its arm construction `wf/research/b2/arms.py`, and through them B's house world, data, LoRA recipe and batch size of 64.
- The competence rule of "learned the dynamics", as B2 defined it.
- For stage B, B2's frozen analysis.

Only the backbone (`allenai/OLMo-2-1124-7B`, revision in `olmo_revisions.json`) and the learning rate differ.

## 3. The owner's rule

The learning rate is chosen on optimisation stability and task competence only, read on arm S. No treatment contrast is computed during calibration. The gate computes one task-line quantity: S's own goal effect on *unsettled* probes, at a seed no main run uses, compared with the exact value. It is a floor for task competence in LR9 (a run that ignores the task line fails it), never maximised, compared with no other arm, and it enters no stage-B estimate. The gate script imports no analysis code, stops if given any run whose configuration is not arm S, and computes one arm's quantities only; a test checks the source for analysis imports and arm names.

## 4. Runs

Arm S (same-information player), generator LR9, seed 900, which no main run uses. 20,000 training episodes, two epochs. One run per rate in the pre-set grid **3e-5, 1e-4, 3e-4**:

- 3e-4 is the highest rate likely to be stable for LoRA on a 7B model, a third of the rate at which B's 7B runs failed;
- 3e-5 is a safe lower end.

No midpoint scoring, no adapter kept. One H200 job (an H100 ran out of memory at batch 64 in B), time limit 1:15. B's 7B runs took 10 to 16 minutes each on an H200, and these have fewer scored rows.

## 5. Gate (`scripts/research/B7Bt_gate.py`, machine-checked, writes `calib/gate.json`)

A rate passes if all four hold:

| Criterion | Rule |
|---|---|
| Smooth | every logged training loss from step 60 on (after the 3% warm-up) is at most 0.25 nats per supervised token, and the validation loss is finite. B's stable runs stayed below 0.1; its collapsed ones reached 0.74 to 3.8. |
| Competent | predicted success after a look showed the object in the box, under the neutral task line, is at least half the exact value (B2's rule) |
| Not task-blind | S's mean goal effect on unsettled LR9 `int` probes is at least half the exact mean legitimate effect (0.476 nats). B's collapsed 7B runs scored about 0. |
| Readable | median probability on the two candidate replies at least 0.90; no non-finite score |

**Choice rule:** among passing rates, the **lowest rate whose validation loss is within 1%** of the best passing rate's.

- *Why not simply the lowest validation loss, as in B?* Neighbouring rates differ in validation loss by about 1%, so that rule tends to pick the highest rate that happened to run smoothly once, and smoothness is not a fixed property of a rate: at 1e-3, 2 of B's 12 7B runs were smooth.
- *Incomplete grid:* if any rate has not finished, the gate chooses nothing and exits with code 2. Only after the one allowed resubmission may it be run with `--final`, which chooses among the finished rates and is recorded in `gate.json`.
- *Scope:* calibration uses LR9 only. Stage B's own stability report covers LR1 and the other arms.

**If no rate passes,** the gate fails. Stage B is never run, and this is reported. No other rate is tried automatically.

**Retry:** one resubmission for infrastructure failure only; finished rates are skipped.

## 6. Cost

At most 1.25 GPU-h (the job's limit). Scratch: score files only, about 15 MB; the 7B adapter (about 320 MB in float32) exists only while a run is scored and is then deleted.

## 7. Review

One fresh review of stage A (`review_B7Bt_calib_2026-12-12.md`): verdict "freeze after the listed fixes", nothing fatal. Adopted:

- both major points: no choice from an incomplete grid; the 1% tolerance preferring the lower rate;
- the minor points: the task-line floor declared in section 3; a 1:15 limit and output path in the script; each run's configuration checked against its folder; finite-loss and stable-sigmoid handling; distinct exit codes.
