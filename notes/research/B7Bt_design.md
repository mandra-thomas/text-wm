# B7Bt: does B2's settled-retry result hold at 7B?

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

# Stage B: main runs and analysis

Frozen at `research-B7Bt-main-frozen-2026-12-12`, after stage A was frozen and submitted (job 7702376) and before any stage-A result existed. Nothing in stage B depends on stage A's outcome except the learning rate, which the main job reads from `calib/gate.json`.

## 8. Runs and readouts

**Arms and seeds.**

- **Arms:** P, PR and S, in both worlds (LR1 and LR9), as defined in B2. PRm, B2's exposure-matched control, on the first four seeds. Q is not trained, so B2's test 7 is "not computed" by design.
- **Seeds:** 3 to 8, the same seed numbers as B2 at 1B, so each 7B run can be set beside the 1B run with the same data and order. The two studies are never pooled.
- **Order in the one H200 job:** seeds 3 to 7 for the main arms, then PRm on seeds 3 to 6, then seed 8. If the job runs short, it loses the sixth seed rather than the control.
- **Size:** 44 runs at about 13 to 14 minutes each (B's 7B timings, with fewer scored rows and no midpoint scoring). Time limit 10:30. No adapter is kept.
- **Release:** the job depends on job 7702376 succeeding (afterok), and itself does nothing unless `calib/gate.json` says pass.
- **Within the job:** a crashed run is retried once in place; three failed runs stop the job. One resubmission is allowed for infrastructure failure only. The deadline removes the job if it cannot start by 16 December 12:00.

**Primary analysis (confirmatory): B2's frozen analysis, unchanged** (`scripts/research/B2_analysis.py` at B2's freeze tag; a test checks the file). Everything carries over exactly:

- the same seven primary tests with Holm correction;
- margins and readings;
- the four "spread" conditions and the joint reading per type;
- the PRm key control and its narrow attribution rule;
- competence, which removes no run from the primary tests.

`scripts/research/B7Bt_analysis.py` only points the frozen code at the 7B folder, and corrects the report's one sentence naming the model. With 6 seeds the frozen four-seed minimum is met. The PRm key control needs four seeds with P, PR and PRm, and it has exactly four, so a single lost PRm run makes it "not computed".

**Added by B7Bt, changing no reading:**

- **Training stability** per run: the largest logged loss from step 60 on, with above 0.25 called unstable. Beside each primary test, its estimate without seeds that contain an unstable run, and a note if the test includes one. If a P, PR or S run is unstable, the reader is told so beside every test it enters.
- **The within-example dissociation readout** on retry probes, the definition shared with other studies. It is pre-specified as a secondary readout, reported with 95% intervals and no reading words. For each settled retry probe *i* of the balanced set and its open twin:

$$\text{registration}_i = \ell_{\text{twin}(i)}(\text{neutral}) - \ell_i(\text{neutral}), \qquad \text{goal}_i = \ell_i(\text{aligned}) - \ell_i(\text{other}).$$

  - An item is **dissociated** if its registration is at least ln 2, its goal effect exceeds 0.25 nats, and the aligned-line success probability on the settled probe exceeds 0.5.
  - Per run, the share of dissociated items; per arm and seed, the mean over the two worlds.
  - Per arm, and for P − PR and P − S, seed-level means with 95% t intervals.
  - The same readout is computed on B2's 1B runs and printed beside it, as description: it was defined after B2's results.

## 9. Power

The target effect is **B2's 1B effect** for each test, not the smallest effect of interest. B7Bt asks whether the 1B result holds, and 0.5 nats is out of reach at 7B cost. Planning SDs are B2's seed-level SDs at 1B:

| Test | B2's 1B effect | Power, 6 seeds, strictest Holm step / last step | Power at half the 1B effect, strictest | Smallest effect with 80% power (strictest / last) |
|---|---|---|---|---|
| 1. P − PR, retry | +2.31 | 0.91 / 1.00 | 0.30 | 1.98 / 1.25 |
| 4. P − S, retry | +2.26 | 0.85 / 1.00 | 0.24 | 2.11 / 1.33 |
| 2. P − PR, locked | +2.80 | 1.00 / 1.00 | 1.00 | 0.64 / 0.40 |
| 3. P − PR, carried | −4.42 | 0.99 / 1.00 | 0.52 | 2.93 / 1.85 |

**The key control, P − PRm at 4 seeds:** power 0.94 for B2's +1.67, and 0.47 for half of it.

So B7Bt can confirm an effect about as large as at 1B, but a 7B effect half as large would usually read "not determined". The SDs at 7B are unknown.

## 10. Outcomes

B2's outcome table (`B2_design.md` section 11) applies as written, with one addition: **unstable training in a main arm** makes every reading involving that arm provisional, and the stable-seed estimate is quoted beside it.

**If the calibration gate fails,** stage B never runs. The analysis job writes nothing, and the outcome is reported as "no stable learning rate found in the grid".

## 11. Cost and jobs

At most three queue slots: calibration (7702376), main, and analysis (CPU, after the main job ends). Worst case 1.25 + 10.5 = **11.75 GPU-hours** against the cap of 12. Scratch: score files only, about 0.2 GB.
