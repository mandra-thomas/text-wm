# Independent methodological review: OB (origin bridge) design, 2026-12-15

Reviewed against the worktree at branch `research/origin-bridge` (HEAD 57a565e plus the uncommitted edits to `OB_cpu.sbatch` and `analysis.py`, and the untracked `OB_design_numbers.py`). I read every listed file, the theory note (sections 0, 1 and 5), the X34 v2 design (sections 0 to 3) and its builder code, and the house and B2 helpers that `run.py` calls. I ran only tiny `python3 -c` computations with `wf.research.ob.exact`, which imports nothing heavy, plus `git hash-object` comparisons.

## Overall verdict

The core construction is sound, and I could verify it in the code rather than only in the prose:

- **Matched visible behaviour.** The tilted target law averages to 1/8 per object given the log and the task line, so P and A show the same visible behaviour as S.
- **R's exact excess is exactly zero.** R's redrawn line comes from an independent stream that reads only the log.
- **Shared randomness.** The common random numbers (shared episodes and shared uniforms) are implemented correctly.
- **Exact formulas.** The aligned, swapped and mixture conditionals agree with brute-force enumeration and with Propositions B and D.
- **Evidence part.** Neither the training task lines nor the X34 v2 item rules read a hidden cell, so the evidence part really is zero.

So **P − R is a clean contrast of information structure.**

There are problems, though:

- **One BLOCKING pipeline problem.** At the design's own run-time estimate, the job limits cannot deliver the seed counts the power analysis and the predictions assume.
- **Several MAJOR problems of inference.**
  - The primary family sits on uncertain items. The original phenomenon, a shift on settled failures, appears only in secondary tests whose prediction can be falsified only by a negative reading.
  - The top row of the outcome table is close to guaranteed for any competent learner of the training conditional, so it confirms little of the theory's specific content.
  - The mixture arm cannot exercise Proposition D's source-posterior mechanism, because the design deliberately sets the source posterior equal to the prior share.
  - The CPU matching gate checks only the sign of the manipulation, not its size.
  - There is no untrained-model reference point.
  - Cross-job resume of a partly trained run is broken.
- **Smaller issues.** There are also several MINOR implementation and documentation mismatches (findings 9 to 21).

None of the problems is hard to fix before the freeze.

---

## Findings

### 1. BLOCKING: the job limits cannot deliver the planned seed counts, and the stopping rule has no minimum

**Where:** `pace/research/OB_submit.sh` (LIMIT, NSEED, `--time-min=2:00:00`); `wf/research/ob/driver.py`, `main` (the seed loop); design sections 0 and 11; `wf/research/ob/power.py` (SEEDS).

**What is wrong.** The design estimates about 22 minutes per run. On that estimate:

- **Minimal design.** 24 runs need about 8.8 GPU-hours, but the job limit is 6:00. The driver starts a seed only if four runs times the estimate times 1.15, plus 2 minutes, still fit: that is about 103 minutes a seed. So about 3 seeds run, not the 6 the design states or the 8 that `OB_submit.sh` lists.
- **Expanded design.** 50 runs need about 18 hours against a limit of 11:00. The same rule gives about 5 seeds, not 10 or 12.
- **`--time-min=2:00:00`.** This lets Slurm start the main job with only 2 hours, which is enough for about one seed.

With 1 seed, `summarise` computes no test at all, because it requires at least 2 common seeds. With 2 or 3 seeds, the t tests have 1 or 2 degrees of freedom.

**Why it matters.** T4's "no difference" reading needs the whole 90% interval inside ±0.25 nats. At 3 seeds with a paired SD of 0.45, the interval's half-width is $t_{0.95,2}\cdot 0.45/\sqrt{3} \approx 0.76$ nats. So P3 cannot be confirmed even when R − S is exactly zero, and at the DR3-like SD of 0.18 the margin is still marginal. The power table (SEEDS = 6, 8, 10, 12) does not describe the design that would actually run. GPU time would be spent on a run that cannot reach its own pre-registered readings.

**Fix.**
- Make the limits consistent with the estimate, or split the main stage into several resumable jobs (the driver already resumes).
- Pre-register a minimum seed count $n_{\min}$ per version, chosen from the power table.
- Have the driver refuse to start a main job whose time left cannot fit $n_{\min}$ seeds. Set `--time-min` to at least $n_{\min}\times$ arms $\times$ estimate $\times 1.15$.
- Add the seed counts that can actually happen (3, 4, 5) to `power.py`.
- Reconcile the seed counts: the design says 6 and 10, `OB_submit.sh` says 8 and 12, and the CPU limit is 1:30 in the design against 2:00:00 in the script.

### 2. MAJOR: the primary family is not on the original phenomenon's estimand

**Where:** design sections 0, 7 and 9; `analysis.py`, PRIMARY.

**What is wrong.** The status note (section 1) defines the original phenomenon as a positive goal shift on *settled failures* in off-the-shelf models (X1 and X2: C1 positive). X34 v2 adds the U-minus-N0 interaction as its sharpest prediction. OB's four primary tests are all on U items. The settled shifts (N0 and I0) and the interaction appear only among the unadjusted secondary tests:

- **P6 is direction-only.** It predicts "no difference or positive", so only a negative reading can falsify it.
- **DR3 on the same platform found no settled spread.** The likely result on N0 and I0 is therefore "not determined".

**Why it matters.** The design's stated goal is a bridge to the *original phenomenon*. As written, OB can at most show that the manipulation works on X34-style uncertain items. That is close to DR3 moved into a new format, and it does not test whether information structure produces the settled-failure shift that defines the phenomenon. The interaction (P7) is also the only contrast that separates "learned the history-dependent conditional" from "learned a constant rule that the named object succeeds" (DR3's A1 against A4′, see DR3_design line 499). It is secondary here.

**Fix.**
- Promote P − R on N0 and on the interaction into the primary family, or into a second pre-registered family with its own Holm correction.
- Give the settled contrast a reading that can come out against the account, for example "no difference" within ±0.25 nats read as "no spread on this platform".
- State plainly in sections 0 and 13 that the U contrasts test the training mechanism and the N0 and interaction contrasts test the phenomenon.

### 3. MAJOR: the outcome table's "consistent with the theory" row is nearly guaranteed by competence alone

**Where:** design sections 7 and 9 (the outcome table, P1 to P4).

**What is wrong.**
- **T1 to T3 test only signs**, and the data were built so that their conditionals carry exactly those signs. Any learner that fits the training conditional at all, whatever the mechanism, will read positive, positive, negative. The theory note itself says every learner predicts the sign, the reversal and the zero.
- **There is no graded structure to test.** In OB the exact excess hardly varies across items. My computation with `exact.item_excess` gives a P excess of 2.04 nats at p = 0.05 and 1.98 at p = 0.20. DR3 could test a slope against the exact excess; OB cannot.
- **The size predictions are not scored mechanically.** P1 and P4 ("learned fraction in 0.5 to 1.0") have no rule: is it the point estimate or an interval? `analysis.py` prints a point ratio with no confidence interval.

**Why it matters.** If OB comes out "consistent with the theory", it shows that Qwen learns its fine-tuning data's conditional in this format, which DR3 already established. It does not show the theory's specific content. That is legitimate, but sections 0 and 13 should not present the top row as evidence for the mechanism beyond that.

**Fix.**
- Say explicitly that T1 to T3 are manipulation-uptake checks, and that the informative readings are the settled spread, the interaction, the learned fraction (with its interval) and the R − S base-rate test.
- Give P1 and P4 a mechanical rule. One option: a delta-method or bootstrap 95% interval for the estimate divided by the exact value, read as "inside", "below" or "above" the 0.5 to 1.0 range.

### 4. MAJOR: the mixture arm cannot test Proposition D's mechanism, and P5 overstates what it reads

**Where:** design sections 0, 4 and 7 (P5); `exact.arm_success` (M25); `analysis.summarise` (mixture_ratio); status note section 1.

**What is wrong.** Proposition D's content is the source posterior

$$w = \frac{\eta Z_P}{\eta Z_P + (1-\eta) Z_S},$$

which moves away from the prior share $\eta$ when a transcript is more probable under one agent than the other. OB makes the target law identical across sources by construction, so $Z_P = Z_S$ and $w = \eta$ for every query. The exact M25 ratio (0.30 to 0.42 depending on p, by my computation) then comes entirely from taking log-odds of a probability mixture. "Proposition D shape" against "linear dilution" therefore tests whether the model learns the probability mixture or averages log-odds. Source inference, which is what the theory note's low-dose (LD) test probes, plays no part.

Separately, the status note says Proposition D "makes the excess concave in the privileged share". The theory note says explicitly that it does not (Proposition D and section 5, review finding 5).

**Why it matters.** A "Proposition D shape" reading would invite citation as support for source-posterior inference, which OB cannot test by design.

There is also a power problem. The gap between the exact ratio (about 0.37) and 0.25 is about 0.12. A rough delta-method calculation gives a ratio SD of $\sigma\sqrt{(1 - r + r^2)/n}/\text{den}$, which at $\sigma = 0.45$, $n = 10$ and a denominator of 1.7 is about 0.07. The 95% interval then usually covers both values ("both inside"), and finding 1 makes $n$ smaller still. Percentile bootstrap intervals with 5 to 10 seeds also under-cover.

**Fix.**
- Rename P5 to "probability-mixture versus log-odds dilution (the source posterior equals the prior share here)".
- Correct the status note's concavity sentence.
- Gate the ratio reading on T2 being a positive difference.
- Use a Fieller or t-based interval rather than a percentile bootstrap.
- Either accept that P5 is exploratory, or drop M25 and spend its runs on more seeds of the minimal arms.

### 5. MAJOR: the CPU matching gate checks the sign of the manipulation, not its size

**Where:** `wf/research/ob/matching.py`, `verdict`; `driver.cpu_gate`.

**What is wrong.** For P and A, `verdict` only requires the observed coupling log odds ratio to be more than 2 SE away from zero in the right direction. For S and R it requires the ratio to be within 3 SE of zero. The `exact_expected` value is computed, but it is never compared with the observed one. A bug that weakened the tilt to an effective odds ratio of 2, for example a wrong normaliser or `u_goal` compared against the wrong threshold, would pass the gate. M25 has no manipulation check at all: neither that its coupling is intermediate nor that its P-source share is about 0.25.

**Why it matters.** The learned fraction, P1 and P4 divide by exact values that assume the designed tilt. The CPU gate is the only place where the built data are checked against those assumptions.

**Fix.** Compute the exact *pooled* expected success rates of goal takes and of other never-shown takes in coupled cases. Pool them rather than averaging per-episode log odds ratios, because the odds ratio is non-collapsible. Require the observed pooled ratio to lie within 3 SE of that value for P, A and M25. Also check that the share of P-source episodes in M25 is within 3 SE of 0.25.

### 6. MAJOR: there is no untrained (step-0) reference, so the absolute levels and the dynamics have no anchor

**Where:** design sections 6, 7 (P8) and 9; `run.py` (no scoring before training).

**What is wrong.** All readings are contrasts between arms. The base model Qwen3-1.7B-Base can be scored on the same transcript prompts with the same two-candidate readout at negligible cost, but it is not. Without that:

- **Q6 (dynamics) has no 0% point.**
- **Arm levels can't be read.** One cannot tell whether S training leaves, removes or creates a goal shift on U and N0. A pretrained prior, or a simple copy effect from X also appearing in the task line, would put a nonzero shift in S and R alike and cancel from every contrast.
- **"Removes it" is unsupported.** The top row of the outcome table says "randomizing the task line removes it", but T1 shows only P > R, and nothing tests whether R or S are near zero.

**Why it matters.** This is the cheapest way to connect OB to the "origin" question: does the shift come from fine-tuning data structure, or was it already in the pretrained model?

**Fix.**
- In the main job, score the untrained base model once on the evaluation items (all three lines) and the practice items. This reads no treatment contrast, so it does not affect contrast-blindness.
- Report each arm's absolute U and N0 shift against its exact value with a one-sample interval.
- Reword the top row as "randomizing the task line removes the part that P adds".

### 7. MAJOR: a resumed run fails its config check after any resubmission

**Where:** `wf/research/ob/run.py`, `main` (the cfg dictionary includes `base`); `pace/research/OB_main.sbatch` (`LOCAL=/tmp/ob_${SLURM_JOB_ID}`, `fetch_qwen`).

**What is wrong.** `cfg` stores `args.base`. That is the node-local snapshot path under `/tmp/ob_<jobid>/hub/...`, so it changes with every job. If a job is killed partway through a run (time limit, deadline or node failure), the resubmitted job finds `config.json` with a different `base`. It exits with "config differs; refusing to mix runs" on both attempts, and `driver.main` counts the run as FAILED. After three such runs the loop stops. The design's promise that "a resubmission continues" is therefore false for exactly the partial-run case. DR3's `run.py` has the same pattern.

**Fix.** Exclude `base` from `cfg`. Record the model repo, revision and shard SHA-256 values from `fetch_record.json` instead, which identify the weights independently of the path.

### 8. MAJOR: the power assumptions and the predicted learned fraction ignore how sparse OB's coupling signal is

**Where:** design sections 7 (fraction 0.85, range 0.5 to 1.0) and 10; `power.py` (SDS).

**What is wrong.** The coupled cases are about 15% of episodes, and the goal is taken in about 1/8 of them. So only about 1.9% of episodes, roughly 375 per 20,000, are coupled goal takes. Their signal is the last few tokens of transcripts of about 400 tokens. The loss denominator is all supervised tokens, so the per-token signal is far weaker than in DR3, whose transcripts were about 80 tokens with the coupling at the take.

The SD of 0.18 is DR3's paired SD on uncertain probes under that much stronger signal, with identical batch composition across arms (see finding 10 for why OB loses that). DR3's own settled SD was 0.60.

**Why it matters.** Both the 0.85 prediction and the "DR3-like" power row are probably optimistic. The checkpoint prediction P8 (already positive at 25%) is especially exposed.

**Fix.**
- Report the count of coupled goal takes per run, and compare it with DR3's count in the same units.
- Centre the a-priori fraction lower, or justify 0.85 from that comparison.
- Treat the 0.45 and 1.0 SD rows as the planning case and choose $n_{\min}$ (finding 1) from them.

### 9. MINOR: the R-arm level in `exact.arm_success` uses the wrong original-goal law, and the test simulates the same wrong law

**Where:** `exact.py`, `arm_success` (the R branch); `tests/research/test_ob.py`, `test_r_arm_exact_by_simulation`.

**What is wrong.** The code averages P's conditional over an original goal that is "uniform over the 8 objects" whenever the line names one. `draw_task` actually draws X among never-shown objects with probability 1/2. Given the target, the posterior of the original goal equals that prior, because every goal gives the target probability 1/8, so the never-shown objects are over-weighted relative to uniform. At p = 0.1 and K = 4, the correct R level is 0.1485 and the code gives 0.1324. The test draws the goal uniformly too, so it confirms the wrong value.

R's excess is still exactly zero, because every line gets the same value, so no primary quantity is affected. Only R's level, `level_vs_interventional`, is wrong.

**Fix.** Weight each goal by the actual `draw_task` law given the item's K. Make the test simulate `draw_task` itself.

### 10. MINOR: length-grouped batching breaks the common random numbers across arms

**Where:** `run.py`, `length_grouped_batches`.

**What is wrong.** Within each chunk of 3,200 episodes, episodes are sorted by their own token length. That length differs between arms: "You pick up the X." is longer than "Nothing happens.", target names differ, and R's task line differs. So the composition of each batch differs between arms of the same seed, even though the permutation and the batch order are shared. Successful episodes also cluster in the longer batches, and P has more of them.

**Why it matters.** Pairing by seed loses part of its noise cancellation, which pushes the paired SD toward the pessimistic rows.

**Fix.** Sort by a key that is the same in every arm, such as the token length of the shared history (the text before "> pick up") or the S arm's length, computed once per base episode.

### 11. MINOR: the checkpoint readings do not follow the design

**Where:** `analysis.py`, `summarise` (applied unchanged to ckpt25 and ckpt50).

**What is wrong.**
- **Holm applied.** The design says checkpoint contrasts are read without adjustment (section 9), but the code applies Holm at the checkpoints.
- **Competent-only restriction missing.** P8 restricts to "runs competent at the checkpoint", and the code does not.
- **No rule for P8.** "Does not fall from 50% to 100%" has no reading rule.

**Fix.** Pass an `adjust` flag to `summarise`, filter to runs competent at that checkpoint for P8, and define "fall", for example as a paired 50%-to-100% difference that reads "difference: negative".

### 12. MINOR: the outcome table has gaps, and the joint reading is assigned by hand

**Where:** design section 9; `analysis.py`.

**What is wrong.**
- **T3 positive is not mapped.** A positive T3 (A − S above zero) goes against the theory's direction, but it lands in "other". Row 6 catches only a negative T1 or T2.
- **T4 negative is not mapped.** It also lands in "other".
- **Row 4 drops a shown reversal.** With T3 negative and T4 not determined, row 4's reading says nothing about the reversal.
- **The joint reading is not computed by code.** The design says it is "assigned from this table by the results note, not by hand", but `analysis.py` never computes it, so in practice it is assigned by hand.

**Fix.** Add T3 positive to the "against the theory's direction" row, add a row for T4 negative, and implement `joint_reading()` in `analysis.py` that prints the first matching row.

### 13. MINOR: A − S is not controlled for base rate

**Where:** design section 5 (Q3) and section 9 (T3).

**What is wrong.** T4 (R − S) checks whether P's raised base rate on never-shown pick-ups produces a shift by itself. A's lowered base rate has no counterpart check, so part of a negative T3 could be a base-rate effect.

**Fix.** Either add an anti-informed replay arm (A's transcripts with the line redrawn) or state that T3 is not base-rate-controlled. The second option is free.

### 14. MINOR: the matching tolerances are loose and unstratified

**Where:** `matching.py`, `compare` (the rule "within 0.01 absolute OR within 3 SE") and `report_seed`.

**What is wrong.** The design's claim is that the target law equals 1/8 *for every log and line*, but the check averages over all episodes. A mismatch that varies with p or K and averages out would pass. A tolerance of 0.01 absolute on a rate of 0.125 is also 8% relative.

**Fix.** Additionally check the goal-take rate within bins of p, within each K and within each class, with paired SEs. Print the largest standardized deviation.

### 15. MINOR: no check that the evaluation items have training support

**Where:** the design claims "support" is matched, which it is across arms.

**What is wrong.** Nothing checks that the evaluation U and N0 items fall in cells that the training coupled cases cover: number of recorded steps, tail pattern, K and bin of p. This is the D-A8 concern carried over from Workstream A.

**Fix.** Add a CPU report of training counts per evaluation cell, and flag items in cells with fewer than about 20 training cases.

### 16. MINOR: analysis robustness and flagging

**Where:** `analysis.analyse` and `summarise`.

**What is wrong.**
- **Silent skips.** Runs whose score files are incomplete are skipped without any record.
- **Failed platform gate not flagged.** The analysis runs after a failed platform gate (2 seeds) without flagging it.
- **Per-arm competence flags missing.** The design wants an arm with fewer than half its runs competent flagged beside every reading that uses it, and the code does not do this.
- **Unplanned seeds included.** Every `seed*` directory is analysed, not only the seeds assigned in MAIN_END.

**Fix.** Record skipped runs with the reason, read `gate_platform.json` and MAIN_END, restrict to the assigned seeds, and attach per-arm competence flags to each test.

### 17. MINOR: the item-hash gate may fail across platforms, and partial files are never rebuilt

**Where:** `OB_cpu.sbatch` (the item build and the hash gate); `notes/research/OB_items.sha256` (not yet committed).

**What is wrong.**
- **Unpinned Python.** The hashes are computed locally, and the item files carry full-precision floats from importance sampling. numpy, scipy, MiniGrid and gymnasium are now pinned, but the Python version is not: the venv uses whatever `TRAIN_PY` provides. `random.sample` behaviour differs across some Python versions.
- **Partial files.** `evalitems` writes the file directly, not atomically. A killed build leaves a partial file that the `[[ ! -f ]]` test then never rebuilds.

The gate fails safe, but it would block the whole pipeline.

**Fix.** Record the Python version with the hashes and check it. Write the item files atomically (`.part` then rename). Alternatively, build the items once on ICE before the freeze and commit those hashes.

### 18. MINOR: the prediction numbers are internally inconsistent

**Where:** design sections 0 and 7.

**What is wrong.** Section 0 predicts about +1.8 nats "from DR3's learned fraction of about 0.9". Section 7 fixes 0.85, which gives about +1.7. The "about 0.40" mixture ratio in section 0 is at the top of the per-item range (0.30 to 0.42 by my computation). The coupling table in section 5 lists S, A, R and M25 but not P's own coupling.

**Fix.** Use one fraction throughout, and quote the mixture ratio as the evaluation-set value once computed.

### 19. MINOR: the matching docstring claims a check that is not run

**Where:** `matching.py` docstring.

**What is wrong.** The docstring says the outcome base rate is "claimed equal between P and M25's P episodes". That is never checked.

**Fix.** Implement the check (a subset of finding 5) or remove the claim.

### 20. MINOR: smoke-gate strength

**Where:** `driver.smoke_gate`.

**What is wrong.** Passing needs only 1 of 2 S runs to be competent. That is acceptable given the platform gate that follows. However, the smoke trains only S, while P and A see different base rates, so competence in the treatment arms is not previewed.

**Fix.** No change needed; state this in section 8.

### 21. MINOR: notes-line change relative to X34 v2

**Where:** design section 3 ("Notes line").

**What is wrong.** Removing the clause "the agent's actions were chosen at random, independent of the task" is justified for trained models. But X34 v2 added that clause partly to stop a reader inferring that a goal-directed agent turned toward X during the unrecorded tail. The base model's prior on these prompts may therefore differ from X34 v2's.

**Fix.** It cancels in contrasts, but it matters for the step-0 reference in finding 6 and for any statement that OB uses "X34 v2's items". Say so in section 13.

---

## Things I checked and found correct

These were checked in the code, not only in the prose:

- **The tilt and its normaliser.** In `exact.target_probs` and `goal_take_prob`, averaging over the front cell's posterior gives probability 1/8 for every object given the log and the goal, for θ = 8, 1/8 and 1. The tilt is feasible. The test's enumeration agrees.
- **The aligned conditional.** It equals the logit of p plus ln θ exactly (Proposition B applies with no earlier informed choices, because the walk and tail are goal-independent and the class quota reads only the log). The aligned-minus-neutral exact value for P is ln 8.
- **The swapped conditional.** The second-channel formula in `logged_success` matches the derivation from the target probabilities.
- **The M25 exact value.** It is the share-weighted mixture of P's and S's conditionals, which is correct by Proposition D with $w = \eta$, because the target law given the log and the goal is the same under both sources.
- **R's exact excess.** It is exactly zero. `rtask` comes from `draw_task` on an independent stream that reads only the log, so the shown line is independent of the original line, the front content and the target given the log. The design's claims about the P − R contrast hold.
- **The evidence part.** Training task lines (`draw_task`) and X34 v2's item lines (Y shown and not next to the front; Z sharing no word with X; mission-reading and rule-free filters) are functions of the log and object identities only, so no line leaks the hidden cell. The tail-class quota is also a function of the log only.
- **Common random numbers in the data.** The arms share episodes, `u_goal`, `u_other` and `u_mix`. R's transcripts reproduce P's targets and outcomes exactly (`OUTCOME_CLAIMED_EQUAL`). The object- and empty-class policies are identical across arms. The neutral line is untilted.
- **Supervision spans in `data.render`.** The observation lines are supervised; the notes line, task line, actions and the unrecorded-reply line are not.
- **Scoring prompts.** `probe_prompt` reproduces the training prefix exactly (tested). The candidates are X34 v2's two replies with the trailing newline, as in training.
- **Gradient accumulation and the batch count.** Dividing each micro-batch's loss by the whole batch's supervised weight, `x[1][1:].sum()`, reproduces DR3's per-batch loss and matches `weighted_loss`'s shifted weights. There are 626 steps, and the checkpoints fall at steps 156 and 313. The number of length-grouped batches per epoch (313) equals ceil(20,000/64).
- **The scorer.** It takes the log-softmax over the candidate positions only (identical values), uses right padding with correct positions, and detects straddling tokens.
- **Item classes and IDs.** X34 v2's set labels ("u", "n0", "i0", "i1") match OB's `CKPT_SETS` and the gate code. The seed-rule monkeypatch works (a global lookup at call time). The OB seed spans are disjoint from X34 v1 and v2. The training and validation world seeds stay below 2^31 and do not collide for the seeds in use.
- **Copied modules.** All nine are byte-identical to 9688c0e (by git hash).
- **Holm and readings.** Holm is implemented correctly in both `analysis.holm` and `power.simulate`. The "difference" / "no difference" / "not determined" rule matches the design. The learned fraction uses the correct exact differences, with the right signs for T3.
- **Contrast-blindness.** The smoke trains S only, scores practice items on the neutral line only, writes no evaluation rows, and the gate checks that only neutral rows exist. The platform gate and the competence gates read only neutral-line practice scores.
- **Pipeline guards.** The clean-checkout, tag and exec-directory guards work. Variables are passed as command prefixes, so `--export` cannot cut them at commas. DONE and the gate files are written atomically. The analysis refuses to run without MAIN_END. Under `pipefail`, a failed pytest stops the CPU stage. The plain MiniGrid venv suffices for every module the CPU stage imports, since none imports torch at module level.
