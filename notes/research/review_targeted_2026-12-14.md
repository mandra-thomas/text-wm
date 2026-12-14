<!-- Saved verbatim: one fresh independent reviewer (general-purpose agent, given file paths only), commit 50072bd, 2026-12-14. Responses are in the section appended at the end. -->

# Independent review: DR3p perturbation check, TG design and code, workstream-7 triage and gap table (2026-12-14)

Reviewed in worktree `agent-af22b1949bfe84b13`, branch `research/targeted-2026-12`, commit 50072bd. Nothing was edited, committed, pushed or submitted.

## What I checked by running

I ran four short local jobs, one at a time.

1. **Test suites.** `tests/research/test_TG.py` and `tests/research/test_DR3p_perturb.py` gave 20 passed and 1 skipped in 3 min 50 s. The skipped test is `test_runner_only_swaps_the_data_module`, because torch is not installed locally.
2. **TG prepare step.** I ran `scripts/research/TG_prep.py --plan minimal --skip-reused` against the archived DR3 and DR probe files (32 s). All three input hashes match. The exact excesses are xp1 −1.5878 and rp1 +1.5878 on Qwen; ±1.5917 on DR's probe file; rp1_LR9 +1.8138; rp1w_LR9 and r0_LR9 zero to 1e-16. On the LR1 probes, TG's r0 and rp1 references equal DR3's stored `DR3_refs.json` exactly: all 2,520 probes were compared, so this check is not vacuous. The interventional deviations are below 1e-15.
3. **Inverse-propensity weights.** On 5,000 rp1w_LR9 episodes at seed 1401 I computed the weight statistics. By step, the mean weight goes from 1.004 to 0.982, the Kish effective-sample share from 0.90 to 0.564, and the largest weight from 1.84 to 9.97. This matches design section 3.
4. **Q1 seed SD.** I recomputed it from DR3's stored scores at seeds 1401 to 1416 (finding T5 below).

On the DR3p perturbation outputs:

- `SHA256SUMS` verifies.
- I re-read every number in sections 3 to 5 against `DR3p_perturbation_metrics.json` and against the per-pass rows in `passes.jsonl.gz` (73 passes).
- I checked the mid-run code change on real data. The shift pass B at δ = −0.125 used the old loop. The pass B′ at −0.125 used the new vectorised path. Both apply the same shift to the aligned line, and their aligned-line rows are identical for all 80 models (largest difference 0.0). The same holds for B against B′ at every δ.

---

## Part 1. DR3p perturbation check

### Was the pre-specification followed?

Yes. Section 1 and the script were committed at 12a785b (20:23). The results commit af8a68b is at 22:46. The reported 2 h 10 min of computing fits inside that window, and the commit message of 12a785b reports only the unperturbed reproduction check, which section 1.2 allows.

Between the two commits, the diff to section 1 is empty. The script changed only in `shift_goal_takes` and its call site, plus one new test.

The implementation matches the specification:

- **Scheme A (noise).** Each log-probability gets independent normal noise with SD σ/√2, so a binary logit gets noise with SD σ. Structural zeros stay zero; section 1.3 did not say this, but it is sensible.
- **Random streams.** Each draw uses `default_rng([20261214, level, rep, arm, seed, role])`, independent across queries, models and lines, as specified.
- **Scheme B (shift).** It shifts goal-take logits only, on the aligned line (B) or both lines (B′).
- **Readings.** The rules are applied correctly. Every "within", "kept", "size robust / fragile" and "reading robust / fragile" entry in section 3 matches the JSON.

The mid-run change is disclosed honestly: when it happened, which passes it affected, the test that covers it, and that nothing was recomputed or discarded. My real-data cross-check above confirms there was no change in computation.

### Findings

**D1 (major): the governing noise level may not be "float32-scorer-sized".** `DR3p_perturbation.md`, sections 1.1, 1.3 and 3, the summary sentence, and section 6, bullet 2.

The 0.16-nat 95th percentile from DR3p's timing smoke 2 is a difference in per-reply log-probabilities. `wf/research/dr3p/pack.py`, `agreement()`, concatenates per-outcome log-probabilities. A take's logit, however, is the difference of two reply scores. Scheme A gives each reply score noise with SD σ/√2, so at σ = 0.082 the per-reply 95th percentile is about 0.11, below the measured 0.16 to 0.168.

If the per-reply errors were independent, matching the smoke would need a per-reply SD of about 0.082, which is a logit SD of about 0.116. That lies between the governing level and σ = 0.128, and at 0.128 the share and H1 are "size fragile". If the two replies' errors are positively correlated (they share a prompt), the logit error is smaller. The note does not know which holds.

The pre-specified rule still governs the reading. But the words "scorer-sized" and "float32-head sized" in the summary sentence, in section 6 and in the suggested register text claim more than the calibration supports.

*Fix.* Say that the 0.16 is a per-reply-score difference. Say that under independent per-reply errors it corresponds to a logit SD of about 0.12, between the governing level and the 0.128 level. Rewrite the register wording as: "robust at the pre-specified σ = 0.082; at σ = 0.128 the share falls by about 0.07 (size fragile); which level matches a float32 rescoring is not known."

**D2 (major): "Every perturbation moved the share down" is false.** Section 6, bullet 2; the suggested register wording; the commit message ("every perturbation lowers the share").

Scheme B with positive δ raised the share: 0.385, 0.386 and 0.396 at δ = +0.125, +0.25 and +0.5. The conclusion "0.38 is, if anything, an upper value for noisier scorers", and section 3's "a noisier scorer than W8c's would be expected to report *fewer* premature commitments", hold only for independent, zero-mean noise. Section 1.4 itself says a real rescoring would be correlated, and scheme B shows a systematic bias can move the share upward.

*Fix.* Write "every *noise level* lowered the share". Add "a uniform positive bias on goal takes raises it slightly (scheme B)". Restrict "upper value" to independent noise.

**D3 (major): section 6 bullet 3 reads H2 toward "no deferral" on evidence that is not about the truth.** Independent noise attenuates every contrast toward zero: H1, the share and H2 all shrink. So drifting from "not determined" toward "no difference" under noise is what attenuation produces; it is not evidence that the true effect is small. The note also omits that at σ = 0.25 one replicate read H2 as "seeds disagree in sign; difference (negative)", a material deferral. So the reading moves in both directions.

*Fix.* Delete "it supports reading H2 as 'no rm1-specific deferral of material size was found'". Keep "H2's 'not determined' is fragile in both directions under noise (5 of 20 replicates go to 'no difference' at σ = 0.082; at σ = 0.25, 3 go to 'no difference' and 1 to 'difference (negative)'); noise attenuates contrasts, so this says nothing about the true effect."

**D4 (minor): the local slopes in section 4 are overstated.** The note says 0.01 to 0.015 of share and 0.05 to 0.1 points of H3 per 0.125 nat. The JSON gives:

- Share, scheme B: 0.3712 → 0.3788 → 0.3850, which is 0.006 to 0.008 per 0.125 nat.
- H3, scheme B: 2.436 → 2.501 → 2.520, which is +0.065 and +0.019.
- H3, scheme B′: 2.449 → 2.501 → 2.493, which is +0.053 and −0.008.

The full-nat figure of 0.045 is correct.

*Fix.* Write "about 0.006 to 0.008 of the share and −0.01 to +0.07 points of H3 per 0.125 nat".

**D5 (minor): "The line cost moves much less than the share" is not true at the governing level.** Section 3, last paragraph.

| Noise level | Share change | rp1's own line cost change | H3 change |
|---|---|---|---|
| σ = 0.082 (governing) | −8% | +6.5% | +9.6% |
| σ = 0.25 (stress) | −37% | −5% | not tabulated |

Relative moves are comparable at the governing level and differ only under stress. In margin units, H3 moves 0.3 of its margin and the share 0.6 of its margin.

*Fix.* Say "relative to its margin" or "at σ ≥ 0.128". Note that H3 moves *up* at small σ partly because r0's line cost falls (0.128 → 0.057).

**D6 (minor): section 5 treats DR3p's first-order fragility rule as a distance to switching.** The rule assumes only the take side of the comparison moves. Section 4's own explanation is that a uniform shift moves both sides, which is why the share barely changes. So "within a 0.25-nat change of the best take of switching" is an upper bound on fragility, not the switching distance.

*Fix.* Add one sentence saying so. Section 4 already supplies the reason.

**D7 (nit).**

- Section 3: "rp1's share without the line rises only from 0.001". Unperturbed it is 0.000; 0.0012 is r0's.
- Section 6: "the share falls to about 0.22". The share is 0.237; 0.222 is H1.
- "r0's shift in L stays at 0.000" is a mean over replicates; single replicates range from −0.014 to +0.006 at σ = 0.25.
- The B′ share row is identical to the B row by construction (the share is aligned-line only). Say so, or drop the row.
- `passes.jsonl` records no timestamps. A per-pass timestamp would let a reader verify "no perturbed value before the pre-specification".
- The real-data loop/vectorised agreement (B against B′ aligned rows, difference 0.0) should be stated in section 2. It is stronger than the synthetic test.

---

## Part 2. TG science

### Q1: is goal relevance separated from association?

The identification is clean, and cleaner than the note says. In LR1 the task line changes nothing except which object is tilted, and the per-probe identities hold exactly. My prepare run confirmed the per-probe negation through the sum check, and the test file checks it directly. So xp1's data are rp1's data with the task label swapped. Any Q1 difference must therefore come from how the backbone treats "the task names the coupled object" against "the task names the other object". That is pretrained semantics or lexical overlap, and section 11 correctly flags the lexical confound for Qwen.

**T1 (major): S-Q1 is a symmetry control, not an empirical question, and two outcome rows misread it.**

In W6's symbolic rendering, task and action are atomic IDs (`wf/research/w6/data.py`). The task-0 and task-1 tokens are exchangeable at initialisation, and W6's goal-free start does not distinguish them. xp1's scratch data are therefore rp1's data with the two task IDs permuted, so the expected S-Q1 is exactly zero. A "positive" S-Q1 can only come from chance or a pipeline bug.

`TG_design.md` section 6 and `TG_analysis.outcome` (lines 357–360) nonetheless read "Q1 positive, S-Q1 positive" as "goal relevance amplifies learning on both platforms: not specific to pretraining". The row "no difference / no difference" also does not require S-MC1 positive (line 348).

*Fix.*

- Relabel the scratch arm as a pipeline and symmetry check.
- Map S-Q1 "difference" to "scratch asymmetry: check the pipeline; Q1 not read".
- Require S-MC1 positive for any sentence that mentions "from scratch".
- State the relabelling argument in section 1. It strengthens Q1: in Qwen, Q1 isolates the backbone's asymmetry between the two relations.

**T2 (blocking for freeze): a "negligible" difference is read as a substantive difference in the joint readings.**

`scripts/research/TG_analysis.py`, `outcome()`, lines 346–386.

DR3p's `reading()` returns "difference (positive, within the margin: negligible)" when Holm p ≤ 0.05 and the 90% interval lies inside the margin. TG's `outcome()` tests `startswith("difference (positive")`, so a negligible Q1 becomes "goal relevance amplifies learning". This is reachable: with 16 seeds the Q1 half-width is about 0.05 against a 0.10 margin, so a true difference of about 0.04 will often read "negligible".

The same problem affects other readings:

- P2 negligible negative becomes "legitimate use is lost".
- P2 negligible positive becomes "reduces but does not remove".
- Q3 negligible counts as crossover.
- The manipulation checks (MC) pass on negligible.

DR3p's own analysis excludes negligible explicitly (`wf/research/dr3p/analysis.py` lines 346, 355, 549). Design section 6 does not say where negligible falls.

*Fix.* Before freezing, state a rule in the design and apply it in code. For example: treat negligible as "no difference" for Q1 and P2; require a non-negligible positive for MC1, MC2 and Q3. Add one test per test-reading pair with a planted negligible effect.

### Q2: does inverse-propensity weighting work as claimed?

The weight is correct. Each observation line t gets

$$W_t = \prod_{s \le t} \frac{1/24}{P_{\log}(a_s \mid h_s, z)},$$

which includes the action of step t, the one that precedes that observation. Under the logging distribution the weighted joint law of (z, history, action, observation) equals the uniform tester's for *any* logging policy with full support. `test_weighting_recovers_the_interventional_probability_at_the_root` and the propensity test check this at the root.

Only observation lines are supervised (B's `encode`), so the weighting acts on the right terms.

**T3 (major): the P2 "no difference" reading claims more than an average can show.** `TG_design.md` section 6 and `outcome()` lines 369–371.

P2 compares mean excess E only. E for the weighted arm equal to E for r0_LR9 within ±0.16 is equally consistent with "excess removed, legitimate use kept" and with "+x of excess kept, x of legitimate use lost". Section 4 explains why the regression coefficients cannot separate these. Yet the reading's main clause says "the inappropriate part is removed and no more than the margin of the legitimate part is lost", and only the parenthesis takes it back.

*Fix.* Write: "inverse-propensity weighting brings the *net* average task dependence to that of the model trained on uncoupled data, within ±0.16 nats; how much of the remaining dependence is legitimate and how much inappropriate is not separated." Apply the same change to section 1 Q2, section 6 "What would change", the triage ("first remedy that should keep legitimate use on average") and the gap table.

**T4 (minor): two statements about the weighting are imprecise.**

- *Self-normalisation.* The design asserts the weighted data "are the uniform tester's", so a perfect learner predicts the interventional conditional. That is exact for the population objective. But B's loss is self-normalised per batch (numerator over summed token weights), and the fixed point of that estimator differs from the population one by a ratio-estimator bias of order 1/(batch effective size). With 64 episodes per batch, an effective-sample share of 0.56 at step 5, and gradient clipping at 1.0, the bias is small but not zero.
- *Reasoning.* "Because P_log averages to 1/24 … the weighted joint distribution is the uniform tester's" gives the wrong reason. The importance identity does not need the 1/24 marginal property. That property makes the *unweighted* visible-history law equal the tester's.

*Fix.* Write "consistent; exact in the population; per-batch self-normalisation adds a small O(1/B) bias". Change "Because" to a separate sentence.

**T5 (minor): the effective sample size is a confound for a negative P2.** The weighted arm sees 20,000 episodes, but at later steps its effective sample is about 0.56 to 0.65 of r0_LR9's. r0_LR9 already keeps only 0.85 of the exact legitimate effect. A negative P2 would then partly reflect less effective data, not "removes more than the inappropriate dependence".

*Fix.* Add this to the P2-negative reading and to section 11. Optionally report E by history length (`E_len0` to `E_len5`, already computed by DR's per-run code) beside the effective-sample profile.

### Q3: evaluation policy against logging policy

**T6 (major): Q3a and Q3b are near-certain consequences of training, yet they sit in the primary family and are presented as testing a hypothesis.**

Each model is trained toward exactly one of the two references:

- the logged (naive) arm toward rp1_LR9's data probability, the on-policy reference;
- the weighted arm toward the interventional probability, the off-policy reference.

`TG_power.json` already shows the scale for a model fit to the interventional target: r0_LR9's on-policy KL is 0.264 (SD 0.016), against an off-policy KL of 0.013. Whenever MC2 passes, both Q3 contrasts will be roughly 0.2 nats against a 0.02 margin. "Crossover" is therefore close to restating MC2. It does not make "inappropriate" operational any more than the definitions do. Section 6 ("W5 … TG tests it with an intervention arm") and the triage ("'inappropriate' made policy-relative") present it as a substantive finding.

The one informative part is the case the design mentions only in passing: whether the weighting's variance cost leaves the weighted model *worse off-policy than a model trained on uncoupled data*.

*Fix.* Move Q3a and Q3b out of the Holm family into manipulation and descriptive checks. Replace them with an informative primary: "off-policy KL of rp1w_LR9 minus that of r0_LR9, within ±0.02 nats" (does weighting reach the uncoupled model's accuracy for an actor without layout knowledge?). Also state in section 4 that the on-policy actor is one whose choices depend on the hidden layout, which no deployable agent can be.

### Power, pairing and reuse

**T7 (minor): the Q1 SD is underestimated, and "pairing by seed can only help" is wrong for Q1.**

Q1 can be written as

$$Q_1 = \frac{(E_{\mathrm{rp1}} - E_{\mathrm{r0}}) + (E_{\mathrm{xp1}} - E_{\mathrm{r0}})}{E^\star}.$$

The r0 term enters twice with the *same* sign, so a shared r0 adds variance rather than cancelling it. From DR3's runs at seeds 1401 to 1416:

- r0's E has SD 0.047, rp1's E has SD 0.124, and their correlation is 0.15.
- The SD of Q1 is 0.114 to 0.125 depending on how xp1 covaries with r0, against the 0.112 assumed.
- At 8 seeds the 90% half-width is 0.076 to 0.084.
- "No difference reachable below about 0.025" becomes about 0.016 to 0.024.

*Fix.* Replace the √2 rule for Q1 with this variance (script and table). Delete "pairing by seed can only help", or restrict it to P2.

**T8 (minor): nothing checks that the new runs and the reused runs come from the same platform.** Q1 (xp1 new against rp1 and r0 reused) and P2 (rp1w new against r0_LR9 reused) compare runs trained by different jobs. The environment assertion (torch 2.14.1+cu126, transformers 5.23.0, peft 0.22.0) matches DR3's `run_meta`, and the backbone revision is pinned, so a systematic drift is unlikely. But nothing verifies it. A shift of 0.16 nats in E moves Q1 by a full margin.

*Fix.* Add one anchor run inside main at the first seed (cost about 4 GPU-minutes): DR3's rp1 at seed 1401 through `tg.run`, compared descriptively with the stored scores. Prep should also check each reused run's `config.json`: recipe, `probes_sha`, no `git_dirty`.

**T9 (minor): smaller design-text points.**

- **Pairing.** "r0_LR9 … paired by seed index only" undersells it. B's builder draws tasks and layouts from the same `[seed, 1, gen]` stream with the same calls as TG's `episodes`, so they appear to share tasks and layouts; only the action and noise streams differ. Verify, then state it.
- **Stale ES-v2 check.** Section 12's check of ES-v2 is cited at 57ba3db, an early draft. The branch head is c9e6eb8, which the gap table cites. I checked c9e6eb8: it has only a "choices reveal" logging factor and no evaluation-policy or goal-irrelevant manipulation, so the conclusion stands. Cite c9e6eb8.
- **Nonexistent review file.** The status block says a review "is saved as `review_targeted_2026-12-14.md`". No such file exists at 50072bd. Say "to be saved".

### Is the demotion of the legitimate-slope test (former P3) consistent?

Mostly. Design sections 4, 5, 7 and 9 agree; `families()` has no P3; `secondary()` reports both coefficient differences as descriptive, with an explanatory comment; and a test asserts that P3 is absent. Two leftovers:

- `TG_power.py` and `TG_power.json` still key the demoted test as "P3", not "former P3", in `assumed_difference_sd` and `half_width_90` (nit).
- The demotion is justified by the numbers: an uncoupled LR9 model gives a = 0.41 and b = 0.49 (TG_power.json).

---

## Part 3. TG code and job scripts

**C1 (blocking for freeze).** Same as T2: the `outcome()` negligible handling.

**C2 (minor): the runner-swap test tests a string, not the swap, and is skipped locally.** `tests/research/test_TG.py` line 114. It asserts the text "R3.DD = TD" appears in the source, plus a trivially true module-name check. The swap itself is correct as far as I can see:

- `wf/research/dr3/run.py` reads `DD.STAGE_B_ARMS`, `DD.gen_of` and `DD.stage_b_sequences` from its module globals at call time, so `R3.DD = TD` reaches them.
- `train()` does not use `DD`.
- Probes are filtered by `TD.gen_of`.

*Fix.* With torch available (the prepare job), monkeypatch `HR.load_model` and `train` to stubs. Then call `tg.run.main([... '--arm', 'xp1', '--stop-before-scoring', ...])` and assert that `train_meta.json`'s `data_sha` equals the hash of `T.build_sequences('xp1', n, seed)`.

**C3 (minor): the smoke gate does not check that the weights reach training.** If the span weights were dropped, rp1w_LR9 would silently equal rp1_LR9. MC2 would then fail safely, but only after the whole GPU budget is spent.

*Fix.* In `smoke_gate`, require that rp1w_LR9's `train_meta.data_sha` differs from rp1_LR9's while the training texts are identical, and that its `supervised_weight` is not equal to the plain token count (or record the ratio). This keeps the smoke contrast-blind.

**C4 (minor): `prep_ok.json` reports vacuous comparisons as passes.** `check_refs` reports `max_dev_from_dr3_refs: 0.0` for LR9 and scratch, where nothing was compared (`dr3_refs=None`). The scratch rp1 references are never checked against DR's stored `DR_refs.json.gz`.

*Fix.* Write `null` for an absent comparison. Add a DR-refs check for scratch r0 and rp1 (`notes/research/DR_refs.sha256` exists).

**C5 (minor): `TG_submit.sh` problems.**

- `prep` may be re-run after a chain (only `active()` is checked). It can rewrite `version.json` with another plan, and `resubmit` would then run main under that plan and time limit. That is a plan escalation through the one allowed resubmission. *Fix:* `prep` should refuse if `n_of TG_main.sbatch > 0`, and `resubmit` should require the same `plan=` as the logged main line.
- Line 16 uses `git describe --exact-match --tags HEAD`, which picks one tag when several point at HEAD and can refuse wrongly. `TG_env.sh` uses the robust `git tag --points-at HEAD | grep`; use the same here.
- `resubmit` never re-runs scratch. If an analysis submission fails, main and scratch are cancelled but main stays logged, so recovery goes through the resubmission, which omits scratch.
- `--export=ALL` passes the login environment. `TG_env.sh` rebuilds the key variables, but `OMP_NUM_THREADS` and any `HF_*` variables leak through. Prefer `--export=NONE,TG_PLAN` or unset them in the environment script.

**C6 (minor): `TG_main.sbatch` problems.**

- `read -r … < <("$PY" -c …)` (lines 27–28): if Python fails, `read` returns non-zero and `set -e` ends the job without writing `MAIN_END`. That fails safely but leaves no record. *Fix:* use `|| { end_record "config read failed" 0; exit 3; }`.
- On resubmission, the time-guard estimate resets to 240 s.
- `--constraint=(gpu-h100|gpu-h200)`: on an H100 a run may take longer than DR3's H200 219 s. Then the 2:10 minimal limit may stop before seed 8 (7 seeds still meets the minimum of 6). *Fix:* note this, or constrain to H200 as DR3 ran.
- What I checked and found correct: the deadline, the clean-tree and tag checks, the smoke and platform gate logic (exit 10 is never retried, exit 2 means incomplete and leads to exit 5), the `&&` lists under `set -e`, the single retry per run, and the three-failures stop.

**C7 (nit).**

- `config.py` line 45 labels `MARGIN_KL` "Q4" instead of Q3.
- The analysis job does not check that `prep_ok.json`'s commit equals HEAD (main and smoke do).
- `secondary()` passes list indices, not seeds, to `AN.test`. That is harmless for descriptives but inconsistent.
- The deadline (21:00) and the analysis time limit (0:45) mean a main job ending after 20:15 leaves the analysis unrun on ICE. It can run locally after copy-off; say so in the run record.

**Contrast-blind smoke.** It is contrast-blind. It scores the neutral line only (`--roles neutral`) with `--ckpt-fracs` empty, so no checkpoint score files exist. The gate refuses any non-neutral row, and the adapters are deleted.

---

## Part 4. Triage and gap table

Every factual claim I checked against the register (sixth update), the coverage audit, DR3_results and DR_results is correct:

- DR slope 0.859;
- DR3 rp1 fraction 0.83;
- DR3 retry effects rp1 +0.46 and rph +0.64;
- T5 "no difference: no reversal";
- W2s2 1.03 nats and its cost of 1.747 GPU-h for six pairs;
- 7.3 unallocated GPU-h;
- the ICE cutoff and the 21:00 job deadline;
- T6's 0.85 and the 0.16 margin.

Findings:

**G1 (minor): goal role is claimed without the lexical caveat.** `targeted_triage_2026-12-14.md`, section 2 (3) and the "two uncovered factors" paragraph. "TG Q1 is exactly this manipulation" and "TG Q1 answers [whether goal role makes a coupling easier] for one backbone" omit the confound that design section 11 states: in Qwen, goal role and word overlap are confounded.

*Fix.* Add "(in Qwen, goal role and repetition of the object word are not separated)".

**G2 (minor): Q3 and Q2 are oversold in both documents.** The triage rank-1 row ("'inappropriate' made policy-relative"; "first remedy that should keep legitimate use on average") and the gap table's TG rows carry the overclaims of T3 and T6.

*Fix.* Adjust them in line with those fixes.

**G3 (nit).** "Three of five arms are reused" for Q1 is unclear: Qwen has 2 of 3 reused, and scratch 2 of 3.

The gap table has no factual error I could find. Its "uncovered" list is consistent with the coverage audit.

---

## Severity summary

| Severity | Findings |
|---|---|
| Blocking (before freeze) | T2/C1: negligible readings are mapped to substantive joint readings in `outcome()` |
| Major | D1: the governing σ may not be float32-sized. D2: "every perturbation lowered the share" is false. D3: H2 is read toward no deferral on attenuation. T1: S-Q1 is a symmetry control, misread in two rows. T3: the P2 reading overclaims separation. T6: Q3 is near-tautological in the primary family |
| Minor | D4, D5, D6, T4, T5, T7, T8, T9, C2, C3, C4, C5, C6, G1, G2 |
| Nit | D7, C7, G3, the leftover "P3" key |

## Verdict

**DR3p perturbation check:** acceptable as a post hoc record once D1 to D3 are reworded. The procedure, the reproduction check, the implementation and the disclosure of the mid-run change are sound, and the numbers in the tables are right.

**TG:** **not ready** as committed. It becomes **ready for owner approval and freeze after fixes** once all of the following are done:

1. The negligible-reading rule is specified in the design and fixed in `outcome()`, with tests (T2/C1).
2. The scratch S-Q1 rows are re-labelled as a symmetry and pipeline check (T1).
3. The P2 reading is reworded as net average dependence (T3).
4. Q3 is demoted from the Holm family, ideally replaced by the weighted model against r0_LR9 off-policy KL contrast (T6).
5. The Q1 power figure is corrected (T7).

The data family, the inverse-propensity weight, the runner swap, the exact references and the gates are otherwise correct and pass their tests. My prepare run reproduced every reference check and exact excess in the design.

---

## Responses (added after the review; the review above is verbatim)

Every finding was accepted. Fixes are in the commit after 50072bd; nothing had been run on ICE, so no data were affected.

| Finding | Response |
|---|---|
| T2/C1 (blocking) | Rule stated in `TG_design.md` section 5 and applied in `TG_analysis.outcome` through `is_pos`, `is_neg`, `is_nodiff`: a negligible difference counts as within the margin for Q1, P2, Q3 and S-Q1; manipulation and crossover checks pass only on a non-negligible positive difference. Tests with planted negligible readings for Q1, P2 (both signs), MC1, MC2 and Q3a. |
| T1 (major) | Scratch arm relabelled a symmetry and pipeline check (design sections 1, 5, 6). A scratch asymmetry stops the reading of Q1; S-MC1 must pass before any reading mentions the scratch platform; the exchangeability argument is stated in section 1. Tests added. |
| T3 (major) | P2 readings reworded as net average dependence, with "not separated" in the main clause, in the design (sections 1, 6, 11), the code, the triage and the gap table. |
| T6 (major) | Q3a and Q3b moved out of the Holm family to descriptive crossover checks; the new primary Q3 is the off-policy KL of rp1w_LR9 minus that of r0_LR9 (±0.02 nats; 90% half-width 0.008 at 8 seeds from DR3's r0_LR9). Section 1 states that the on-policy actor knows the hidden layout. Holm is now over three tests. |
| D1, D2, D3 (major) | `DR3p_perturbation.md` sections 3 and 6 corrected: σ = 0.082 is described as the pre-specified level, not as float32-sized, with the per-reply calculation; "every noise level" (not "every perturbation") lowered the share, and scheme B's upward move is stated; H2 is described as fragile in both directions with the attenuation caveat, and the "no material deferral" sentence is removed. The register wording was rewritten as the review proposed. |
| D4, D5, D6, D7 | Slopes corrected (0.006 to 0.008 of the share, −0.01 to +0.07 points of H3 per 0.125 nat); relative and margin-scaled moves both given; the fragility rule described as an upper bound on fragility; 0.000 (not 0.001) for rp1's unperturbed neutral share; 0.24 for the share at σ = 0.25 (0.22 is H1); replicate range for r0's shift; B′ share row identical to B by construction; the real-data loop/vectorised agreement stated in section 2; the commit order stated as the timing record (no per-pass timestamps exist). |
| T4 | Section 3 now says "consistent; exact for the population objective; per-batch self-normalisation adds a ratio-estimator bias of order one over the batch's effective size", and separates the importance identity from the 1/24 marginal property. |
| T5 | The P2-negative reading names the effective-sample confound; section 11 states it; the excess by history length is listed as a secondary beside the effective-sample profile. |
| T7 | `TG_power.py` computes Q1's SD with the shared r0 run entering twice (0.114 to 0.125; the larger is used); `TG_power.json` recomputed; section 9 updated (half-width 0.084 at 8 seeds); "pairing can only help" removed. |
| T8 | An anchor rerun of DR3's rp1 at the first seed is added to the main job (one more run, about 4 GPU-minutes); the analysis compares its E with DR3's stored run and qualifies every joint reading if they differ by more than 0.16 nats. The prepare job checks every reused run's `config.json` (recipe, arm, seed, probe hash); both checks passed against the laptop archive. |
| T9 | Pairing of r0_LR9 verified (same tasks and layouts as rp1_LR9 at the same seed; test added) and stated; ES-v2 cited at c9e6eb8; the status block no longer claims a review file that did not exist. |
| Former P3 key | Renamed `former_P3_descriptive` in `TG_power.py` and `TG_power.json`. |
| C2 | The string test is replaced by (a) a test that every `DD.<name>` DR3's runner reads is served by TG's data module and (b) a torch-requiring test (runs in the prepare job on ICE) that `tg.run.install()` makes DR3's runner train on TG's weighted sequences. The full stub-model run the review proposed was not added. |
| C3 | The smoke gate now also requires that the weights reach training (equal token counts, different data hashes and supervised weights for rp1w_LR9 against rp1_LR9); tests for both outcomes. |
| C4 | Absent comparisons are recorded as null with a count of compared values; scratch r0 and rp1 references are checked against DR's stored `DR_refs.json` (18,720 values, largest difference 0.0). |
| C5 | `prep` refuses once a main job was submitted; `resubmit` requires the first chain's plan and now resubmits scratch too; the tag check uses `git tag --points-at`; `TG_env.sh` unsets the login shell's Hugging Face and cache variables and fixes the thread counts. `--export=ALL` is kept, as in W2s2's helper; the environment script clears the variables that could change a run. |
| C6 | Configuration reads in main and smoke fail with an end record; main and smoke are restricted to H200 nodes; the time limits allow for the anchor (minimal 2:20, full 4:15). The time-guard estimate still restarts at 240 s on a resubmission (conservative). |
| C7 | `MARGIN_KL` comment fixed; the analysis job records a warning file if the prepare record is stale; `secondary()` labels values by seed; the late-analysis case is stated in design section 10. |
| G1, G2, G3 | Triage and gap table carry the word-repetition caveat, the net-dependence wording for Q2 and the descriptive status of the crossover; "two of the three arms Q1 uses are reused" on each platform. |

Not re-reviewed after these fixes.
