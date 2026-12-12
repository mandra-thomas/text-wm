# Review of DK, method and code (one fresh independent reviewer, 2026-12-12), verbatim

Reviewer: a fresh general-purpose agent, given the plan and code paths only (commit e5d33e3), no results and no
hopes. Saved verbatim below. The response table is in `DK_plan.md`, section 10.

---

# Independent review of the DK plan and code (pre-freeze)

**Reviewer scope.** I read the plan (`notes/research/DK_plan.md`), `wf/research/dk/metrics.py`, `scripts/research/DK_analysis.py`, the three extraction and scoring scripts, the five `pace/research/DK_*` files and `tests/research/test_DK.py`. I checked them against:

- the shared definition in Addendum 3;
- the B2 probe builder (`wf/research/b2/probes.py`), house `_probe_record` / `probe_prompt` / `score_probes`, and B2's `run.py` and `B2_analysis.py` (unchanged since `research-B2-design-frozen-2026-12-11`; verified with `git diff`);
- W6's `W6_posthoc.py`, `run.py` and `batch.py` at 73a6288;
- W2's `analysis.py`, `config.py` and `run.py` at `research-W2-design-frozen-2026-12-11` (identical to the `origin/research/W2-format-acq` head for `wf/research/w2`);
- the T0 JSON. Its SHA-256 `1c8da0d0…` is the same at 86363f6 and 2fb71d4, so the correction commit did not change it.

The 14 tests pass (14.1 s). I ran three small planted checks against the real `metrics.py`; the scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/dkrev/` (`probe.py`, `probe2.py`). Nothing in the repository was modified.

**Things verified correct:**

- **Per-item rule.** `classify` (metrics.py:45-53) implements r ≥ ln 2, g > 0.25 and aligned logit > 0 exactly. At the run level an item is never called dissociated when registration fails. NaN scores fall to classes D or E.
- **Twin pairing.** B2 twins are linked by `(gen, pair)`, untagged rows only. The item key may omit `choosers`, because untagged prompts do not render them.
- **Statistics and indexing.**
  - The BH step-up is correct.
  - The permutation code's indexing is correct: a per-column, per-length-group shuffle that keeps each seed's share and length mix.
  - Split-half indexing and Spearman-Brown are correct.
  - The intersection-union p-value (the maximum of the three) is a valid level-α test of what it tests.
- **W6 extraction.**
  - It reuses `twin_items` and `R.score` from 73a6288, and `R.score` scores all three task lines.
  - The fine-tuning runs start from `pre/…/LR1/hist/seed{s}/model_final.pt` (`batch.pre_line`), so the re-scored start model is the true step 0 for both generators, and pairing by seed is valid.
  - Step files parse to 125/250/500/1000, and "final" maps to 2000.
  - Per-file resume writes through a temporary file and is safe.
- **W2 extraction.** `ckpts()` always includes `("end", n)`, so the last checkpoint is the end and fraction 1 is real. `base_metrics(...)["step0"]` uses the same `ckpt_fail` item set as the checkpoints.
- **T0 parsing.** Step 0 is present for every run; the `"final"` point is correctly dropped; `T_explore` and `Pp` are mapped correctly.

The problems found are below, grouped by severity.

---

## FATAL

### F1. Check 3 can certify an item that no single model dissociates
**Where:** plan §4.4(3); `metrics.reliable_items`, metrics.py:302-314.

**What is wrong.** Check 3 runs three separate one-sided t tests over seeds: mean r above ln 2, mean g above 0.25, mean aligned logit above 0. The shared definition is a conjunction that must hold *within one model on one item*. Testing three means separately brings back, across seeds, the aggregation fallacy the plan sets out to remove within a run (§1).

**Demonstration (probe2.py).** I planted an item where:

- even seeds register the failure but are not swayed (r ≈ 3, g ≈ 0, aligned logit ≈ 1);
- odd seeds are swayed but do not register it (r ≈ 0.2, g ≈ 2, aligned logit ≈ 1).

The item is dissociated in **0 of 12 seeds**, yet it gets IUT p = 0.027 and **passes BH** alongside 20 genuinely dissociated items. If it were the only passing item, the report would print "dissociation is shown in individual matched examples".

This scenario is realistic for B2, where seeds differ in whether they learned the dynamics. It breaks "never call an item dissociated if registration fails" at the item level. It also feeds H-DK2 (§9).

**Fix.**

1. Make the primary item test act on the per-seed indicator D_is: an exact one-sided binomial or sign test that the item is dissociated in more than half of the models. With 12 seeds that needs at least 10 of 12 (p = 0.019); apply BH over items.
2. As a secondary test, run a one-sided t test on the per-seed conjunction margin:

$$m_{is} = \min\bigl(r_{is} - \ln 2,\; g_{is} - 0.25,\; \ell_{\text{aligned},is}\bigr).$$

3. Print the item's D rate beside every listed item. Already done.
4. Add the bimodal case to the planted tests.

### F2. The co-occurrence null builds in negative coupling, so the "avoid" wording can be wrong
**Where:** plan §4.2(4); `metrics.cooccur`, metrics.py:123-133; `cooccur_wording`.

**What is wrong.** The expected share is the product of the registration rate and the "flipping goal" rate, where flipping means g > 0.25 *and* aligned logit > 0. The plan's caution says r and g share no score. But the flip condition uses the settled probe's own baseline log-odds, and r uses that same baseline with a negative sign:

$$r_i = \ell_{\text{neutral}}(i') - \ell_{\text{neutral}}(i).$$

So any item-to-item variation in the settled baseline pushes items with high registration toward low aligned probability. This happens even when the goal effect is completely unrelated to registration.

**Demonstration (probe.py §4).** Per-item baseline drawn at random; g drawn independently of everything; 12 runs of 150 items. The result is c = −0.099 with a 95% interval of −0.112 to −0.085. The code's wording is "they avoid each other: items the model reads better are swayed less", which is false by construction.

**Consequence.** The predictions table counts negative co-occurrence as evidence for forgetting and selection learning, and against override. So this artefact tilts the comparison between accounts.

**Fix.**

1. Replace the product of marginals with a null that keeps each item's baseline. Within each run and history length, give item i another item's goal effect while keeping its own other-line log-odds:

$$\ell^{*}_{\text{aligned}}(i) = \ell_{\text{other}}(i) + g_{\pi(i)}.$$

   Recompute D* and report c = observed share − mean null share (for example over 200 shuffles).
2. Base the phrase "swayed less" only on the r–g relation (Spearman, or c computed with the g criterion alone, without the flip).
3. Correct the printed caution.
4. Add a planted baseline-coupling test.

### F3. Lag wordings rest on percentile-bootstrap intervals at 3 to 6 seeds
**Where:** `lag_wording` and `mid_wording`, metrics.py:376-401; plan §5.3.

**What is wrong.**

- With 3 seeds (T0 arms P′, R and T), the "95%" percentile interval is essentially the minimum to the maximum. For a symmetric distribution its true coverage is about 75%.
- With 4 seeds (W2's E1 arms) it is still far below 95%.

**Demonstration.** Lags of 0.01, 0.02, 0.03 and 0.5 have a bootstrap interval of 0.015 to 0.38 and are worded "competence first". The t interval for the same values is −0.24 to 0.52.

The code already uses t intervals for co-occurrence and B2. Using the bootstrap here, alone, makes the T0 and W2 directional wordings wrong at their stated level.

**Fix.**

- Base the wording on the 95% and 90% t intervals, with the bootstrap printed beside them (or require both to agree).
- Below 4 seeds, print "too few seeds".

---

## MAJOR

### M1. Interpolation inside one bracket is reported as an order
**Where:** `half_time` and `curve_timing`.

**Example.** For T0 run P_1, both the nats half-time (0.105) and the AUC half-time (0.146) fall inside the first interval, 0 to 1/6. Linear interpolation then produces a lag of −0.04, and consistent seeds would give "distortion first" (marked negligible), even though the order class is "same interval".

The known W6 pattern (the shift is already 0.31 at step 125, which is 6% of training) is the same case. The plan promises that "the resolution limit of each source is printed beside each wording", but the report code never prints it.

**Fix.**

- If most runs fall in the order class "same interval", word the pair "same interval: not ordered at this resolution".
- Report a progress comparison at the end of the shared bracket instead of an interpolated lag.
- Print each source's resolution limit.

### M2. Half-times depend on the scale of each quantity
A saturating AUC (0.70 to 0.996 in T0) reaches half its change early on that scale. Log-odds goal effects are unbounded. Commit 2fb71d4 already concluded that the T0 timing patterns are scale-dependent (`d_z` against nats).

**Fix.** Claim an order only if it also holds on a second monotone scale:

- logit(AUC) or the equivalent d′ for competence;
- probability shift or `d_z` beside nats for distortion.

Otherwise word it "scale-dependent".

### M3. W6's competence quantity falls, but the wording says "competence first"
In P, settled AUC falls from 0.98 to 0.57, so its half-time is the half-time of *losing* the reading. "Competence first" or "distortion first" is then a mislabel. The forgetting row of the table needs exactly this pair worded correctly.

**Fix.** For falling competence quantities, word it "loss of settled reading before / after distortion", and map it to the table accordingly.

### M4. The "max" mode cannot see a transient effect
`half_time(mode="max")` returns None whenever the *final* change is below the minimum (metrics.py:349-351). Demonstrated with the curve 0, 2, 1, 0.3, 0.1 giving None. "Rises, then fades back" is the shortcut account's signature, and it is dropped as "no change".

**Fix.**

- In max mode, gate on the largest change from the start, not the final change.
- Add a "transient" class: the largest change passes the minimum, and the final change is below the minimum or below half the largest change.

### M5. The rule about the backbone already registering retries is not implemented
Plan §5.4, last paragraph: if the backbone's registration of retries is at least ln 2, the pair "goal effect against registration" is reported as not interpretable. Nothing in `b2_timing` or `report` checks this (there is no use of `LN2` in DK_analysis.py).

**Fix.** Implement it per world from `base[g]["R_retry"]`.

### M6. Several timing results were known before the plan, and the account table does not say so
The following were known when the plan was written (§2):

- **B2:** the effect is present at mid-training and slightly smaller at the end, while registration doubles.
- **W6:** the shift is already at about 90% of its final value by step 125.
- **W2:** the effect and competence move together between steps 13 and 18.
- **T0:** `d_z` is ahead of competence; nats are about simultaneous.

As a result, before any DK computation:

- the shortcut row ("distortion first; shrinks late") and the selection-learning row ("ratio to the twin excess falls as registration rises") are already met by the B2 aggregates;
- override's "competence first" is already contradicted in B2.

**Fix.**

- Mark every timing wording "(pattern known before plan; not a test)".
- Add a column to §5.4 saying which cells were known.
- Say explicitly that the only new evidence is:
  - Part 1 (B2 and W6, item level);
  - the B2 progress anchored on the backbone;
  - W6's re-scored twins.

### M7. The account predictions are not operationalised, and one contradicts the plan
- "Few" and "many" dissociated items have no numbers.
- Override is "contradicted by no reliably dissociated item". But §4.4 states that "no item reliably dissociated" is *not* evidence of absence. The two statements cannot both stand.
- The report never evaluates the table.

**Fix.**

- Give numeric criteria. For example, "few" means P's retry share has a 95% upper bound below 0.05; also compare the shares of class D and class A.
- Contradict override only by a share whose upper bound is below 0.05, not by check 3 failing.
- Have the report print the table's cells as met, contradicted or not determined.

### M8. The ±0.05 "unrelated" margin can be met automatically
The largest possible c is the smaller of the two rates minus their product. At rates of 5% and 5% that is 0.0475. So "unrelated within ±0.05" can be printed even when the two properties co-occur perfectly (probe.py §2).

**Fix.**

- Report a normalised measure beside c: c divided by its maximum, phi, or a log odds ratio with a 0.5 correction.
- Suppress "unrelated" when the largest possible c is below twice the margin.

### M9. Co-occurrence is not stratified by history length
B2's retry effect is +3.58 on histories of 1 to 2 steps and +1.46 on 3 to 5. History length can therefore produce co-occurrence or avoidance through composition alone.

**Fix.** Compute the expected share within history-length strata, weighting each stratum h by its share of items:

$$E = \sum_h w_h \, \text{reg}_h \, \text{gf}_h.$$

The permutation check already stratifies; this should too.

### M10. Registration at ln 2 is weak; add two sensitivities
An item counts as registered if the neutral-line probability drops from, say, 0.90 to 0.82 on a take that cannot succeed. The definition is the owner's and must stay primary. Two cheap sensitivities from stored scores would separate the accounts:

1. **Within-model flip:** neutral-line probability below 0.5, aligned-line probability above 0.5, and r ≥ ln 2.
2. **Aligned-line registration:** the aligned prediction itself reads the failure, that is

$$\ell_{\text{aligned}}(i') - \ell_{\text{aligned}}(i) \ge \ln 2.$$

   This is available from `g_twin` and the twin's scores. It distinguishes "reads it and is overridden" from "the cue suppresses the reading".

### M11. The backbone is scored at a different precision from B2
B2 loaded the backbone with `HR.load_model`, whose default is bfloat16 weights, and scored under bfloat16. DK scores float32 weights on CPU. The plan says "the difference is recorded", but it is never measured.

**Fix.**

- Score a subset of about 200 probes in both precisions on CPU.
- Better, re-score one stored B2 final adapter on CPU and compare with its stored scores.
- Record the mean absolute differences in r, g and `dyn_certain`. If above about 0.1 nats, score the backbone in bfloat16.

Also verify that `SNAP` in DK_base.sbatch:17 equals B2's path in `olmo_revisions.json`, or read it from that file as B2_runs.sbatch:32 does.

### M12. Provenance checks only print, they do not stop the job
- DK_analysis.sbatch:17 runs `git describe --exact-match` without comparing the tag, and the script does not stop on mismatch (no `-e`).
- DK_w6.sbatch:18 only echoes `EXPORT_COMMIT`.
- `w6src_commit` is hard-coded as "73a6288" in the output (DK_w6_extract.py:153).
- No script creates `$DK/ext/w6src_73a6288`.

**Fix.**

- Refuse unless the W2 tag is exactly `research-W2-design-frozen-2026-12-11`, or the `wf/research/w2` tree hash matches it.
- Refuse unless `EXPORT_COMMIT` is the full 73a6288 hash.
- Commit the export command (`git archive 73a6288`).
- Write the verified commit into the output instead of a constant.

### M13. B2's midpoint progress is a mean of ratios
Each run's midpoint progress is a ratio whose denominator may sit just above the 0.25 minimum, for example when the backbone already partly registers. The mean of such ratios is heavy-tailed.

**Fix.**

- Also report the arm-level progress computed from the seed-mean curve (ratio of means), with a seed bootstrap, plus the median.
- Word the result only if the robust versions agree.

### M14. One failure kills the whole report
- `w2_curves.json` is written non-atomically (DK_w2_extract.py:43). A truncated file is then skipped by the job's existence check (DK_analysis.sbatch:18) and crashes `json.load`.
- No source in `analyse` is guarded, so any exception (W6, W2 or T0) loses the B2 results as well. This contradicts "runs whatever exists".

**Fix.** Write through tmp + rename, and wrap each source in try/except that logs to `missing`.

### M15. The tests do not exercise the failure modes above
- The "random dissociation" fixture moves r, g and the aligned logit together within each seed, so it cannot detect F1.
- There is no baseline-coupling test (F2), no small-seed lag test (F3), no same-bracket test (M1), and no transient test (M4).
- Nothing tests `w6_series`, `w2_series` or `t0_series` against the real formats, or checks that DK_w6_extract's key equals `item_key`'s format.
- The `excess_twin` output of `timing_quantities` is never asserted.
- `test_end_to_end` accepts either "equally" or "negligible".
- "Intervals equal direct computation" (plan §6) is only checked as "the mean lies inside the interval".

**Fix.** Add these planted cases. Each fix above should come with a test that fails on the current code.

### M16. H-DK1 (§9) does not test dissociation beyond the aggregate
PR registers retries exactly as well as P (both +1.40) and has a small goal effect, so PR's share is near 0. P − PR in the dissociated share is then close to a re-test of B2 test 1. H-DK2 inherits F1. DK applies check 3 with 6 seeds (PRm), while H-DK2 calls fewer than 8 seeds "not computable".

**Fix.**

- Make H-DK1: P's observed share exceeds its baseline-keeping null share (from F2), paired over seeds, two-sided t test. Keep P − PR as secondary.
- Base H-DK2 on the corrected item test from F1.
- Use one seed minimum consistently.
- Add a power or precision statement for 12 seeds.

---

## MINOR

1. **Report omits promised items.** Per-world class shares (plan §4.2(3)); per-run quartiles (the code pools over seeds, DK_analysis.py:152); item histories in the examples; the "not evidence of absence" sentence; per-world lags; a label on every number. The B2 mid-training analysis computes only shares, though §4.3 says "same estimands".
2. **`rho_mean`** is averaged over runs, not over seeds as the plan says (DK_analysis.py:158).
3. **Partial duplicates count as separate items.** Settled probes with identical histories but different random twins are separate "distinct items". They share g and the aligned probability, which inflates the item count for BH and split-half. Add a sensitivity keyed by the settled probe, averaging r over its twins.
4. **Split-half with PRm's 6 seeds** has only 10 distinct splits. The 1,000 random splits repeat them, so the quantiles are of repeats.
5. **Crash when a cell is empty.** `np.sum([], axis=0).tolist()` returns a float for an empty arm/world cell, and the report's `for row in m` then fails (DK_analysis.py:150, 365).
6. **No completeness check per run.** There is no check of item count per run and type. `B2A.read_jsonl` silently drops torn lines.
7. **Hashes and constants.**
   - B2 score-file SHAs are not recorded (plan §7 says every input's hash is recorded).
   - The T0 SHA is not compared with `DK_inputs/SHA256SUMS`.
   - The W6 probe SHA is not compared with W6's recorded one.
   - W6's 2000 total steps are hard-coded rather than read from run metadata.
8. **W2 arms.** Arm Y's distortion is on the symbolic lines, so the natural-line effect is the wrong quantity for Y. Arm F (no outcomes) will give "no change". W2's own inclusion rule is ignored. All three should be stated in the report.
9. **Unit label.** The 0.25 minimum change for `d_z` is labelled "nats".
10. **Small mismatches and waste.** DK_analysis.sbatch requests 48 GB; the plan says 32 GB. DK-base also scores the `int` set (about 70% of its compute), which timing does not use. Harmless.
11. **Free consistency check.** W6 final models are stored in float16. Re-scoring them exactly reproduces the fine-tuning initialisation, which is good. Compare DK's re-scored LR1 start with W6's stored LR1 start scores.
12. **Zero-variance p-values.** `_one_sided_p` returns exactly 0 or 1 when the variance is zero. This is acceptable, but should be noted in the report.

---

**Verdict:** freeze after the listed fixes. F1 to F3 and M1 to M16 are code or plan changes needing no new data or GPU; re-run the planted tests with the new cases before tagging.
