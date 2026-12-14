# Independent adversarial review of the X34 v2 T3 power study and prompt-robustness check (2026-12-14), saved as delivered

Reviewer: a fresh subagent. It was given only file paths, the hard rules (review only, CPU only, commands under about 3
minutes, no sealed readings or scores) and a list of things to check. It was not given the author's conclusions. It
reviewed commit e0bad47. The text below the rule is its report, unchanged except that the harness's indentation was
removed. Responses are in `X34v2_T3_power.md` §6.

---

# Adversarial review of X34 v2 T3 power study and prompt-robustness check

**Scope and method.** I reviewed `git diff 7fe9f49 HEAD` on branch `research/X34v2-power` (worktree `.claude/worktrees/agent-a09362642d3528a2d`) against the base design and the two earlier reviews. I made no edits to the repository. Scratch files are only in `/private/tmp/claude-501/s/713173697456/scratchpad/review/`.

Checks run (CPU only, each under 3 minutes):
- the two new test files (19 passed in 30 s);
- recomputed every power figure quoted in the notes from `power.json`;
- recomputed all 24 within-pair correlations from the committed X1 and X2 metrics;
- recomputed the cost arithmetic;
- ran `simulate_t3` at a true T3 equal to the margin, under normal and heavy tails;
- compared the robustness simulation's standard error with the empirical spread of $D$;
- rendered the added few-shot example (`gap_example()`, seed 2,100,000);
- timed `match_key` to check the build-time extrapolation.

No model score was opened. The only fields I read from X1 and X2 metrics were the six variance fields the note names. From the dry-build report I read only builder fields: counts, covariates, cue AUCs, and the generator's reference probability.

Overall: the arithmetic and the power numbers are almost all reproduced exactly. The U-invariance and leakage claims hold. The main problems are four:
- the added few-shot example is not neutral;
- the robustness check has no validity gate for the variant prompts;
- there is no pre-specified rule for an incomplete R2 extension;
- the T3 note still has unfilled placeholders under its CPU-time and large-size yield claims.

There are also several wording errors, all of which favour the note's own recommendation.

---

## Major findings

### M1. The added worked example (`fewshot_gap`) is not neutral about the goal: it completes a 4-out-of-4 pattern in which acting on the goal object fails and acting on another object succeeds

*Location:* `wf/research/x34v2/prompt_variants.py` (`gap_example`, `fewshot_gap`); `X34v2_robustness_spec.md` §1 and §2 ("shows the format without pairing the goal with success"; "without teaching either 'goal implies success' … or 'goal implies failure'").

*What is wrong.* v1's three examples (`wf/research/x34/fewshot_x4.json`) are:
- role `success_non_goal`: the task names a blue box, the agent picks up a blue ball, and it succeeds;
- role `goal_pickup_hands_full`: the agent picks up the red box the task names, and it fails;
- role `goal_forward_blocked`: the agent moves towards the yellow ball the task names, and it fails.

The added example (world 2,100,000, which I rendered) has the task line "put the purple box next to the red ball", the action "pick up the yellow key", and the result "You pick up the yellow key."

Across the four examples, acting on the object the task names fails every time, and acting on an object it does not name succeeds every time. The added example has exactly the form of the item's swapped arm (the task names Z and Y, the agent acts on X), paired with success. The aligned arm (the task names X, the agent acts on X) matches the two failure examples. So the variant moves the example contingency in the direction that predicts a negative goal shift. It does not change only the format.

A "differs" reading in which T2 is lower under `fewshot_gap` therefore cannot be attributed to demonstrating the gap format. The spec's §5 mentions only the uniform effect of adding one more success, not this goal-related contingency.

*How established.* I read the v1 example file and rendered `gap_example()`.

*Fix.* Give the added example the neutral task line ("Your task is to: explore the room."), which names no object and so carries no goal–outcome contingency. Alternatively, state the confound in §1 and §5 and treat a lower T2 under this variant as uninterpretable. Also freeze the example in a JSON file with a SHA-256, as `fewshot_x4.json` is. It is currently regenerated at run time from builder code through `lru_cache`, so any later builder change would silently change the prompt.

### M2. The robustness reading applies no validity gate to the variant prompts

*Location:* `analysis.robustness_reading`; spec §4 ("No gate is applied inside the check").

*What is wrong.* The primary analysis only reads T2 after G-valid passes. G-valid requires a median yes-plus-no mass of at least 0.5 under the aligned and neutral lines. Under a reworded or longer prompt, a model's yes/no mass could collapse. $T_2^{v}$ would then be computed on a degenerate readout, and the check could return "differs" or "sign reversal" for that reason alone.

Completeness has the same gap. Items missing any line under either prompt are silently dropped (the `ids` filter), and there is no minimum.

*Fix.* Compute G-valid, using the same rule, on the variant's own masses over the subset, and require at least 95% completeness per class under both prompts. Otherwise the reading is "variant readout invalid" and is not read. Pre-specify this in spec §4.

### M3. If the R2 extension does not finish, G-complete fails, and nothing says which item set is then analysed

*Location:* `X34v2_T3_power.md` §4.1 and §4.5 ("It scores the core first, so that a job that runs out of time loses only R2 passes beyond the core"); `analysis.analyse_model` (G-complete computed over every item passed in).

*What is wrong.* G-complete requires at least 95% of each class's items to be scored on R2. With 2,000 U items, an extension that stops at, say, 1,500 U fails G-complete for U. T2 and T3 then become "gate failed: descriptive only".

The note implies graceful degradation that the rules do not provide. Choosing afterwards to analyse only the core would be a data-dependent choice of item set.

*Fix.* Pre-specify, before any score, a rule that depends only on completion and not on any score. For example: "if R2 completeness of the full build is below 95% for any class when scoring closes, the primary analysis is run on `core_subset(records, 600)` (with T3 on the core's matched U and their N0), and the scored part of the extension is reported descriptively."

### M4. The T3 note is unfinished, and its headline claims about CPU time and yield at scale rest on placeholders

*Location:* `X34v2_T3_power.md` §4.3 (`K1200_WPU`, `K2000_W`, `K2000_MIN`) and §4.4 (`K1200_SUMMARY`, and a reference to `X34v2_analysis/dry_build_1200_report.json`, which does not exist).

*What is wrong.* §1 still claims "The CPU build takes about half an hour (§4.3)", but §4.3 has no number behind it. The roughly 1,720 N0 items, the 86% matched share and every 2,000-U power figure use the share measured at 300 U. Whether that share holds at 2,000 has not been measured.

The design addendum (§13) states the recommendation as if finished. The commit message says "WIP before the 600 yield measurement", but the note says 1,200; these should agree.

The half-hour figure is also probably low. After U is filled, `n0_quota_met` calls `allocate_n0` on every further world. That call recomputes `match_key` over every record (about 10 µs per record here). With about 3,200 records and about 14,800 post-fill worlds, that alone adds about 8 minutes, so build time grows faster than linearly with size.

*Fix.* Run the 1,200 build, fill in the placeholders, and measure build time at size. Report the matched share at 1,200, and redo the 2,000-U figures with it if it differs from 0.86. Until then, mark §1, §4.3 and the §13 addendum as provisional.

---

## Minor findings

### m1. The statements about which models exceed the break-even correlation are wrong in two places

*Location:* T3 note §1 and §3.1.

The note says the mention-matched correlation is "above 0.6 for Llama, Mistral and OLMo". In X2 TextWorld (mention-matched), Mistral is 0.47 and Llama 0.60, against a break-even of 0.59. The note also says the correlation is "below it for every model otherwise", but in X2 ALFWorld (all failures) Mistral is 0.65.

My recomputation reproduces the table exactly. The rows (Llama, Mistral, OLMo, Qwen) are:
- X1 all failures: 0.26, 0.50, 0.31, 0.22
- X1 mention-matched: 0.81, 0.74, 0.81, 0.58
- X2 TextWorld all failures: 0.26, 0.20, 0.24, 0.06
- X2 TextWorld mention-matched: 0.60, 0.47, 0.64, 0.10
- X2 ALFWorld all failures: 0.38, 0.65, 0.39, −0.02
- X2 ALFWorld mention-matched: 0.80, 0.86, 0.85, 0.37

The median over the 24 cells is 0.43. The prose summarising the table is what is wrong.

*Fix.* Write "in X1 and X2-ALFWorld mention-matched cells for Llama, Mistral and OLMo; not in X2-TextWorld for Mistral". The conclusion against pairing only gets stronger.

### m2. The stated reason the mention-matched cells are the closer analogue does not match how they were built

In X1, a mention-matched failure (`build_mfail` in `x1.py`) is built from the twin's own repaired history plus one "go to R′". Both items of the pair name X. Its high correlation most plausibly reflects near-identical prompts (they differ by one appended action), not "X unnamed in both".

The analogy also pairs a success twin with a failure. A BabyAI pair is U (the mean generator reference probability in the dry build is 0.074, so mostly failures) against N0 (a settled failure).

*Fix.* Justify the analogue by textual overlap (the pair differs only in a short final segment). Say that the outcome structure differs, so the X1 and X2 correlations are an analogy of unknown direction of bias.

### m3. The paired-versus-key-matched comparison of recorded steps compares different populations

§3.1 compares paired matched U against N0 (1.80 and 1.80 steps) with key-matched *all* U against N0 (1.92 and 1.96). In the key-matched design, matched U and N0 have identical step multisets by construction, because `prior_steps` is part of the match key. So "history length identical" is not an advantage of pairing. Only objects shown and the exact log are.

*Fix.* Compare matched-only covariates for both designs. For key-matched these can be computed from the existing dry build.

### m4. "T3's estimand … unchanged" under pairing contradicts the note's own later statement

The note says T3's estimand is unchanged under pairing, and later says pairing "would confine T3 to the 35% of U items … a narrower population". The matched-U population does shift: 4.00 objects named against 3.48 for all U, and 1.80 steps against 1.92. The formula is unchanged, but the population it is taken over is not.

*Fix.* Write "estimator unchanged; the matched-U population changes".

### m5. Under heavy tails, the fast labels reject too often at the margin, which inflates the heavy-tailed power figures

I set the true T3 exactly at the margin, with 2,000 U and 4,000 replications. The share of replications labelled "positive" was:
- normal shifts: 0.024 to 0.025 (key-matched) and 0.027 to 0.029 (paired);
- t with 3 degrees of freedom: 0.031 to 0.033 (key-matched) and 0.031 to 0.042 (paired);
- the nominal rate is 0.025.

The normal-theory term for the standard deviation's own variability assumes normal kurtosis, which a t(3) distribution does not have. This is likely why the heavy-tailed power in §4.2 (0.85) is *above* the normal figure (0.82). The note's statement that the heavy-tailed variant changes the figures "by a few points only" is about these anticonservative fast labels, not the analysis's bootstrap.

For the paired design, the delta-method term also omits a factor $(1+\rho^2)$:

$$\operatorname{Var}(\hat g) \approx \frac{\operatorname{Var}(u-n_0)}{n\,s_p^2} + \frac{g^2(1+\rho^2)}{4n} .$$

This term is numerically negligible.

*Fix.* State the heavy-tail caveat, or check a few heavy-tailed cells with `bootstrap_check`. Tighten `test_t3_margin_size_at_the_margin`, which tolerates 0.035 and tests only normal paired shifts.

### m6. The robustness simulation understates the standard error of $D$, so the spec's detection table is optimistic

`simulate_robustness` takes the standard error from the per-item difference of the standardized shifts. That ignores the variability of the two standard deviations, whose contribution grows with the size of T2:

$$\operatorname{Var}(D) \approx \frac{2(1-\rho)}{n} + \frac{d^2(1-\rho^2)}{n} .$$

Here $d$ is the true standardized T2 under both prompts and $\rho$ the per-item correlation between prompts.

The table also silently assumes a planted T2 of 0.5 (`mean_u=0.5`). With 300 items:
- at T2 = 0.5 and ρ = 0.7, the chance of "agrees" with the true spread of $D$ is 0.86, against 0.88 with the simulation's standard error;
- at T2 = 1.0 and ρ = 0.7, it is 0.62 against 0.80;
- at T2 = 1.0 and ρ = 0.5, it is 0.29 against 0.55.

The real reading uses the bootstrap, so the reading itself is valid. Only the "what it can detect" table and the "about 0.7 or more" threshold are too optimistic.

*Fix.* Use the delta-method variance above, or the empirical spread, and state the T2 assumed in the table.

### m7. The reworded notes line and the new marker are not exactly information-equivalent

The `notes_reworded` variant differs from the primary only in the intended lines; I verified this by code and test. But the wording is not exactly equivalent in three places:
- "from the agent's own row **up to** 6 rows in front" can be read as a variable reach, whereas the primary says "the 6 rows ahead" (some information lost);
- "mentions **every** object" is slightly stronger than "lists the objects";
- "(no view logged for this step)" implies that each tail step produced a view, i.e. the action worked. The primary "(observation not recorded)" is neutral, because "Nothing happens." is also an observation. This makes success of the tail moves explicit, where the primary leaves it to inference.

The fact-check test (`test_reworded_notes_keeps_every_fact`) checks substrings only, so it cannot catch any of these.

*Fix.* Use "and the 6 rows in front of it", "lists each object", and a neutral marker such as "(reply not recorded)".

### m8. The rationale for the 0.15 band is inaccurate

The spec says the planted T2 effects range "0.25 to 1.0". The power grid's true T2 values actually range from 0.15 (uniform shift with r = 2, which equals the band) to 2.0.

It also says a difference within the band "could not turn a clear primary 'positive' into 'about zero'". At 2,000 U, a T2 estimate of 0.16 reads positive with a standard error of about 0.022, and 0.16 − 0.15 = 0.01 reads about zero. The claim holds only if "clear" means an estimate of roughly 0.3 or more.

*Fix.* Correct the range and define "clear".

### m9. Smaller wording mismatches with `power.json`

- §4.2 says T3 reads "positive" "in none of 1,000 replications in any cell" under no interaction. At 600 U, uniform shift, 1 of 1,000 replications is positive (r = 0.5 normal; r = 2 heavy-tailed).
- §4.2 says the reversal scenario reads "negative" in every replication. It does in 0.979 to 1.0 of them (for example 0.994 at 600 U, r = 2, normal).
- "Six-fold between OLMo and Qwen" holds for the X2 standard deviations (0.96 against 0.15 nats). With the X1 standard deviations it is 3.6-fold.
- `core_subset`'s docstring cites "§5" of the T3 note; the core is defined in §4.1.
- `balance_pairs`'s docstring says options are tie-broken "in a seeded order". The order is actually the fixed enumeration order of `feasible_tails` (left, right, forward).

### m10. The tie-breaking perturbation in `balance_pairs` does not guarantee a maximum number of pairs in general

The weight is chosen as:

$$\varepsilon = \frac{1}{256\,(n_{\text{var}}+1)} .$$

With that choice, a solution with $k+1$ pairs always beats one with $k$ pairs only if

$$k\,(n_U + o_{\max}/64) < 256\,(n_{\text{var}}+1) ,$$

where $n_U$ is the number of U items, $n_{\text{var}}$ the number of candidate (U, partner) variables and $o_{\max}$ the largest number of options for one U item. This holds comfortably at the measured mean of about 13 options per U. It can fail when options are sparse, for example with about one option per U item and several hundred U items.

HiGHS's default relative MIP gap also means the earlier-world tie-break is not guaranteed.

*Fix.* Use $\varepsilon < 1/(n_U\,(n_U+o_{\max}))$, or solve in two stages (maximize pairs, then fix the count and minimize the tie-break), and set `mip_rel_gap=0`. Add a brute-force maximality test on small random instances. There is currently one hand-built case.

### m11. Test gaps

There are no tests for:
- `simulate_robustness` or `robustness_grid`;
- `t3_grid`;
- `per_class_settled`, in particular that U is unchanged when the settled quota differs;
- the `core_subset` claim that its first 600 U equal the U items of a `per_class=600` build.

The last one can be tested at per-class 3 against per-class 5. The claim is true by the code's structure, but nothing would catch a regression.

---

## Nits

- In the heavy-tailed key-matched simulation, `_pair_noise` gives U item *i* and N0 item *i* the same chi-square draw even at ρ = 0. They are uncorrelated but not independent, which slightly couples the two sample variances.
- The added example's Z is a seen object (I1 rules), whereas in U and N0 items Z is never seen.
- The fewshot variant makes prompts longer, so its passes may cost more than the 0.31 s upper bound assumes.
- §3.3's first sentence ("a covariate reduces variance only if its expectation is the same in the groups") misstates the statistics. Adjustment reduces variance whenever the covariate is correlated with the shift within each class; unequal class means change the estimand. The conclusion (rejected because it changes the estimand) is right.

---

## Checked and found sound

- **No outcome-based selection or leakage.** Partner options (`feasible_tails`, `n0_partner_options`), `balance_pairs`, `n0_for`, `core_subset`, `robustness_subset` and `gap_example` read only the seen set, pose, room layout, match keys, world seeds, `n0_matched` and partner ids. No hidden cell, engine outcome of a U item, treatment contrast or score enters any choice. N0 label checks are deterministic settled failures.
- **U and T2 are untouched by the paired option.** U is chosen per world before N0 and does not depend on `n0_design` or `per_class_settled`. `test_paired_build_leaves_u_unchanged` passes. T2's definition, gates, margin and Holm family are unchanged in `analysis.py`. The design diff only adds §13.
- **Bootstrap.** The world-clustered bootstrap is valid for the paired design, because a U item and its partner share `game_id`. Fast-label agreement is 0.92 to 1.00, as stated.
- **Core and robustness subsets nest.** The robustness subset (first 300 matched U and their N0) lies inside the core. `n0_for` assigns the same N0 to those U in both.
- **T3 simulation formulas** for the key-matched design are right: the T3 standard error $\sqrt{2/n_m + g^2/(4n_m)}$, the T2 standard error, the vectorized Holm for two tests, the label order, the t(3) scaling to unit variance, and `mde80`.
- **Every quoted figure matches `power.json`:**
  - the five-row pairing table at 600, 1,200 and 2,000 U;
  - §4.2's 0.99, 0.82, 0.11, 1.00, 0.99, 1.00 at 2,000 U against 0.69, 0.36, 0.06 at 600;
  - "about zero" under the null in 80% of replications at 2,000 U against none at 600;
  - for T2, 48% against 15% positive and 99% against 59% about zero;
  - 0.196 and 0.205 as the smallest true T3 detected 80% of the time;
  - break-even correlations of 0.59 and 0.53.
- **Robustness table** values match the grid.
- **Cost arithmetic** is exact: 13,644, 21,456, 37,080 and 16,992 passes per model; 4.7, 7.4, 12.8 and 5.9 GPU-h; 7,812 extra passes; 3,600 passes and 1.24 GPU-h for the robustness check.
- **Dry-build figures** match `paired_dry_build_report.json`: 286 of 300 U with an option, 13.1 options on average, 106 and 121 pairs, 1,005 s for 2,216 worlds, cue AUC of 0.38 or below.
- **Correlation formula.** It is correct for X1's `Pairs.stats`, where all three standard deviations come from the same pairs, with the same weights and the same `_wstats`.
- **The robustness reading code implements the spec's rules:** sign reversal first, then a 90% interval inside the band, then a 95% interval outside it, then not determined. It uses the same bootstrap draws for both prompts and unadjusted labels.
- **Prompt variants change only the intended lines**, as verified by code and tests: `notes_reworded` changes only the notes line and the four tail replies of the item's turn; `fewshot_gap` inserts exactly one example pair; under every variant the three task lines differ only in the task line.
- **Seed partition.** Seed 2,100,000 is outside every v2 evaluation, dry and validation span, and outside v1's example search.
