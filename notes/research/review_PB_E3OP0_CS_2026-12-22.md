# Independent review: PB-E3-OP0 prediction record and PB-E3-CS record (branch research/PB-E3 at 0fb9f62)

Reviewer: independent agent, 2026-12-22. Read only; nothing in the worktree was modified or pushed. CPU only.
Scratch scripts: `/private/tmp/claude-501/s/817369473670/scratchpad/rv/` (check.py, check2.py, check3.py, randtest.py).

## What was done

I checked the commit and push history of both records against their status lines; diffed the pre-pushed sections
against the final commit; read every script, the coarse module and both test files; ran all tests (12 of 12 pass, the
RAND reproduction test with 4 workers instead of 8 to respect the load limit); verified every SHA256SUMS entry; and
recomputed from the stored output files every number quoted in the results sections. I computed a few new quantities
that bear on the interpretations (per-probe interventional differences on RAND, the top decile of the coarse-minus-exact
divergence, and a simulation of E3A's primary rule under a box-blind truth). I did not open any S-run or other model
score file: section 5 of the CS record asks that the S-run excess not be read before its method is pushed, and I
respected that.

Overall: the pre-registration discipline is clean (the pre-pushed sections are unchanged apart from status lines; both
pre-pushed rules were applied exactly as written; the code computes what the records define; almost every number
matches the outputs). The problems are in the interpretation and in the guidance written for E3A, which is about to be
frozen: one blocking error in CS section 6, and four major issues, two of which (M1, M2) also concern text that has
already been copied into E3A's design.

Counts: 1 blocking, 5 major, 12 minor.

---

## Blocking

### B1. CS section 6: the stated implications for E3A's primary rule are partly wrong and omit the most likely reading

Location: `notes/research/PB_E3CS_record.md` lines 262–270 and the suggested sentence for E3A's design (lines 281–286).

Evidence. E3A's primary rule (`PB_E3A_design.md` lines 96–108) reads "H-scaled supported" if the interval contains 0.428
and excludes 0.264, *and* (the precision condition) the half-width is below 0.082; otherwise "not determined
(imprecise)". It reads "neither prediction" if the interval excludes all three values, and E3A's interpretation table
(line 220) reads "neither, between 0.264 and 0.428" as "moves in the predicted direction but not the whole way".

The CS record says that a box-blind learner measured without error (true value 0.369) gives "H-scaled supported" if the
half-width is between 0.059 and 0.105. That is wrong at the upper end: between 0.082 and 0.105 the interval contains
0.428 and excludes 0.264, but the precision condition fails, so the reading is "not determined (imprecise)". The
correct band is half-width between 0.059 and 0.082. The record names the 0.082 condition in the same sentence and then
does not apply it.

More importantly, the record treats "an interval containing none of the three predictions" as a side case. At E3A's own
projected precision it is the most likely outcome. I simulated E3A's rule (mean of $n$ normal seed values with SD
$\sigma$, 95% t interval, containment plus precision condition) with the true value at the box-blind 0.369 (20,000
draws each; `rv/check3.py`):

| Seed SD, seeds | H-scaled supported | neither (between 0.264 and 0.428) | H-SP supported | not determined |
|---|---|---|---|---|
| 0.05, 12 | 0.04 | 0.96 | 0.00 | 0.00 |
| 0.08, 12 | 0.36 | 0.62 | 0.01 | 0.00 |
| 0.10, 12 | 0.48 | 0.38 | 0.06 | 0.07 |
| 0.12, 12 | 0.40 | 0.19 | 0.10 | 0.31 |
| 0.08, 8 | 0.42 | 0.36 | 0.06 | 0.16 |

So a box-blind source-posterior learner would most often produce E3A's "neither, between" reading, which E3A interprets
as partial movement toward H-SP. That interpretation is also the box-blind learner's prediction, and the record does
not say so. The claim "it can never give 'source posterior (H-SP) supported'" holds only without sampling error; with
E3A's projected seed SD of 0.08 to 0.12, the probability is 1 to 10%.

The same applies to E3A's secondary 2, the seed-paired difference $D_s$. Using TLD's realized R (0.442), the box-blind
prediction is $0.442 - 0.369 = 0.073$. E3A's two predictions are 0.164 (H-SP) and 0 (H-scaled), with midpoint 0.082,
so the box-blind value sits almost exactly midway, where E3A's own power section reports frequent "not determined"
readings. Section 6 gives the 0.073 in its table but does not draw this conclusion.

Fix. Correct the band to half-width between 0.059 and 0.082 (above 0.082 the reading is "not determined (imprecise)").
State that at E3A's projected precision the box-blind learner most often gives "neither prediction, between 0.264 and
0.428", the reading E3A interprets as partial support for the source posterior, and give the simulated rates above.
Replace "can never" with "cannot without sampling error; with seed SD of 0.08 to 0.12, in 1 to 10% of runs". Extend
the suggested sentence for E3A to cover the "neither (between)" reading and the near-midway $D$ (0.073), not only
"H-scaled supported". Do this before the sentence is inserted into E3A's design.

---

## Major

### M1. Both the CS record and E3A's primary separate the coarse and exact learners only through the privileged run's denominator, which CS section 4.3 shows departs from both learners

Location: CS lines 136–140 (4.1, "Where the difference comes from"), 193–199 (4.3), 262 ("The primary does separate the
two learners in principle"), and the table rows at lines 244 and 255.

Evidence. On RAND the numerators of the two learners agree to within 0.01 nats for both pairs of players. For TLD's
pair: coarse 0.912 / 0.655, exact 0.919 / 0.661. For the matched pair: coarse 0.500 / 0.388, exact about 0.510 / 0.398
(`cs_results.json`, `per_world.matched`). The whole gap between 0.369 and 0.264 therefore comes from the P5-minus-S5
denominator (coarse 1.189 / 1.218 against exact 1.696 / 1.759).

Section 4.3 shows that B2's privileged run's denominator on RAND, 1.61 / 1.50, lies between the coarse (1.22 / 1.10)
and exact (1.87 / 1.82) values, and that its interval excludes both. Its natural conclusion ("E3A's denominator can be
expected to do the same") means that E3A's primary contrast between the coarse and exact learners measures the P5 run's
denominator, the quantity known to depart from both learners. So "the primary does separate the two learners in
principle" holds only if the P5 run is itself an exact learner of one kind or the other, and the record's own evidence
says it is not. Section 6 should say so; as written it presents the primary as a (badly placed) discriminator.

Fix. In 4.1 and 6, state that on RAND the coarse–exact difference in R is entirely a difference of denominators, and
that E3A's primary therefore discriminates the two learners only through the P5 run's P5-minus-S5 excess, which (by
4.3) need not match either learner. Present section 5's undifferenced S-run test as the only clean route; the R-level
statement is not one.

### M2. OP0 section 4 block (E1): the H-SP prediction for the seed-paired difference on `onpol_P` (0.808) contradicts the difference's definition; the realized-R prediction is about 0.04

Location: OP0 record line 191 ("Seed-paired $D_s$: H-SP 0.808, rivals 0"); copied verbatim into `PB_E3A_design.md` line
151.

Evidence. $D_s$ is defined as TLD's *measured* M10 R on `onpol_P` (against B2's S and P) minus this study's. OP0 section
6.1 measured TLD's R on `onpol_P` at 0.595 (interval 0.551 to 0.639), not the exact 1.363. A learner that matches H-SP
exactly (0.555) would therefore give a realized $D$ of about $0.595 - 0.555 = 0.040$, and the empirical H-scaled
prediction is 0. For RAND, E3A's design already makes this correction (0.178 rather than 0.164). Applied to `onpol_P`
it shows that the E3A criterion's premise ($|D| \ge 0.10$ makes the set discriminating) does not hold for the realized
difference. The block's own reason for attaching no support reading (0.555 against 0.595) is the same fact; the 0.808
line contradicts it.

Fix. In the OP0 block and in E3A's E1 text, replace "H-SP 0.808" with "H-SP 0.808 with TLD's exact R; about 0.04 with
TLD's measured R on this set (0.595), against 0 for the empirical H-scaled". Add one sentence to OP0 section 4 noting,
after 6.1, that the realized D on `onpol_P` does not meet the 0.10 criterion, so recommendation (i) rests on the exact
TLD value only. The rule's mechanical outcome stays as reported.

### M3. CS section 4.2: "No selection of RAND probes rescues the differenced comparison" is not supported; the cited statistic hides cancellation

Location: CS lines 166–172.

Evidence. The record says that "even the tenth of probes where it is largest averages only −0.07 (−0.05) nats". That
is the *signed* mean over the decile selected by *absolute* difference (`cs_separation.json`, `top_decile_abs.mean_diff`).
In that decile (79 / 81 probes) the differences have both signs (19 positive and 60 negative in LR1; 14 and 67 in LR9).
The mean absolute difference is 0.21 / 0.25 nats, the SD of the difference is 0.48 / 0.51, and the largest single
difference is 3.6 / 3.0 nats. Within that decile the coarse and exact patterns correlate at only 0.13 (LR1) and 0.22
(LR9), against 0.98 to 0.99 over all probes (`rv/check3.py`). The coarse pattern is nearly flat there (SD 0.06 / 0.11),
while the exact pattern varies. A probe subset selected on predictions only, which is legitimate if pushed in advance,
may therefore separate the two learners in principle. Whether 80 probes per world give enough power against the
model's misfit is an open question, not a settled no.

Fix. Replace the sentence with the mean absolute difference, the sign counts and the within-decile correlation; delete
"No selection of RAND probes rescues"; and either list a prediction-selected subset regression as a candidate
(post hoc, method pushed before any score is read) or say why it would lack power. Also soften "structural, not a
matter of sample size" (see m9).

### M4. CS section 5: in LR9 the proposed S-run slope test is confounded with under-use of the task line

Location: CS lines 216–225, and the "exact learner slope 0, box-blind learner slope 1" clause of the suggested E3A
sentence (lines 284–286).

Evidence. The coarse excess is defined as

$$c_S = \operatorname{logit} p_{C1,S}(\text{A}) - \operatorname{logit} p_{C1,S}(\text{O}) - d_{\text{int}},$$

where $d_{\text{int}}$ is the interventional difference between the aligned and the other task line. In LR1,
$d_{\text{int}}$ is exactly 0 on every RAND probe, so there is no confound there. In LR9, $d_{\text{int}}$ has mean
0.45 and SD 0.36 on lengths 1 to 5 and correlates at −0.98 with $c_S$ (−0.98 with $c_{S5}$).

Consider a model trained on S data that conditions on the whole history but shrinks the task line's effect by a factor
$\lambda$. Its own excess is

$$e_S = (\lambda - 1)\, d_{\text{int}},$$

and E3b-0's slopes of 0.5 to 0.6 suggest that such shrinkage is real. Regressing $-d_{\text{int}}$ on $c_S$ with one
intercept per length gives slope 0.25 for S and 0.30 for S5 (`rv/check2.py`). So in LR9 a box-aware learner that
ignores the task line completely gives slope 0.25 (0.30 for S5), and one with $\lambda = 0.5$ gives about 0.13. The
record's statement that "a learner that uses box numbers only partly gives a slope between them, which estimates the
box-blind fraction" is then wrong for LR9: a slope of 0.1 to 0.3 cannot be attributed to box-blindness. The record's
argument about a history-independent naming bias is correct but does not cover this history-dependent one.

A second, weaker point. On RAND lengths 1 to 5, $c_S$ correlates at −0.95 with the exact step-local pattern
$x_{\text{step}}$ in both worlds. So $c_S$ is largely a feature of probe structure, and it is not specific to
box-blindness.

Fix. Specify the test per world. Treat LR1 as the clean test. In LR9, either add $d_{\text{int}}$ as a covariate (the
slope on $c_S$ is then identified only from the roughly 2% of $c_S$ variance not explained by $d_{\text{int}}$, so say
LR9 cannot carry the test) or report LR9 as descriptive only. State the slope a fully line-ignoring learner would give
in each world (0 in LR1; 0.25 for S and 0.30 for S5 in LR9). Carry this into the suggested E3A sentence.

### M5. CS sections 4 and 6 omit that TLD's realized R already excludes the box-blind prediction for TLD's own pair

Location: CS table 4.1 (line 120) and section 6 (lines 258–270).

Evidence. Under the box-blind learner, TLD's M10 R on RAND would be 0.672 (all lengths). TLD measured 0.442, with
interval 0.392 to 0.493 (OP0 6.1). That excludes 0.672 and contains the exact 0.428. The record reports both
predictions but never sets them beside TLD's observation. Yet the table row "D on RAND using TLD's realized R" (0.073)
combines an observed TLD value that did not behave box-blind with a hypothetical box-blind M10m. Under M1's caveat (R
differences are denominator differences) this is weak evidence either way. Still, it is the only existing R-level
observation of the comparison E3A will make, and it points to the exact learner, so an honest section 6 must report it.

Fix. Add a sentence to 4.1 or 6: "TLD's realized R (0.442, 0.392 to 0.493) excludes the box-blind prediction for its
own pair (0.672) and contains the exact one (0.428); because the two learners' numerators agree, this is a statement
about B2's P run's denominator (4.3), not about M10." Label the 0.073 row as mixing an observed value with a
hypothetical one.

---

## Minor

**m1. OP0 6.1, "lengths 1 to 5 likewise".** The record says the numerator matches within 0.05 on lengths 1 to 5 as
well. Its own example contradicts that: `onpol_P` LR9 is 0.42 against an exact 0.50 (a difference of −0.079), and the
observed interval, 0.355 to 0.477, excludes 0.495. Fix: say "within 0.08 on lengths 1 to 5 (`onpol_P` LR9 interval
excludes the exact value)".

**m2. OP0 6.1, "about half the step mixture's".** The observed-to-step ratios are 0.51 and 0.70 (`onpol_P`), 0.56 and
0.63 (`onpol_PR`), but 0.32 and 0.29 (`onpol_S`) and 0.35 and 0.36 (B2-mix). Fix: "between a third and 0.7 of the step
mixture's".

**m3. OP0 6.1, "equals ... within 0.05 nats".** This is a statement about point estimates; no equivalence test was
run. One of the eight intervals (`onpol_S` LR1: 0.458 to 0.523) just excludes the exact 0.457. Fix: report the
intervals and say "point estimates within 0.05; 95% intervals within ±0.07 of the exact value".

**m4. CS 4.2, the descriptive privileged-run regression.** It was skipped because the script places it under the
M10 condition. Its own patterns ($c_P - c_S$ against the exact P pattern) correlate at 0.940 / 0.907, below the 0.95
threshold (`cs_results.json`, `corr_C1P_exactP_len1to5`). The record's reading of "the same" as including the stop rule
is defensible, but the correlation is not reported and the reader cannot see that the stop rule's own criterion would
not have applied. Fix: report the two correlations and state that the skip follows the script, not the P patterns.

**m5. CS section 6, "E2 ... the same to within 0.02 nats".** The largest difference is 0.023 (`onpol_S` LR9: 0.204
against 0.227). Fix: "within 0.025".

**m6. CS section 5, "$c_S$ is 0 on more than half the probes".** This is true in LR1 (exactly 0 on 59.6%). In LR9,
$c_S$ is exactly 0 on no probe; it lies within ±0.05 of zero on 54.6%, and the share below 0.05 is 0.56, not the
tabled 0.55. Fix: "within ±0.05 of zero on more than half" and correct the table cell or its header.

**m7. OP0 section 2, "on every set and stratum the step mixture's exact excess ... is larger".** At length 0 the two
are equal by construction (verified for every set). Fix: "on every set and every stratum with history".

**m8. OP0 bootstrap for B2-mix.** It resamples the union of `onpol_P` and `onpol_S` without stratifying by component
(`pb_e3op0_predictions.py` lines 146–149), so the component counts vary across resamples. The bootstrap is
descriptive only, but it should resample within each component.

**m9. CS 4.2, "structural, not a matter of sample size".** With a divergence SD of 0.155 nats over 785 probes and 12
seeds, separability depends on the model's systematic misfit (the correlation of the seed-mean y with either pattern is
0.89 to 0.91), not only on structure. Fix: "mainly structural".

**m10. Tests (CS).** The class enumeration beyond two events is checked against SC's frozen table only for LR1 and the
sources P, P5, S and rand. For S5 and for LR9 it rests on the brute-force test (up to 2 events) and on the
single-history test of `raw`, which does not exercise `enumerate_c1`. The risk is low, because only parameters
changed. A three-event brute force for LR9 with S5 (about 216,000 histories per line) would close it in minutes. I
confirmed that the committed fixture equals SC's archived table on all 621 classes of up to 2 events (largest relative
difference 0).

**m11. E3A design, cross-reference.** E3A's design line 152 says that positive exact denominators for both pairs in
both worlds hold "only for `onpol_P` at all lengths". `onpol_PR` overall also has them (TLD pair 1.09 / 2.24, matched
1.21 / 1.99; OP0 correctly says so at lines 203–205). Fix the E3A wording to "only `onpol_P` among the rule's stored
sets".

**m12. OP0 6.1 and CS 4.3, "a positive one where the exact value is strongly negative".** Two of the four relevant
intervals include 0 (`onpol_S` LR1: −0.22 to 0.30; B2-mix LR1: −0.02 to 0.48). Fix: "positive or indistinguishable from
zero".

---

## Verified as correct

The push history and the pre-pushed sections are as the status lines say:

- `git reflog origin/research/PB-E3` shows each commit pushed within seconds of being made: e9a9f46 at 02:56:29,
  243702c at 03:02:07, dafab0d at 03:05:48, 19b4a5e at 03:12:13, ac8bff6 at 03:17:20, d13198d at 03:33:32 and 0fb9f62
  at 04:20:56 (+0100).
- OP0 sections 0–1 differ between e9a9f46 and 0fb9f62 only in the status line.
- CS sections 0–3 differ between 19b4a5e and 0fb9f62 only by the two added status sentences.
- `pb_e3cs_compute.py` is unchanged from ac8bff6.
- The prediction script is unchanged after 243702c; the only later code change is the test import in dafab0d.
- The output mtimes come after the pushes: OP0 outputs at 03:29 and 03:31; the CS tables at 04:01 and 04:12, after the
  03:17 push, which supports "before any table existed".

The tests:

- All 12 tests pass: 7 in CS (the "seven tests" are 4 tests, three of them parametrised over both worlds) and 5 in OP0.
  RAND reproduces 0.428, 0.308, 0.264 and 0.781, and on lengths 1 to 5 0.391 and 0.230.
- All SHA256SUMS entries verify. The archive table hashes match `cs_results.json`.
- The SC full comparison gives 75,012 classes in both tables, the same key set, and a largest relative difference of
  $1.26 \times 10^{-14}$.

The code computes what the records define:

- The definitions of excess and R: the per-world ratio of mean excesses, then the two-world mean.
- The B2-mix weights: $\alpha/200$ and $(1-\alpha)/200$ over uncertain probes are the correct restriction of the
  whole-set probe measure, because B2 draws 200 probes per set including settled ones.
- The $\tau$ and $\alpha$ values: $\tau$ = 0.613 and 0.561 (LR1), 0.723 and 0.637 (LR9); $\alpha$ = 0.1082 and 0.1120.
- The generator matches B2's onpol construction with the player drawn per episode.
- The coarse excess $c_X$ and the coarse pattern $x_{C1} = c_{\text{ep10}} - c_S$.
- $R_{C1}$, $D_{C1}$ and the within-0.05 check.
- The stop rule: `separable = corr <= 0.95`, so the regressions were correctly not run.
- The empty-history equality: $2 \times 10^{-16}$ in OP0; the coarse equals the exact value within $10^{-6}$ on the data.

The OP0 rules were applied correctly:

- The primary rule counts for TLD's pair: $\Delta_{\text{RAND}}$ = −0.353 and $\Delta_{\text{OP10}}$ = +0.861.
- The secondary rule counts too: −0.503 against +0.521, an interaction of 1.025.
- Neither rule counts for the matched pair: −0.173 against −0.739, and −0.223 against −4.438.
- The E3A criterion passes on every set with the D values quoted, and recommendation (i) follows the pushed order.
- The explanation that the crossover is produced by the denominator's sign is correct: on OP10 both worlds'
  denominators are negative (−1.48 and −0.98), and the numerators, 0.46 against 1.64 and 0.52 against 1.42, do not
  reverse.

The numbers match the output files:

- Every number in OP0 tables 2, 4 (E1 and E2) and 6.1 (both tables) matches the outputs. This includes the OP10m LR1
  denominator of 0.067, the bootstrap ranges, the posterior by length, and the RAND reproduction of E3b-0 (0.442,
  0.392 to 0.493; lengths 1 to 5: 0.425).
- Every number in CS tables 4.1, 4.2, 4.3, 5 and 6 matches `cs_results.json` and `cs_separation.json`, except the
  0.55 cell in m6. This includes the correlations 0.988 / 0.978, the divergence SDs 0.155 / 0.162 with pattern SDs
  1.02 / 0.78, and the top-decile P-minus-S values (−2.96 against +0.08; −1.79 against +1.51).
- The CS 4.3 verbal claims hold: an eighth to a quarter of the way (0.12 to 0.23); at most 0.08 toward the observed
  value in LR1 and away in LR9; every interval excludes both predictions; RAND is closer to the exact value.

The labelling is honest. Post hoc material is labelled as such: OP0 section 6 and its "added after seeing the table"
decomposition, CS 4.3, and the separation script. OP0's handling of the negative-denominator problem (the rule applied
mechanically, then the guarded E1 restricted to `onpol_P` overall) is candid and correct. I found no pooled mean that
hides opposite per-world results in the quoted claims; the per-world values are given wherever the two worlds differ
in sign.
