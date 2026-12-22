# Independent review of the PB-E3A results note (2026-12-22)

Object of review: `notes/research/PB_E3A_results.md` at commit 6110106 (branch `research/PB-E3A`), with its outputs in
`notes/research/PB_E3A_analysis/`. References: the frozen design and code at tag `research-PB-E3A-frozen-2026-12-22`
(d22f367), the pre-data addenda A1 and A2 (`PB_E3A_deviations.md`, 768825e), and the prediction files pushed on
`research/PB-E3` before any E3A job (`PB_E3_analysis/predictions.json` at e1a0014, `PB_E3_analysis/CS/cs_results.json`
at 0fb9f62, `PB_E3_analysis/OP0/predictions_op0.json` at d13198d). Line numbers below refer to the results note unless a
file is named.

## Summary

No blocking finding, 4 major, 12 minor. Every number in the note that was checked (all estimates, intervals,
per-world values, predictions, prediction differences, E1 and E2 values, the Holm p, seed SDs, signs, informed shares,
anchor) matches `metrics.json`, `posthoc.json` or the pushed prediction files. The frozen rules are quoted verbatim
with the design's labels, and A1 and A2 are applied as written (A1 is not triggered; the box-blind value is printed
in section 6; A2's two values are printed in section 5.5 with the comparison each belongs to). The analysis code at
d22f367 computes what the design specifies for the primary, the lengths 1 to 5 reading, the paired difference, E1, E2,
the gate and the competence sensitivity. Both re-runs reproduce the committed outputs up to the last bit of 36 (frozen)
and 11 (exploratory) floating-point values; the frozen `report.md` is byte-identical apart from its time stamp.

The major findings concern what "supported" licenses. The test is severe against the two non-learning accounts it
names (H-scaled, which keeps TLD's fraction, and H-linear, which equals the privileged share): their predictions lie
0.164 from the exact value, about seven half-widths away. It is less informative than the note's interpretation
suggests about *how* the model arrives at the value, and the agreement of the ratio rests on a coincidence of two
shortfalls that does not recur on the privileged player's own histories.

## Re-runs

**Frozen analysis.** A clean detached worktree of d22f367 (tracked tree clean, HEAD equal to `--expect-commit`) and one
of B2's tag (611b4ea, for `B2_analysis.py`, SHA-256 `32bb4d4c…` checked by the code) were created under the scratch
directory. The analysis was run with the arguments the note records (`--expect-commit
d22f36713c0ce0efd8077bbac7672dfaf7345da1 --final`, default prediction, OP0 and deviation files of the checkout) on the
archived data (`research_2026-12/PB_E3A`, comparators `research_2026-12/TLD/runs/OLMo-2-0425-1B` and
`research_2026-12/B2/runs/OLMo-2-0425-1B`, probes `research_2026-12/B2/probes/probes.jsonl`, SHA-256 `39bb76e7…`). Because
the code appends to `ANALYSED` in the study root it is given, the study root was a scratch folder holding symbolic links
to the archived `runs/` and `anchor/`, so the archive was not written to. All refusals passed. Results:

- the claim and every reading are identical;
- `report.md` is byte-identical once the "Generated" time stamp is masked (SHA-256 `e3a8d110…` for both);
- `metrics.json` differs from the committed file in the `time` field and in the last binary digit of 36 floating-point
  values (largest absolute difference 1.1e-16, largest relative difference 1.3e-15), in `tests`, `by_length_R` and
  `mean_excess_nats`. The cause is described in finding m1.

**Exploratory script.** `PB_E3A_analysis/exploratory/pb_e3a_posthoc.py` was run against the clean freeze-tag worktree,
the committed `metrics.json` and `cs_results.json` from 0fb9f62 (SHA-256 `1b98b8f8…`, asserted by the script). It
passed its own reproduction check and its output agrees with the committed `posthoc.json` except for 11 values that
differ in the last bit (at most 2.2e-16). Both worktrees were removed afterwards.

## Major findings

### M1. "Source inference as the mechanism" claims more than the test can show (lines 291-298, 163-168)

The exact source-posterior learner of the design (design section 3, the weight formula) is the Bayes-optimal predictor
of the training distribution of the mixture arm: it is what any learner that fits its 10% episode mixture perfectly
would predict, whatever it computes internally. The two rivals named in the frozen design are not fits to the
training data at all; one copies TLD's fraction, the other dilutes linearly. So "H-SP supported" establishes that the
model's relative excess equals what a perfect fit of the mixture gives, and excludes two accounts under which the
model would not track its training distribution. It does not establish that the model infers the source as a
computational step, and no measurement in the study (for example, a probe of an internal source variable) addresses
that. Section 8 ends with "Together this is the outcome the design described as 'support for source inference as the
mechanism, not only for the shape of the low-dose curve'". The quotation is accurate, but a reader new to the project
will take it as evidence about the computation. The section "What they do not establish" lists "That the model *is*
the exact learner" but not this point. Suggested wording: the value is the one a learner that fits the mixture's
predictive distribution would give; the test separates this from fixed-fraction and linear accounts, not from other
ways of approximating the same distribution.

### M2. The ratio agrees because two shortfalls coincide on the random-tester probes; on the privileged player's histories they do not (lines 257-269, 181-184, 302-303)

The relative excess $R$ is the mixture's excess over the same-information arm divided by the privileged arm's excess
over the same-information arm. On the random-tester probes (B2's `int` set) the note shows (section 7.1, `posthoc.json`)
that the numerator is 0.87 (LR1) and 0.80 (LR9) of its exact value and the denominator 0.88 and 0.83 of its exact
value. Both intervals of the numerator exclude the exact value (LR1 0.444, 0.404 to 0.484, against 0.511; LR9 0.318,
0.277 to 0.359, against 0.398), and so do both intervals of the denominator (1.485, 1.414 to 1.555, against 1.696; 1.467,
1.387 to 1.548, against 1.759). The ratio equals the exact value because the two shortfalls are nearly equal. The design
anticipated this ("any fraction of the exact excess that all three arms learn alike cancels"), but whether the fraction
is common is an assumption, not a measured property.

On `onpol_P` (E1), the same arms depart from the exact values in opposite ways: the numerator is at its exact value
(E2: 0.606 against 0.614 in LR1, 0.811 against 0.831 in LR9) while the denominator exceeds its exact value by a factor of
about 1.65 in LR1 (1.483 against 0.898 nats) and 1.21 in LR9 (2.359 against 1.948). So the arms do not share a common
attenuation across probe sets, and the agreement on the random-tester probes may be partly coincidental. The note
reports each half separately (7.1; 5.5) but never puts them together. Section 7.1's sentence "Both fall short of the
exact learner by a similar fraction within each world, so the ratio matches the exact value" (lines 266-267) and the
"What they establish" paragraph (lines 291-298) should say that the match of the ratio rests on equal shortfalls that
are observed on the random-tester probes only, and that on `onpol_P` the privileged arm's departure alone moves $R$ to
0.378 against 0.555. Line 302-303 says "all three arms learn about 80% to 88% of the exact excess"; on `onpol_P` the
mixture learns about 100% and the privileged arm's difference 121% to 165%. The same consideration weakens the
exclusion of the box-blind learner through the primary, which the note already concedes (lines 304-309): with the
denominator free to depart from the exact value by tens of percent, the primary does not discriminate between
learners that differ mainly in that denominator.

### M3. The "absent" same-information excess omits the pre-registered test of the same signature (lines 271-277, 306-309)

Section 7.2 calls the same-information arm's own excess "the strongest separating signature" and concludes that "the
same-information arm's model uses the full history, as the exact learner does". The values reported in that section
include LR9 on lengths 1 to 5, 0.042 (0.002 to 0.083), whose interval excludes the exact learner's 0. The pre-registered
test of exactly this signature, PB-E3-SOWN on `research/PB-E3` (record 45d8e35, result 63392c6, both before any E3A
job), measured it on B2's same-information runs (LR1, random-tester probes, lengths 1 to 5) as 0.048 (0.023 to 0.072)
nats against exact 0 and box-blind 1.119, and its rule read "neither". The note does not cite it. The conclusion
against the box-blind learner (an excess of 0.83 to 0.95 nats) is unaffected: the observed values are 20 to 45 times
smaller. But "as the exact learner does" is not established; a small, possibly real, non-zero excess is present in one
of four cells here and in the sister arm's pre-registered test. The ratio given in line 277, "roughly 30 to 45 times
larger", covers the all-lengths cells (44 and 29) and LR1 on lengths 1 to 5 (45), but LR9 on lengths 1 to 5 is about
22 times. Suggested: cite SOWN's reading and say "far from the box-blind value, close to but not always
indistinguishable from 0".

### M4. "Excludes the box-blind value in each world separately" holds for the paired difference only at the third decimal (lines 245-246)

Line 245-246 states that on the three random-tester readings the intervals "exclude the box-blind, H-scaled and
H-linear values, in each world separately as well as on the two-world mean". For the primary and secondary 1 this is
true by wide margins. For the paired difference, the per-world box-blind values are printed nowhere in the note.
Computed from `cs_results.json` (0fb9f62, `sets.RAND.overall.per_world`), the box-blind learner's per-world difference
is 0.751 − 0.420 = 0.330 in LR1 and 0.594 − 0.318 = 0.275 in LR9. With TLD's realized per-world values (`posthoc.json`,
`D_per_world.TLD_R`: 0.501 and 0.383) in place of the box-blind TLD values, as section 6 does for the pooled value,
they are 0.081 and 0.065. The observed LR1 interval is 0.082 to 0.321 (`posthoc.json`). It excludes 0.330 by 0.009 and
0.081 by 0.001. "In each world separately" is therefore a knife-edge statement for LR1, based on an exploratory
per-world interval of 12 seeds; a single seed would change it. The table row in line 242 also lists H-linear for the
paired difference as "not a test", which the sentence then includes (see m6). Suggested: restrict the per-world
sentence to the primary and secondary 1, or print the per-world box-blind differences with their margins.

## Minor findings

**m1. The frozen outputs are not bit-reproducible (code at d22f367, `scripts/research/pb_e3a_analysis.py` lines
130-132, 216-219).** Strata are Python `set`s of string probe ids; their iteration order depends on the per-process
string hash seed, and `excess_by_stratum` averages the per-probe excesses in that order. Different runs therefore sum
in different orders and differ in the last bit (36 values in `metrics.json`). No number at the reported precision and
no reading is affected, but a byte-for-byte reproduction check of `metrics.json` (as in the SHA256SUMS workflow) fails
unless `PYTHONHASHSEED` is fixed. The note does not claim byte-identity of `metrics.json`, so nothing in it is wrong;
a reproduction instruction for this analysis should state the tolerance or fix the seed.

**m2. The "neither" label does not say between which predictions (code lines 316-320).** `reading3` returns "neither
prediction (between the predictions)" for any interval that falls between two predictions. The design (section 5)
says the report states "whether below, between or above them", and addendum A1 applies only to "between 0.264 and
0.428". Had the primary read "neither", the frozen label would not have said whether A1 applies; the reader would
have had to compare the interval with the predictions by hand. Not triggered here.

**m3. The analysis writes into the data archive (code lines 940-944).** It appends to `ANALYSED` in whatever study
root it is given. Run on the archive, as the note's run was, every re-run (including a reviewer's) adds a line to a file
not covered by the copy-off manifest. The note reports the creation of that file (issue 2, lines 339-344). A
re-run instruction should point to a scratch root, as used here.

**m4. Length 0 does depend on the source posterior (lines 326-328).** The caveat says "There the exact value does not
depend on source inference". The exact length-0 value (0.380) is not the privileged share: the weight formula includes
the queried take, so the posterior over the source is updated on that one action, and log-odds are not linear in the
mixture weight. What is true at length 0 is that the episode and step mixtures coincide (the record's
`empty_history_episode_vs_step_max_abs_err`), so length 0 does not test inference *across steps*. The 0.020 shortfall
there (interval excluding 0.380) is a departure in what the arms learn from the empty history and the take alone.

**m5. "All three arms learn about 80% to 88% of the exact excess" (lines 302-303) names the wrong quantities.** The
exact same-information excess is 0, so no fraction of it is defined. The 0.80 to 0.88 fractions are those of the
numerator and the denominator (differences of arms). The arms' own excesses are 0.89 and 0.85 of exact for the
privileged arm (1.503 against 1.696; 1.496 against 1.759) and 0.91 and 0.87 for the mixture (0.463 against 0.511;
0.347 against 0.398). Line 351-352 ("in nats they are 12% to 20% lower") has the same ambiguity.

**m6. H-linear and the paired difference (lines 242, 245).** The table row says "not a test" for H-linear, as the
design does, but the sentence below says the intervals exclude the H-linear values on all three readings. Either drop
H-linear from the sentence for the paired difference or give the implied value (about 0.34 pooled; 0.40 and 0.28 per
world with TLD's realized values) and say it is descriptive.

**m7. "The privileged arm's excess lies between the exact and box-blind learners' values" (line 269).** The quantity
in the table is the denominator, the privileged arm's excess *minus* the same-information arm's. The box-blind
learner's own privileged-arm excess is about 2.0 nats (denominator 1.189 plus its same-information excess 0.830), far
above the observed 1.50. Say "the privileged arm's excess over the same-information arm".

**m8. No split against the neutral line (lines 72-77, 329-331).** The project rule asks that every contrast of two task
lines be split against the neutral line. The note names its reference (the other-object line) correctly and says the
design does not ask for the split. The neutral cue is scored for every probe (`cues.neutral` in the probe file; the
competence gate uses it), so an exploratory split of the numerator and denominator is computable without GPU time.
Its absence should be stated as an open item rather than justified by the design alone.

**m9. Length 5 in nats is not reported.** The design's descriptive list (section 5, "Descriptive only") includes
"length 5 in nats (the privileged denominator is about zero there)". `metrics.json` has it (`mean_excess_nats.*.len5`:
same-information 0.029 and 0.066, privileged 0.593 and 0.651, mixture 0.218 and 0.123 in LR1 and LR9); the note's
section 5.7 omits it. The design's parenthesis does not fit this pair of players: in `predictions.json`
(`worlds.LR1.length5_excess_over_S_nats`) the exact matched privileged excess over the same-information learner at
length 5 is 0.608 nats in LR1 and the exact matched mixture's 0.195, against observed differences of 0.564 and 0.189.
These agree well and would strengthen section 5.7; the parenthesis appears to carry over from TLD's pair.

**m10. Provenance of the box-blind values (lines 62-64, 374).** The note cites the CS record at 0fb9f62; addendum A1
cites 0fb9f62 and f82a41e. `cs_results.json` is identical at both commits (checked), and the text at f82a41e is what
corrected the record's implications for E3A. One sentence saying so would close the gap.

**m11. Claim label (lines 166-168).** The design's table gives the claim as "H-SP supported: the value matches and
moved with the pair of players"; the note's bold claim adds "(paired difference agrees)", which is the code's string
(`combined_claim`, code line 360). Both are quoted, but the note should say which one is the design's label and which
the code's output.

**m12. Readability for a researcher new to the project.**

- "Random-tester probes" (first used at line 54) is never defined. It is B2's `int` probe set, whose histories come from
  a tester acting at random rather than from either player; the whole study turns on this, because matching the
  players' exploration rates makes these histories uninformative about the player through exploration alone.
- Lines 28-31 state that matching exploration lowers the exact value from 0.428 to 0.264 but not why. One or two
  sentences from the prediction record (section 2, "Exploration matched") on how a difference in exploration rate
  alone shifts the source posterior on random-looking histories would let a reader follow the logic of the test.
- "Uncertain probes" and "exact interventional probabilities" (lines 72-75) are used without a gloss.
- "B2" appears throughout (recipe, probe file, comparators, the `PR` player of line 208) without a sentence saying what
  study it is.
- The table in 7.1 gives the box-blind same-information excess as 0.830 nats without saying why a learner of purely
  same-information data would show an excess at all (it ignores which boxes have been seen, so it cannot settle
  outcomes that the history settles). Without that sentence, section 7.2's argument is hard to follow.
- Section 10 (issues for review) mixes process items (stale header, `ANALYSED`, `--final`) with interpretive ones (items
  5 and 6). Moving items 5 and 6 into section 8 would put the limits of the claim where a reader looks for them.

## Checks that passed (no finding)

- Predictions quoted in the note match `predictions.json` at e1a0014 (SHA-256 `a3d92a87…`; H-SP 0.2637 overall, LR1
  0.3011, LR9 0.2264, lengths 1 to 5 0.2304, lengths 0 to 4 0.380, 0.265, 0.221, 0.190, 0.214; H-scaled 0.4279 and 0.3911;
  per-world TLD 0.4916 and 0.3640), `cs_results.json` at 0fb9f62 (box-blind 0.3695, LR1 0.4205, LR9 0.3185, lengths 1 to
  5 0.3666, paired difference 0.3028, `onpol_P` 0.4613) and `predictions_op0.json` at d13198d (SHA-256 `5da09b76…`;
  E1 0.555, 0.684, 0.427, 1.363, D 0.808; E2 exact episode and step values per set). The OP0 TLD-observed value 0.595
  (`tld_onpolicy_observed.json`, `c0a6927b…`) is also reproduced by the analysis as `onpolicy_E1.TLD_R`.
- The prediction commits and A1 precede the first job (02:08 to 04:37 CET, 22 December; jobs released afterwards per
  `PB_E3A_runs.md`), and are on `origin/research/PB-E3`.
- Primary, secondary 1, paired difference: containment and precision conditions applied as frozen (half-widths 0.024,
  0.030, 0.063 against 0.082, 0.065, 0.082). Claim row as in the design's table.
- E1: the denominator condition is checked against the 95% intervals of the observed denominators, as specified; no
  reading is attached.
- E2: the intersection-union p (larger of the equivalence p of the episode difference and the two-sided p of the step
  difference) and Holm over four sets match the design; largest reading p 6.5e-8. The single per-world exclusion
  reported (`onpol_S` LR1) is the only one of eight.
- Gate, data check (random-step share 0.4976 to 0.5024), competent-seed sensitivity, GPU counts and anchor fields
  match `metrics.json`. The `signs.R_below_TLD_exact` comparison with the pooled 0.428 is disclosed (issue 7) and the
  per-world maxima given there (0.376, 0.320) are correct.
- Per-world statements for the primary and secondary 1 hold against every prediction and box-blind value; no pooled
  value hides opposite per-world results (all 24 seed-world values are positive and above 0.10; the world difference
  is reported, 0.082, 0.046 to 0.118).
- Every task contrast names its reference line (the other-object line); see m8 for the neutral split.
