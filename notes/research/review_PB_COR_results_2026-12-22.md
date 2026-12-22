# Independent review of the PB-COR results note (2026-12-22)

Reviewed: `notes/research/PB_COR_results.md` at commit 8c41639, against the frozen design and code at tag
`research-PB-COR-frozen-2026-12-22` (commit cd82600), the committed analysis outputs
(`notes/research/PB_COR_analysis/metrics.json`, `report.md`, `exploratory/exploratory.json`) and the archived run
(`research_2026-12/PB_COR/main`, `design2`, `calib2` in the runs archive). Line numbers refer to the results note unless a
file is named. Nothing in the note, the design, the code or the cluster was changed.

## What the study asks, in brief

A world model trained on transcripts of a player that acts on hidden facts learns to lean on the task line ("find the
key") because that player only tries actions it knows will work. The study trains one small Transformer (0.41 million
weights) in a six-box house world under 13 training conditions, 26 seeds each, in two worlds: an *uninformative* world,
where the task line carries no information about the house (any task-line effect is inappropriate), and an *informative*
world, where the named object is more likely present (part of the effect is legitimate). The conditions are ordinary
training, two clean-data references, three *privileged* weighting corrections (exact propensity weights, clipped exact
weights, weights estimated with the hidden layout), two soft-target references, and five *deployable* corrections
(transcript-only weights, a randomized task line, a consistency penalty, naive mixing of exploration episodes, and tagged
mixing). Four frozen primaries ask whether a privileged correction is selective (P1), whether a deployable one is (P2),
whether repairs reach outcomes the history already settles (P3), and whether the lead weighting helps a planner (P4).

## Verdict

**Blocking: 0. Major: 7. Minor: 11.**

Every number in the note that I checked (all gate values, all four primaries and their parts, every table cell, every
exploratory figure in section 6, the weights, clipping and planner figures) matches `metrics.json` or
`exploratory/exploratory.json`. The four frozen readings are quoted verbatim with their labels ("supported", "not
supported", "not supported (exact weights and soft targets, both worlds)", "not supported"). The analysis code at cd82600
computes what the design specifies for P1 to P4, the platform gate, the clean-data gate, the settled-reader qualifier, the
per-model and per-condition competence rules and the lead rule, with one definitional deviation that changes no reading
(minor m2). The problems are interpretive: one reading is wrongly attributed to chance, the only passing P3 unit hides the
same kind-level reversal that sinks the other exact-weights unit, a direction is asserted that the interval does not
establish, P1's interpretation omits its own pre-specified within-kind rival, and two labels ("loss of competence" and
"competent" lead) can mislead a new reader.

## Reproduction

- The frozen analysis was rerun from a `git archive` of cd82600 on the archived run (the HEAD check was bypassed because
  the export is not a git checkout; every other check ran). Compared leaf by leaf with the committed `metrics.json` using
  the note's own `reproduction_compare.py`: 19,442 numeric leaves, the only differences being the floating-point residue
  (below 1e-16) of ordinary training's zero-by-construction selectivity contrast and the recorded calibration path. Same
  result as `reproduction_check.md`.
- The exploratory script (`exploratory/pbcor_exploratory_split.py`, SHA-256 matches its `SHA256SUMS`) was rerun on the
  archived run: `exploratory.json` and `exploratory.md` are byte-identical to the committed files.
- The script computes what section 6 of the note says it does: the split of each naming line against the neutral line on
  uncertain probes, the P3 quantity by kind of settled failure with ordinary training read on the same items, the floor
  sensitivity at 1e-4 and 1e-3, per-seed sign counts and the uninformative world's per-kind shares, and the planner under
  the neutral line. Its registration rule, minimum counts (30 overall, 10 per kind) and probe-column order match the frozen
  analysis.
- The calibration file (`calib2/calibration_summary/calibration.json`) has 78 units, seeds 2901 to 2903, and the unclipped
  exact weights competent in share 1.0 in both worlds, so the lead "IPW" follows from the frozen rule.

## Major findings

**M1. Observational soft targets' "partial (direction only)" is attributed to chance; the data contradict this (lines
249-251).** The note says the informative-world reading "partial (direction only)" for observational soft targets is what
"the planted runs showed happens by chance for conditions identical to ordinary training (design, section 4)". Three things
are wrong. First, the four parts that put it there are not near the threshold: selectivity contrast p 0.0048, legitimate
share within margin p 2.6e-22, divergence lower p 1.7e-07, Brier lower p 1e-06 (recomputed with the frozen `arm_parts`).
Second, the planted rates the note cites (design lines 244-249) are, for the informative world, "partial" (13 to 14 of 100)
and "loss of competence" (7 of 100); "partial (direction only)" appears among the planted false readings only in the
uninformative world (1 to 6 of 100). Third, the planted runs gave this condition the ordinary learner's exact answer plus
independent noise, so they cannot represent what actually happened: a finite learner trained on noise-free observational
targets is more accurate than one trained on sampled replies. Against ordinary training it lowers divergence by 0.012
(0.009 to 0.016) and Brier by 0.005, raises the legitimate share from 0.85 to 0.95 (difference 0.098, 0.067 to 0.128), and
removes none of the inappropriate share (difference 0.000, −0.022 to +0.023; removed −0.00). This is a real effect, not
chance, and it matters for reading the whole study: four of the five P1 parts can be passed by a condition that corrects
nothing, so the size part alone carries P1's discrimination, and the label "partial (direction only)" is misleading for a
condition with no correction in any direction. The same applies in the uninformative world (divergence p 0.0025, Brier
p 0.00019). Suggested text: report it as a finite-learner gain from noise-free labels, not a false positive.

**M2. The only passing P3 unit hides the same retry reversal that the note uses to explain the failing one (lines 203-204,
281-284).** The note says exact weights in the uninformative world "reach settled failures as required" and that the
informative-world unit "fails for a kind-specific reason": better than ordinary training on locked boxes, worse on retries.
The exploratory output shows the same pattern in the uninformative world, where the unit passes. On retries the ordinary
model's effect on the same items is −0.19 and the exact-weights model's +0.05, so ordinary minus exact is −0.24 (−0.46 to
−0.03), negative in 16 of 26 seeds; on locked boxes it is +1.16 (+0.96 to +1.36), 25 of 26 positive; seen elsewhere +0.07
(−0.13 to +0.26) (`registered_settled_by_kind["LR1 IPW retry"]`, `["LR1 IPW locked"]`, `["LR1 IPW elsewhere"]`). The unit
passes its contrast part only because the pooled measure averages a locked-box improvement with a retry worsening. Its own
per-kind effects are all small (+0.05, +0.12, +0.06), so the equivalence part would hold by kind; the contrast part would
not. The planner shows the matching cost in the uninformative world too: settled-take regret 1.53 points for the lead
against 0.75 for ordinary training (pre-specified secondary, ordinary minus lead −0.78, −1.16 to −0.39). The note should
say that exact weights are better than ordinary training on locked boxes and worse on retries in *both* worlds, and scope
"reaches settled failures" to "within 0.25 nats on every kind; below ordinary training on locked boxes only".

**M3. "Larger than the ordinary model's, not smaller" asserts a direction the interval does not establish (lines
204-205).** For the informative-world exact-weights unit, ordinary minus exact is −0.16 (−0.35 to +0.03), with 11 seeds
positive and 15 negative (`primary.P3.units["LR9 IPW"].ML_minus_arm`; exploratory sign count). The frozen contrast failed
(p 0.95), which shows only that the exact-weights model is not shown to be smaller. "Not shown to be smaller; the point
estimate is larger (+0.49 against +0.34)" is what the data support. The kind-level statement in section 6 (worse on retries,
−0.77, −1.03 to −0.51) is established; the pooled one is not.

**M4. P1's interpretation omits the pre-specified within-kind rival, which qualifies what "selective" means here (lines
149-151 against 253-256).** The design added a secondary rival that shrinks takes and looks separately, to ask "whether a
condition is selective within a query kind rather than merely shrinking takes more than looks" (design lines 376-378). For
the three privileged weights the answer is barely: 0.009 (−0.015 to 0.033), 0.012 (−0.005 to 0.028) and 0.016 (0.002 to
0.030), against 0.09 to 0.14 for the clean-data conditions and the interventional soft targets, and below two conditions
that correct nothing or are not selective: observational soft targets +0.051 (0.038 to 0.064) and the penalty +0.023
(0.014 to 0.032). Section 5 reports this, but P1's "What it establishes" says the weights act "selectively in the sense of
beating a matched uniform shrink" without saying that this selectivity is the take-versus-look split. That paragraph should
carry the qualifier, and its scope: informative world only (in the uninformative world selectivity is not assessable by
design), one learner, one world family, weights that need the hidden layout or the logger's exact choice probabilities.

**M5. Transcript-only weights are said to behave "as the identification argument predicts"; they did worse than predicted
(lines 179-180).** The derivation (design section 3) predicts that a perfect learner keeps all of the confounding (an
inappropriate share near ordinary training's) and that a finite learner may improve a little on rare histories. What
happened is that the inappropriate share rose above ordinary training's: 1.07 (1.04 to 1.10) against 0.92 in the informative
world, share removed −0.17 (−0.21 to −0.12), the size quantity negative in 26 of 26 seeds, and similarly 1.06 against 0.92
in the uninformative world. The legitimate share fell to 0.66 (0.60 to 0.72), divergence rose (0.114 against 0.098), the
selectivity contrast is −0.180, and the registered settled effect is 1.82 nats against 0.40 (locked boxes 3.11). 22% of its
training steps hit the gradient-norm clip, as many as the unclipped exact weights (minor m9). The note should report that
transcript-only weighting made the model worse on every measure, which the derivation did not predict, rather than present
the result as confirmation.

**M6. "Loss of competence" and "competent in every seed" are two different notions sharing one word (lines 115-116 against
167-168 and 243).** Section 3 says every condition was competent in a share 1.0 of seeds "so no reading below is qualified by
incompetence"; section 4 and 5 then report the randomized line and transcript-only weights as "loss of competence". The
per-condition label (`classify`, `scripts/research/PB_COR_analysis.py` lines 320-323 at cd82600) means: neutral-line
divergence significantly worse than ordinary training's, and not both accuracy measures better. For the randomized line in
the informative world the neutral divergence is 0.069 against 0.032 (p 1.2e-19), its Brier score is better than ordinary
training's (p 0.013) and its divergence is not (p 0.48), so it reads "loss of competence" although its divergence from the
truth equals ordinary training's (0.098). The note should define the label where it first appears and say it is not the
per-model competence rule.

**M7. P4: the lead is called competent with no qualifier, but it fails the design's own bar for reading settled outcomes,
and the "What it establishes" paragraph makes a causal attribution that was not tested (lines 223, 234-235, 312-314).** The
unclipped exact weights separate uncertain from settled takes under the neutral line with an area under the curve of 0.77
(0.76 to 0.78) in the informative world, against 0.88 for ordinary training and 0.93 for interventional soft targets; the
design's settled-reader qualifier uses 0.90 as the standard for a competent settled reader (design lines 354-356). The
reading correctly carries no qualifier, because the per-condition rule does not use this quantity, but P4's section should
state the 0.77 next to the result it explains (higher settled-take regret, 4.91 against 0.98 points), not only in the
exploratory section, where "still above the per-model competence rule, which does not use this quantity" is hard to parse.
Separately, "the planner gains from the removal of the inappropriate part where it can see it" attributes the lower
information regret to the removed share; the lead and ordinary training differ in more than that share (settled reading,
gradient clipping on 22% of steps), and no pre-specified test isolates it. "The lead lowered information regret in both
worlds" is what is established.

## Minor findings

**m1. The tagged-mixing reading is paraphrased, not quoted (lines 171, 244).** The frozen string is "partial: more
selective than the matched global shrink; divergence from the interventional target lower than ML's; Brier score lower than
ML's; inappropriate dependence at least halved against the same seed's ML [at 0.05/5: ...the same four parts]". The note's
"partial (four parts hold, not the legitimate share)" is accurate in content but omits the bracket, which says all four
parts also hold at 0.05/5, the strength the design asks a "partial" reading to carry (design lines 428-429).

**m2. The group error is probe-weighted in the code but defined as a mean over groups in the design.** Design lines 367-368:
"the mean over groups of the absolute difference". `group_error` in `wf/research/pbcor/measure.py` lines 142-149 (cd82600)
weights each group by its share of grouped probes. Recomputing the selectivity contrast with the unweighted mean gives the
same sign and significance for every condition in the informative world (exact, clipped and hidden-state weights 0.301,
0.330, 0.354 instead of 0.252, 0.263, 0.261; same-information 0.381; tagged mixing 0.225; randomized line −0.002, p 0.61),
so no part or reading would change. The planted calibration used the same code. It should be logged as a deviation of the
code from the design text in the runs record, not changed.

**m3. "They shrink the legitimate share about as much as the inappropriate one" is an untested equality (lines 178-179).**
Relative to ordinary training (0.92 and 0.85), the randomized line keeps 36% and 33% and the penalty 24% and 27%. No test
compares the two reductions. Say "by similar fractions (point estimates)", and note that both match their perfect learners'
values (0.345 and 0.390; 0.232 and 0.277).

**m4. Ordinary training's "negative" retry effect is not established and is floor-dependent (lines 279-280, 365).** −0.21
(−0.43 to +0.02) at the frozen floor of 1e-6; +0.06 (−0.09 to +0.20) at a floor of 1e-3. The pooled settled reference
"pools kinds of opposite sign" only on point estimates; its retry component is indistinguishable from zero. The substantive
point (the pooled contrast is mostly about locked boxes) stands.

**m5. "About a quarter of the legitimate share" needs its reference (line 175).** Tagged mixing's 0.73 is 27% below the
exact value 1 and 14% below ordinary training's 0.85.

**m6. The profile-against-average summary omits the depth version and is ambiguous about "best" (lines 257-261).** The
design names four versions (design section 7); the mean-by-depth version gives mean absolute error 2.85 and correlation
0.51 (uninformative) and 7.01 and 0.27 (informative). The shuffled profile has the lowest error in the uninformative world
(1.66). "Best among the structured versions" should say which versions count as structured and give all four.

**m7. "The size part held in every seed" (line 146).** The size part is a test over seeds; what holds in every seed is the
per-seed quantity being positive. The cited key is for exact weights only; the clipped and hidden-state counts (also 26 of
26) are under `per_seed_signs["LR9 IPWC"]` and `["LR9 IPWH"]`.

**m8. "Does not come through the task line" over-reads the neutral-line planner run (lines 310-311).** It shows that a
settled-take cost of similar size (+4.03 against +3.93 points) appears without the task line; it does not show that the
task line contributes nothing when present. "Is present without the task line" is what is shown. The comparison is
exploratory and is labelled so.

**m9. The clipping caveat names only the unclipped exact weights (lines 327-329).** Transcript-only weights hit the
gradient-norm clip on 21.5% (uninformative) and 22.4% (informative) of steps, clipped exact weights 2.1% and 10.3%,
hidden-state weights 3.0% and 12.8% (`clipped_steps`). This bears on M5 and on the comparison between the three privileged
weights.

**m10. The planner-regret parts are listed inconsistently (lines 99-100).** The list of parts names misdirected search but
not suppressed checks, while "information regret" is defined as premature takes plus suppressed checks plus misdirected
search. In the code (`plan.py` lines 226-245) the partition is settled, premature, wrong box, deferred and wrong
information, and wrong information splits into suppressed and misdirected. Listing the five partition parts and then the
split would remove the mismatch.

**m11. Readability.** The note is well ordered: motivation first, every condition and measure described in words, the
reference line of every contrast named (the other-object line), and the exploratory section clearly labelled. Two places
would help a new reader: define "loss of competence" and "partial (direction only)" in section 2 with the other measures
(see M1, M6), and in section 4 state once that the "parts" are one-sided tests at 0.05 unadjusted, while the primary's
p-value is the largest part times the Bonferroni factor, then Holm.

## Checked and found correct

- Gates: platform shares 1.0 in both worlds; settled-reader shares 1.0 and 0.96; clean-data contrast +0.333 (+0.318 to
  +0.348), legitimate share 0.993 (0.976 to 1.010), p-values 6.7e-26, 5.4e-21, 8.7e-28; seeds 26 of 26; no (world, seed)
  dropped.
- P1: best member hidden-state weights, family p 8.0e-08 (2.65e-08 times 3), Holm 6.4e-07 (times 4, doubled). P2: best
  member tagged mixing, own p 0.74, family 1, Holm 1. P3: largest unit p 0.9994, Holm 1, all four units testable with 26
  seeds. P4: largest part p 0.99985, Holm 1. All table cells in sections 4 and 5.
- Code against design: inappropriate and legitimate shares (two equations in the informative world, least squares in the
  uninformative one); matched global shrink (both naming lines pulled toward the neutral line by the ratio of average
  dependences, which scales their difference exactly); size part with the absolute value; equivalence by two one-sided
  tests; P3 registration on the condition's own neutral line at 0.05, with at least 30 registered items in at least 24
  seeds; P4 information regret as premature plus wrong-information; Holm with each one-sided p doubled; lead rule; the
  per-condition rule in the design's order.
- Pooled-sign checks the note makes: the uninformative world's take and look inappropriate shares have the same sign for
  every condition; the other-object line barely moves predictions against the neutral line (largest |0.14|), so the
  named-minus-other contrasts are almost entirely the named line against the neutral one.
- Exploratory labelling: section 6 states that the splits were computed after the frozen readings were seen and change
  none of them; no method, threshold or member was selected after the results.
