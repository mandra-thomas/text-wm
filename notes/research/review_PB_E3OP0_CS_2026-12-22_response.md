# Response to the independent review of PB-E3-OP0 and PB-E3-CS (2026-12-22)

Review saved verbatim in `review_PB_E3OP0_CS_2026-12-22.md` (reviewer: fresh agent given file paths only; read only;
it did not open any S-run score). Every finding is answered below. "Fixed" means the record now says what the review
asks, with the change marked in the text as made after review. No pre-pushed section, rule or computed table changed.

## Blocking

**B1 (CS section 6, E3A's primary under a box-blind learner).** Accepted and fixed. The band for "H-scaled supported"
is now half-width 0.059 to 0.082 (the precision condition was named and not applied). Section 6 now states that at
E3A's projected precision the most likely reading under a box-blind learner is "neither, between 0.264 and 0.428"
(the reviewer's simulation: 62% at seed SD 0.08, 12 seeds), which E3A reads as partial movement toward the source
posterior, and that "H-SP supported" occurs in 1 to 10% of runs, replacing "can never". I rechecked the 0.08 row by a
normal approximation (half-width 0.051; "H-scaled supported" needs a mean above 0.377, probability 0.36; "neither,
between" needs 0.315 to 0.377, probability 0.63). The D row is now said to sit near the midpoint and to mix an observed
with a hypothetical value. The suggested sentence for E3A covers both readings and the D.

## Major

**M1 (separation only through the P5 denominator).** Accepted and fixed in 4.1 and 6: on RAND the two learners'
numerators agree within 0.01 nats for both pairs, so the R gap is entirely a denominator gap, and the P5 run is the
quantity section 4.3 shows departing from both learners. The undifferenced S-run test (section 5) is presented as the
clean route.

**M2 (OP0 E1 D prediction 0.808).** Accepted and fixed in the OP0 block and section 5: with TLD's measured R (0.595)
the realized D is about 0.04, below the 0.10 criterion; recommendation (i) rests on the exact value only; the
mechanical outcome stands. E3A's design (read-only worktree, already contains the line) must be corrected by E3A's
implementer before the freeze.

**M3 (signed decile mean).** Accepted. I verified the reviewer's numbers (mean absolute difference 0.213 / 0.247 nats,
19/60 and 14/66 signs, within-decile correlation 0.13 / 0.22). "No selection of RAND probes rescues" is withdrawn and
the withdrawal stated; a prediction-selected subset regression is listed in section 5 as a candidate whose power is
unknown.

**M4 (LR9 confound with under-use of the task line).** Accepted; verified: in LR9 the interventional difference
correlates at −0.981 with $c_S$, a line-ignoring box-aware learner gives slope 0.250 (S) and 0.296 (S5), and only 3%
of $c_S$'s within-length variance is left after adjusting for it. In LR1 the difference is 0 on every probe. Section 5
now makes LR1 the test and LR9 descriptive, states the line-ignoring slopes, and adds the reviewer's weaker point
($c_S$ correlates at −0.95 with the exact step pattern in both worlds, verified) as a limit on specificity.

**M5 (TLD's realized R excludes the box-blind prediction).** Accepted and added to 4.1, with M1's caveat that this is a
statement about B2's privileged run's denominator.

## Minor

- m1, m2, m3 (OP0 6.1 wording on lengths 1 to 5, "about half", "equals within 0.05"): fixed as proposed.
- m4 (P correlations not reported): fixed in 4.2 (0.940 / 0.907, and why the P regressions were skipped).
- m5 ("within 0.02"): fixed to 0.025.
- m6 (share near zero): table header now "within 0.05 of zero", LR9 0.55 correct under that header, S5 cells filled;
  text says "exactly 0 on 60% in LR1".
- m7 (OP0 section 2, length 0): clarified in OP0 section 5's after-review paragraph rather than by editing section 2.
- m8 (unstratified B2-mix bootstrap): acknowledged as a limit; not rerun, because the bootstrap is descriptive and no
  reading depends on it.
- m9 ("structural, not a matter of sample size"): now "mainly structural".
- m10 (enumeration beyond two events checked only for LR1): closed by a three-event brute force for LR9, every source
  including S5 (`scripts/research/pb_e3cs_bruteforce3.py`; result in `PB_E3_analysis/CS/bruteforce3_LR9.log`).
- m11 (E3A design wording "only for `onpol_P`"): for E3A's implementer; noted in OP0 section 5.
- m12 ("a positive one"): fixed in OP0 6.1 to "positive or indistinguishable from zero".
