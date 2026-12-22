# Response to the review of the PB-ST results note (2026-12-22)

Review: `notes/research/review_PB_ST_results_2026-12-22.md` (commit ab758f2), of `notes/research/PB_ST_results.md` at
commit f6c5edd. Line numbers below refer to the revised results note. The frozen readings and labels are unchanged and
quoted verbatim (lines 40-42, 278, 307, 336). The design, the frozen code and `PB_ST_analysis/PB_ST_read.json` are
untouched.

**New exploratory material.** `notes/research/PB_ST_analysis/exploratory/` holds `pbst_exploratory.py`, its output
`PB_ST_exploratory.json`, the printed summary `exploratory.log` and `SHA256SUMS`. The script reuses the frozen loader
(`PBST_main.load`) and estimators (`analysis.ratio`, `analysis.stat`, `analysis.contrast`, `analysis.ratio_diff_strat`).
It asserts that its masks, without the kind restriction and with the 40-item rule, reproduce the frozen `G_set` and
carry-over ratio (with 90% interval) of all four pooled strata (`registered_replay`, `unregistered_replay`,
`registered_full`, `unregistered_uncoupled`), and that its per-seed H4 equals the frozen `tests.H4.per_seed`. It also
checks that the mean of the three per-kind length-stratified ratios equals the frozen HL inputs (0.0394 and 0.2048). All
checks pass.

## Blocking

**B1 (pooled readings average opposite kind effects).** Agreed. The review's appendix script was re-run verbatim on the
archived scores at the freeze-identical checkout and reproduces every number of its table (registered retries +0.168
nats, ratio 0.098; locked +0.368, 0.232; carried -0.822, ratio -0.463, 0 of 32 seeds positive; unregistered locked
+0.850, ratio 0.711 (0.664 to 0.758), 32 of 32; unregistered carried -0.166, ratio -0.101). The script computes what it
claims: its masks and per-seed estimators are those of `analysis.registered()` restricted to one kind, and its
jackknife is `analysis.ratio()`. One qualification: its per-kind HL ratios are unstratified within the kind; the new
script also gives the length-stratified version, whose mean over kinds reproduces the frozen HL exactly. Actions:

- New section 6.1, "Split by settled kind" under "6. Exploratory (post hoc) analyses" (lines 373-453; table at lines 391-402), with per-kind
  values, 90% intervals, seeds with items, seeds that would meet the 40-item rule and item ranges, for both comparators,
  and the legitimate association by kind. It states that the 40-item rule is not applied within a kind (line 389) and
  that the pooled frozen values average effects of opposite sign (lines 416-423).
- The reversal is described only by what the data show: it holds on all carried items without the registration filter,
  it is the coupled model's own effect (comparators within 0.035 nats of zero), and carried objects are weakly
  registered (lines 425-431). Two candidate explanations are listed as open and untested (lines 447-453).
- The general claims were rewritten. Old line 308 ("do not carry ... onto settled items they register") is now the
  pooled bound with the kind split (lines 498-504). Old lines 312-313 ("carry less than a quarter") is now "not shown to
  exceed a quarter", pooled, with the kind content (lines 504-510). Old line 331 ("both spread little at full support")
  was removed; the kind split of HL replaces it (lines 527-532). Old lines 339-340 now say that the pooled spread
  follows supervision and that the kind-level effects are explained by neither statement (lines 541-545).
- Planted learners: lines 290-293 (with the H2 spread) and caveat lines 559-563 state that the planted confusion rates and
  the bias bound were computed for learners with no kind whose effect has the sign opposite to the twin's. This is the
  review's own point (no law with opposite-signed kind effects), stated precisely: the design's planted learners do have
  kind-specific depths (design 8.1), so the note says "no kind ... of the opposite sign", not "no kind structure".
- Summary paragraph "Exploratory (post hoc)" (lines 53-60) and caveat line 556; issue 5 for the next design (line 606).

## Major

**M1 (HU label on an unadjusted bound).** Agreed. Section 5.1 (lines 264-274) now states HU's pre-specified test exactly,
with the display equation of the $t$ statistic, $p = 0.093$ and Holm $p = 0.113$, and says that the label comes from the
class, whose 90% upper bound 0.2478 is an unadjusted one-sided test at 5% (one-sided $p = 0.047$, half the two-sided
value in `tests.HU.p`). The summary gives the interval as 0.039 to 0.248 (line 38) and says the label rests on that
bound (lines 45-48). Section 7 says "not shown to exceed a quarter" (lines 504-506). Issue 1 updated (lines 590-595).

**M2 (HL "as much" for a fivefold difference).** Agreed. The summary gives both ratios, the difference, its interval and
Holm $p$ (lines 48-51). Section 5.2 adds "about five times larger" and the margin's consequence (lines 298-303). Section
7 (lines 519-532) says only the point estimate exceeds $b$ in size, the interval reaches 0.118, and $b$ does not bound
this learner's bias because no planted learner has the observed kind structure. "If anything it spreads less" is
replaced by the accurate statement with the kind split.

**M3 (no-support equality untested).** Agreed; computed rather than dropped. Section 6.3 (lines 481-488) gives the
within-condition comparison, labelled exploratory: settled 0.210 against twin 0.216 on the probability scale, ratio
0.973 (0.958 to 0.988); in nats 1.638 against 1.660, ratio 0.987 (0.973 to 1.000). The nat values reproduce the review's
1.64 and 1.66. The summary now says "nearly the twins' size" with the interval (lines 62-65), not "about as fully", and
says the absence of registration without support is built into the design. Section 7 (lines 534-545) says H1 measures
the size of the support contrast, not whether supervision matters, and that within full support the kind effects are not
ordered by support.

**M4 (registered effect not absent).** Agreed. Section 5.1 (lines 250-254), the summary (lines 44-45) and section 7
(lines 498-504) say the effect is small and its 90% interval excludes zero, and give the pooled bound "at most about 9%"
(90% upper bound 0.090), with the kind split.

## Minor

- **m1** (scratch registration range). Agreed: 6.56 to 7.19 (line 222).
- **m2** (test description). Agreed: H1 to H4 have per-seed values; HU and HL are ratios of seed means with a jackknife
  standard error (lines 185-187).
- **m3** (not every number is a JSON field). Agreed: lines 12-15 now say "or of the design section cited", and point
  exploratory numbers to their JSON; "(design)" added at the matched exact effects (line 125).
- **m4** (neutral-line split). Agreed and computed: section 6.2 (lines 455-479), both comparators. It reproduces the
  review's values (registered: aligned +0.22, other +0.14; unregistered +0.33 and +0.11). Added: on twins the effect is
  almost wholly the aligned line, and on carried objects the two lines move in opposite directions. Section 3 and the
  caveat name the reference line (lines 165-167, 570-572).
- **m5** (comparators agree on labels only). Agreed: section 7, "The replay comparator" (lines 512-518).
- **m6** (H3 label). Agreed: lines 354-356 explain that the label omits "smaller than the margin" because the point estimate
  is 0.051.
- **m7** (H4 and failed coupled scratch runs). Agreed and computed: section 6.4 (lines 490-494), 0.053 in 19 passed
  seeds and 0.058 in 13 failed ones; caveat updated.
- **m8** (earlier learners). Partly agreed. The caveat (lines 564-569) now says W6 to W6e used the same 2-layer
  Transformer family (design section 4), so the difference from them is one of design, and that PB-ST itself finds a
  small positive effect on registered retries. The design does not describe the retry-registration study's learners,
  and naming them would need a source outside this note's files, so the note says so rather than asserting them.
- **m9** (readability). Agreed: the summary opens with what is compared and defines coupled, replay, uncoupled, task
  effect, settled, open twin, full support, registration and carry-over ratio (lines 23-32), and ends with the scope
  caveat (line 67). Count law, mixture law and fixed-chance misreading are defined with a display equation (lines
  191-196); "Holm-matched" is replaced by a description of the family (line 282); margin labels are defined (line 148).
  The H-twin and H-override names are left to section 1, since the summary now quotes them only inside the frozen reading.
- **m10** (code-design divergences). Agreed; recorded as issue 6 (line 610) for the next design revision. No reading is
  affected.
- **m11** (episode count). Agreed: the scratch runs' 80,000 episodes are stated (line 143); the design inconsistency is
  recorded as issue 7 (line 616). The design itself is not edited.

m8 was partly declined: the caveat does not name the retry-registration study's learners, because the design names that
study without describing its learners and no other source in this note's files does; the note says so instead. No other
finding was declined.

## Response to confirming review

Confirming review: section "Confirming review 2026-12-22" of `notes/research/review_PB_ST_results_2026-12-22.md`. Line
numbers below refer to the results note after this change. No frozen reading or label, the design, code or JSON changed.

- **N1** (major). The registered locked-box effect is now stated against H2's override margin, from
  `PB_ST_exploratory.json` (`kind_split.coupled_vs_replay/registered.locked`): +0.368 nats, 90% interval 0.246 to 0.491
  (+0.334, 0.213 to 0.456, with the uncoupled comparator), above the 0.25-nat margin with the lower bound at it; labelled
  exploratory and not a reading, with the caveat that locked boxes are only shallowly registered (2.34 nats), so the cell
  cannot separate an override from graded carry-over near the threshold. Lines 505-512; the support paragraph says the
  no-override statement holds pooled but not on registered locked boxes (lines 553-555); the summary mentions the value
  (line 56). "Small positive effects" on retries and locked boxes became "positive effects" (line 506).
- **N2** (minor). In-place "exploratory, post hoc" labels added at lines 64, 291, 504-508, 517, 551, 577 and 584.
- **N3** (minor). The caveat credits the registered-retry finding to the retry-registration study (RR) only, says the
  design does not describe RR's learners, and says only that W6 to W6e share PB-ST's learner family; the "difference of
  design" sentence was removed (lines 574-577).
- **N4** (minor). "does not bound" became "is not known to bound" (line 535).
- **N5** (minor). "On settled items pooled over kinds, both task lines raise predictions" (line 478).
- **N6** (minor). "the pattern is the same" became "the signs are the same" at lines 406 and 481, and "the kind pattern
  appears with both comparators" became "the signs of the kind effects are the same with both comparators" (line 525).
  Lines 406-409 add the one interval that differs: on unregistered carried objects the uncoupled comparator gives
  -0.303 nats (-0.551 to -0.055; ratio -0.182, -0.329 to -0.034), excluding zero, while the replay's interval includes it.
- **N7** (minor). The last line of the main response now says m8 was partly declined and why; the B1 entry now presents
  the planted-learner wording as a precise statement of the review's point, not a correction of it. No note change.
