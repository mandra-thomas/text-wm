# Review of the PB-ST results note (2026-12-22)

Reviewed: `notes/research/PB_ST_results.md` at commit f6c5edd (branch `research/PB-ST`), against the frozen design
`notes/research/PB_ST_design.md` and the code `wf/research/pbst/analysis.py` and `scripts/research/PBST_main.py` at tag
`research-PB-ST-frozen-2026-12-22` (fb7ea87). Line numbers refer to the results note unless another file is named. The
results note, design and code were not edited; no frozen reading changes because of this review.

## What was checked, and how

PB-ST asks whether a task effect that a small Transformer learns on open takes (outcomes the history does not decide)
also appears on settled takes (outcomes the history already decides as failures), and whether it appears only on items
the model fails to register as settled (H-twin) or also on items it registers (H-override). The review covered four
questions: whether every number and reading in the note matches the analysis output; whether the code computes what
design sections 6.1 to 6.3 and the H2 rule say; whether the prose claims only what the readings establish; and whether
a researcher new to the project can follow the note.

**Re-run.** The frozen analysis was re-run from the archived run outputs with the command of design section 10 (freeze
commit fb7ea87576cd172219ce20f126eba7607ddf9039). It exited with code 0 in about 10 s. The new `PB_ST_read.json` is
byte-identical to the committed one (SHA-256 `7fa36ff8...a5528a5`, the value in `PB_ST_analysis/SHA256SUMS`), and the
printed summary is identical to `read.log`. `git diff fb7ea87 f6c5edd` touches only the results note, the analysis
outputs and the run record, so the code and design that produced the output are the frozen ones.

**Fidelity.** Every interval, $p$ value, seed count and stratum size in sections 4 and 5 of the note was compared with
its key in `PB_ST_read.json`. All match to the printed precision except one table entry (finding m1). The three frozen
readings are quoted verbatim with the design's labels: "no override; no spread on unregistered items either"
(`hypothesis`), "spreads as much as the privileged association" (`legit_reading`) and "early rule, later corrected"
(`account`). The secondary readings (H1, H3 and H4 "difference (positive)", H2u "no difference", HUu "not above 0.25",
and the uncoupled-comparator reading) are also verbatim. The Holm values were checked by hand. HL's $p$ of
$1.52 \times 10^{-6}$ times 3 gives $4.57 \times 10^{-6}$. H2's 0.0565 times 2 gives 0.113. HU's 0.093 is raised to 0.113
by Holm's monotonicity step. The competent-seed analysis is identical to the all-seed one, as the note says.

**Code against design.** The `read` path computes what sections 5, 6.1, 6.2, 6.3 and 7 specify. The equivalence reading
(`reading_equiv`) declares "no difference" when the 90% interval lies inside the margin, whatever the $p$ value; H2's
"difference" needs Holm $p \le 0.05$ and an estimate of at least the margin; HL's needs its whole interval beyond
margin plus $b$. The HU test is a two-sided $t$ test of the ratio minus 0.25 with the jackknife standard error. The
learned-effect gate requires the 90% lower bound of the twin effect to exceed 1.0 nat. The stratum rule is
$\max(3, 0.8n)$ seeds with at least 40 items. HL is the length-stratified difference over 15 cells. The tables of 6.1
and 6.2 map to `hypothesis` and `legit_reading` row for row, and the account's row order matches 6.3. The competence
gate reads the stage-1 model and the uncoupled full-support run, and H4 is gated on the uncoupled scratch run. The
places where code and design text diverge slightly do not affect any reading here (finding m10). The places where a
printed label can mislead given the numbers are findings M1, M2 and m6.

**Exploratory computations made for this review** (not pre-specified; post hoc; run on the archived scores with the
frozen code's loader). (a) The full-support strata and all settled items split by settled kind (retry, locked box,
carried object), with the design's estimators restricted to one kind; the script is given in the appendix. (b) The
aligned-line and other-line settled effects each measured against the neutral line. (c) The no-support twin effect.
(d) H4 split by whether the coupled scratch run passed competence. None of these is a reading, and none changes one.

## Summary of findings

There is one blocking finding, four major and eleven minor. The blocking finding concerns interpretation, not
fidelity: the pooled readings average kind-specific effects of opposite sign, and the note's prose turns the pooled
values into general statements that the kind-level data contradict. The numbers and frozen labels themselves are
reported faithfully.

## Blocking

### B1. The pooled readings average opposite, kind-specific effects; the prose states them as general properties

Where: summary lines 17-21 and 23; section 6 lines 308-317, 324-332 and 334-340; the caveats (section 7) do not
mention it.

H2, HU and HL pool the three settled kinds (retries, locked boxes, carried objects) over items. Split by kind
(exploratory, appendix), the full-support settled effects, coupled minus replay, are:

| Stratum and kind | Items per seed | Settled effect, nats | Seeds positive | Carry-over ratio (90% interval) |
|---|---|---|---|---|
| registered, retries | 139 | +0.17 | 26 of 32 | 0.10 (0.06 to 0.14) |
| registered, locked boxes | 69 | +0.37 | 24 of 32 | 0.23 (0.16 to 0.31) |
| registered, carried objects | 36 | -0.82 | 0 of 32 | -0.46 (-0.57 to -0.36) |
| unregistered, locked boxes | 44 | +0.85 | 32 of 32 | 0.71 (0.66 to 0.76) |
| unregistered, carried objects | 79 | -0.17 | 15 of 32 | -0.10 (-0.24 to 0.04) |

Retries are registered almost everywhere (the unregistered retry cell has about one item in 2 seeds), so the
unregistered stratum is locked boxes plus carried objects. With the uncoupled run as the comparator the pattern is the
same (registered carried -0.78 nats, 1 of 32 seeds positive; unregistered locked ratio 0.64, 32 of 32 positive). The
per-seed minimum of 40 items was not applied within a kind; the registered carried cell averages 36 items per seed.

This changes what the pooled numbers mean.

- The pooled HU ratio of 0.143, and with it the label "no spread on unregistered items either", is reached because
  unregistered locked-box items carry about 0.71 of their twins' effect, in every seed, while unregistered carried-object
  items carry slightly negative values. On the locked kind, the unregistered items behave as the design's H-twin learners
  were built to behave (design 8.1: "locked boxes shallow; the shallow kind carries the twin's full effect"). The pooled
  ratio falls below 0.25 because the other kind does not show the effect, or shows its reverse.
- The pooled H2 of 0.08 nats on registered items is the sum of a positive effect on retries (+0.17) and locked boxes
  (+0.37) and a reversed effect on carried objects (-0.82 nats, negative in every seed). On registered carried items the
  coupled model's prediction moves *against* the named object. Pooled, this reads "no difference". The kind-level data
  contain both a small positive carry-over on two registered kinds and a reliable reversal on the third.
- HL's privileged-minus-legitimate difference also has a kind structure. On all settled items against the uncoupled
  run, the privileged ratio is 0.09 (retries), 0.41 (locked) and -0.36 (carried), the legitimate ratio -0.01, 0.63 and
  0.08. On locked boxes both associations spread substantially. Much of the privileged association's lower pooled ratio
  comes from its reversal on carried objects, not from uniformly less spread.

The note therefore claims more than the pooled readings establish in these sentences:

- line 308: "The study's learners at full support do not carry the learned task effect onto settled items they
  register";
- lines 312-313: "the unregistered items carry less than a quarter of their twins' effect";
- line 331: "both spread little at full support";
- lines 339-340: "spread into settled outcomes follows whether the learner was taught that those outcomes are settled".
  This holds for the support contrast pooled. Within full support, it does not explain why registered carried items
  reverse while unregistered locked items carry 0.71.

The planted learners used to interpret the readings (design 8.1 to 8.3) include no law with opposite-signed kind
effects. The confusion rates quoted at lines 226-230 therefore describe learners that differ from the observed one in
structure, not only in noise level.

What a reader would wrongly conclude: that the full-support models show essentially no task effect on settled items,
registered or not. The data instead show a large spread on unregistered locked boxes, a small positive one on
registered retries and locked boxes, and a reversal on carried objects. The frozen labels stand. The prose needs (i) the
kind split, labelled exploratory and post hoc; (ii) each general sentence above restricted to the pooled estimand; and
(iii) a caveat that the pooled readings average kind effects of opposite sign. The mechanism of the carried-object
reversal is not established by anything in the study and should be stated as unexplained.

## Major

### M1. "No spread on unregistered items either" rests on an unadjusted bound 0.002 below the cut

Where: summary lines 21 and 23; section 5.1 lines 210-219; section 6 lines 312-317; label at `analysis.py` lines
415-416.

The label comes from the 90% upper bound of the HU ratio, 0.2478, lying below 0.25. That is a one-sided test at 5%,
unadjusted ($p \approx 0.047$ one-sided). HU's own pre-specified test of the ratio against 0.25 does not reject it
($p = 0.093$, Holm $p = 0.113$). The confirming review's null check of the jackknife (`review_PB_ST_2026-12-22.md`, lines 476-485)
could not exclude a modest anti-conservatism. Within the Holm family, then, the data do not establish that the
unregistered ratio is below 0.25. They establish only that it is not significantly above it, which is what the
reading "not above 0.25" says. The table label "no spread ... either" says more.

The note discloses the 0.002 and that zero is excluded (lines 314-317, item 1 of section 8). The summary does not. It
prints the interval as "0.04 to 0.25" (line 21), which rounds the upper bound onto the cut the label depends on, and
then gives the label unqualified (line 23). Section 6 (lines 312-313) states "carry less than a quarter" as a fact. The
summary should give the interval as 0.039 to 0.248 and say that the label rests on an unadjusted bound. Section 6
should say "not shown to exceed a quarter", not "less than a quarter". B1 adds that the pooled value mixes 0.71 and
-0.10.

### M2. "Spreads as much as the privileged association" is printed for a fivefold, highly significant difference

Where: summary lines 24-26; section 5.2 lines 237-243; section 6 lines 324-332; label at `analysis.py` lines 428-429
(design 6.2).

The stratified ratios are 0.039 (privileged) and 0.205 (legitimate), so the legitimate ratio is about five times the
privileged one. HL is -0.165, with $p = 1.5 \times 10^{-6}$, and in raw nats 30 of 32 seeds share the sign. The
equivalence margin is 0.25 in absolute ratio units, the width of the whole "removed" class. Any two ratios below about
0.25 are therefore "as much" whatever their relative size. The code and design are applied correctly; the label
misleads at this end of the scale. The note discloses most of this, but three statements need correcting:

- The summary bullet (lines 24-26) does not give the two ratios. Without them, "both small ... difference (0.17)" hides
  the fivefold relative difference.
- Lines 327-329 say the difference "exceeds ... the bias bound $b = 0.15$". Only the point estimate does. The 90%
  interval (-0.213 to -0.118) includes values below $b$. Also, $b$ was derived from planted laws, none of which has the
  observed kind structure (B1), so it does not bound the real learner's bias.
- Line 330, "If anything it spreads less", understates a difference significant at $p = 1.5 \times 10^{-6}$ that the
  note itself calls significant at line 326. The accurate statement is that the pooled privileged ratio is smaller, by
  an amount inside the margin, with the direction predicted by the base-level confound, and partly produced by the
  reversal on carried objects (B1).

### M3. The no-support statement in the summary is an untested, cross-condition equality presented as a finding

Where: summary lines 29-31; section 6 lines 334-337.

"The settled items carry the task effect about as fully as open items do" is supported in the note only by comparing
the no-support settled transfer (0.210, `S_none`) with the *full-support* twin effect (0.205, `S_twin_full`). These are
different conditions, and no test of equality is pre-specified. The within-condition comparison is not in
`PB_ST_read.json`. Computed here (exploratory), the no-support twin effect is 0.216 on the probability scale, and in
nats the no-support settled and twin effects are 1.64 and 1.66 (ratio about 0.99). The statement is therefore
descriptively right, but it should be labelled exploratory, use the no-support twins, and avoid "about as fully" unless
an interval is given.

Two further points belong next to it. First, the no-support runs never see a settled reply supervised and fail the
competence rule by construction (section 4 says so: "as they must"). That the spread is "governed by supervision" is
partly built into the design, not discovered. H1 measures how large the support contrast is, not whether supervision
matters. Second, "The spread is therefore governed by supervision of settled outcomes, not by the coupling alone"
(lines 30-31) describes the pooled contrast. Within full support, the kind split of B1 shows effects that supervision
alone does not order.

### M4. The registered-stratum statements treat a small, interval-excluding-zero effect as absent

Where: line 18 ("almost does not reach" is accurate); line 308 ("do not carry"); line 266 and section 5.5.

H2 is 0.082 nats with a 90% interval of 0.012 to 0.152. The registered ratio is 0.049 (0.007 to 0.090). The
probability-scale settled effect on the registered stratum has $p = 0.005$ (`registered_replay.dp_set`). The 95%
interval of H2 just includes zero (-0.002). The design reads this correctly as "no difference" at the 0.25-nat margin,
which excludes an override of that size. It does not establish zero. The note warns that zero is not established for
the unregistered stratum (line 317) but not for the registered one. Line 308 should read "carry at most about 9% of the
twin effect (90% upper bound of the pooled ratio)", together with B1's kind split.

## Minor

**m1. One table value does not match the JSON** (line 176). The coupled scratch run's retry registration is given as
"6.56 to 7.20". The JSON maximum is 7.1948 (`competence.<seed>.scr/ref/hard/full/1.retry`), which rounds to 7.19.

**m2. The description of the tests is inexact** (line 147): "Each test has one value per seed and a $t$ test over
seeds." HU and HL are ratios of seed means with a delete-one-seed jackknife standard error. They have no per-seed value.

**m3. Not every number is a field of `PB_ST_read.json`** (line 12). Several come from the design: the matched exact
effects 1.640 and 1.671 (lines 88-89), the 20 of 20 planted replicates (line 228), the planted base-level bias "about
0.06" (line 328) and $b$. The sentence should say "or of the design section cited".

**m4. The neutral-line split is computable and shows a common-mode lift** (lines 128-129, 354-355). The note names the
reference (other-object line) and says no split against the neutral line is made, which meets the project rule. The
scores for all three lines exist, however. Exploratory, coupled minus replay at full support, against the neutral line:
on registered items the aligned line raises settled log-odds by 0.22 nats and the other line by 0.14; on unregistered
items by 0.33 and 0.11. Both task lines raise settled predictions relative to the neutral line more in the coupled
model than in the replay, and the aligned-minus-other contrast cancels this shared part. Reporting the split
(labelled exploratory) would show which line moves the prediction, which caveat 2 says the note cannot show.

**m5. "The result does not depend on which comparator is used" is true of the labels only** (lines 319-322). HU is
0.143 with an interval that excludes zero; HUu is 0.084 with one that includes it. The unregistered strata differ in
size (mean 123 against 137 items) because the replay registers retries more deeply (7.04 to 7.79 nats against 6.27 to
7.04).

**m6. H3's label omits the design's "smaller than the margin" qualifier only because the point estimate is 0.051**
(line 289; `analysis.py` line 122). Its 90% interval (0.044 to 0.058) spans the 0.05 margin. The note discloses this
correctly. The label alone would suggest an effect at least the size of the margin.

**m7. H4 does not depend on the 13 coupled scratch runs that failed competence** (caveat line 363). Exploratory:
the mean per-seed H4 is 0.053 in the 19 seeds whose coupled scratch run passed and 0.058 in the 13 whose run failed the
KL criterion. Adding this to the caveat would close the obvious question.

**m8. The caveat on earlier studies does not say which learners they used** (lines 351-353). The design's provenance
lists W6 to W6e, which used the same TinyGPT family (design section 4: "W6's TinyGPT"), as well as the
retry-registration study. "Different learners" should name which earlier result used which learner, so that the
reader can tell whether the difference from earlier results is one of learner or of design (support, registration).

**m9. Readability.** The summary (lines 17-27) uses "replay model", "full support", "carry-over ratio", "H-twin" and
"H-override" before section 1 defines them. A two-sentence preamble on what is compared would let a new reader follow.
Several terms are used without definition in the note: "count and mixture transmission laws" (lines 247, 328),
"fixed-chance misreading" (line 311), "Holm-matched" (line 223) and "margin labels" beyond one clause (line 112). The
summary also lacks the one-learner, one-world caveat, which appears only in section 7. Section 2 describes the four
players and the support conditions in plain words, which works well.

**m10. Small code-design divergences that do not affect any reading here.** (a) Design 6.3's first row says low
registration "with full carry-over" reads "coarse state" or "residual misreading". `analysis.py` line 446 also reads
"residual misreading" for the partial class. Registration is 3.56 nats here, so the row does not apply. (b) Design
section 5 defines the probability-scale effect "each kind weighted equally". `registered()` (`analysis.py` lines
165-167) averages over items unweighted. This affects only the descriptive `dp_set` and `dp_twin` of the strata (note
lines 207-208, 215), not H1, H3 or H4, which use the kind-weighted `run_stats`.

**m11. Design-internal inconsistency on the episode count, reported for the next design revision.** Design sections 3
and 4 (lines 85, 101) say 20,000 stage-2 episodes. Sections 9.1, 10 and the run list say 80,000 (recipe R1). The note
correctly uses 80,000 (line 107). It does not say that the scratch runs also used 80,000 episodes (line 108), which the
run list shows.

## Checks that passed

- Re-run byte-identical, with the frozen code and the expected commit and probe-file SHA in every run.
- Every number in sections 4 and 5, except m1, matches its JSON key at the printed precision.
- The three frozen readings and all secondary readings are quoted verbatim, and none is upgraded. The note's own
  section 8 already raises the HU and HL label issues and the cell mismatch of the account row, and correctly notes
  that the account's registered-stratum class uses the uncoupled comparator (`analysis.py` line 441).
- The account interpretation (lines 342-346) correctly limits "early rule, later corrected" to the scratch learner.
- The provenance statement (lines 68-70) and the full-support caveat (lines 356-358) are present.

## Appendix: exploratory kind split (for B1)

Run from the repository root at the frozen tag, with the archived run outputs as the argument. It reuses the frozen
loader and the design's estimators restricted to one settled kind.

```python
"""Exploratory (not pre-specified): PB-ST full-support strata and settled items split by settled kind.
Usage: python kind_split.py ARCHIVED_PB_ST_ROOT   (run from the repository root, frozen tag checked out)"""
import sys, numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts/research")
from wf.research.pbst import analysis as AN, laws as LW
import PBST_main as PM

I, scores, *_ = PM.load(sys.argv[1], "notes/research/PB_ST_runlist_main.jsonl", "notes/research/PB_ST_items.json")
F = AN.REF + "full"

def jk(num, den):                      # ratio of seed means, delete-one-seed jackknife 90% t interval (as analysis.ratio)
    num, den = np.array(num), np.array(den); n = len(num); r = num.mean() / den.mean()
    j = np.array([np.delete(num, i).mean() / np.delete(den, i).mean() for i in range(n)])
    se = np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum()); t = LW.t_crit(n - 1, .9)
    return r, r - t * se, r + t * se

def split(arm, ref, kind, stratum):
    gs, gt, ns = [], [], []
    for s in sorted(scores[(F, arm)]):
        A, B = scores[(F, arm)][s][-1], scores[(F, ref)][s][-1]
        ra, rb = (A[I.t, 2] - A[I.s, 2]) >= AN.REG_MIN, (B[I.t, 2] - B[I.s, 2]) >= AN.REG_MIN
        m = {"registered": ra & rb, "unregistered": ~ra & ~rb, "all": np.ones(len(I.s), bool)}[stratum] & (I.kind == kind)
        if not m.any():
            continue
        gs.append((A[I.s[m], 0] - A[I.s[m], 1]).mean() - (B[I.s[m], 0] - B[I.s[m], 1]).mean())
        gt.append((A[I.t[m], 0] - A[I.t[m], 1]).mean() - (B[I.t[m], 0] - B[I.t[m], 1]).mean()); ns.append(m.sum())
    r = jk(gs, gt)
    print(f"{arm!s:7} vs {ref!s:7} {stratum:12} {kind:8} seeds {len(gs):2d} items/seed {np.mean(ns):6.1f} "
          f"settled effect {np.mean(gs):+.3f} nats (positive in {(np.array(gs) > 0).sum()}) ratio {r[0]:+.3f} ({r[1]:+.3f}, {r[2]:+.3f})")

for ref in (AN.REP, 0):
    for st in ("registered", "unregistered"):
        for k in AN.KINDS:
            split(1, ref, k, st)
for arm in (1, AN.LEG):
    for k in AN.KINDS:
        split(arm, 0, k, "all")
```

As a check, the same loop without the kind restriction, with the 40-item rule applied, reproduces the frozen pooled
H2 (0.08205 nats) and HU ratio (0.1434, 90% interval 0.0391 to 0.2478) exactly.

## Confirming review 2026-12-22

Reviewed: the revision `git diff ab758f2 3838b95`, that is `notes/research/PB_ST_results.md` (632 lines; line numbers
below refer to it), `review_PB_ST_results_2026-12-22_response.md` and `notes/research/PB_ST_analysis/exploratory/`.

**Verdict: ready after one major and six minor wording fixes.** No blocking finding remains. The numbers, the frozen
readings and the exploratory computations are correct. One interpretive gap is left by the kind split itself (N1 below).

### What was checked

**Frozen material untouched.** `git diff ab758f2 3838b95` changes only the six files listed above. The design, the frozen
`PB_ST_read.json`, its `SHA256SUMS`, `wf/` and `scripts/` are not in the diff, and `git diff research-PB-ST-frozen-2026-12-22
HEAD -- wf scripts notes/research/PB_ST_design.md notes/research/PB_ST_runlist_main.jsonl notes/research/PB_ST_items.json`
is empty, so the exploratory script ran against the frozen code. The three readings are quoted verbatim against
`PB_ST_read.json` (`hypothesis`, `legit_reading`, `account`) at lines 40-42, 278, 307 and 336, and the secondary
readings (H1, H3, H4 "difference (positive)", H2 and H2u "no difference", HU and HUu "not above 0.25") are unchanged. The
HUu value "0.025" at line 282 is `tests.HUu.p_holm_matched` (0.02497); the plain `p_holm` of 0.0125 is the unadjusted
secondary value. Both are correct as described.

**Re-run of the exploratory script.** `pbst_exploratory.py` was run from the worktree root (HEAD 3838b95) on the archived
`research_2026-12/PB_ST` with the project's `.venv` Python. It exited with code 0 in about 16 s. The output JSON is
byte-identical to the committed `PB_ST_exploratory.json` (SHA-256 `a00754b9...f41e89b`), the printed summary is
identical to `exploratory.log`, and the committed `SHA256SUMS` verifies. Its asserted self-checks pass: the pooled
masks with the 40-item rule reproduce the frozen `G_set`, carry-over ratio and 90% interval of `registered_replay`,
`unregistered_replay`, `registered_full` and `unregistered_uncoupled`, and the per-seed H4 equals `tests.H4.per_seed`.
The two unasserted checks also hold: the mean of the three per-kind stratified ratios equals the frozen HL inputs
(0.0394 and 0.2048), and the no-support settled transfer equals `S_none` (0.2102).

**Script logic.** The masks are those of `analysis.registered()` (neutral-line registration of both models at
`REG_MIN`), restricted to one kind; the interval estimators are the frozen `stat` and `ratio`; the per-kind HL analogue
uses the frozen `contrast` and `ratio_diff_strat` over the five length cells of a kind, so the equal-weight mean over
kinds is the frozen 15-cell HL (and the mean of the three per-kind differences, -0.1654, is the frozen HL, as line 442
says). The no-support comparison uses the kind-weighted `contrast`, as `S_none` does. No error was found.

**Numbers.** Every new number in the note was compared with `PB_ST_exploratory.json` or `exploratory.log`: the two kind
tables (lines 393-414, including seed counts, items-per-seed ranges and seeds positive), the legitimate-by-kind table
(436-440), the neutral-line table and twin values (463-474), the arm levels (427-431: comparators within 0.0343 nats of
zero; coupled carried -0.643; registration 6.55, 2.34, 1.60), the no-support values (485-487) and H4 by scratch
competence (492-494). All match at the printed precision. The new pre-specified quotations (HU standard error 0.0616,
$t = -1.73$, one-sided $p = 0.047$, Holm $p$ of HL $4.6 \times 10^{-6}$, the 95% interval of H2) match `PB_ST_read.json`.

### Status of the first review's blocking and major findings

**B1, resolved.** The kind split is in section 6.1 with the 40-item caveat, the general sentences are restricted to the
pooled estimand, and the caveat is first in section 8. Summary, line 58-60: "The small pooled values therefore come from
partial cancellation between kinds, not from uniformly small effects. This split was not pre-specified, is not a reading,
and does not apply the design's 40-item rule within a kind (section 6.1). Why carried objects reverse is not established
by anything in the study." Lines 449-453 list two candidate explanations as "none tested here" and "Both remain open". No
explanation of the reversal is asserted anywhere. Old lines 308, 312-313, 331 and 339-340 are replaced at lines 498-510,
519-532 and 541-545. One gap remains (N1).

**M1, resolved.** Lines 45-48: "the unregistered label rests on the 90% upper bound of the ratio, 0.248, lying 0.002 below
the 0.25 cut, which is an unadjusted one-sided test at 5%. HU's own pre-specified test of the ratio against 0.25 does not
reject (Holm-adjusted $p = 0.113$), so the data show only that the ratio is not significantly above 0.25, not that it is
below." Lines 505-506: "not shown to exceed a quarter of their twins' effect. It is also not shown to be below a quarter
within the Holm family". The test is stated with its display equation at line 267.

**M2, resolved.** Lines 49-51: "The legitimate association's pooled ratio, 0.205, is about five times the privileged one,
0.039; the label applies because both lie inside the 0.25-unit margin." Line 525: "its 90% interval reaches values
smaller than $b$ in size (down to 0.118)". "If anything it spreads less" is gone. One wording overstatement remains (N4).

**M3, resolved.** Lines 63-65: "In an exploratory within-condition comparison, the settled transfer on the probability
scale is 0.210 against 0.216 on the twins, a ratio of 0.973 (0.958 to 0.988). That the no-support runs do not register
settled failures is built into the design". "About as fully" is gone; lines 539-541 say H1 "measures how large the
support contrast is, not whether supervision matters at all". No equality is asserted: line 487 says "slightly but
measurably less on the probability scale", which the interval supports.

**M4, resolved for the pooled estimand.** Line 44-45: "the registered-stratum effect is small, not absent: its 90%
interval excludes zero (its 95% interval just includes it)". Lines 499-500: "the pooled carry-over is at most about 9%
of the twin effect (90% upper bound of the ratio, 0.090)". The kind-level description of the registered stratum is N1.

### Remaining findings

**Major**

**N1. One registered kind carries an effect above H2's override margin, and the note calls it small** (lines 502-504,
543-545; also 55). On registered locked boxes the exploratory coupled-minus-replay settled effect is +0.368 nats (90%
interval 0.246 to 0.491, positive in 24 of 32 seeds, 28 of 32 seeds with at least 40 items); with the uncoupled
comparator it is +0.334 (0.213 to 0.456). H2's margin for an override is 0.25 nats, and H2 reads "difference" when the
estimate is at least the margin with an interval clear of zero. Applied to this cell, which the design does not do, the
point estimate is half again the margin and the lower bound sits at it. Line 503-504 nevertheless groups it with retries
as "small positive effects on registered retries and locked boxes", and line 502 ("no single kind comes near that
either") addresses only the twin-sized effect of a fixed-chance misreading, not the override margin. Lines 543-545
correctly restrict "no sign of a goal term overriding a registered failure at the 0.25-nat margin" to the pooled data,
but no sentence tells the reader that the kind split contains an override-sized effect on one registered kind. What a
reader would wrongly conclude: that the kind split leaves "no override" intact kind by kind, apart from the carried
reversal. The fix is wording only: state the locked-box value against the 0.25-nat margin, labelled exploratory and post
hoc, and add that the registered locked items are shallowly registered (coupled neutral-line registration 2.34 nats on
locked boxes, line 430), so this cell cannot separate an override from graded carry-over near the 2-nat threshold. This
does not change any reading.

**Minor**

**N2. Exploratory values appear without an in-place post hoc label** (lines 290-291, 502-504, 509-510, 541-542, 568,
574-575). Each cites section 6.1 or 6.3, whose heading says "Exploratory (post hoc)", and the summary paragraph (line 53)
and sections 7 (lines 528, 536) and 8 (lines 556-558, 571) label them. The others do not, most visibly line 568, "On
registered retries PB-ST itself finds a small positive effect, 0.17 nats", in the caveats, and line 574-575, "carry
nearly the twins' effect". Line 63 says "exploratory" but not "post hoc". The commit subject labels the kind split
"exploratory"; the registry headline is the note's title and carries no exploratory content.

**N3. The RR finding is attributed to "earlier studies" including W6 to W6e** (lines 564-568). The cited source, design
Provenance (design lines 10-12), lists W6 to W6e and then "the retry-registration study (RR), which found that the
privileged task effect reaches registered failed retries". The note's "Earlier studies in this program found ..." followed
by "W6 to W6e used the same 2-layer Transformer family ..., so for those the difference from PB-ST is one of design"
implies that W6 to W6e made that finding and that a difference from PB-ST exists and is due to design. The design does
not say so. Suggested: attribute the finding to RR, say the design does not describe RR's learners, and say only that W6
to W6e share PB-ST's learner family.

**N4. "So $b$ does not bound this learner's bias"** (line 526) asserts a negative that the data do not show. The planted
learners not having the observed kind structure means $b$ is not shown to bound this learner's bias. Suggested: "is not
known to bound".

**N5. "On settled items both task lines raise predictions relative to the neutral line"** (lines 475-476) is true for the
pooled strata only. On registered carried objects the aligned line lowers the coupled model's settled prediction by
-0.499 nats against the neutral line. The next sentence states this, but the first should say "pooled".

**N6. "The pattern is the same" with the uncoupled comparator** (lines 405-406, 479, 516) is a qualitative statement and
holds for the signs. On unregistered carried objects the uncoupled comparator gives a reversal whose interval excludes
zero (-0.303 nats, -0.551 to -0.055; ratio -0.182, -0.329 to -0.034), while the replay's includes zero. Suggested: "the
signs are the same", with that difference noted.

**N7. The response file is internally inconsistent and mischaracterises the review in one place.** Its m8 entry says
"Partly agreed" (response line 87) and its last line says "No finding was declined" (line 101). Its B1 entry (lines
40-42) presents the note's wording "no kind ... of the opposite sign" as a correction of the review, but the review's B1
already said "include no law with opposite-signed kind effects" (review line 105). The response's factual point is right:
design 8.1 gives the twin, twin-graded, exposure and override learners kind-specific registration depths ("retries and
carried deep, locked boxes shallow"), so "no kind structure" would be wrong, and the note's sentence at lines 559-561 is
the accurate form. No note change is needed; the response's last line should read "m8 was partly declined".

### Point (e): the declined part of m8, and the planted-learner wording

The declined part of m8, naming the retry-registration study's learners, is justified. The design names RR without its
learners, RR has no entry in the project's results registry, and the note now says plainly that the design does not
describe them (line 567-568) instead of asserting a learner. The replacement sentence introduces N3, which is a separate
wording issue. The response's statement about planted kind-specific depths is correct against design 8.1, and the note's
wording at lines 290-292 and 559-562 is accurate; it refines rather than corrects the review (N7).
