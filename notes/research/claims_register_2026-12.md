# Claims register (2026-12-09; updated the same evening; review corrections the same night; updated 2026-12-12, four times; updated 2026-12-13, twice)

Every result claim the project could make, course-era and post-course, with its status, its numbers as committed, the
evidence (path and the short hash of the last commit touching that file), the 2026-12-06 audit corrections that apply,
and its scope. Null and negative results are listed with the same prominence as positive ones. Nothing here upgrades a
reading: each claim carries the label its own study gave it, and corrections made by the audit of 2026-12-06 (recorded
in `A_results.md` §10–11, `C_results.md` §8, `E_results.md` §7, the generalization notes, the agent-harm notes, and on
`main` in commit 485c012) are used in place of the statements they corrected. Companion: `status_2026-12-09.md`
(what is finished, queued or blocked); its update with the evening's results is `status_2026-12-09b.md`. The update
of 2026-12-12 (section "Update of 2026-12-12", below the second update) adds the results of 2026-12-09 to 2026-12-12; its companion is `status_2026-12-12.md`. The second update of
2026-12-12 (08:10 EST, below the third update and its corrections log) adds seven later results. The third update of 2026-12-12 (about 17:30
EST, below the fourth update) adds the results, designs and running studies of 08:10 to 17:30, sorted into confirmatory
results, exploratory analyses, methodological failures and open questions. The fourth update (about 18:00 EST, below
the fifth update) enters W8c and W6e. The fifth update (2026-12-13, below the sixth update) enters the results of DR3
(with DR3x's post hoc qualification), W8d, W8e and ESp, and two frozen studies in flight, DR3p and W2s2, with status
only. The sixth update (2026-12-13, first section below) enters the results of DR3p and W2s2.

## Sixth update of 2026-12-13 (read this first)

This update enters the results of the two studies that the fifth update listed as pending, DR3p and W2s2. Every number
was copied from the results note named in the entry, at the commit given, on origin after `git fetch`; the numbers
listed under "Could not verify" as checked were then checked against the study's metrics file (the others are listed
there as copied and not checked): DR3p's `DR3p_metrics.json` in the run archive (its SHA-256 and that of `DR3p_report.md`
match the archived `SHA256SUMS`) and W2s2's `W2s2_metrics.json` as committed beside its note (its SHA-256 matches the
committed `SHA256SUMS` and the archive copy). What was and was not checked is listed under "Could not verify". GPU-hours
are each note's figure, with the shared ledger's `actual` rows (`text-wm-runs-archive/ledger/ledger.tsv`) beside them.
PC-109 (DR3p) and PC-110 (W2s2) are rewritten in place from pending entries into result entries, as PC-105 and PC-106
were before them. No entry is added. No status note accompanies this update. The fifth and sixth updates were then
reviewed together by one independent reviewer (`review_claims_register_updates5-6_2026-12-13.md`, saved verbatim); its
findings and the fixes are in corrections 37 to 39.

| Study, in plain words | Note (branch, commit) | Label | Entry |
|---|---|---|---|
| DR3p: DR3's Qwen3-1.7B-Base adapters (five coupling arms, 16 seeds) driving W8c's value-of-information planner, to ask whether the direction and size of the learned distortion change planning errors and regret | `DR3p_results.md`, `DR3p_runs.md`, `review_DR3p_results_2026-12-13.md` (DR3p, 89e0d21); design frozen at `research-DR3p-design-frozen-2026-12-13` (c4983ef) | post hoc in origin; primary family (four tests, Holm) and the full version's dose family (four tests, Holm) confirmatory for a new question; threshold-planner family a pre-specified secondary; the rest secondary, descriptive or post hoc as labelled | PC-109 |
| W2s2: W2s's broken and sham training transcripts in a world where every object and receptacle name is a meaningless code, to ask whether the no-task-line arm's goal effect, and its dependence on the take–listing contingency, survive without nameable objects | `W2s2_results.md`, `W2s2_runs.md`, `W2s2_analysis/`, `review_W2s2_results_2026-12-13.md` (W2s2, fd24450); design frozen at `research-W2s2-design-frozen-2026-12-13` (15bd472) | post hoc; one primary reading that its design calls "confirmatory only in a narrow sense"; three co-readings; one secondary test; the rest exploratory | PC-110 |

**Not independent.** DR3p drives W8c's planners, configuration and reading rules with DR3's adapters (PC-105, PC-106);
W2s2 repeats W2s's broken and sham constructions at fresh seeds and compares with W2s's nine natural pairs (PC-94).

**A. Confirmatory results.**
1. **DR3p (PC-109), value-of-information planner, Qwen3-1.7B-Base, 16 seeds per arm.** In the design's required wording
   (the first applicable row of its frozen outcome table): **"Optimism produces premature commitment and regret. A
   deferral by rm1 is not shown (as in W8c's symbolic models)."** The strongly informed arm's (rp1's) task line makes the
   planner take at once where looking first is optimal, beyond the uncoupled arm's (r0's) line: H1 +0.379 of such
   episodes (95% +0.344 to +0.413), "difference (positive)", all 16 seeds positive, attributable. That costs regret
   against the optimal planner: H3, rp1's line cost minus r0's, +2.50 points of expected success (+2.21 to +2.79),
   "difference (positive)", attributable, regret condition met (+2.30 with the line). For the strongly anti-informed arm
   (rm1) a line-induced deferral beyond r0's is not shown: H2 −0.027 (−0.077 to +0.023), "seeds disagree in sign; not
   determined". rm1's line cost shows no difference from r0's within ±1.0 point: H4 −0.15 (90% −0.30 to −0.003), "seeds
   disagree in sign; no difference" (smaller costs are not excluded; the margin is 40% of H3's effect). The design's joint
   claim, "direction sets the kind of first decision", is **not read**. Dose family: G1 (premature commitment per nat of
   exact excess, informed side) +0.230 and G3 (line cost, informed side) +1.53 points per nat, both "difference
   (positive)", attributable; G2 (deferral, anti-informed side) "seeds disagree in sign; not determined"; G4 (line
   cost, anti-informed side) "seeds disagree in sign; no difference" within ±0.5 points per nat. All four shape readings are **"not determined"** under the frozen code; the literal design
   text would read G1 and G3 "graded"; the note records the discrepancy and makes no shape claim. **Fragility:** with the
   line, 92% of rp1's first decisions (0.919, 0.894 to 0.945) lie within a 0.25-nat shift of switching between taking and
   gathering, so the size of the 38% share and of the 2.5-point cost is not robust; the direction is consistent across
   all 16 seeds.
2. **W2s2 (PC-110), OLMo-2-1B, coded world, minimal plan of six seed pairs.** Every gate passed at its only attempt. The
   coded sham version's goal effect on the 414 take failures decided by position, above the coded backbone, is 1.03 nats
   (0.70 to 1.37), **"present"**. The fraction of it kept in the broken version is 0.56 (95% Fieller 0.33 to 1.00),
   **"not determined"**, outcome row **R5**: "Nothing concluded about the kept fraction; the existence result stands."
   The broken effect is below the sham effect at all six seeds; the design prints that count and does not read it.
   Co-readings: manipulation check (the coded sham models respond to a mere mention of a code) "present", 0.79 (0.55 to
   1.04); gap-normalized kept fraction 0.71 (0.44 to 1.15), "less than two thirds removed, size not determined", printed
   beside the primary; decisiveness condition met. Secondary, coded minus natural kept fraction, 0.07 (−0.24 to 0.39),
   **"not determined"**: the register does not say that the two worlds keep the same fraction.

**B. Exploratory, secondary and post hoc.**
1. **DR3p's threshold planner (pre-specified secondary, Holm over four).** It reverses the picture in behaviour but not
   in cost: rm1's line cuts the take-first share where taking at once is optimal by 57.8 percentage points beyond r0's
   (H2 −0.578, −0.678 to −0.477, "difference (negative)", attributable), while both strong-arm line-cost contrasts with
   r0 (H3 and H4) read "seeds disagree in sign; no difference" within their margins; this planner never takes first where looking is optimal, so its H1 reads "not
   determined (zero spread across seeds)".
2. **Why DR3p's H2 is not determined (descriptive; neither account is identified).** At the planner's own queries rm1's
   line lowers the seen-box take now and the same box once certain by nearly the same amount (−1.36 and −1.23 nats), a
   profile of −0.13 nats against r0's −0.06, a sixth to a quarter of what the design's arithmetic assumed. And, post hoc:
   without the line every arm's planner already gathers first in most of the episodes where the oracle takes at once
   (take-first share 0.21 in rm1 to 0.47 in rp1, against the oracle's 1.00 and the 0.90 the design's power simulation
   assumed), leaving little room for a line-induced deferral. DR3's rm1 models do not err in box choice, the route by
   which W8c's symbolic rm1 models paid about 6 points.
3. **DR3p beside W8c (descriptive, not formally compared).** The optimistic side agrees in sign and comparable size (H3
   +2.50 against W8c's D+ +2.0, +1.7 to +2.3, "seeds disagree in sign; difference (positive)", 29 of 30 seeds positive;
   rp1's premature-commitment shift +0.379 against +0.41), although the line-cost intervals barely overlap (per-arm rp1
   line costs 2.63 against 1.8). The pessimistic side does not replicate: H4's 95% upper limit (+0.03) lies below the
   whole of W8c's D− interval (+0.6 to +1.2; "seeds disagree in sign; difference (positive)", 27 of 30 positive). A narrow
   replication on another platform is a boundary condition, not generality.
4. **DR3p's informed-side dose response is concentrated in the strong arm** (descriptive): rph's line adds 3.3% premature
   commitments and 0.55 points of line cost beyond r0's; rp1's adds a further 34.6% and 1.95 points. A post hoc
   sensitivity shows the G3 shape reading also depends on the margin applied to the adjacent contrasts.
5. **W2s2 printed and exploratory quantities.** The same kept fraction on the standardized, probability and net-decision
   scales is 0.89 (0.65 to 1.23), 0.81 (0.46 to 1.51) and 0.93 (0.20 to 3.03), printed, not read. The coded and natural
   sham effects (1.03 and 0.93 nats) are not distinguished (difference 0.11, −0.24 to 0.45), a comparison the design
   calls confounded by tokenization, length and decisiveness; this is not a "same size" claim. On non-take failures
   decided by position, where the contingency was not broken, the coded kept fraction is 1.02 (0.55 to 2.17), an
   interval that does not exclude a substantial reduction. In both worlds most of the sham goal effect is plain mention
   (coded: raw mention 0.61 of a raw goal effect of 0.86 nats; natural, W2s: 0.75 of 0.91); in the coded broken version
   mention is less than half of the goal effect (raw 0.18 of 0.41). The goal-minus-mention remainder is 0.24 (0.09 to
   0.39) in the sham and 0.23 (0.14 to 0.32) in the broken version; no test compares versions or worlds.
6. **W2s2's post hoc paired test** of broken minus sham (−0.45 nats, 95% −0.90 to −0.0006) was looked at only after the
   Fieller interval's upper end was seen to lie near 1; the note labels it post hoc, not a reading, and concludes nothing
   about removal from it. The register does the same.

**C. Methodological failures, stops and deviations.**
1. **DR3p.** No deviation: run and analysis both at the freeze commit c4983ef; every gate passed; all 80 models passed
   the scoring check (median and 95th-percentile differences from DR3's stored scores 0.0 nats; largest single
   difference 0.250 nats; smallest Pearson 0.99997); no model dropped; no seed stopped by the time guard. A
   **design–code discrepancy** in the shape rule, found after the data were read, is recorded in the note's status block
   and not treated as a deviation because nothing was changed: the design text would read the two informed-side shapes
   "graded" (a mild arm's contrast with r0 is a "difference, within the margin: negligible", which design section 7.3
   counts as a kind of difference), while the frozen code, whose rule the design's power simulation and tests used, reads
   all four "not determined". The note follows the frozen code and makes no shape claim. 2.622 GPU-h on the main job
   against 3.92 reserved (115 s per model against 147 s estimated).
2. **W2s2.** No deviation, no resubmission, no run dropped; the one allowed pre-reading resubmission was not needed.
   Every gate passed at its only attempt: data gate (31 unit tests and 115 data checks at all eleven seeds), competence
   gate (two calibration runs at seeds 31 and 32 passed C1, C2, C2′ and C3), timing gate (slowdown 0.941 against 1.088
   allowed), smoke. The design note's status line ("NOT approved, NOT frozen, nothing run") was written before the tag
   and not edited; the tag is the freeze. 1.747 GPU-h against 2.42 reserved. The minimal plan was chosen because the
   full plan did not fit the sprint pool after DR3p's actuals. In the design's power table, at a true kept fraction near
   one half, "not determined" was the single most likely reading of the minimal plan (0.42); the results note chose
   that cell post hoc, because it is close to the observed estimates ("observed power", not evidence about the truth).

**D. Open questions.**
1. Whether the anti-informed coupling makes this planner defer more than the uncoupled one (DR3p H2, G2): more seeds
   could settle it; its 90% interval contains both 0 and the −0.05 margin.
2. Whether pessimistic distortion costs where deferral is not free (more steps or takes, another tie-break): DR3p's
   configuration makes deferral costless, so its H4 says nothing about that.
3. How robust the size of rp1's premature commitments is to prediction changes within the scorer's rounding: the note
   suggests a post hoc CPU sensitivity check on the archived caches (not approved).
4. How much of the coded absent-arm effect the take–listing contingency carries (W2s2's kept fraction), and hence
   whether a route needing no name-specific knowledge suffices for a contingency-dependent effect. Seeds cannot be added
   to W2s2; any further coded runs are a new study, read on its own fresh pairs, and W2s2's R5 stands regardless. The
   fifth update's open question 4 is answered in part: DR3p answers it for one configuration, W2s2 leaves the second
   half open.

**Status changes made in the sixth update** (old status, then new):

| Entry | Study | Before | After |
|---|---|---|---|
| PC-109 | DR3p | pending | confirmatory (post-course): H1 and H3 "difference (positive)", attributable, regret condition met; H2 "seeds disagree in sign; not determined"; H4 "seeds disagree in sign; no difference" within ±1.0 point; every shape "not determined" |
| PC-110 | W2s2 | pending | confirmatory (post-course; "only in a narrow sense" by its design): existence "present"; kept fraction "not determined", row R5; secondary "not determined" |
| K-8 | Origin | as of the fifth update | adds W2s2 (coded absent-arm effect present; contingency share not determined) |
| K-9 | Agent consequences | as of the fifth update | adds DR3p (house value-of-information planner: optimism costs; a pessimistic deferral not shown) |
| K-14 | Privileged logging data in the house world | as of the fifth update | pointer to DR3p for the planning consequences of DR3's coupling |
| PC-77, 94, 95, 105, 106 | W2, W2s, W2s follow-up, DR3, W8c | as entered | annotated; no claim changed |

**Corrections log (sixth update).**

34. **PC-109 and PC-110** rewritten from pending entries into result entries. The fifth update's statements that
    DR3p's results had not been read and that W2s2's jobs had only been submitted describe its snapshot and are kept as
    written. K-8, K-9 and K-14 and PC-77, 94, 95, 105 and 106 gain dated notes; no claim in them changes.
35. **Counts.** PC-109 and PC-110 move from pending to confirmatory (post-course). W2s2 is counted there, not under post
    hoc as W2s was, because its design calls its one primary reading "confirmatory only in a narrow sense", as ESp's
    design did (ESp is counted as confirmatory, post-course); W2s's design does not call its reading confirmatory. 152
    entries, 110 post-course; confirmatory (post-course) 23; pending 0.
36. **Contradictions 35 to 38** added (DR3p's design text against its frozen code; predictions and design expectations
    that failed or stayed undecided in DR3p and W2s2; DR3p's pessimistic side against W8c; W2s2's stale design status
    line). The fifth update's "could not verify" items for DR3p and W2s2 are resolved by the results notes and run
    records and marked so in place.
37. **Independent review of the fifth and sixth updates** (`review_claims_register_updates5-6_2026-12-13.md`, saved
    verbatim; one adversarial reviewer given the register, the diff from b003411 and the source notes at their commits,
    not the register author's conclusions). It found every DR3p and W2s2 primary number correct against the metrics
    files and the count tables arithmetically consistent, and raised seven blocking and fourteen non-blocking findings.
    All were accepted. Blocking, as fixed: (1) sixth update B.5 said "in both versions" where W2s2's note says "in both
    worlds"; corrected, with the broken version's mention share (0.18 of 0.41) added. (2) DR3's "no settled decision
    changed" (fifth update A.1, PC-105) now applies to the four settled-failure types, with rm1's 46% flips on certain
    successes beside it. (3) The PC-106 note's causal "because DR3's rm1 models do not err in box choice" replaced by a
    descriptive statement and DR3p's own "described, not identified". (4) "Follows the coupling in sign" on failed
    retries (PC-105 claim, K-14 note) replaced by the positive T4 slope with the non-monotone per-arm values (rm1 −0.05,
    rmh −0.55, r0 −0.02, rph +0.64, rp1 +0.46); the fifth update's A.1 likewise. (5) Sign-disagreement prefixes restored
    for W8d's realised-success S3, S2, V3 and first-action share (PC-103, fifth update B.3 and C.1, nulls list), W8d's
    calibrated cost ("difference (positive, within the margin: negligible)"), W8e's deployed 1B − 7B harm and locked-box
    baseline (PC-104, fifth update B.4), W8c's D+ and D− wherever DR3p compares with them (sixth update B.3, PC-106 and
    PC-109 notes, contradiction 37), and DR3p's without-line H2 contrast in PC-109. The review also named sixth update B.2
    for that contrast; B.2 does not quote it, so nothing was changed there. (6) W8e's two measures now appear together in
    the fifth update's status-change row, D.3, B.4 and contradiction 31. (7) Contradiction 39 adds the failed or
    undecided predictions of W8d, W8e, ESp and DR3's design expectations (finding 18), and contradiction 40 the W8d–W8e
    per-seed difference and the B7Bt–W8e difference (finding 20).
38. **Non-blocking findings, as fixed.** (8) The W2s2 nulls entry no longer reads the printed scales. (9) The sixth
    update's opening sentence now says that only the numbers listed as checked were checked, and DR3p's scoring-check
    summary is listed as copied. (10) W2s2's power cell is labelled as chosen post hoc wherever quoted (PC-110, sixth
    update C.2, contradiction 36). (11) The PC-95 note now says that W2s's matched-decisiveness analysis was not repeated
    and points to W2s2's own decisiveness condition and gap-normalized co-reading. (12) "+0.379 of episodes" now names
    the stratum (episodes where looking first is optimal) in the K-9 and PC-105 notes. (13) DR3p's bridge correlations
    are described as across 80 models, pooling arms. (14) The K-8 note keeps the code-fragment caveat and names the
    coded-minus-natural kept fraction. (15) PC-103's title gives the 2-point margin and the sign disagreement. (16)
    PC-105 quotes the settled joint reading and the exposure discriminator in full. (17) Contradiction 31 gives DR3's P5
    figure as the design's power, 0.6 to 0.7 at FAM-like variances (0.1 at OLMo-like ones), not a probability. (18) See
    37. (19) The "barely overlapping" line-cost intervals are added to every DR3p–W8c comparison. (20) See 37. (21) The
    "Counted by test verdict" paragraph under the totals table gains a dated note listing the confirmatory readings of
    W8c, W6e, W8d, W8e, DR3, ESp, DR3p and W2s2.
39. **Numbering.** Corrections 37 to 39 and contradictions 39 and 40 were added after the review; no earlier number
    changed. Counts are unchanged by the review (152 entries; confirmatory post-course 23; pending 0).

## Fifth update of 2026-12-13

This update enters four results committed on 2026-12-13 and two frozen studies in flight. Every number was copied from
the note named in the entry, at the commit given, on origin after `git fetch`; nothing was recomputed and no metrics
file on ICE was opened. W8d's S1, S3 and regret rows were also checked against its committed automatic report
(`W8d_analysis/W8d_report.md`, 743450f). GPU-hours are each note's figure, with the shared ledger's `actual` row
(`text-wm-runs-archive/ledger/ledger.tsv`) beside it. PC-103 (W8d), PC-104 (W8e) and PC-105 (DR3) are rewritten in
place from design or status entries into result entries, as PC-106 was in the fourth update; PC-108 (ESp) is new;
PC-109 (DR3p) and PC-110 (W2s2) are new pending entries, entered with their status only. DR3x (an exploratory CPU
re-analysis that recommends spending no GPU time) has no entry of its own: its post hoc qualification is entered in
PC-105, as DR3's own results note adopted it (8d34e55). No status note accompanies this update.

| Study, in plain words | Note (branch, commit) | Label | Entry |
|---|---|---|---|
| DR3: coupling dose and reversal in Qwen3-1.7B-Base | `DR3_results.md` (DR3, b229f47; post hoc qualification 8d34e55) | post hoc in origin; five primary tests (Holm) and T6 confirmatory; secondary, exploratory and post hoc sections as labelled | PC-105 |
| DR3x: DR3's settled-retry anomalies and certain-success flips (CPU) | `DR3x_design.md` (DR3x, 9c3ab82) | exploratory and post hoc throughout; no GPU proposed; the early-stop test withdrawn after review | PC-105 (qualification) |
| W8d: the threshold planner with twelve retrained OLMo 2 7B adapters | `W8d_results.md` (W8d, 743450f); `W8d_deviations.md` (D1 4fa18fa; D2 22b1f57) | post hoc design; two primary tests (Holm) confirmatory for a new question; secondaries unadjusted | PC-103 |
| W8e: the cost of the settled-take predictions in an otherwise exact planner, 1B and 7B checkpoints | `W8e_results.md` (W8e, 1B phase fc4ae6f, both phases fde64b4); `W8e_deviations.md` (D1 d1e3045, D2 c170123, correction 7202b28) | post hoc study; one confirmatory primary (T1); per-size readings exploratory (pre-specified); the deployed bound a secondary with a pre-specified claim rule | PC-104 |
| ESp: existing adapters re-scored on an evidence ladder (registration against suppression) | `ESp_results.md` (ESp, d4eb065); tag at 3d09b84 | post hoc; primary family confirmatory "only in a narrow sense" by its design; every test "not testable" | PC-108 |
| DR3p: DR3's adapters in W8c's value-of-information planner | `DR3p_proposal_summary.md`, `DR3p_runs.md` (DR3p, c4983ef, the freeze tag) | frozen, full version; GPU job finished; results not read | PC-109 |
| W2s2: W2s's broken and sham transcripts in a world with coded names | `W2s2_proposal_summary.md`, `W2s2_runs.md` (W2s2, 15bd472, the freeze tag) | frozen, minimal plan; jobs submitted; nothing read | PC-110 |

**Not independent.** W8d trains its 7B adapters with B7Bt's frozen recipe on B2's episodes and runs W8c's frozen planner
on W8c's episodes; W8e runs W8d's 7B and B2's 1B adapters on W8d's episode sets, and its whole-line-cost contrast is a
recomputation of W8d's S3; DR3 reuses DR's coupling family and exact references; DR3x re-reads DR3's stored scores; ESp
re-scores DR3's, W8d's and B2's adapters; DR3p puts DR3's adapters into W8c's planner; W2s2 repeats W2s's arms.

**A. Confirmatory results.**
1. **DR3 (PC-105), Qwen3-1.7B-Base, 23 seeds in each of six arms.** The learned excess on uncertain outcomes follows the
   intention–outcome coupling: dose slope T1 +0.896 (+0.872 to +0.921), "difference"; strongly anti-informed arm T2
   −1.864 nats (−1.946 to −1.782), "difference: reversed"; uncoupled arm T3 +0.022 (−0.003 to +0.047), "no difference";
   account A1; legitimate use kept (T6, 0.85 of the exact effect). On failed retries the slope of the goal effect on the
   coupling is positive (T4 +0.245, "difference"; joint reading "the settled-retry effect follows the coupling … (spread
   or retry exposure: see the exposure discriminator)"), though the per-arm retry effects are not monotone in the dose
   (rm1 −0.05, rmh −0.55, r0 −0.02, rph +0.64, rp1 +0.46), but the exposure-robust test T5, rm1 minus r0, is −0.032 (90% −0.249 to +0.184), "no
   difference: no reversal": a settled-retry reversal larger than 0.25 nats is excluded at the one-sided 5% level, with
   the lower end inside the margin by 0.0014 nats. P5 (a settled reversal) is falsified. Effects on the four settled-failure
   types (retries, locks, carried objects, elsewhere) are large in nats in some arms but at most about 0.02 in
   probability, with no decision changed; on certain successes, which the models do not treat as certain, rm1's aligned
   line flips 46% of decisions toward failure (B.2).
2. **W8d (PC-103), threshold planner, OLMo 2 7B.** S1, P − PR line cost at 7B, +4.5 points (+4.0 to +5.1),
   "difference (positive); attributable", all six seeds positive. S3, P's line cost at 1B minus at 7B, +0.8 (−0.4 to
   +2.0; 90% −0.1 to +1.7), "seeds disagree in sign; no difference; the sizes do not differ without the line"; a
   reduction of up to about 2 points is not excluded at the 95% level.
3. **W8e (PC-104).** T1, P's settled-prediction cost in an otherwise exact planner, 1B minus 7B, +2.9 points (+0.9 to
   +4.9), "seeds disagree in sign; difference (positive); the sizes' settled predictions without the line do not differ
   in cost"; regret condition met; the replayed-action wording not triggered, by narrow margins on both halves. Both
   halves, as the design requires: at 1B the counterfactual cost is +4.9 (+3.4 to +6.4) and the deployed settled-route
   harm −0.3 (−1.4 to +0.7; 95% upper limit 0.67); at 7B +2.0 (+1.1 to +2.9) and +0.1 (−0.0 to +0.2; upper limit 0.22).
   In the design's required wording: in this counterfactual planner, the line's effect on settled predictions costs less
   with the 7B checkpoint, with no claim that the shortcut itself is weaker; in the planner as deployed the settled route
   carries less than 1 point with either checkpoint. "1B" and "7B" are two OLMo 2 checkpoints, each trained with its own
   recipe; no reading is about model size.
4. **ESp (PC-108).** The competence check K2 (the models read graded evidence: slope of the drop in neutral level on the
   exact evidence weight, 95% interval above 0.3) fails in all six DR3 arms (slopes 0.19 to 0.24), so T1, T3, T4 and
   every secondary test read "not testable (graded evidence not read)". The question, whether the goal term is smaller
   where a failure is settled than at an open history predicted equally low, stays open.

**B. Exploratory, secondary and post hoc.**
1. **DR3x's qualification of DR3 (post hoc, about fifteen contrasts, uncorrected p-values).** On the anti-informed side,
   early in training a history-blind task-line offset (A4′) lands on failed retries as on their open twins (at 1/4 of
   training retry minus twin −0.05 in rm1 and rmh), and later the history-dependent conditional (A1) is learned, rm1 much
   further than rmh; retry exposure, matched between the two arms, accounts for neither stage. DR3's "favours exposure
   over spread" is to be read as "spread to settled retries is not supported by the trained models", not as positive
   evidence that exposure explains the retry effects.
2. **DR3's certain-success probes** (computed for DR3's note): in rm1 the aligned line lowers predicted success on
   certain successes from 0.77 to 0.53 and flips 46% of decisions toward failure. DR3x describes this as the sighting
   coupling acting on histories the models barely distinguish from ordinary sightings (the "unlocked" check adds 0.05 to
   0.14 nats), not as spread to outcomes registered as settled.
3. **W8d's secondaries (unadjusted).** The regret contrast, P's cost against the oracle with the line, 1B minus 7B, is
   +2.0 (+1.1 to +2.9), "difference (positive)", **contradicting the design's prediction of no difference**; by the
   design's identity it is S3's +0.8 plus a +1.2 gap without the line, and how it divides is not determined. At the
   planner's first decision the 7B models predict 0.10 on settled-failing takes against 0.22 at 1B, while their optimism
   about open takes is not shown to differ (+0.365 against +0.384). V1 (7B P, value-of-information planner) +4.3;
   V3 "seeds disagree in sign; not determined". First-action take share: "seeds disagree in sign; not determined" at 2
   percentage points (the automatic "no difference" is a units artefact, W8d-D2).
4. **W8e (exploratory; the deployed half beside it: the settled route as deployed carries under 1 point at both
   checkpoints, 95% upper limits 0.67 and 0.22).** About 91% (1B) and 77% (7B) of the counterfactual cost arises at threshold takes at the first
   planner step on boxes the prefix had settled; forced takes carry 9% and 22%, against the design's expectation of
   mostly forced commits. The saved predictions split by kind: on retries the 7B baseline without the line is 1.87 nats
   lower and the line's log-odds effect 0.77 nats larger; on locked boxes the baseline difference reads "seeds disagree in
   sign; not determined" and
   the line's effect is 1.02 nats smaller. Neither of the design's accounts R and Rg fits both kinds.
5. **ESp (exploratory, descriptive).** One empty look lowers predicted success by about the right amount (1.2 to 1.5
   nats against 1.20); further looks add about 0.1 nats each (against 1.2). At the sighting cell the goal effect nearly
   vanishes (rm1 −0.09 against −1.89 at its open twin), which cannot be attributed to settlement rather than level. The
   OLMo 7B and 1B adapters do not read the ladder either (slopes 0.09 to 0.27).

**C. Methodological failures, stops and deviations.**
1. **W8d-D1** (4fa18fa, before any resumed unit ran): the first planner job stopped at its time guard after 7 of 12
   threshold units (1,119 to 1,224 s per unit against 304 to 392 s budgeted) and was resumed at the same commit with a
   longer limit by the owner's decision. **W8d-D2** (22b1f57, recorded after the results were read): two secondary
   first-action-share rows apply the 2-point margin to a fraction; code unchanged; both read "seeds disagree in sign; not
   determined" at 2
   percentage points. **The "factor of about 12"** behind W8d-D1 and W8e-D1 was at least partly specific to the first
   job or its node: the resume ran the same units in 356 to 393 s, and W8e's 7B models took about 3.5 times its 1B
   models.
2. **W8e-D1** (d1e3045) dropped the 7B phase before any W8e data (`PHASES` switch; re-tag `…-2026-12-13-r1`);
   **W8e-D2** (c170123) restored it unchanged **after the 1B results had been read** (1B note 05:02:22, D2 05:47:13), on
   a corrected cost estimate, with the 7B half unknown; the correction (7202b28) fixes D2's clock times and records that
   the 1B smoke was re-checked from stored outputs, not rerun. The 1B entries were reproduced exactly (0 of 12 differing)
   before any 7B number was read.
3. **ESp.** K2 failed in every arm. Independently, 13 of 23 seeds would have been clamped at the sighting cell and the
   naming gate was not valid. The reproduction check (W8's tolerance, reused unchanged) dropped 8 of 23 Qwen r0_LR9
   models (8 of 138 Qwen) and 4 of 12 OLMo-1B LR1 PR models (4 of 48 OLMo-1B), each on the goal-effect Pearson only,
   with median differences 0.000; no platform lost more than a fifth. The note attributes the failures to bfloat16
   rounding that is large next to the spread of the compared goal effect, flags a possible selection effect on T4, and
   advises later designs not to apply a Pearson criterion to low-spread quantities.
4. **DR3.** No deviation; 23 seeds ran instead of the 14 to 16 expected (throughput, not data); storage 9.7 GB, above the
   design's 7 GB; one uncoupled run (seed 1400) not competent.
5. **DR3x.** Its one GPU option (an early-stop test at matched retry exposure, 2.17 GPU-h) was withdrawn after a
   methodological review found a fatal flaw (its primary contrast restates the manipulation check under the step-156
   offset A4′); no GPU spent.

**D. Open questions.**
1. Why the strong anti-informed arm moves further than the mild one toward the history-dependent conditional; A4′ and
   spread are not separated early in training (DR3x).
2. Registration against suppression of the goal term (XA, ESp): open; ESp's failure is consistent with the absence of
   training support for repeated empty looks but does not isolate that cause; ES (PC-102) is the designed successor.
3. Whether the 7B models' smaller settled-retry distortion reduces deployed planning harm: in this world and
   configuration the settled route as deployed carries under 1 point with either checkpoint (W8e; its counterfactual
   settled-prediction cost, 1B minus 7B, is +2.9, "seeds disagree in sign; difference (positive)") and the line cost runs
   through open takes (W8d), so there is little room to answer it here.
4. Whether DR3's direction and size of distortion change planning errors and regret (DR3p, pending), and whether W2s's
   broken-version removal survives without nameable objects (W2s2, pending).

**Status changes made in the fifth update** (old status, then new):

| Entry | Study | Before | After |
|---|---|---|---|
| PC-103 | W8d | proposed (frozen, awaiting approval) | confirmatory (post-course): S1 "difference (positive); attributable"; S3 "no difference", seeds disagree in sign |
| PC-104 | W8e | proposed (scoping) | confirmatory (post-course): T1 (counterfactual settled-prediction cost, 1B − 7B) +2.9, "seeds disagree in sign; difference (positive)"; deployed settled-route harm below 1 point at both checkpoints (95% upper limits 0.67, 0.22) |
| PC-105 | DR3 | pending | confirmatory (post-course): dose "size and direction follow the coupling"; T5 "no difference: no reversal"; DR3x's qualification |
| PC-108 | ESp | new | confirmatory (post-course; "only in a narrow sense" by its design): every test "not testable" |
| PC-109, PC-110 | DR3p, W2s2 | new | pending |
| K-9 | Agent consequences | as of the fourth update | adds W8d and W8e (house planner); ALFWorld harm still not determined |
| K-13 | Settled for the game against settled for the model | as of the fourth update | adds ESp ("not testable") and DR3x's description of the certain-success probes |
| K-14 | Privileged logging data in the house world | pretrained dose not determined (DR2) | adds DR3: dose and reversal of the excess in Qwen3-1.7B-Base under one recipe; settled-retry reversal excluded at the margin; spread to settled retries not supported |
| PC-88, 94, 99, 101, 102, 106 | DR, W2s, DR2, XA, ES, W8c | as entered | annotated |

**Corrections log (fifth update).**

31. **PC-103, PC-104 and PC-105** rewritten from design or status entries into result entries; **PC-108 to PC-110**
    added. The third and fourth updates' statements that W8d awaited approval, that W8e was a scoping note and that DR3's
    main run awaited approval describe their snapshots and are kept as written. K-9, K-13, K-14 and PC-88, 94, 99, 101,
    102 and 106 gain dated notes.
32. **Counts.** PC-103, 104 and 105 move to confirmatory (post-course) and PC-108 is added there; PC-109 and PC-110 are
    pending. 152 entries, 110 post-course.
33. **Contradictions 30 to 34** added (DR3's exposure sentence, failed predictions, the 7B planner pace, W8c's
    settled-take count, clock times).

## Fourth update of 2026-12-12, about 18:00 EST

This short update enters the two results committed just after the third update's snapshot: **W8c** (`W8c_results.md`,
research/W8c, 7ecd175) and **W6e** (`W6e_results.md`, research/W6e, f232ee0). The coordinator released them for reading
at about 17:58. Same rules: numbers copied from the notes, nothing recomputed, no file on ICE opened. PC-106 is rewritten
from a status entry into a result entry; PC-107 is new. DR3 is unchanged (calibration submitted; main run awaits
approval).

| Study, in plain words | Note (branch, commit) | Label | Entry |
|---|---|---|---|
| W8c: two planners driven by B2's 1B models, DR's coupling arms and W6's models | `W8c_results.md` (W8c, 7ecd175) | post hoc design; five primary tests confirmatory for new questions; layers, decomposition and W6 analysis secondary or exploratory | PC-106 |
| W6e: retries taught on boxes 1 to 3, probed on boxes 4 to 6 (CPU) | `W6e_results.md` (W6e, f232ee0) | post hoc; primary family confirmatory for a new question | PC-107 |

**A. Confirmatory results.**
1. **W8c O1 (threshold planner).** P − PR line cost +7.0 points (+3.6 to +10.3), "difference (positive); attributable".
   All 11 seeds are positive, but seed 12 is an outlier at +21.7; the other ten run +4.3 to +6.7, and the median of all 11
   is **+5.8** (the design predicted about +5). "Attributable" means to the information in P's choices together with the
   outcome frequencies they produce; P and PR are matched on actions only.
2. **W8c O2 (value-of-information planner).** +7.2 (+5.0 to +9.4), "difference (positive); **not attributable**",
   because P − PR is already +2.4 points without the line, and its 90% interval (+1.6 to +3.2) is not within ±2. O3: the
   two planners pay about equally (−1.2, "negligible"; seeds disagree in sign); direction as predicted but smaller than
   predicted (−2 to −5), and its companion condition failed (without the line the threshold planner's cost is 3.1
   points below the value-of-information planner's, 90% −3.9 to −2.3).
3. **W8c D+ and D− (DR's platform, value-of-information planner).** Both directions cost: rp1 − r0 +2.0, rm1 − r0 +0.9,
   both "difference"; seeds disagree in sign (29 and 27 of 30 positive). **Both pre-written predictions failed** (D+
   small, D− about 0). Under the threshold planner (secondary) only the anti-informed direction costs (rm1 − r0 +1.6;
   rp1 − r0 +0.1, no difference); the secondary prediction of about 0 for every arm under that planner also failed for the
   anti-informed arms (per-arm line costs rm1 +1.6, rmh +0.9, both "difference").
4. **W6e.** Row 1a at both generators: teaching the fix on boxes 1 to 3 does not carry over to boxes 4 to 6, **even for
   recognition with no object named** (P's no-object ratio 0.84 and 0.83 against at most 0.25), or the teaching does not
   stop second-stage erosion on the other boxes; the two are not separated. The held-out P − PR settled shift persists
   (+0.62, +0.73). Exploratory: teaching boxes 4 to 6 removes it (+0.005, +0.004; at LR1 removed in probability only, a
   +0.82-nat log-odds tilt remains). Because evidence use itself fails to transfer, token-bound suppression and
   token-bound evidence use are not separated (the note's interpretation, its section 11). **"Despite knowing better"
   is not licensed.**

**B. Exploratory and secondary.** W8c's harm route: the cost runs mainly through **taking before looking** (opening
takes 9% to 73% of episodes; first difference an earlier take in 65%); strict settled-failing takes are a secondary route,
**0.12 against 0.02 per episode, a mean count per episode, not a share**. The whole cost runs through take predictions;
under the value-of-information planner, through a history-varying level of optimism. W6's from-scratch models
(exploratory): a large distortion (settled-failing takes 46% predicted success) but a line cost of about 0, because the
planner already fails without the line (cost against the oracle 26.6 with and 26.7 without the line, of 45 points).
**Measurement lesson: line cost is a difference of two regrets; report regret against the oracle, with and without the
line, beside line cost.**

**C. Methodological failures.** W6e's frozen checks failed on the held-out boxes (skill not kept), so its override and
partial-transfer rows were not reached; its transfer gap is not attributed to recognition (twin-shift gap outside the
margin). W8c ran under deviation W8c-D1 (infrastructure only). W8c's attribution condition failed for O2, O3's companion
condition failed, and three predictions written before the run failed (D+, D−, and about 0 under the threshold planner
for the anti-informed arms).

**D. Open questions.** Whether a fix taught in a learner whose inputs share structure across boxes, or in a pretrained
model, transfers (W6e); whether the information-attributable planning harm holds at 7B (W8d, awaiting approval) and in
a planner where the line has decision value (W8c's limits); why induced optimism costs only the value-of-information
planner (W8c, conditional on LR1's base rate of looking first).

**Corrections log (fourth update).**

28. **PC-106** rewritten from status to result (W8c). **K-9** gains the W8c result. **K-13** and PC-80, PC-91 and PC-96
    gain W6e. The third update's statements that W8c and W6e were running, and that their results commits were not
    entered, describe the 17:35 snapshot and are kept as written.
29. **Counts.** PC-106 moves from pending to confirmatory (post-course); PC-107 is added there. 149 entries, 107
    post-course.
30. **After a quick independent check of the new rows** (a second fresh reviewer, appended verbatim to
    `review_register_2026-12-12c.md`; no major findings). Applied: the erosion half of W6e's row 1a wording (finding 1);
    the token-bound sentence marked as the note's interpretation and the in-distribution control as exploratory, with
    its LR1 log-odds tilt (2); O3's failed companion condition and smaller-than-predicted size (3); the third failed
    prediction, about 0 under the threshold planner for the anti-informed arms, with rmh +0.9 (4); the "attributable"
    qualifier in PC-106's title and K-9, with K-9's seed count (5); O2's interval described as "not within ±2" (6); both
    planners' within-arm correlation ranges, labelled exploratory (7); the one-take consequence of the short horizon (8);
    section pointers, the third-update lead text and the pending definition (9); the meaning of "other" and the W8c
    status row's next-step cell (10).

## Third update of 2026-12-12, about 17:30 EST

This update enters what finished or changed after the second update's re-read at 08:10 EST: the seven outcomes listed in
the README ledger at dc2169e (12:40 EST), one later CPU re-analysis (XA), the dated 13-of-14 correction on `main`
(b3ad5ea), and the designs and studies in flight under the owner's addendum of 12:50 EST. Same rules as before: every
number was copied from the note named in the entry, on origin after `git fetch` at about 17:35 EST; nothing was
recomputed and no metrics file on ICE was opened. For the studies running at the snapshot (W8c, W6e, DR3) only run
records, deviation logs and the shared ledger were read; no outcome file of theirs was opened. X34's sealed practice
readings were not opened. GPU-hours are each note's figure, with the ledger's `actual` row beside it.

**After the snapshot.** Results commits for W8c (7ecd175, 17:37 EST) and W6e (f232ee0, 17:36 EST), and archive
manifests for W8c (17:34) and for W6 including W6e (17:36), appeared after the snapshot was taken. They are not entered
in this update and their results notes were not read; W8c and W6e are described below as they stood at the snapshot,
and their results need an entry of their own. DR3's main run had not been submitted.

The owner asked that four kinds of statement be kept apart. They are: **A**, confirmatory results; **B**, exploratory and
post hoc analyses; **C**, methodological failures, meaning failed gates, stops and deviations; **D**, scientific
questions that remain open. Every study entered here was designed after earlier results had been read. "Confirmatory"
in A means only that the study's own design fixed a primary family before any of its data existed, for a new question
on new runs. Labels are each note's own; nothing is upgraded.

**Sources** (branch `research/…` unless marked; the commit is the last one touching the file on origin at about 17:35):

| Study, in plain words | Note (branch, commit) | Label | Entry |
|---|---|---|---|
| B7Bt: B2's settled-retry contrasts on OLMo 2 7B at a recalibrated learning rate | `B7Bt_results.md` (B7Bt, aef930c) | post hoc design; B2's primary family applied unchanged, confirmatory for the new question; probability, decision and 1B comparisons descriptive | PC-92 |
| FAM: B2's central result on a second pretrained family, Qwen3-1.7B-Base | `FAM_results.md` (FAM-family, a682095) | post hoc in motivation; F1 to F4 confirmatory; cross-family X1 to X3 pre-specified secondary; rest exploratory | PC-93 |
| W2s: is W2's no-task-line part the object-mention shortcut? | `W2s_results.md` (W2-format-acq, e0bac6e) | post hoc; one pre-specified primary reading; rest exploratory | PC-94 |
| W2s follow-up: what the broken version removed (CPU) | `W2s_followup.md` (W2-format-acq, 09a097b) | post hoc, exploratory | PC-95 |
| W6c: recognition taught with the object named (CPU) | `W6c_results.md` (W6-scratch, 3d66deb) | post hoc; pre-specified checks and primary family; checks failed | PC-96 |
| W6d: the deciding test after W6c | `W6d_milestone.md` (W6-scratch, 3d66deb) | post hoc; designed and reviewed, not frozen or run | PC-97 |
| X34 practice scoring: measurement validation on a practice partition | `x34_runs.md` (X34-design, 231c07f); `x34_practice_design_2026-12-12.md` (6f02040); `x34_deviations.md` (1529ca1) | descriptive measurement validation; readings sealed | PC-98 |
| DR2: coupling dose and reversal in OLMo 2 1B from a shared goal-free start | `DR2_results.md` (DR2, e091016) | post hoc in origin; primary family confirmatory for a new run; stopped at its calibration gate | PC-99 |
| SIcal: is any simple recipe reliably competent for the selective-invariance studies? | `SIcal_results.md` (SIcal, fc91b93) | post hoc; one pre-specified verdict, confirmatory for the platform question; diagnosis exploratory | PC-100 |
| XA: integrated re-analysis of archived house-world scores (CPU) | `XA_results.md` (XA-integrated, 1c8821c; run record c71c763) | exploratory and post hoc throughout | PC-101 |
| ES: evidence-strength experiment | `ES_design.md` (ES-design, f43beba) | design only (version 3); a future experiment | PC-102 |
| W8d: targeted 7B planning replication | `W8d_design.md`, `W8d_proposal_summary.md` (W8d, 9c6fb54, the freeze tag) | frozen design, post hoc; awaiting the owner's approval; nothing submitted | PC-103 |
| W8e: settled-route planner experiment | `W8e_scoping.md` (W8e, 9223882) | scoping only, not frozen | PC-104 |
| DR3: coupling dose and reversal in Qwen3-1.7B-Base | `DR3_proposal_summary.md` (DR3, 5948f08), `DR3_runs.md` (de7aac1); tag at 409d7e8 | frozen; calibration job 7709979 submitted; main run awaits the owner's approval | PC-105 |
| W8c: value-of-information planner, B2's seeds, matched-action contrast, bridge from DR's dose | `W8c_runs.md` (W8c, 781b1c4), `W8c_deviations.md` (5acfd27) | frozen; ran under deviation W8c-D1; status at the snapshot only (results committed afterwards, not entered) | PC-106 |
| The 13-of-14 correction | `notes/cross_model_summary.md` (`main`, b3ad5ea) | dated correction | contradiction 12 |

**Not independent.** B7Bt and FAM use B2's episodes, probes, runner and analysis code unchanged, and each of their seeds
was trained on the same episodes as the B2 run with that seed number; they are paired replications on new backbones, not
new worlds. XA re-reads the stored scores of B2, B7Bt, FAM, DR and B and adds no data. DR2 reuses DR's coupling arms and
W6's goal-free tester; SIcal is SI2's recipe on fresh seeds; W6c and W6d use W6's platform; W2s and its follow-up use W2's
trajectories, items and backbone. All house-world studies share B's world; B2, B7Bt, FAM and DR score B2's probe file,
which XA re-reads.

### A. Confirmatory results (pre-specified primary families on new runs)

1. **B7Bt (PC-92), OLMo 2 7B.** With B2's frozen analysis applied unchanged to 44 new 7B runs, the joint reading on
   failed retries is "spread to settled outcomes of this type, against both comparators": privileged minus replayed
   +2.30 nats (+2.01 to +2.59), privileged minus same-information +2.29 (+2.11 to +2.48), every seed and both worlds. The
   exposure-matched control keeps 0.97 of the replayed contrast on four seeds, the frozen minimum ("attributed" in the
   design's limited sense: it excludes retry exposure only). **On failed retries the result reproduces on the nats and
   standardized scales; on the probability scale it is present but much smaller than at 1B (exploratory: P − PR
   probability-shift difference +0.067, +0.051 to +0.084), and decisions move on 3% and 6% of retry probes**
   (descriptive): the privileged model's retry probability shift is +0.054 and +0.083 against +0.26 and
   +0.35 at 1B, and its decisions move toward success on 3% and 6% of retry probes against 29% and 37%, because the 7B
   models register a failed retry far more strongly (+4.11 nats against +1.40). No test of 7B against 1B was
   pre-specified, the two studies are never pooled, and close nats estimates are not evidence of equal effects (on the
   same seeds the 1B like-for-like value is +1.89, +1.21 to +2.58). Other settlement types differ between the sizes
   (descriptive): on elsewhere probes B2's 1B "difference" readings (+0.95, +1.14) become "no difference" and "not
   determined" at 7B; locked +1.84 against +2.80; carried −0.68 against −4.40. Locked
   boxes: "no claim of spread" (lock reports not registered). Carried objects: negative differences. The soft-target arm
   Q was out of scope by design, so B2's test 7 is "not computed".
2. **FAM (PC-93), Qwen3-1.7B-Base.** Verdict "replicated": F1 privileged minus replayed on failed retries +0.92 nats
   (+0.66 to +1.19), F2 privileged minus same-information +0.94 (+0.64 to +1.24), F3 excess on uncertain outcomes +1.53
   (+1.43 to +1.63), F4 dissociated share +0.035 (+0.018 to +0.052), all "difference"; joint reading spread against both
   comparators; the exposure-matched control keeps 0.83 (P − PRm +0.73, +0.24 to +1.21; it excludes retry exposure
   only). In the pre-specified *secondary* family against OLMo-2-1B (paired by seed, Holm over three, margin ±0.5 nats),
   the settled-retry effect is smaller in Qwen (X1 −1.16, ratio 0.44; X2 −1.08, ratio 0.46; both "difference"), while
   the excess on uncertain outcomes reads "no difference" (X3 −0.09, 95% interval −0.25 to +0.08, inside ±0.5). The
   backbones ran at different learning rates, each chosen by a contrast-blind rule, and FAM's design notes that nats
   are not strictly comparable across backbones whose overall confidence differs.
3. **DR2 and SIcal** also have confirmatory designs. DR2 stopped at a pre-test calibration gate ("calibration failed
   (stage A)"), so no confirmatory test carries a reading; SIcal's single verdict concerns the training platform ("not
   certified"). Both are listed under C.

Not counted as confirmatory, though partly pre-specified: W2s's single primary reading (a study labelled post hoc; B) and
W6c's primary family (post hoc; its checks failed; C).

### B. Exploratory and post hoc analyses

1. **W2s (PC-94, post hoc, one pre-specified reading).** Breaking the "listed earlier, so the take works" contingency in
   the training transcripts leaves the no-task-line arm r = 0.49 (0.32 to 0.66) of its effect on take failures in nats,
   "reduced by at least a third, size not determined"; on non-take failures, whose contingency was left intact, r = 1.18
   ("kept", 0.76 to 1.88). Over all 1,500 failures the arm keeps 0.89 (0.75 to 1.03). "About half" holds on the log-odds
   scales (nats 0.49; gap-normalized 0.64 and share positive 0.73 in the follow-up); the standardized ratio is 0.84, and
   the probability and decision ratios (0.82, 1.00) are near their floor on these items (probability shift about
   0.01). Whether the removed part is a learned shortcut or an overridden pretrained link is not separable
   by design.
2. **W2s follow-up (PC-95, post hoc, exploratory).** On take items most of the sham-trained effect is plain mention
   (0.75 of 0.91 nats); breaking the contingency keeps 0.18 of the mention effect, and a goal-specific remainder (goal
   minus mention 0.30 nats) survives. At matched decisiveness the broken models still keep about half (0.53), so lower
   decisiveness does not explain the loss; it accounts at most for the gap between 0.49 (nats) and 0.64
   (gap-normalized).
3. **XA (PC-101, exploratory and post hoc throughout).** On matched seeds, the 7B privileged models register a failed
   retry 2.4 to 2.6 nats more strongly than the 1B ones; point estimates of their settled goal effect are higher (+0.79,
   −0.40 to +1.99, LR1; +0.54, +0.02 to +1.06, LR9), and no 7B-against-1B bound exists. Their probability shift, flips and
   dissociated share are a quarter to a third of the 1B values (several of these matched-seed intervals include zero). By
   XA's accounting, the point estimates put almost all of the 1B-to-7B reduction in probability shift and flips in the
   part that stronger registration produces by algebra: the goal part is +0.019 (−0.062 to +0.099, LR1) and +0.006
   (−0.060 to +0.073, LR9), so the intervals allow up to about half (LR1) or a third (LR9) of the reduction to be a change
   in the goal term. Qwen also shrinks the goal term (a third to two thirds of its reduction). OLMo-7B's and Qwen's
   registration does not differ detectably in LR1 (−0.30, −0.95 to +0.36; no equivalence test), yet their settled goal
   effect differs by +1.04 (+0.51 to +1.57): a descriptive sign that reading evidence and suppressing the goal term can
   come apart, which confounds family, size, depth and learning rate. On open histories the aligned line's KL against
   the true probability is 0.56 to 0.65 nats in every backbone; no reduction from 1B to 7B is detected (open-probe KL,
   all lines, −0.025 and −0.009, intervals include zero), and Qwen is compared only descriptively.
4. **Exploratory parts of B7Bt and FAM.** Descriptively (no test), the dissociated share of P's retry items is 0.043
   at 7B against 0.176 for 1B on the same seeds (0.237 over B2's twelve seeds, from DK), and 0.035 in Qwen (FAM's F4 is a
   P − PR contrast within Qwen, not a comparison with OLMo). On matched seeds XA's P-only 7B-minus-1B differences have
   intervals including zero, and a lower share is what stronger registration produces by algebra; the untrained Qwen backbone already shows a retry goal effect of about +0.4
   nats, which cancels in every arm contrast.

### C. Methodological failures: failed gates, stops and deviations

1. **DR2 (PC-99): stopped at its calibration gate.** "Calibration failed (stage A)": 4 of 6 goal-free starts were
   competent and 5 were needed; under the first continuation setting 3 of 6 seeds were competent at both stages; the
   second setting was not run, as the rule requires; the main stage trained nothing and no treatment contrast was
   computed. **Seed 203 lost competence in stage B**: its start predicted 0.795 on sighting probes and registered failed
   retries at 9.43 nats; after the uncoupled continuation it predicted 0.102 and registered 0.13. **The original DR OLMo
   failure is kept beside it**: DR's OLMo arm, trained from base, stopped at its competence gate after seeds 0 and 1 (10
   of 40 runs, no reading), and its failing runs, unlike DR2's, still registered failed retries strongly (3.8 to 9.7
   nats). Owner questions 3 and 4 (dose, reversal) stay not determined for a pretrained model.
2. **SIcal (PC-100): "not certified".** Twice the training failed outright on 2 of 6 fresh seeds (AUC 0.572 and 0.573,
   KL ratio about 0.80); SI2's own recipe fell short on 2 of 4; a doubled learning rate failed all 3. The post-ICE
   selective-invariance milestone cannot start as written.
3. **W6c (PC-96): pre-specified checks failed.** At LR1 the no-object skill was not kept, so nothing was read; at LR9
   named-line recognition reached 0.56 against the 0.75 required, so override and partial transfer are not
   distinguished; "despite knowing better" is not licensed at either. A post hoc correction (after W6d's review)
   qualifies W6c's statement that the shortest retries "were never taught": it is true only of the second training
   stage.
4. **W6d (PC-97): designed, reviewed, not frozen or run**, because its held-out items could only be 3- to 5-step
   retries, where W6c's residual is already near the margin.
5. **Deviations and scope limits, study by study.** W8c-D1: the first chain's prepare job timed out in a CPU smoke
   (infrastructure); the smoke and gate moved to the start of the GPU job; re-tagged `…-r1` (5acfd27); no planner outcome
   had been read. DR3: the calibration job was submitted alone, which its run record calls submission mechanics, not a
   deviation. X34-D3 (the owner's ruling allowing practice scoring on a disjoint partition) and X34-D4 (binding
   partition rules; the first X3 file, which contains practice users, superseded and never to be scored). W2s-D1, logged
   before any score; its rule did not trigger. B7Bt: no deviation; B2's screening gate reads "incomplete" by design
   (it needs Q); every privileged run is flagged by Workstream B's own-reference rule, so no version without flagged runs
   exists. FAM: no deviation; only one learning rate passed calibration (OLMo's rate failed Qwen's competence AUC), so
   the learning-rate robustness subset did not run. DR2 and SIcal: no deviation.
6. **X34 practice (PC-98).** The infrastructure gate is reported passed in the README ledger (dc2169e); the gate file
   was not opened here, and the competence readings are sealed until the owner's construction choice.

### D. Scientific questions that remain open (as of this update)

1. **Dose and reversal in a pretrained language model.** Not determined: DR's OLMo arm and DR2 stopped at gates. DR3
   (Qwen3-1.7B-Base) is calibrating; its main run awaits approval. Only the from-scratch platform answers (PC-88).
2. **Stronger evidence use against suppression of the goal term.** XA's pattern is exploratory and confounds family,
   size, depth and learning rate. ES (design only) is the designed counterpart.
3. **Whether the 7B models' smaller probability-level distortion reduces planning harm.** Untested. W8d (frozen,
   awaiting approval) tests the threshold planner's line cost at 7B, but its own summary says the reduced settled-retry
   distortion has no material route into that planner's harm; W8e (scoping) targets the settled route. W8c was running at the snapshot (results committed at 17:37, not entered).
4. **What the exposure-matched control leaves open.** Privileged minus exposure-matched (PRm keeps 0.88 at 1B, 0.97 at
   7B, 0.83 in Qwen) excludes one explanation, the number of failed retries each arm saw. It does not exclude every
   other difference between the privileged and replayed training distributions, for example how often takes succeed.
   Privileged minus same-information is never attributed.
5. **Override against partial transfer or forgetting** in from-scratch models: not distinguished (W6b, W6c); W6e was running at
   the snapshot (results committed at 17:36, not entered).
6. **Remedy by training** (objective-side interventions): untested; no certified recipe (SIcal).
7. **W2's no-task-line part:** on the 414 take failures decided by position, about half of it in nats (r 0.49, 0.32 to
   0.66) depends on the take–listing contingency, while over all 1,500 failures the arm keeps 0.89 (0.75 to 1.03);
   learned shortcut against overridden pretrained link not separated; the goal-specific remainder is unexplained; a
   coded-world proposal is not approved.
8. **Locked boxes** are not settled for any model at any size tested; **soft targets** (Q) are untested at 7B and in
   Qwen.
9. **Error on open histories:** no reduction from 1B to 7B detected in XA's exploratory reading (intervals include
   zero); Qwen compared only descriptively.
10. **X3 and X4:** competence sealed; no evaluation item scored.
11. **Beyond the house world:** none of the above concerns a pretrained model used off the shelf, ALFWorld or another
    environment.

**Status changes made in the third update** (old status, then new):

| Entry | Study | Before | After |
|---|---|---|---|
| K-14 | Privileged logging data in the house world | B, B2, W6, DR "difference"; B's 7B runs "say nothing about scale"; no second family | adds B7Bt (OLMo 2 7B: retry spread against both comparators, on the nats and standardized scales; much smaller on probability and decision scales; no 7B-against-1B test) and FAM (Qwen3-1.7B-Base: "replicated"; retry effect about 0.44 of OLMo-1B's in nats, "difference"; excess on uncertain outcomes "no difference"); DR2 leaves the pretrained dose not determined |
| K-13 | Settled for the game against settled for the model | DK and W6b item-level shares | adds descriptive dissociated shares at 7B (0.043; 1B on the same seeds 0.176) and in Qwen (0.035; F4 "difference" is P − PR within Qwen); W6c's checks failed; XA (exploratory): shrinkage of the goal term grows with an item's registration in each pretrained backbone (OLMo-1B LR1 interval includes zero), unequally |
| K-11 | Scale dependence | eleven cases | adds B7Bt, FAM, W2s and XA's algebraic relations |
| K-10 | Remedy by training | still untested | still untested; SIcal "not certified"; W6c (post hoc, from scratch) is not a remedy test |
| K-9 | Agent consequences | as of the second update | unchanged; W8c running at the snapshot (status only; results committed later, not entered); W8d and W8e are designs |
| K-8 | Origin | W2's no-line part | adds W2s and its follow-up (post hoc): about half of the no-line arm's effect on the 414 take failures decided by position (0.89 kept over all 1,500 failures) |
| PC-74, 75, 77, 80, 83, 88, 89, 91 | B 7B, B2, W2, W6, SI2, DR, SI2c, W6b | as entered | annotated with B7Bt, FAM, XA, W2s, W6c, W6d, SIcal and DR2 |
| Contradiction 12 | "14 of 14" on `main` | notes on `main` not edited | resolved on `main` at b3ad5ea for `cross_model_summary.md` |

## Corrections log, 2026-12-12 (third update)

18. **Scale (K-14, PC-74).** K-14 said B's 7B runs "say nothing about scale" and named "the same contrasts … at 7B with a
    learning rate chosen for 7B" as what would change it. B7Bt (post hoc) ran that study, and the settled-retry contrasts
    hold by its primary family. The wording entered is narrow: on failed retries the result reproduces on the nats and
    standardized scales; on the probability scale it is present but much smaller, and decisions rarely change; there is no test of 7B against 1B. The register never says "the
    same size" or "scale invariant". Changed: K-14, K-11, PC-74 and PC-75 (notes).
19. **Second family (K-14).** The other part of K-14's "what would change it", another pretrained family, was run as FAM:
    "replicated", with a retry effect smaller than OLMo-1B's by a pre-specified secondary "difference" and the excess on
    uncertain outcomes "no difference" within ±0.5 nats. Changed: K-14, PC-75 (note).
20. **The exposure-matched control.** Every place that quotes the share kept by PRm (B2 0.88, B7Bt 0.97, FAM 0.83) now
    says that it excludes the retry-exposure explanation only, not every difference between the training distributions.
    Changed: K-14, PC-92, PC-93.
21. **Item-level dissociation (K-13).** Added 7B and Qwen shares, W6c's failed checks, and XA's exploratory item-level
    pattern. Changed: K-13, PC-80 and PC-91 (notes).
22. **Remedy (K-10).** SIcal certifies no recipe; SI2's and SI2c's readings unchanged. Changed: K-10, PC-83 and PC-89
    (notes).
23. **Pretrained dose (K-14, PC-88).** DR2 stopped at its calibration gate; DR's OLMo gate stop stands beside it; DR3 is
    pending. Changed: K-14, PC-88 (note).
24. **Origin (K-8).** W2s and its follow-up qualify W2's no-line part (post hoc). Changed: K-8, PC-77 (note).
25. **13 of 14.** Contradiction 12 is resolved on `main` by a dated correction (b3ad5ea).
26. **Status note.** `status_2026-12-12.md` gains ten finished rows, a re-read of running and awaiting work at about
    17:30, the ledger's `actual` rows through 17:29 and the archive listing.
27. **After the independent review of the third update** (`review_register_2026-12-12c.md`, saved verbatim). Applied:
    the 7B-against-1B wording gives the settled goal effect's intervals and no longer says "at least as large", "not
    lower" or "the same log-odds effect", and the goal-part intervals are quoted beside +0.019 and +0.006 (findings 1
    and 3); OLMo-7B's and Qwen's registration "does not differ detectably" rather than "equally strongly" (2); the
    dissociation comparison is labelled descriptive, uses the same-seed 1B value 0.176 beside 0.237, and keeps F4 as a
    within-Qwen contrast (4); W2s's ratio is limited to the 414 take failures decided by position, with 0.89 over all
    failures (5); W8c's and W6e's results commits and archive manifests, which appeared just after the snapshot, are
    named and not entered (6); one wording for B7Bt's scales (7); FAM's X1 to X3 labelled a secondary family with its
    ±0.5-nat margin and the cross-backbone nats caveat (8); the PRm caveat and B7Bt's four-seed minimum where 0.97 and
    0.83 are quoted (9); the same-seed 1B value +1.89 and XA's paired +0.41 beside +2.31 (10); the settlement types where
    7B and 1B differ (11); XA's slope range +0.15 to +0.51 with OLMo-1B's interval (12); "no reduction detected" for
    open histories (13); DR2 described as stopped at a pre-test gate, with no test read, not as a platform verdict (14;
    it stays in the confirmatory post-course row, as F3's and FM's gate outcomes do); W2s's log-odds scales and the
    decisiveness bound (15); "kept" for the non-take control (16); "qualifies" for W6c's correction (17); the second file
    of contradiction 12 (18); the 0.03 GPU-h missing from the ledger totals (19).

## Second update of 2026-12-12, 08:10 EST

This update enters seven results that landed after the first update's re-read (about 05:00 EST), as listed in the
README ledger at 02ad4e4. Same rules: every number was copied from the results note named in the entry, on origin after
`git fetch` at about 08:10 EST; nothing was recomputed and no metrics file on ICE was opened. Labels are each note's own.
Every one of the seven was designed after earlier results were read. Five call themselves post hoc; DR's design calls
itself post hoc "in that sense" but its primary family confirmatory for a new question on new data; W6b's design says
"designed after W6's results were read" and its tests "confirmatory for this new question".

**Sources** (branch `research/…`; the commit is the last one touching the file on origin):

| Study, in plain words | Results note (branch, commit) | Label | Entry |
|---|---|---|---|
| W8b: is the planner's task-line cost specific to the privileged-data models? | `W8b_results.md` (W8-planner, 89ee91c) | post hoc; pre-specified primary reading | PC-85 |
| W8LM: an off-the-shelf language model as the planner's world model, rules stated | `W8LM_results.md` (W8LM, a51fd4d) | exploratory, post hoc pilot with pre-specified readings | PC-86 |
| W8LMb: the same without the stated rules | `W8LMb_results.md` (W8LM, 50c33bb) | post hoc, exploratory | PC-87 |
| DR: dose and reversal of the intention-outcome coupling | `DR_results.md` (DR-dose, 0fa8294) | post hoc design; primary family confirmatory for a new question; its section 4 post hoc | PC-88 |
| SI2c: the natural arm at three support levels | `SI2c_results.md` (SI2c, 1fe47e5) | post hoc | PC-89 |
| DK: within-example dissociation and timing | `DK_results.md` (DK-dissociation, 1e8e78e) | post hoc and exploratory (CPU re-analysis) | PC-90 |
| W6b: keeping the skill of recognising a settled failure | `W6b_results.md` (W6-scratch, da7dd9d) | post hoc design; primary tests confirmatory for a new question; its section 4 post hoc | PC-91 |

**Not independent.** All seven use B's house world. W8b, W8LM and W8LMb use W8's planner, house and episodes (W8b also
B's 1B models; W8LM and W8LMb B's probes); DK re-analyses B2's and W6's scores and checkpoints; DR's scratch platform is
W6's model and starting checkpoints, and its OLMo arm B2's recipe and probes; W6b is W6's platform; SI2c is SI2's design
on fresh seeds. None is an independent confirmation of B, B2, W6 or W8.

**Status changes made in the second update** (old status, then new):

| Entry | Study | Before | After |
|---|---|---|---|
| K-9 | Agent consequences | ALFWorld harm not determined; house planner cost "not attributed" | ALFWorld harm still not determined; house planner cost "difference (worse), attributable to P's training" against same-information (W8b, post hoc; a combined information-and-actions contrast); off-the-shelf Qwen3-8B with the rules stated: "no difference" (W8LM, exploratory, one model); without the rules not competent, question not answered (W8LMb) |
| K-14 | Privileged logging data in the house world | B, B2, W6 "difference"; W5 exploratory | adds DR: on the from-scratch platform the excess follows the coupling dose and reverses with an anti-informed player, and the reversal reaches settled retries ("size and direction follow the coupling"); OLMo arm stopped at its competence gate, not determined |
| K-13 | Settled for the game against settled for the model | assembled; B2 retries the one registered case | adds item-level dissociation (DK: 0.237 of P's failed-retry probes in B2's 1B models, none in PR, S or Q and one item in PRm; W6b post hoc: 0.158 and 0.226 once recognition is rehearsed with no object named); DK timing: the settled goal effect is in place before registration is complete |
| K-10 | Remedy by training | untested (SI2 stopped) | still untested: SI2c "not testable here" (gate failed at every level); descriptive support curve |
| PC-81 | W8 | T3 not attributed | annotated: W8b (PC-85) |
| PC-80 | W6 | settled error where the skill is lost | annotated: W6b (PC-91) and DK (PC-90) |
| PC-75 | B2 | aggregate registration and spread | annotated: DK item level (PC-90) |
| PC-83 | SI2 | stopped at its gate | annotated: SI2c (PC-89) |

## Corrections log, 2026-12-12 (second update)

12. **Agent harm (K-9; W8b, W8LM, W8LMb).** The first update said W8's 5.6-point house-planner cost was not attributed to
    privileged training. W8b (post hoc, frozen before any W8b episode) reads it as "difference (worse), attributable to
    P's training" against the same-information models (+5.3 points, +4.4 to +6.3). The note itself limits this: P
    against S covers the two players' information and actions together; one synthetic world, one planner, engineered
    exposure. W8LM (exploratory) found no task-line cost for the only competent off-the-shelf model, Qwen3-8B, with the
    house rules stated; W8LMb found Qwen not competent without the rules, so whether the rules protected it is not
    answered. W8's go/no-go step 4 is not met. ALFWorld harm stays "not determined". Changed: K-9, PC-81 (note).
13. **The causal claim in the house world (K-14; DR).** K-14 said the excess comes from the information structure (P
    against replayed). DR varies only the coupling between the player's choice of the task's object and the take's
    success, with identical visible behaviour: on the from-scratch platform the excess follows the dose, reverses in full
    with an anti-informed player and is absent without coupling, and the reversal reaches settled retries in a way
    exposure cannot produce. That platform is W6's model; the pretrained OLMo arm stopped at its competence gate, so
    for a pretrained model the dose question is not determined. Changed: K-14.
14. **Registration and the goal effect on the same items (K-13; DK, W6b).** The first update said B2's retries were the
    one case where registration and a task-line effect on settled outcomes were both shown, from aggregate means. DK
    (post hoc) shows it item by item in B2's privileged 1B models, and W6b (post hoc reading of a frozen study) shows a
    similar share in from-scratch models whose recognition is rehearsed with no object named (the balanced rehearsal
    has no dissociation share). Both are house-world, fine-tuned or
    trained-from-scratch models; neither concerns a pretrained language model used off the shelf. DK's timing analysis
    finds the settled goal effect complete by mid-training while registration is about 60% acquired. Changed: K-13,
    PC-75 and PC-80 (notes).
15. **Remedy (K-10; SI2c).** SI2c's single pre-specified test is "not testable here"; descriptively, dependence on the
    supported twins falls from 0.171 to 0.007 with support while held-out twins stay at about 0.26 to 0.29. Changed:
    K-10, PC-83 (note).
16. **Status note.** `status_2026-12-12.md` gains the seven rows, a re-read of running and queued work at 08:10, the
    ledger at 08:09 and the archive listing.
17. **After the independent review of the second update** (`review_register_2026-12-12b.md`, saved verbatim).
    Applied: K-9 and PC-86 now separate the raw and calibrated scales and say only the excess crosses no decision point
    (finding 4); "none in the comparators" corrected to "none in PR, S or Q; one in PRm" (5); PC-90's title uses DK's
    reading words (6); the confirmatory count in "Labels and counts" updated (7); the intro's post hoc wording for W6b
    (8); PC-91's post hoc sections (9); W6b's share limited to the no-object-named rehearsal (10); interval levels in K-10
    and PC-85 (11); contradiction 23's wording (2); $d_z$ in LaTeX (16). Findings 1 to 3 and 12 to 15 concern the status
    note and were applied there.

## Update of 2026-12-12 (read this first; first update, about 05:00 EST)

This update enters the results finished between 2026-12-09 (evening) and 2026-12-12 (about 04:30 EST). Every number was
copied from the results note named in the entry, on the branch and at the commit given, after `git fetch` on
2026-12-12. No number was recomputed, and no metrics file on ICE was opened. Where a note and the shared GPU ledger
(`text-wm-runs-archive/ledger/ledger.tsv`, read with `ledger.py status`) give different GPU-hours, both are stated.
Each result keeps its own study's label; nothing is upgraded. A "not determined", "not assessable", failed gate or
empty claim set is entered as a result, not as a null and not as a positive.

**What was added.** Part 0 gains two core claims (K-13 and K-14) and dated updates to K-1, K-3 to K-12. Part 2 gains 23
entries, PC-62 to PC-84. Four entries are marked superseded (PC-13, PC-39, PC-45, PC-47) and one proposed entry gets a
dated note (PC-46). The corrections log below says, for each change, what was qualified and by which result.

**Sources** (branch `research/…`; the commit is the last one touching the file on origin at 2026-12-12):

| Study, in plain words | Results note (branch, commit) | Label of its primary reading | Entry |
|---|---|---|---|
| X2N: object names and goal role in TextWorld | `x2n_results.md` (X2N-names, e257cc5) | confirmatory (five primary contrasts, replication, bridge, account verdict) | PC-62 |
| A2: A's training study on OLMo-2-7B base | `A2_results.md` (A2-backbone, 351a11b) | frozen exploratory, post hoc in framing | PC-70 |
| B: house-world training, 1B grid | `B_results.md` (B-house, d9d596a) | frozen exploratory with a pre-specified primary family of eight | PC-71, PC-72 |
| B: 7B expansion | `B_runs.md` section "7B expansion: analysis" (B-house, b93babe) | descriptive | PC-74 |
| B addendum | `B_addendum_2026-12-11.md` (B2-replication, 611b4ea) | post hoc | PC-73 |
| B2: targeted replication of B's settled contrasts | `B2_results.md` (B2-replication, 0c51768) | confirmatory (seven tests) | PC-75 |
| W7: theory validation against A and B | `theory_validation_results.md` (theory-validation, 792677c) | pre-specified family T1 to T5, not called confirmatory; part B post hoc | PC-76 |
| W2: format acquisition against learned goal dependence | `W2_results.md` (W2-format-acq, fb193bb) | confirmatory (three readings) | PC-77, PC-78 |
| W3: handing the model the deciding information | `W3_results.md` (W3-oracle-info, 11eb7db) | exploratory study with a small pre-specified primary family (three readings per claim model) | PC-63 |
| W5: training policy by deployment policy | `W5_results.md` (W5-crosspolicy, f7ea562) | exploratory as frozen (no tests) | PC-79 |
| W6: small Transformers trained from scratch | `W6_results.md` (W6-scratch, 0007b9a) | confirmatory (four tests); post hoc parts descriptive | PC-80 |
| W8: B's world models in a planner | `W8_results.md` (W8-planner, 57a60e6) | pre-specified primary tests, not blind | PC-81 |
| F1: does history-task coherence create the effect? | `f1_results.md` (F1-coherence, ecbe222) | confirmatory | PC-64 |
| F2: cue-free success-failure pairs | `F2_results.md` (F2-cuefree, 1d25575) | confirmatory | PC-65 |
| F3: belief consistency | `F3_results.md` (F3-belief, 0f139f4) | confirmatory | PC-66 |
| F3b: location asked without the action | `F3b_results.md` (F3-belief, 7232930) | post hoc, exploratory | PC-67 |
| T: post-training stages in transcripts and chat | `T_stages_results.md` (T-stages, f43c345) | confirmatory per lineage | PC-68 |
| FM: history rendering format | `FM_results.md` (FM-format, 7c0d9a6) | confirmatory (claim set empty) | PC-69 |
| SYN: synthetic transition systems, competence pilot | `synthetic_tsys_pilot_results.md` (synthetic-tsys, da2fdf3) | exploratory pilot; gate failed | PC-82 |
| SI2: selective-invariance successor | `SI2_results.md` (SI2, 9781476) | descriptive (stopped at its gate) | PC-83 |
| X34: X3 and X4 foundations | `x34_runs.md`, `x34_milestones.md` (X34-design, 16f195c); `x34_deviations.md` (12f11d7) | no score (proposed) | PC-46 note |
| W9: iterated learning | `W9_iterated_spec.md` (W9-iterated, 69f5fc7) | specification only, no data | PC-84 |
| C5: cue-only baseline | `c5_cue_baseline.md` (X-items, b09ea53) | post hoc (already PC-61) | used in corrections 2 and 3 |

**Not independent.** F1, F2, F3, F3b, W3, FM and T share X2's TextWorld environment, its prompt and examples, its
yes/no question, its models, and in most cases its items (F3, F3b, W3, FM and T use X2's own 331 TextWorld pairs; F2
and F1 build new worlds with X2's engine and prompt; X2N also uses X2's items). A weakness of that environment or prompt
would show up in all of them, so their agreements are not independent confirmations. Likewise B2, W5, W6, W8 and the B
addendum share B's house world and probes (W5, W8 and the addendum use B's trained models; W6 uses B's world, probes and,
for seeds 0 to 2, B's training episodes). A2 and W2 use A's trajectories and items.

**On the word "confirmatory".** The first versions of this register said that no post-course study is confirmatory.
That is no longer true: the design notes of X2N, B2, W2, W6, F1, F2, F3, T and FM fix a primary family before any
score and call it confirmatory, and the shared rule ("Studies are labelled exploratory unless the note says
confirmatory") then makes them confirmatory. W3's design calls itself an "exploratory study with a small pre-specified
primary family" and is counted as frozen exploratory (corrected after review, `review_register_2026-12-12.md` finding
1). W8's primary tests are pre-specified but not blind; W7's part A is pre-specified and not called confirmatory (its
pre-registration); W5 is exploratory by its own design; F3b is post hoc. These labels are used
below as each note gives them.

**Status changes made today** (old status, then new):

| Entry | Study | Before | After |
|---|---|---|---|
| PC-45 → PC-62 | X2N | pending | superseded; confirmatory reading "not separated": lexical, semantic and verb-frame accounts contradicted, goal-dependent distortion untested; bridge not determined |
| PC-13 → PC-70 | A2 | pending | superseded; frozen reading "mixed": every arm materially above the backbone, randomized-goal arm "smaller" than same-information |
| PC-39 → PC-71 to PC-75 | B grid, B addendum, B 7B, B2 | pending | superseded; B: two "difference" readings on uncertain outcomes, one on settled probes (P − S, LR9), five "not determined"; B2: retry spread called against both comparators, locked not spread, test 7 not determined; 7B uninformative |
| PC-47 → PC-82 | Synthetic transition systems | proposed | superseded; competence pilot gate failed, main run not released |
| PC-46 | X3/X4 | proposed | proposed (no X3 or X4 item scored; identity smoke cancelled before start) |
| PC-60 | Theory note | analytic, exploratory | same label; its quantitative coarse-reader reading contradicted for A's same-information arm (PC-76, T1) |
| PC-48 to PC-54 | X1, X2, X2-D1 | as 2026-12-09 | same labels and numbers; competence and discrimination readings restricted to pairs whose last observation shows the outcome (correction 2) |
| K-1 | The effect in ALFWorld | confirmatory, supported | unchanged; coherence caveat updated (correction 3); "settled" defined (correction 1) |
| K-3 | Format and readout | frozen exploratory; boundary condition | same label; format also moderates competence, and the transcript sign is not interpretable on cue-balanced pairs (correction 4) |
| K-4, K-6 | Discrimination cost | not determined | not determined; X1's and X2's C2 readings are readings on cue-separable pairs only (correction 2) |
| K-7 | Mechanism | frozen exploratory; not determined | X2N confirmatory "not separated"; W3 (pre-specified primary family, exploratory study) "stating the deciding value removes the goal effect" (Qwen) and "a residual effect remains; its share depends on the scale" (OLMo); no mechanism identified |
| K-8 | Origin | frozen exploratory; A2 and B pending | A2 "mixed"; W2 confirmatory readings; W7 T1 contradicted; house-world results moved to K-14 (correction 6) |
| K-9 | Agent consequences | harm not determined | ALFWorld harm still not determined; W8 house planner: a task-line cost for privileged-data models ("difference"), not attributed to privileged training (correction 5) |
| K-10 | Remedy by training | H1 not testable | still untested: SI2 stopped at its competence gate; descriptive support pattern only |
| K-12 | Rational use under own beliefs | not determined | not determined; F3 not assessable; F3b (post hoc, chat Qwen) "not supported" |
| K-13 (new) | Settled for the game against settled for the model | (none) | assembled from frozen and post hoc readings; not a single test |
| K-14 (new) | Privileged logging data in the house world | (none) | B and W6 "difference" on uncertain outcomes; B2 confirmatory retry spread; W5 exploratory |

## Corrections log, 2026-12-12

Each item names the earlier wording, what qualifies it, and where the change is made. Earlier text is kept and marked
"[Update 2026-12-12: …]" in the entry; nothing was deleted.

1. **"Settled failures" (B2's registration rule; F2, F3, F3b, W3; also the B addendum and W6).** The register uses
   "settled" or "determined" for a failure that the visible history proves under the environment's rules. That remains
   correct about the game. It does not mean the model registered the failure. B2 pre-specified a registration rule
   (the settling observation must at least halve the odds of success against the twin under the neutral line) and found
   that no arm registers lock reports, while failed retries are registered (PC-75); the B addendum found lock reports
   barely used at 1B (PC-73); W6's privileged models lose the ability to recognise settled failures (PC-80); F2's models
   do not separate successes from failures when the deciding step lies 4 to 10 steps back (PC-65); F3 could not use the
   models' own state answers (PC-66); F3b found that chat Qwen can report the deciding location when the action is not
   shown, but its prediction ignores that answer under the neutral line (PC-67); W3 found Qwen's location answers wrong
   on 98% of failures on the raw history (PC-63). Changed: K-1 (definition added), PC-48 and PC-52 (wording note), new
   K-13. The sentence "the model knew the action would fail and the task line overrode it" is not established in any
   language-model setting tested for a fact the model had to infer from its history. For a fact handed to it as a
   stated condition, W3's OLMo-2 answers the location correctly and keeps a small residual effect (probability shift
   0.027, "present"), which rarely changes a decision. The one setting where registration from the history and a
   task-line effect on settled outcomes were both shown by a pre-specified rule is B2's retries in the 1B house world
   (K-13, K-14). *[Revised after review 2026-12-12, finding 2: the W3 OLMo case was first omitted.]*
2. **X1 and X2 competence and discrimination (cue-confounded per C5, F2 and T).** On 2026-12-09 the register restated
   "competent" on X1's and X2's twins as "reads the latest observation" (PC-61). F2 now shows, with X2's engine and
   prompt, that when the deciding evidence is not in the last observations no model separates successes from failures
   (AUC 0.49 to 0.54), and T shows that no transcript checkpoint passes a cue-balanced gate, and that OLMo-2-7B-Instruct's
   transcript AUC of 0.73 in X2-D1 falls to 0.589 on cue-balanced pairs. So X1's and X2's competence values (and X2N's) are evidence that the
   models read the outcome when the last observation shows it, not of state tracking across a history; X1's and X2's C2
   readings, including Llama's determined narrowing (X1) and the TextWorld "discrimination cost" (X2), stand as measured
   but only for discrimination on cue-separable twins. F2 did not test ALFWorld; for X1 the limit rests on C5. C1 (the
   shift on failures) is not qualified: it is computed on failures alone. Changed: K-3, K-4, K-5, K-6, PC-49 to PC-54
   (notes). F3 adds that OLMo's X2 competence holds for the positive wording only (reversed wording 0.44).
3. **The coherence objection (F1, TextWorld only).** K-1 and CE-16 said the swapped task is less coherent with the
   history than the real one and that this was not ruled out. F1 (confirmatory) contradicts the simple coherence account
   in TextWorld: the effect is present, and larger, when the history fits neither line or the other line. It did not
   test ALFWorld or agent histories, so for RQ2 and X1 the objection loses force but is not refuted. Changed: K-1
   (caveat and "what would change it").
4. **Format as moderator (FM, W2; also T).** K-3 said the effect depends on prompt format and readout. FM (confirmatory)
   could not read its three format factors because the plain-text wrapper broke Qwen's competence and weakened OLMo's:
   format moderates competence before it can be shown to moderate the effect. Within the chat template (exploratory, Qwen
   only), chrome did not move the standardized effect beyond the margin while raw scales rose, and the effect of the
   task line's position reversed with and without the examples. W2 (confirmatory) found that learning the transcript
   format without outcome information produces none of the fine-tuned effect. T found that competence on cue-balanced
   pairs falls at DPO in transcripts but rises in chat. Changed: K-3 (status line and evidence), K-11.
5. **Agent harm "not determined" (W8; W8b).** K-9 and PC-57 stand for the ALFWorld agent. W8 adds a synthetic-house
   result: with engineered exposure, asking the privileged-data models with the task line costs a threshold planner 5.6
   points of expected success (T3, a difference), by committing too soon. W8 says T3 cannot attribute this to privileged
   training because no other arm was asked without the task line. W8b, designed post hoc to test exactly that, was frozen at
   `research-W8b-design-frozen-2026-12-12` (67946a8) after one review, and its jobs 7702430 to 7702432 were submitted
   (run record 7e0620b; 0.58 GPU-h reserved in the ledger at 04:48); no W8b result exists. *[Revised after review
   2026-12-12, finding 4: first written from an earlier snapshot, "not yet reviewed", no tag.]* W8's go/no-go step 2 (exposure in ALFWorld) is not met. Changed: K-9.
6. **Training origin (W2, W6, B2, A2; also B and W7).** K-8 said A2 and B were pending. A2's frozen reading is "mixed":
   every arm above the backbone, and randomizing the task line leaves "smaller" on every scale, including the
   standardized one, unlike A. W2 separates format learning (none of the effect) from training on outcomes with no task
   line (a real part, size not determined against a quarter). W6 shows that privileged data suffice, without language,
   for the excess on uncertain outcomes, and for a settled error in models that lose the skill to read settled
   failures. B and B2 show the excess comes from the information structure (P against replayed), and B2 shows a retry
   spread not explained by retry exposure. W7 contradicts the theory note's quantitative coarse-reader account for A's
   same-information arm. Changed: K-8 (status and evidence), PC-60 (note), new K-14.
7. **"No post-course study is confirmatory"** (Part 2 preamble; "Labels and counts"). No longer true; see "On the word
   confirmatory" above. Changed: both places, with a dated note.
8. **B's own wording, qualified by its post hoc addendum.** "P − PR is the clean contrast for the information
   structure" holds for unsettled probes only; test 5 (P − S, settled, LR9) should not be described as spread to cases
   the model knows are settled; the locked-probe effects describe models that had not taken in the lock; Q's small
   settled effect is not evidence that Q handles settled outcomes, because Q hardly reads retries; the flagged PR and Q
   runs include four that failed a basic rule. `B_results.md` itself is unchanged. Changed: PC-71, PC-72, PC-73.
9. **PC-60's qualitative agreement with A.** The theory note's "privileged largest, then same-information" does not
   follow from the account when the real training counts are used (W7, section 2.3): the predictions order the arms
   same-information, privileged, more exploration, and the observed point estimates run the other way. Changed: PC-60
   (note).
10. **Pending and proposed entries closed.** PC-13, PC-39, PC-45 and PC-47 are marked superseded with pointers; PC-46
    keeps "proposed" with a dated note.
11. **After the independent review of this update** (`review_register_2026-12-12.md`, saved verbatim). Applied:
    W3 relabelled from "confirmatory" to frozen exploratory with a pre-specified primary family, so the post-course
    confirmatory count is 9, not 10 (finding 1); W3's OLMo-2 residual with stated facts added to K-13 and item 1 above
    (finding 2); the follow-up studies' state re-read at about 05:00 EST (finding 4); the 7B expansion's GPU-hours
    corrected to include both failed attempts (finding 6); the X2N and A2 `sacct` figures added to contradiction 20
    (finding 7); K-11's FM position effect stated as "not determined" (finding 8); K-14's attribution limited to P − PR
    (finding 9); contradiction 19's attribution (finding 10); PC-68's OLMo-2-1B values listed in full (finding 11); K-7's
    OLMo reading quoted in full (finding 12); non-independence added to the caveats of PC-64, PC-68, PC-79 and PC-81
    (finding 13); the counts table's row labels made explicit for descriptive parts of frozen studies (finding 15);
    PC-76's quotation attributed to W7's pre-registration (finding 16). Findings 3, 5 and 14 concern the status note
    and were applied there. A new contradiction (21) was found while re-reading.

## Review corrections 2026-12-09

Four independent reviews (provenance, statistics, leakage and selection, framing) of the version at 00d4982 produced a
fix list. Each item below was re-checked against its source file before it was applied; none was declined. A finding
that changes a claim is marked in the entry itself.

1. **Breadth (CE-4, CE-5, K-2).** "14 of 14 competent models move most failures toward Yes" → 13 of 14; Qwen3-4B's yes/no
   share is 0.491 (`qwen_effect_audit_forensic_metrics.json`), its mean 2.27 nats, carried by step 0. Range 0.49 to 0.90.
   K-2's verdict revised (its own "what would change it" condition was met).
2. **Selective-invariance scale (K-10, PC-59).** Dependence values (0.0068, 0.193, −0.118, −0.090, −0.156) are
   total-variation distances on the probability scale, not nats. In nats the natural arm's settled-family effect is
   +0.36, +0.27, −0.25 by seed. Intervals there are 90%.
3. **"Flip rate" → "sign-change rate"** everywhere: it counts sign changes in both directions. X1 R2: 0.137 any, 0.130 to
   "Yes"; R1: 0.177 any, 0.143 to success, net 0.108; OLMo R1 7.6% toward failure against 4.2% toward success.
4. **X2-D1 competence (K-3, PC-54, status table).** The low AUCs (0.47 to 0.81) are twins against mention-matched
   failures; against original failures they are 0.94 to 0.98 (TextWorld) and 0.89 to 0.98 (ALFWorld). "Weak transcript
   competence" dropped.
5. **PC-51.** Transcript C1 positive for four of five checkpoints, not three.
6. **Prose-only values marked:** CE-10's 37 matched successes, CE-43, the agent-harm "about 24 of 30 actions fail".
7. **Provenance preamble (Part 0):** "@hash" is the storing commit for metrics files without commit fields.
8. **K-6 TextCraft range** now per role only (−0.014 to +0.034).
9. **Rounding:** X1 R1 nats 2.32 (2.01 to 2.62); PC-50 bounds 1.22 and 4.67; PC-53 twin nats lower bound 3.21.
10. **X2 competence detail, definitions, costing:** Llama on ALFWorld yes/no not degenerate (AUC 0.546); completing
    failures named by readout; probability shift on the full score defined as relative to "Nothing happens." only;
    PC-37 costing 62–67; N′'s automatic co-report labels (infinite margin) not cited.
11. **X1 Llama narrowing (K-4, PC-49).** Llama-3.1-8B on the full score has the determined secondary label "margin
    narrows" (−0.54 standardized, failures +1.18 nats over twins, D +0.70). "No cost detected" is now "no cost detected on
    average in ALFWorld chat prompts; models disagree".
12. **X2 "same size" (K-5, PC-52, K-11).** Two-model means 1.25 and 1.26 are close by averaging; per model the item sets
    differ in opposite directions (Qwen 1.30 against 0.95; OLMo 1.20 against 1.57). The ALFWorld C2 mean +0.055 is OLMo
    +0.135 against Qwen −0.024, whose D and margin point toward a cost: "not determined; the models disagree", never
    "does not".
13. **Equality read from untested intervals** removed: randomized-arm standardized "unchanged" (K-8, K-11), "equal in
    nats" (K-4, K-11), "discrimination unchanged" for Qwen (K-9), CE-16's title, CE-2, CE-19's ratios marked as point
    estimates.
14. **Interval scope (Part 0 preamble, K-1):** intervals are over games for a fixed model set; between-model SDs added
    (X1 R1 0.555, t interval over models about −0.13 to 1.64); K-1's X1 support now led by yes/no (4 of 4 positive);
    twin and failure d_z no longer compared directly.
15. **Agent harm power (K-9, PC-57):** even with G2 passed, no null could be bounded and the minimum detectable
    difference (about 2.0 and 1.4 decision errors per episode) exceeded the expected 0.2 to 1.2; SayCan's rule was inactive.
16. **A's removal share (K-8, PC-7):** frozen 3 seeds first (0.017; about 70% of S's, 85% of P's); seed-bootstrap ranges
    43% to 93% (3 seeds) and 57% to 91% (5 seeds), computed during this review; the seed addition and the multi-scale
    reporting came after the standardized null.
17. **K-10 wording:** "keeps more task gain" → "keeps no more legitimate use than".
18. **Nats beside every standardized value:** CE-25 (0.44 → 3.59 nats full score); τ's post hoc 0.80 separated from its
    confirmatory readouts and its tag timing stated (K-5); PC-51 "descriptive intervals exclude zero"; PC-58 "small in
    Gemma"; K-3 rests on one run per stage, and OLMo's base first-token effect is −0.06 (−0.22 to 0.09).
19. **X1 as a re-measurement (K-1, PC-48):** a subset of RQ2's confirmatory sample, high-effect, selected for
    twin-buildability; not an independent replication.
20. **"No cost in chat prompts"** restricted to ALFWorld chat prompts, with the TextWorld chat cost and Llama's narrowing
    stated beside it.
21. **Origin evidence (K-8):** P − S on probability shift and sign-change rate, PC-4's opposite-signed pre-specified
    contrast, PC-5's nulls and CE-13's Word2World null or reversal added; PC-1 marked as having no pre-specified test.
22. **Omitted evidence added to Part 0:** CE-15, CE-37, CE-23, CE-40, CE-27, CE-42 and PC-50 now appear in K-2, K-7,
    K-9 and the new K-12 (rational use of the task line under the model's own beliefs, evidence on both sides).
23. **Limitations:** the cue-only baseline (C5) was then run: cues alone reach AUC 0.97 to 1.00 (new PC-61; K-3, K-4, K-6, X1 and X2 scopes restate "competent" as reading the latest observation); any agent design chosen after seeing exposure is a
    stress test (K-9).
24. **New contradictions 12 to 14** (the "14 of 14" count on `main`, X1's omitted Llama label, the "flip rate" reading).

## Update of 2026-12-09, evening (read this first)

Seven results finished on 2026-12-09 after the first version of this register (3c97a9c) was written: the agent-harm
Stage 3 and Stage 2 readout, X1 (ALFWorld failures against matched success twins), the probes P2–P4 and N′ (the
object-free training task line), X2 (harmonized TextWorld against an ALFWorld stratum), X2-D1 (X2's items as raw
transcripts), the selective-invariance GPU pilot, and a theory note. This update does four things.

1. **Part 0 (new)** states twelve core claims (eleven in the first version; K-12 added after review) at the level of a summary of the project's findings. Each gives the claim in
   plain words, its label and verdict, the evidence (file, commit, numbers with intervals and their scale), the caveats,
   and what would change it. The detailed entries in Parts 1 and 2 stay the authority for every number; Part 0 points
   to them.
2. **Part 2 gains thirteen entries, PC-48 to PC-60**, one per new reading, each with a "What would change it" line.
3. **Six Part 2 entries are marked superseded**, not deleted: PC-37 (agent harm, now PC-57 and PC-58), PC-40 (X1, now
   PC-48 to PC-51), PC-41 (probes, now PC-55), PC-42 (N′, now PC-56), PC-43 (X2, now PC-52 and PC-53) and PC-44 (X2-D1,
   now PC-54). Three entries move from "proposed" to **pending** because their jobs are in flight and nothing has been
   read: PC-13 (A2, training finishing), PC-39 (B grid, last job queued) and PC-45 (X2N, smoke and gate rerun at the
   re-tag after deviation X2N-D1). No value is guessed for them.
4. **Corrections to the first version** are made in place and marked "Corrected 2026-12-09 (evening)": PC-1 said the
   fine-tuned effect exceeds the untrained backbone's "on every scale", which is false for the randomized-goal arm on the
   gap-normalised scale; PC-37's and the status note's agent-harm costing is overtaken by the gate failure. New
   disagreements between notes are added to "Contradictions found (post-course)", items 7 to 11.

**Status changes made today** (old status, then new):

| Entry | Study | Before | After |
|---|---|---|---|
| PC-37 → PC-57, PC-58 | Agent harm (world model inside a planner, no admissible list) | proposed | frozen exploratory; exposure gate G2 failed, no loop ran: harm **not determined** (boundary condition of this deployment); offline Stage 2 descriptive |
| PC-40 → PC-48 to PC-51 | X1 (ALFWorld failures against matched success twins) | proposed | goal effect on failures **positive** on both readouts; discrimination cost **not determined** on average (direction favours successes), with a determined per-model narrowing for Llama-3.1-8B on the full score; secondary comparison "favours successes" |
| PC-41 → PC-55 | Probes P2–P4 (can these checkpoints read transcripts?) | proposed | gate readings: P2 two of three OLMo stage checkpoints readable in one format; P3 both Qwen readable; P4 readable |
| PC-42 → PC-56 | N′ (constant object-free training task line) | proposed | **not determined** on the combined rule; standardized +0.09, nats −1.46 |
| PC-43 → PC-52, PC-53 | X2 (TextWorld against an ALFWorld stratum) | proposed | "shift in both; C2 not determined" (two of four models pass the gate in both item sets) |
| PC-44 → PC-54 | X2-D1 (raw-transcript format) | proposed | descriptive: twins separated well from original failures, poorly from mention-matched failures; sign of the effect differs by model |
| PC-59 (new) | Selective-invariance GPU pilot | (designed) | descriptive pilot: H1 **not testable**; twins exploratory |
| PC-60 (new) | Theory note | (none) | analytic, exploratory, not reviewed |
| PC-13, PC-39, PC-45 | A2, B grid, X2N | proposed | **pending** (jobs in flight; nothing read) |
| PC-1 | A: fine-tuning raises the effect above the backbone | frozen exploratory, "every scale" | same label, wording corrected (not on the gap-normalised scale for the randomized-goal arm) |
| CE-4, CE-5 (K-2) | Breadth across ALFWorld models | "14 of 14 competent models move most failures toward Yes" | 13 of 14: Qwen3-4B's yes/no share is 0.491 (found by review) |
| CE-10 | Failure-specificity in ALFWorld | not established (post hoc, 37 matched successes) | still not established; now also tested on 289 matched twins (PC-49), where no cost was detected |

**On the word "confirmatory" in two new results notes.** `x1_results.md` (3fdd9b7) and `x2_results.md` (6281ff3) each
begin "Confirmatory run of the design frozen at …". Neither design note (`x1_design.md` at the 12-09 tag;
`x2_design.md` at b429f47) labels the study confirmatory, and the shared rule in `README.md` is "Studies are labelled
exploratory unless the note says confirmatory". Both designs do fix a primary family with Holm-adjusted labels before
any score, so they are frozen-tag tests in the sense used for the course-era TextCraft and τ-bench rounds. This
register labels them **frozen exploratory with a pre-specified primary family** until the project owner decides; the
verdicts themselves are unaffected (contradiction 7). *[Update after review: both results notes now use this label
(X1 at 4211d8d, X2 at ff4e461).]*

## Part 0. Core claims (2026-12-09, evening; revised after review the same night; updated 2026-12-12, K-13 and K-14 added)

**Scales.** *Nats* are summed log-probability differences. *Standardized* or d_z is the mean item effect divided by the
SD of item effects; it is unchanged when every item effect shrinks by one factor, so it is never quoted alone.
*Probability shift* is the mean change in the predicted probability of the success reply; on the full and first-token
readouts that probability is relative to the failure reply ("Nothing happens.") only, not to all continuations; on
yes/no it is the probability of "Yes" against "No". *Sign-change rate* (called "flip rate", `flip_rate`, in A's, X1's and X2's metrics
files and in earlier versions of this register) is the share of failures whose score changes sign between the swapped and aligned task, **in either direction**;
where the direction matters the share moving to success is given separately.

**What the intervals cover.** Unless marked, intervals are 95% bootstrap intervals over games (or worlds) for a fixed
set of models. They do not describe variation across models. Where a claim generalizes over models, the between-model
SD is given. A difference between two d_z values computed on different items has different denominators; for twins
against failures the pooled-scale difference D and the nats difference are quoted instead.

**Provenance.** "@hash" is the last commit that touched the file. For metrics files without commit and clean-tree
fields (A's metrics, `Np_metrics.json`, `SI_pilot_report.json`, C's `C_ladder_metrics_D2.json`, and the course-era rq2,
forensic, mech, τ, TextCraft, Option C and xenv metrics), that is the commit that stored the file, not the commit the
analysis ran from. X1's and X2's `metrics.json` record their own commit (73119a2, 3b3bee3) and a clean tree. The
agent-harm readout script was committed together with its output (83c2b4a). Values marked "prose only" have no
machine-readable source the reviews could find.

**Name.** "Goal effect" is the project's historical name. What is manipulated is which object the task line names, so
"task-line object effect" is the more exact name; Part 0 uses "the effect".

Labels: *confirmatory* (filed preregistration or frozen-tag confirmatory), *frozen exploratory*, *post hoc*,
*descriptive*. Verdicts: *supported*, *not supported*, *not determined*, *boundary condition*, *pending*.

### K-1. The effect exists in ALFWorld
**Claim.** When the task line names the object of an action whose failure the agent's history already settles under
the environment's rules, a language model used as a world model raises the relative likelihood of the success reply,
compared with a task line naming another object. **Status.** *[Update 2026-12-12: status unchanged. "Settles" here means the game's history proves the failure, not that the model registered it (corrections log 1; K-13). The coherence caveat is updated below (corrections log 3).]*  Confirmatory, supported (RQ2, filed preregistration) for
Qwen3-8B and Llama-3.1-8B-Instruct. X1 re-measured it on a subset of the RQ2 sample in four chat models (frozen
exploratory). **Evidence.** RQ2 (CE-1, `notes/rq2_results.md` @1b8e687 on `main`): Qwen3-8B 6.12 nats (5.48 to 6.75),
Llama-3.1-8B 1.65 nats (1.51 to 1.78), on 4,666 failures from 125 games; standardized 1.02 (0.91 to 1.14) and 0.85 (0.78
to 0.92) (CE-8). Of Qwen's 6.12 nats, 59% is the success sentence's tail and about half disappears without the empty
think block (3.31 nats, CE-2). X1 (PC-48, `x1_results.md` @3fdd9b7): on the yes/no readout every one of the four models
is positive, mean 1.10 standardized (1.01 to 1.24; between-model SD 0.10), 2.02 nats (1.83 to 2.22), probability
shift 0.12 (0.10 to 0.14), 13.0% of failures moved to "Yes" (13.7% changed sign either way). On the full score the mean
is 0.76 standardized (0.66 to 0.87), 2.32 nats (2.01 to 2.62), but the between-model SD is 0.555, so a t interval over
the four models runs from about −0.13 to 1.64, and OLMo-2-7B-Instruct's own value is 0.09 (0.09 nats), not determined.
**Caveats.** X1's failures were chosen because a working twin could be built for them, not for their effect, but they
are a high-effect subset of RQ2's sample (first-token d_z Qwen3-8B 1.19 against 0.73 on RQ2's other later-step failures,
Llama 0.99 against 0.60), so X1 is a re-measurement, not an independent replication, and its sizes are not comparable to
RQ2's (PC-40). The score is not the model's probability of success. The swapped task is less coherent with the history
than the real one; the counterfactual-task arm (CE-16) leaves the point estimate close (Qwen 6.52 against 6.33 nats, no
interval on the difference) and does not rule this out. The aligned task is also the one the history's policy pursued.
Practical size depends on calibration: Qwen3-8B moves 0.2% of failures from "No" to "Yes", Mistral-7B 37.5% (CE-7).
**What would change it.** A fresh preregistered sample in which the effect is absent; a control in which the swapped task
is as coherent with the history as the aligned one (for example histories from a goal-blind policy) and the effect
disappears.
**Update 2026-12-12.** *Coherence (F1, PC-64).* F1 is a control of the second kind named under "What would change it" (coherence varied, not a goal-blind
policy), run in TextWorld (confirmatory; worlds built with X2's machinery; Qwen3-8B and OLMo-2-1124-7B-Instruct read). Its histories
pursue the action's object, a third object, or the other line's object. The coherence-only account predicted no effect
when the history fits neither line and a reversed effect when it fits the other. Instead the two-model mean
standardized effect is 1.77 (1.67 to 1.91) when the history fits the line naming the action's object, 2.13 (2.02 to
2.27) when it fits neither and 2.27 (2.16 to 2.41) when it fits the other, positive in both models; the pre-specified
reading is "fit_lowers". So in these TextWorld items the effect does not need a history that fits the line, and did not
disappear. F1 tested neither ALFWorld nor agent histories, so for RQ2 and X1 the objection loses force but is not
refuted. *Settled.* F2 (PC-65) found a task-line shift on failures of about the same size as on successes in models that
do not separate the two at all, so a positive effect on failures is not by itself evidence that a model recognized them
as failures (K-13).

### K-2. Breadth across models in ALFWorld: positive mean in every competent model; most failures moved in 13 of 14
**Claim.** Every competent model tested has a positive mean effect on the yes/no readout; in 13 of 14 most failures
move toward "Yes"; the two-candidate effect is positive in 13 of 14. **Status.** Frozen exploratory (one scoring run per
model). The first version's "14 of 14 move most failures" was wrong, and the condition this entry gave for changing it is
met; verdict revised to *supported in direction for mean effects, not for the item share*. **Evidence.** CE-4, CE-5
(`families_results.md` @c5b654d, `families_waveb_results.md` @97dd906): share of failures moved toward "Yes" 0.65 to
0.90 in the 13 models with a majority. Qwen3-4B (`qwen_effect_audit_forensic_metrics.json` on `main`): yes/no share moved
0.491 (0.501 moved the other way), while its mean is 2.27 nats (1.80 to 2.78), standardized 0.27 (0.22 to 0.31), carried by
step 0 (12.04 nats at step 0, 1.06 at later steps). Two-candidate: Qwen3.8-27B −0.02 nats (−0.08 to +0.03). Qwen3 sizes
4B to 32B, two-candidate standardized 0.86 to 1.02 with the think block (7.49 to 2.35 nats) (CE-9). **Caveats.** Few-shot
chat formats; wave B's standardization differs from wave A's; "every competent model" means direction of the mean, not
size. Newer and larger models tend to have smaller standardized yes/no effects (Qwen3.8-27B 0.25, Gemma 4 31B 0.20;
CE-5), and reasoning (thinking mode) lowers Qwen3-8B's standardized effect to 0.25 while its nats do not fall (CE-27):
a decline with newer, larger or reasoning models is possible and untested. Frontier models are untested. **What would
change it.** A competent model, chosen by a rule fixed in advance, with a mean effect at or below zero.

### K-3. The effect depends on prompt format and readout; in raw transcripts its sign depends on lineage
**Claim.** In instruction-tuned models in chat prompts the effect is positive; in raw game transcripts without
instructions it is smaller, and for the OLMo 2 7B lineage negative on the full score, a difference that lies in the
wording of the success reply rather than its first token. **Status.** *[Status updated 2026-12-12: same label. The claim now also covers competence: in X2's prompt the plain-text wrapper removes Qwen3-8B's competence (FM), and on cue-balanced transcript pairs no checkpoint of either lineage is competent, so the transcript sign difference is not interpretable there (T). Learning the transcript format alone produces none of the fine-tuned effect (W2). Corrections log 4.]*  Frozen exploratory (Workstream C under its
post-gate rule C-D2; X1's transcript arm and X2-D1 descriptive by design); boundary condition. **Evidence.** C (PC-16,
PC-19, `C_results.md` @b09b125): OLMo 2 7B full-score effect −0.26 standardized (−0.142 nats) at base to −0.575 (−1.573
nats) at Instruct, 1.347 nats of it in the continuation; the base's first-token effect is −0.061 (−0.221 to 0.092); Tülu 3
DPO and RL above zero (+0.190, +0.255 standardized). X1 transcript arm (PC-51): full-score effect positive for four of five
checkpoints, Llama-3.1-8B base 0.25 (0.09 to 0.41; 0.12 nats), Qwen3-8B-Base 0.68 (0.44 nats), Qwen3-8B 0.71 (0.88 nats),
Llama-3.1-8B-Instruct 1.47 (2.79 nats), and negative for OLMo-2 7B base, −0.30 (−0.16 nats). X2-D1 (PC-54):
OLMo-2-7B-Instruct −0.34 standardized (−0.38 nats) in TextWorld. **Caveats.** The lineage claim rests on one released run
per training stage in two lineages (C). C's frozen gate failed for every checkpoint. Competence depends on the
population, and on these twin items it measures reading of the latest observation (a cue-only rule reaches 0.98 to
1.00; PC-61): X2-D1's models separate twins from original failures well (neutral-line AUC 0.94 to 0.98 in TextWorld, 0.89
to 0.98 in ALFWorld), but twins from mention-matched failures poorly (0.69 to 0.81 and 0.47 to 0.67). **What would change
it.** A transcript-format test with several runs per stage, or more lineages, in which the sign agrees.
**Update 2026-12-12.** *FM (PC-69, confirmatory, X2's TextWorld items).* The claim set is empty: no model passed the
competence gate in all four screening formats, so the three pre-registered format effects are undefined, not zero.
The cause is the plain-text wrapper: Qwen3-8B's neutral-line AUC falls from 0.87 (X2's chat cell) to 0.50 and 0.46,
OLMo-2's to 0.63 in the plain-text cell with chrome. Within the chat template (exploratory, Qwen only), the chrome
changes the standardized effect by +0.03 (−0.03 to +0.08), "no material effect", while its nats rise by +2.1 (1.5 to
2.8); the effect of placing the task line last depends on the examples, −0.24 (−0.42 to −0.08) with X2's three examples
and +0.53 (0.35 to 0.74) without (difference −0.77, −1.06 to −0.53). Without its empty think block Qwen puts almost no
probability on "Yes" or "No", so that comparison is uninterpretable. *T (PC-68, confirmatory per lineage).* In raw
transcripts no checkpoint of OLMo-2-7B, Llama-3.1-8B to Tülu 3, or OLMo-2-1B passes the cue-balanced competence gate,
so every distortion stage change is "not interpretable"; competence (AUC on delayed pairs) is "lower" at SFT → DPO in
both primary lineages and "the same" at DPO → final, while in the chat format the same step raises discrimination
(exploratory). The transcript shift signs match C (OLMo negative, Llama lineage positive) but successes move about as
much and the checkpoints do not discriminate the pairs, so neither size nor sign is interpreted. *W2 (PC-77,
confirmatory).* A format-only control that learns the transcript format and wording without being told which outcome
occurred shows none of the fine-tuned effect: share −0.00 (−0.03 to 0.02).

### K-4. In ALFWorld chat prompts no discrimination cost is detected on average; one model shows a determined narrowing
**Claim.** Whether the effect raises predicted success more for failing actions than for matched working ones (C2) is
not established in ALFWorld. In chat prompts the mean over models points away from a cost, but the models disagree:
for Llama-3.1-8B the failures move more, a determined pre-specified narrowing of the twin-minus-failure margin. **Status.** *[Update 2026-12-12: status unchanged (C2 not determined). X1's C2 and margin readings, including Llama-3.1-8B's determined narrowing, are discrimination of twins whose last observation shows the outcome; they say nothing about discrimination without that cue (corrections log 2).]* 
Frozen exploratory; primary C2 **not determined** on both readouts (X1); post hoc on 37 matched successes (CE-10, prose
only). **Evidence.** X1 (PC-49): AUC change of twins against failures from swapped to aligned, over the models below the
AUC ceiling, +0.028 (0.014 to 0.042) on the full score and +0.018 (0.004 to 0.031) on yes/no; Holm-adjusted p for
"favours successes" 0.105 and 0.0495 against one-sided 0.025, so not reached. The full-score pooled-scale difference D
(failure shift minus twin shift, positive meaning failures move more) averages −0.15 (−0.29 to −0.02) over Llama +0.70
(0.50 to 0.91), Mistral −0.43 and OLMo −0.73. Llama's per-model secondary label is "margin narrows": −0.54 standardized
(−0.70 to −0.39), failures moving 1.18 nats (0.81 to 1.55) more than twins, AUC change +0.014 (−0.002 to 0.032). The
three-model mean of the nats difference is −0.02 (−0.23 to +0.18): not distinguishable from zero, with models of
opposite sign. On yes/no both below-ceiling models (Llama, OLMo) have twins moving more (D −0.62, −0.51). CE-10: 37
matched successes, Qwen 10.3 nats, Llama 1.5. **Caveats.** Qwen (both readouts) and Mistral (yes/no) are at the AUC
ceiling and cannot show a cost. The twin's history is longer and ends at the receptacle. A cue-only rule (history length,
steps since and count of the object's mentions) separates twins from failures at AUC 0.977 (PC-61, post hoc), because the
twin's last observation is the success evidence; X1's C2 therefore cannot separate a goal-dependent discrimination change
from a change in how that cue is read. In X1's raw-transcript arm, descriptive intervals for
Llama-3.1-8B-Instruct (−0.084, −0.107 to −0.059) and Qwen3-8B (−0.030, −0.044 to −0.016) exclude zero, with no
multiplicity control (PC-51). A cost was also labelled in TextWorld chat prompts (K-6). **What would change it.** A
determined C2 label on new items in which the cue and the outcome come apart (failures whose last observation names the
object elsewhere; twins whose success evidence lies further back), with more models below the ceiling.
**Update 2026-12-12.** F2 (PC-65, confirmatory, TextWorld with X2's engine and prompt) built the kind of items named
under "What would change it": pairs in which the deciding step lies 4 to 10 steps back and 25 surface heuristics give an
AUC of exactly 0.500. No model passed the competence gate (neutral-line AUC 0.49 to 0.54), so C1, C2 and the margin were
not read ("no competent model"). T (PC-68) found the same for transcript checkpoints on cue-balanced pairs. So C2 without
a cue cannot yet be read in these models and formats; F2 did not test ALFWorld, where the limit on X1 rests on C5
(PC-61).

### K-5. Generality beyond ALFWorld: the shift on failures recurs, with model- and environment-specific boundaries
**Claim.** The positive shift on settled failures (C1) appears in τ-bench retail and in TextWorld, and in TextCraft for
Qwen3-8B only; in a harmonized test both competent models are positive in TextWorld and in a matched ALFWorld stratum.
**Status.** *[Update 2026-12-12: status unchanged. X2's competence gate (and X2N's) shows that Qwen3-8B and OLMo-2 read the outcome when the last observation shows it, not state tracking (F2); OLMo's X2 competence holds for the positive wording of the question only (F3). C1 is not qualified (corrections log 2).]*  Mixed. τ-bench: Qwen3-8B "replicates" and Llama-3.2-3B supported under frozen-tag designs (the main τ tag was
created after scoring, before analysis; CE-34), Llama-3.1-8B not supported (size); TextCraft round 1 Qwen3-8B supported,
two-model replication not; round 3's penalty not replicated; X2 frozen exploratory, "shift in both". Boundary condition
throughout. **Evidence.** CE-30, CE-34, CE-35 (confirmatory readouts): τ-bench first token Qwen3-8B +3.98 nats (3.61 to
4.35), Llama-3.2-3B +0.99 nats (0.90 to 1.08), Llama-3.1-8B +0.47; TextCraft r1 Qwen3-8B +0.94 nats (+0.63 to +1.24),
standardized 0.20, Llama-3.1-8B −0.19 nats. PC-32 (post hoc harmonized re-analysis): τ-bench standardized Qwen3-8B 0.80
(0.73 to 0.87), Llama-3.2-3B 0.86. X2 (PC-52, yes/no, mention-matched failures): Qwen3-8B 1.30 (1.18 to 1.44; 13.5 nats)
in TextWorld and 0.95 (0.76 to 1.18; 11.4 nats) in ALFWorld; OLMo-2-7B-Instruct 1.20 (1.06 to 1.37; 0.30 nats) and 1.57
(1.33 to 1.89; 0.98 nats). Two-model means 1.25 and 1.26 (between-model SD 0.07 and 0.44), probability shift 0.18 and
0.25, sign-change rate 0.19 and 0.33. **Caveats.** The two-model means being close is a coincidence of averaging: per
model the item sets differ in opposite directions, and equality was not tested. ALFWorld is built on the TextWorld
engine, so this is generality across two world generators of one engine family under one policy class. Two of four
models passed the gate in both X2 item sets, and on these twin items the gate measures reading of the latest observation
(PC-61). τ-bench breaks the theory note's task-independence assumption (the
backend's permitted replies depend on the request; theory counterexample 3), so task dependence there is partly
correct. **What would change it.** X3/X4 (τ-bench harmonized, BabyAI as text; designed, deferred) under the frozen
cross-environment rules.
**Update 2026-12-12.** In F2's TextWorld pairs Qwen3-8B and OLMo-2 pass the gate when the evidence comes last
(revealed pairs, AUC 0.96 and 0.95) and fail when it does not (0.543 and 0.511). F3 found OLMo's success AUC in
TextWorld 0.76 with the positive wording and 0.44 with the reversed one. No new environment was added: the synthetic
transition-system pilot failed its competence gate (PC-82) and X3/X4 scored no item (PC-46).

### K-6. Failure-specificity is established in no environment
**Claim.** Whether the effect costs discrimination is not determined anywhere; the direction differs by item set,
format and model. **Status.** *[Update 2026-12-12: status unchanged (established in no environment). X2's TextWorld "discrimination cost" stands as measured, for twins whose last observation shows the outcome (corrections log 2).]*  Not determined (frozen exploratory and post hoc). **Evidence.** PC-33 (matched
re-analysis, `xenv_reanalysis_results.md` @2fb71d4, first token, per role, competent models): TextCraft changes run from
−0.014 (Qwen3-8B r1, ingredient role) to +0.034 (Gemma-2-9B r2, goal role; Llama-3.1-8B r2 +0.032); τ-bench within-order
Qwen3-8B +0.019 (0.004 to 0.034), Llama-3.1-8B on determined orders −0.004 (−0.019 to 0.010). PC-53 (X2, yes/no):
TextWorld −0.039 (−0.056 to −0.023), labelled a cost in both models; ALFWorld stratum two-model mean +0.055 (0.011 to
0.100), which is OLMo +0.135 (labelled "favours successes") against Qwen −0.024 (−0.083 to 0.038), whose D +0.31 (0.10 to
0.54) and margin −0.27 (−0.49 to −0.09) point toward a cost (per-model label not determined); cross-environment "C2 not
determined". K-4 for ALFWorld. **Caveats.** By X2's design a difference between item sets cannot be attributed to the
environment. In X1 and X2 the twin's last observation is the success evidence, so a cue-only rule separates the pairs
(AUC 0.98 to 1.00; PC-61) and C2 there cannot separate goal-dependent discrimination from cue reading. Scale dependence: in X2's ALFWorld stratum failures move more in nats (6.18 against 4.55; +1.63, 0.39 to
2.80) while the two-model AUC change is positive. **What would change it.** A cost, or its absence, determined in two
engine families under one frozen estimand.
**Update 2026-12-12.** New readings, none of them a determined C2 on cue-free items: F2's revealed pairs
(exploratory, confounded with a cue) give a yes/no summary "no cost at this resolution" that averages Qwen's D +0.42 and
OLMo's −0.52 and should not be quoted alone, and on the full score, for Qwen alone, "discrimination cost" (AUC change
−0.10, −0.12 to −0.08). FM's blocked-move pairs (exploratory; other wording cues separate them perfectly): for Qwen the
aligned line lowers AUC by about 0.08 to 0.11 in three chat cells and is not determined in two. T: in transcripts, and
for Tülu in chat, the aligned line moves real successes about as much as settled failures (Tülu chat success shifts +0.77
and +0.72); Tülu's DPO → RL discrimination change is not determined (−0.057, −0.122 to +0.008). W2 (exploratory): in
the natural arm real successes move 1.0 to 1.8 nats against 7.0 to 8.5 on failures, but successes sit near their
ceiling, so this is not a test.

### K-7. Mechanism: not explained by missing facts alone; no single content account; no mechanism identified
**Claim.** Telling the model the deciding facts removes little of the effect, most of it survives a forced correct
statement of the deciding fact, it follows the object's meaning rather than only its name, and no proposed content
account fits alone. Several observations are also consistent with the model treating the task line as evidence about
hidden state (K-12). **Status.** *[Status updated 2026-12-12: X2N's confirmatory reading is "not separated": lexical priming, semantic association and verb-frame or failed-negation accounts are each contradicted in TextWorld, goal-dependent distortion is untested. W3 (pre-specified primary family; an exploratory study) reads, for Qwen3-8B, "stating the deciding value removes the goal effect" and, for OLMo-2, "a residual effect remains; its share depends on the scale". No mechanism identified.]*  Frozen exploratory; not determined. **Evidence.** CE-14: object-free task descriptions
keep 61% (54% to 68%) of Qwen's and 92% (83% to 103%) of Llama's nats. CE-18: stating the deciding facts removes 25% (21%
to 29%) of Qwen's and 2% (−3% to 8%) of Llama's nats; stating the environment's rules increases the effect (Qwen 10.06,
Llama 2.10 nats). CE-19: for Qwen, "Ignore the {obj}." reproduces the effect (ratio 1.03 two-candidate, 1.15 yes/no; point
estimates, no interval in the register), while a user's stated hope gives a ratio of 0.07, so it is not a response to
what the user wants. CE-15: once both objects are named, the goal-role part is negative for Qwen (−0.99 nats, −1.42 to
−0.55) and about a third for Llama (0.59). PC-25: Qwen3-8B plain text keeps an application share of 0.912 (0.829 to 1.010)
after a forced correct fact; the retrieval shift 0.218 nats (0.148 to 0.289) straddles its boundary, so the account is
undecided (PC-26). CE-29: localization partial, no mechanism. **Caveats.** The fact in E was forced, not stated by the
model; mediated shares have almost no power in Qwen's regime (PC-28); Llama fails E's gates (PC-30). The bare-mention
control still presupposes that the object exists. Behavioural interventions license no claim about representations.
**What would change it.** X2N's confirmatory contrasts (pending); a belief-consistency test (K-12).
**Update 2026-12-12.** *X2N (PC-62).* Pooled fractions of the goal effect (essentially Qwen's): goal role at equal words
D(a) +0.42 (0.36 to 0.48), positive; naming X rather than W in an undesirable goal U(a) +0.34 (0.27 to 0.40), "at least
about zero"; negated against non-negated Ng(a) −0.31 (−0.38 to −0.23), "at most about zero". *W3 (PC-63).* With the
location condition stated as a yes/no fact, Qwen keeps 0.14 (0.12 to 0.17) of its nats against the same block without
it ("removed"); the remaining nat moves a placebo question as much (ratio 0.99, 0.88 to 1.12). Listing the full state,
or the rooms, removes much less. The note reads this as a failure between retrieval and application: Qwen does not
derive the location relation from facts it has. *W2 (PC-78, exploratory).* In fine-tuned 1B models, naming the object as
a goal moves the prediction more than a mere mention ("There is a mug in this house."): natural arm 3.18 nats (2.63 to
3.74). All three studies are in TextWorld or ALFWorld-format training; X2N and W3 share X2's environment, prompt and
models.

### K-8. Origin: present before post-training in one lineage; raised by trajectory fine-tuning; task-line randomization reduces it on probability scales
**Claim.** Qwen3-8B's base model already shows the effect and post-training raises it; fine-tuning a Llama-3.1-8B base
world model on agent trajectories raises it in every arm; randomizing the training task line reduces it on the
probability and sign-change scales, while on the standardized scale no difference was detected; whether a privileged
trajectory policy raises it more than a same-information one is not determined. **Status.** *[Sixth update 2026-12-13: status unchanged. W2s2 (PC-110; post hoc, primary reading confirmatory only in a narrow sense) repeats W2s in a world where every object and receptacle name is a meaningless code: the no-task-line arm's goal effect on the 414 take failures is "present" (1.03 nats above the coded backbone, 0.70 to 1.37), so an effect of about this size can be learned when the names carry no name-specific pretrained meaning (a few English token fragments survive in the codes, assigned at random); the fraction the take–listing contingency carries is "not determined" (0.56, 0.33 to 1.00; row R5), and the coded-minus-natural kept fraction is "not determined" (0.07, −0.24 to 0.39). A learned shortcut and a pretrained link are still not separated. Corrections log 34.]* *[Third update 2026-12-12 (17:30): status unchanged. W2s and its follow-up (post hoc) find that, on the 414 take failures decided by position, about half of the no-task-line arm's effect in nats (r 0.49) depends on a take–listing contingency in the training transcripts; over all 1,500 failures the arm keeps 0.89 (0.75 to 1.03). Corrections log 24.]* *[Status updated 2026-12-12: A2 is no longer pending (PC-70, frozen reading "mixed"); W2 (PC-77) gives three confirmatory readings; W7 (PC-76) contradicts the theory note's quantitative account for A's same-information arm; B's house-world results are in K-14. Corrections log 6.]*  Frozen exploratory
(post-training, A, N′, C); post hoc (A's multi-scale co-report and the added seeds, both made after the standardized
null had been read); pending (A2, B). **Evidence.** CE-25: Qwen3-8B-Base full score 0.44 nats (0.35 to 0.54), standardized
0.67 (0.52 to 0.85), against 3.59 nats (3.17 to 4.01), 1.32, after post-training. PC-1: fine-tuned arms 0.95 to 1.25
standardized against the backbone's 0.35 (0.115 nats); A has no pre-specified arm-against-backbone test. PC-7, frozen 3
randomized-goal seeds: probability shift 0.017 against same-information 0.055 and privileged 0.109, about 70% of S's and
85% of P's removed (seed bootstrap 43% to 93% and 67% to 96%; it undercovers at 3 to 5 seeds); with two post hoc seeds
(D-A12) 0.012, 78% (57% to 91%) and 89%. Standardized R − S +0.08 (−0.22 to +0.37, 5 seeds; frozen 3 seeds −0.45 to
+0.57), not determined. PC-2, PC-3: privileged minus same-information −0.040 standardized (−0.332 to 0.253), +0.054
probability shift (−0.013 to 0.120), +0.051 sign-change rate (−0.010 to 0.112), all not determined; +1.33 nats (0.19 to
2.46). PC-4: the pre-specified supported-cell contrast is −0.402 (−0.811 to 0.007), opposite to the privileged-information
prediction. PC-5: every dose and provenance-tag contrast not determined; H2 non-inferiority not met. PC-56: N′ minus
privileged +0.09 standardized (−0.22 to +0.39), −1.46 nats (−3.00 to +0.08), not determined. CE-13: Word2World world
models fine-tuned with the full state show no effect (Qwen −0.03, −0.21 to 0.15) or a reversed one (Llama −0.28, −0.42 to
−0.15). PC-60 (theory): on determined outcomes, selection by the trajectory policy cannot by itself create task
dependence; a learner-side ingredient, or a wrong dynamics belief, is needed. **Caveats.** One backbone in A; the Llama
base is not interpretable in plain text; OLMo's transcript effect is negative (K-3). **What would change it.** A2 and B
(pending); a Llama-lineage base comparison in a readable format.
**Update 2026-12-12.** *A2 (PC-70; OLMo-2-7B base, A's trajectories, three seeds).* Every arm is materially above the
untrained backbone, including the randomized-goal arm (D_R 0.562, 0.365 to 0.758), but the randomized-goal arm rises
less than the same-information arm, D_R − D_S −0.496 (−0.773 to −0.218), "smaller", so the frozen joint reading is
"mixed". On the co-reported scales it keeps about 0.16 of S's probability shift (R − S −0.205, −0.283 to −0.128) and
0.57 of S's standardized arm mean. In this backbone randomization lowers the effect on the standardized scale too,
unlike A (Llama), where R − S was not determined. P − S is not determined on every scale (d_z −0.027, −0.394 to 0.341).
*W2 (PC-77; OLMo-2-1B base, A's privileged trajectories, six seeds).* Shares of the natural arm's effect: format-only
control −0.00 (−0.03 to 0.02), "below a quarter, zero not excluded"; no task line 0.31 (0.19 to 0.41), "present, size not
determined"; coded task lines 0.03 (0.01 to 0.04), "small but present". The no-line part is not attributable to a
pretrained association: a learned "an already-named object's action works" cue is an equal candidate. *W7 (PC-76).* The
coarse-reader account predicts 9.78 nats for A's same-information arm from its training counts; the models show 1.94
(T1, contradicted); it also does not predict the order of A's arms. *W6 and the house world:* K-14.
**Third update 2026-12-12 (17:30).** *W2s (PC-94, post hoc, one pre-specified reading).* Retraining W2's no-task-line
arm on transcripts in which "this object's type was listed earlier" no longer predicts that a take works leaves 0.49
(0.32 to 0.66) of the arm's effect on take failures decided by position, in nats, "reduced by at least a third, size not
determined"; on non-take failures, whose contingency was left intact, 1.18 (0.76 to 1.88), "kept". On the standardized,
probability and decision scales the ratio is 0.84, 0.82 and 1.00 (the last two near their floor on these items), so
"about half" holds on the log-odds scales only; over all 1,500 failures the arm keeps 0.89 (0.75 to 1.03). *W2s follow-up
(PC-95, post hoc, exploratory).* On take items most of the sham-trained effect is plain mention of the object (0.75 of
0.91 nats), which the contingency carries (the broken version keeps 0.18 of it); a goal-specific remainder (0.30 nats)
survives, and the loss is not explained by lower decisiveness (0.53 at matched decisiveness). The design limit stands:
a learned shortcut cannot be told from a pretrained link that the broken data override, although the untrained
backbone's mention effect on these items is 0.00.

### K-9. Agent consequences: no decision effect detected with natural candidates, and none could be tested at adequate power
**Claim.** A task-aware verifier can be pushed into choosing failing actions on constructed menus, but in the agents
built here the states the effect needs were rare, and no decision or success effect was detected or could be tested at
adequate power. **Status.** *[Sixth update 2026-12-13: DR3p (PC-109) puts DR3's Qwen3-1.7B-Base coupling arms into W8c's value-of-information planner in the house world (W8c's paired configuration, where deferral is costless): the strongly informed arm's task line causes premature commitment (+0.379 of the episodes where looking first is optimal, beyond the uncoupled arm's) and regret against the optimal planner (+2.50 points of line cost), attributable; a deferral by the strongly anti-informed arm is not shown (not determined), and its line cost shows no difference from the uncoupled arm's within ±1.0 point. The size of the informed effect is fragile (92% of rp1's with-line first decisions within 0.25 nat of switching). ALFWorld harm still not determined. Corrections log 34.]* *[Fifth update 2026-12-13: W8d (PC-103) puts retrained OLMo 2 7B models into the house threshold planner: P − PR line cost +4.5 (+4.0 to +5.1), "difference (positive); attributable"; P's line cost 1B minus 7B +0.8, "no difference" (seeds disagree in sign); the regret contrast +2.0 contradicts its prediction. W8e (PC-104): in a counterfactual planner exact except on settled-failing takes, the line's effect on settled predictions costs less with the 7B checkpoint (T1 +2.9; 4.9 against 2.0 points), while in the planner as deployed the settled route carries under 1 point with either checkpoint (95% upper limits 0.67 and 0.22). Neither reading is about model size. ALFWorld harm still not determined. Corrections log 31.]* *[Fourth update 2026-12-12 (18:00): W8c (PC-106) adds a house-planner result on B2's seeds: threshold-planner P − PR line cost +7.0 on 11 seeds (median +5.8; seed 12 an outlier at +21.7), "attributable" (matched on actions, not on outcome frequencies); value-of-information planner +7.2, "not attributable"; harm mainly through taking before looking. ALFWorld harm still not determined. Corrections log 28.]* *[Third update 2026-12-12 (17:30): unchanged. No new planning result: W8c was running at the snapshot (status only, PC-106; its results, committed at 17:37, are not entered); W8d (frozen, awaiting approval, PC-103) and W8e (scoping, PC-104) are designs.]* *[Second update 2026-12-12 (08:10): ALFWorld harm still not determined. The house-planner cost is now read by W8b (post hoc) as "difference (worse), attributable to P's training" against the same-information models, a combined contrast of the players' information and actions. An off-the-shelf Qwen3-8B with the house rules stated shows "no difference" (W8LM, exploratory, one model); without the rules it is not competent and the question is not answered (W8LMb). Corrections log 12.]* *[Status updated 2026-12-12: ALFWorld harm still not determined (unchanged). New, in the synthetic house: with engineered exposure, asking privileged-data world models with the task line costs a threshold planner 5.6 points of expected success (W8 T3, "difference"), not attributed to privileged training; W8b, which would test that, has no result. Corrections log 5.]*  Stage 1a confirmatory supported (Qwen3-8B gate; Llama-3.1-8B no reliable change); RQ3
confirmatory not supported; Stage 1b, Option C, D and agent harm frozen exploratory; harm **not determined**; boundary
conditions. **Evidence.** CE-42 (descriptive): Qwen3-8B as a natural world model inside a loop already calls 68.0% to
84.3% of true failures successes. CE-38: Stage 1a +19.5 points of failing choices (17.2 to 22.3) for Qwen3-8B on fixed
menus with artificial exposure (failing goal-object actions at step 0), +1.1 (−0.1 to 2.6) for Llama. CE-40 (post hoc):
under forced ranking on encounter states Llama +23.6 points (6.3 to 38.5), Mistral +11.8. CE-37: RQ3, the only
preregistered agent test, not supported (interaction +0.94 steps, −0.20 to 2.14) in a design that could not test the
question well. CE-39, CE-43: the with-list agent's candidates contain a settled goal-object failure at 4.3% of states
(2.2 to 6.8), never at step 0 (CE-43 prose only); no reliable difference. CE-41: Option C −1.2 points of success (−3.0 to
0.0). PC-23, PC-24: exposure 3.7% to 4.5% without the list. PC-57: agent-harm G2 failed (41.0% and 39.3% of games, need
50%); the no-list agent succeeds in 0 of 134 and 1 of 140 episodes; even with G2 passed the loop could not have bounded a
null (probability 0.000 of reaching "no difference" at 67 to 274 games) and its minimum detectable difference, about 2.0
(134 games) and 1.4 (274) decision errors per episode, exceeds the expected 0.2 to 1.2; SayCan's rule was inactive under
the frozen 2% rule (0% to 1.3% of states differ). PC-58: offline acceptance of failing takes rises by about 10 points in
two models (Qwen +11.4, 6.9 to 16.5; Llama +9.9, 6.6 to 14.2) and is small in Gemma-2-9B (+1.5, 0.1 to 2.9); for Qwen
working takes rise too and no AUC change is detected, so its shift is mostly uniform and a threshold would remove it.
**Caveats.** Offline acceptances are fixed-string likelihood shifts; no harm is claimed from them. Any new agent design
chosen after seeing these exposures is a stress test. **What would change it.** A loop with a functional agent and a
planner the world model can influence, in a deployment class fixed by rule in advance.
**Update 2026-12-12.** *W8 (PC-81; pre-specified primary tests on models whose probe scores were known, so not blind).*
B's 1B world models drove a threshold planner in the house world, after a random prefix that creates settled failures in
89% to 90% of episodes (engineered exposure, not a natural rate). T3, the cost of asking the privileged-data models with
the task line rather than without: +5.6 points (+3.9 to +7.2), "difference", through committing too soon (first-step
takes 74% to 78% of episodes with the line, 8% to 11% without), not through retrying known failures. T1, privileged
against replayed: +2.1 (−12.9 to +17.0), not determined, and its control failed its check (replayed seed 0 cost 11.9
points). T2: the privileged models make fewer settled-failing takes than the soft-target models, −0.65 per episode
(−0.92 to −0.38), the opposite of the expected direction. W8's go/no-go step 2 (exposure in ALFWorld) is "not met",
so a closed-loop ALFWorld agent study stays not justified by W8's own rule.
**Second update 2026-12-12 (08:10).** *W8b (PC-85, post hoc; frozen before any W8b episode).* On 1,000 fresh episodes
per training seed, the privileged-data models' line cost replicated (+5.5 points, +4.8 to +6.1), and the primary
contrast, P's line cost minus S's, is +5.3 points (+4.4 to +6.3; p = 0.002; every seed positive), read as "difference
(worse), attributable to P's training": S was competent without the line, P's cost replicated, and P and S were within
the 2-point margin without the line (+1.0, 90% +0.5 to +1.5). S's own line cost is +0.1 (−0.5 to +0.7). The note says
this covers the players' information and actions together, not the information alone. *W8LM (PC-86, exploratory).*
Only Qwen3-8B of four off-the-shelf models passed the competence gate with the rules stated; its line cost is +0.1 points
(−0.4 to +0.5; 90% −0.3 to +0.4), "no difference". On probes the line raises its log-odds by 1.73 nats on live takes; on
the planner's calibrated scale that shift is 0.60, of which 0.46 is what the stated rules justify, and the remaining
excess crosses none of the planner's decision points (no settled probe's decision crosses 0.5; on live probes 34
decisions move toward "Yes" and 1 toward "No"). W8's step 4 (two competent models
each costing at least 3 points) is not met. *W8LMb (PC-87, post hoc).* Without the stated rules Qwen3-8B is "not
competent" (settled-failure AUC 0.742 against 0.75), so whether the rules protected its planner is not answered.
**Third update 2026-12-12 (17:30).** No planning result was added. *W8c (PC-106)*, a value-of-information planner on
B2's twelve seeds and DR's scratch-platform models, ran under deviation W8c-D1; at the snapshot it had no results note,
and its results commit (17:37) is not entered here.
*W8d (PC-103, frozen, awaiting approval)* would retrain twelve OLMo 2 7B adapters and test the threshold planner's line
cost at 7B; its own summary says it cannot answer whether the 7B models' smaller settled-retry distortion reduces
planning harm, because in this planner the harm runs through committing too soon on uncertain boxes, where the 7B
models are about as distorted as the 1B ones on probes. *W8e (PC-104, scoping)* would measure the settled route
directly. ALFWorld harm stays "not determined".

### K-10. Remedy by training: not testable in the pilot
**Claim.** Whether training can remove task dependence where the history settles the outcome while keeping it where it
does not was not testable with the pilot's natural arm. **Status.** *[Third update 2026-12-12 (17:30): still untested. SIcal (post hoc; verdict confirmatory for the platform question) certifies no recipe: "not certified" (PC-100), so the post-ICE intervention milestone cannot start as written. Corrections log 22.]* *[Second update 2026-12-12 (08:10): still untested. SI2c's single pre-specified test is "not testable here": SI2's skill gate failed at all three support levels (PC-89). Corrections log 15.]* *[Update 2026-12-12: still no test of H1. The successor SI2 stopped at its stage-1 competence gate (one seed 0.898 against 0.90), so its two interventions were never trained (PC-83).]*  Descriptive pilot; H1 not testable. **Evidence.**
PC-59 (`SI_pilot_runs.md` @31901a9; `SI_pilot_report.json`). Dependence is a total-variation distance between predicted
outcome distributions (probability scale, 0 to 1), not nats. The natural arm's dependence on the well-supported settled
family is 0.0068 against an existence threshold of 0.03; on the thinly supported twins 0.193. In nats the natural arm's
effect on the settled family is +0.36, +0.27 and −0.25 by seed (standardized 0.81, 0.46, −0.49): inconsistent in sign,
not near zero. On the twins (90% t intervals over 3 seeds, unlike the 95% elsewhere): selective minus natural −0.118 TV
(−0.257 to 0.020); selective minus duplication −0.090 (−0.113 to −0.068); full-dose non-selective minus natural −0.156
(−0.248 to −0.065). In the note's words, the selective arm keeps no more legitimate use than a non-selective arm of the
same dependence. **Caveats.** 1B model in a synthetic house; three seeds; learning rate at the grid edge. **What would
change it.** A redesign giving the lock family training support, then the confirmatory stage.
**Update 2026-12-12.** *SI2 (PC-83, descriptive).* With training support for the explicit-check family, the natural arm
shows dependence 0.007 (one-sided upper bound below 0.03) with twins read perfectly (AUC 1.000), and on held-out twins
that no training sequence supported 0.19 with the history read backwards (twin AUC 0.115, 0.000, 0.004). The note itself
says this is not the pre-specified reading and not a controlled comparison with the pilot. *B (PC-72, descriptive):* soft
interventional targets (Q) bring the excess to −0.08 and −0.22 nats and the settled effect near zero while keeping 0.34
(0.23 to 0.44) of 0.48 nats of legitimate use; goal randomization removes all goal dependence including legitimate use;
counterfactual copies do not remove the settled effect. The B addendum (PC-73) qualifies Q: it hardly reads retries, so
its small settled effect is not evidence that it handles settled outcomes. B2's test of Q's legitimate use against the
replayed arm is not determined (−0.05, −0.20 to +0.10).
**Second update 2026-12-12 (08:10).** *SI2c (PC-89, post hoc).* Descriptively (gate failed, no reading), dependence on
the supported twins is 0.171 (90% interval 0.034 to 0.308) at thin support, 0.030 at intermediate and 0.007 at full support, while on
held-out twins it stays at 0.272, 0.285 and 0.262, read backwards at every level (twin AUC 0.008 to 0.056). Across SI2 and
SI2c, 4 of 12 natural-arm seeds scored below the 0.90 competence threshold. A level changes the whole logging mixture,
not only the targeted support.
**Third update 2026-12-12 (17:30).** *SIcal (PC-100).* On fresh seeds 41 to 46, twice the training (40,000 episodes,
1,250 steps) is "not certified": seeds 41 and 45 fail SI2's rule outright (AUC 0.572 and 0.573, KL ratio 0.801 and
0.803, barely better than a history-blind predictor), while the other four score 0.934 to 0.970; the 90% prediction
bound for a new seed's AUC is 0.349 against the 0.90 required. SI2's own recipe fell short on 2 of 4 fresh seeds (0.843,
0.868), and a doubled learning rate failed all three seeds (mean AUC 0.494). No dependence on the task line was
computed. *W6c (PC-96, post hoc, from scratch)* is not a remedy test: teaching failed retries with the object named
inside the privileged player's episodes cut the settled shift by about two thirds, but the shift persists ("difference")
and the study's checks failed.

### K-11. Scale dependence is a finding in its own right
**Claim.** Several conclusions differ between the standardized scale and the nats or probability scales. **Status.**
Post hoc (audit corrections) and frozen co-primary rules (N′-D1). **Evidence.** PC-7 (randomizing the task line: no
standardized difference detected, about 70% to 78% removed on probability shift), PC-11 (learning-curve patterns
scale-dependent), PC-56 (N′: standardized +0.09, nats −1.46), PC-49 (twins against failures: the three-model nats
difference not distinguishable from zero while models differ in sign), PC-52 (X2: two-model means of d_z close while
per-model values and probability shifts differ), PC-53 (X2's ALFWorld stratum: failures move more in nats while AUC
favours successes), PC-59 (SI: small TV distance, nats inconsistent across seeds), CE-8 (Qwen's nats 3.7 times Llama's,
standardized 1.2 times). **What would change it.** Nothing; it is a reporting rule.
**Update 2026-12-12.** Further cases: A2 (PC-70), where the randomized-goal arm keeps 0.57 of the same-information
arm's standardized mean but about 0.16 of its probability shift; W6 (PC-80), where the privileged models learn about
three quarters of the exact excess in nats but match it in probability on average at LR1 (0.336 against 0.340); FM
(PC-69), where chrome raises Qwen's raw scales (+2.1 nats) while its standardized effect shows "no material effect"
(+0.03), and the task line's position raises the raw scales (+2.4 nats) while its standardized effect is "not
determined" (−0.11, −0.27 to +0.04); W2 (PC-78), where the natural arm's standardized effect is 1.22 at step 4 while its effect is 0.23 nats; W3
(PC-63), where Qwen's probability shift and flips reach zero partly by saturation (neutral log-odds −24.5 against −13.5),
so the nats share is the stronger evidence.
**Third update 2026-12-12 (17:30).** *B7Bt (PC-92).* The settled-retry contrast reproduces at 7B in nats (+2.30, $d_z$
+8.27) but on the probability scale P's retry shift is +0.054 and +0.083 against +0.26 and +0.35 at 1B, and decisions
move on 3% and 6% of retry probes against 29% and 37%. *FAM (PC-93).* Qwen's retry effect is 0.44 of OLMo-1B's in nats,
while its probability shift (+0.03, +0.08) and decision changes (2%, 6%) are a far smaller share of OLMo's. *W2s
(PC-94).* The broken-over-sham ratio is 0.49 in nats, 0.84 on the standardized scale, 0.82 in probability and 1.00 in net
decisions (the last two near their floor on these items). *XA (PC-101, exploratory).* It sets out which relations are
algebra: for a fixed log-odds goal effect, the probability shift shrinks as the baseline falls, a flip needs a baseline
at or below zero, and the dissociated share falls as registration strengthens. A model that reads the failure more
strongly must therefore show smaller probability and decision effects even with an unchanged log-odds effect, so those
reductions are not by themselves evidence about mechanism.

### K-12. Rational use of the task line under the model's own beliefs: evidence on both sides
**Claim.** Part of the effect may be the model treating the task line as evidence about hidden state or about the
environment's dynamics, which would be correct under its own beliefs; the evidence is mixed. **Status.** *[Update 2026-12-12: status unchanged (not determined). The belief-consistency test named below was run as F3 and was not assessable (competence); its post hoc successor F3b made it readable for chat Qwen only, where the pre-specified reading is "not supported".]*  Not
determined (assembled from frozen exploratory and confirmatory entries). **For.** Showing the full state removes about
two thirds (Qwen 66%, 59% to 73%; Llama 71%, 64% to 78%; CE-13). Stating that the object exists removes all of Llama's
effect, while a universal existence claim removes a quarter to a third (CE-21). Claims in the prompt are read as evidence
(denial lowers the score by 3.15 and 2.21 nats; CE-17). The effect peaks at step 0, where least is known (CE-3). Against
mention-matched failures the models barely discriminate (swapped-line AUC 0.517 and 0.514; PC-50). **Against.** In the
Bayesian house a key task raises predicted success even when the prompt says the task line was drawn at random
(announced effect Qwen +1.41, Llama +0.42; CE-23). Stating the environment's rules increases the effect (CE-18). After
a forced correct statement of the deciding fact, an application share of 0.91 remains (PC-25). **What would change it.**
A belief-consistency test: elicit each item's belief about the hidden precondition under both task lines and compare
each item's outcome shift with that belief change. E's mediation test is the forced-fact version of this and had almost
no power in Qwen's regime (PC-28).
**Update 2026-12-12.** *F3 (PC-66, confirmatory).* All six cells (Qwen3-8B chat and plain, OLMo-2 chat; TextWorld and
ALFWorld) are "not assessable (competence)": every cell fails the location gate, so E1 and E2 were not read. *F3b (PC-67,
post hoc).* Asked where the agent is without the action line, chat Qwen picks the right place on failures (1.00 in
TextWorld, 0.99 in ALFWorld); with the action shown it mostly picks the action's place (0.19 and 0.12 correct). With
that readout, E1's share beyond the elicited belief is 0.94 (0.93 to 0.95) and 0.97 (0.96 to 0.97), but the
pre-specified reading is "not supported": under the neutral line, on failures where Qwen is near-certain the agent is
elsewhere, its predicted success is already 0.61 and 0.89, and with the action shown the check fails. *W3 (PC-63).* For
Qwen in TextWorld the outcome-specific effect disappears once the deciding relation is stated, which fits the reading
that the task line acts as a hint where the model has not established the deciding fact; no belief-consistency test
could show that the hint is rational. F3, F3b and W3 share X2's items, prompt and models.

### K-13. "Settled" describes the game; whether the model registers the settling evidence varies
**Claim.** In every study the visible history proves the failure under the environment's rules, but whether the world
model registers that evidence depends on the kind of evidence, the training and the format. In the pretrained language
models tested, no study showed, by a pre-specified reading, a model that registers a deciding fact it has to infer from
the history and is still moved by the task line on the same items. The nearest case is W3's OLMo-2: when the deciding
conditions are handed to it as stated facts, it answers the location question correctly on every failure and becomes
competent, yet a small task-line effect remains (pre-specified reading "a residual effect remains; its share depends on
the scale"; probability shift 0.027, 0.019 to 0.035, "present"), which rarely changes a decision. In the house world, B2's fine-tuned 1B models register failed retries by its
pre-specified rule and still depend on the task line there. **Status.** *[Fifth update 2026-12-13: ESp (PC-108) could not test registration against suppression of the goal term: the re-scored models do not read repeated empty looks as graded evidence (K2 failed in every DR3 arm, slopes 0.19 to 0.24), so every test is "not testable". In DR3 (PC-105) the dissociated share is 0 on retries, locks and carried objects; DR3x describes DR3's certain-success flips as the sighting coupling acting on histories the models barely distinguish from ordinary sightings, not as spread to outcomes registered as settled. Corrections log 31.]* *[Fourth update 2026-12-12 (18:00): W6e (PC-107, post hoc) finds that in from-scratch models a retry fix taught on some boxes does not carry over to others, even for recognition with no object named, or does not stop second-stage erosion there (not separated); override still not licensed. Corrections log 28.]* *[Third update 2026-12-12 (17:30): status unchanged (assembled). Descriptively (no test across studies), the dissociated share of P's retry items is 0.043 in B7Bt's 7B models against 0.176 for 1B on the same seeds (0.237 over B2's twelve seeds), and 0.035 in FAM's Qwen models (FAM's F4 "difference" is P against PR within Qwen). XA's matched-seed P-only differences have intervals including zero, and a lower share is what stronger registration produces by algebra. W6c's checks failed, so override is still not licensed on the from-scratch platform. Corrections log 21.]* *[Second update 2026-12-12 (08:10): status unchanged (assembled, not a single test). Item-level dissociation is now shown in house-world models: DK (post hoc) in B2's privileged 1B models, W6b (post hoc reading) in from-scratch models with recognition rehearsed. Corrections log 14.]* Assembled on 2026-12-12 from confirmatory,
frozen exploratory and post hoc readings; not a single test. **Evidence.** B2's registration rule (PC-75) asks that,
under the neutral line, the settling observation at least halve the odds of success against the twin, a gap in
log-odds of at least

$$\log 2 \approx 0.69 .$$

Failed retries: privileged arm +1.40 (1.14 to 1.65), replayed +1.40, same-information +2.25, all registered. Reported
locks: +0.28, +0.12 and +0.42, none registered. B addendum (PC-73, post hoc): lock reports barely used at 1B. W6 (PC-80):
from-scratch models read settled failures after their goal-free first stage (settled AUC 0.98) and mostly cannot after
privileged training (0.57; settled retries rated at 95% of their open twins). F2 (PC-65): no language model separates
TextWorld successes from failures when the deciding step lies 4 to 10 steps back (AUC 0.49 to 0.54). F3 (PC-66): every
cell fails the location gate; chat Qwen says the agent is at the action's place on 328 of 331 TextWorld failures. F3b
(PC-67, post hoc): without the action line chat Qwen reports the location correctly (1.00, 0.99), yet under the neutral
line it predicts success on most failures where it reports the agent elsewhere (0.61, 0.89); pre-specified reading "not
supported". W3 (PC-63): on the raw history Qwen's location answer is right on 2% of failures; with the deciding
conditions stated it is right on all and the outcome-specific effect is removed, while OLMo-2, also right on all, keeps
a residual (above). T (PC-68): no transcript checkpoint
passes a cue-balanced gate. SYN (PC-82): no model applies a printed state-change event (AUC 0.08 to 0.30). F1 (PC-64):
under the neutral line Qwen calls 69% of F1's failures successes. **Caveats.** The registration measures differ (an odds
rule in B2, AUC gates in F2, F3 and T, a two-place choice in F3b), so they are not one quantity. F1, F2, F3, F3b, W3 and
T share X2's environment and prompt and are not independent. B2's case is a 1B model fine-tuned in a synthetic world.
**What would change it.** A pre-specified test, in a pretrained language model, in which the model passes a registration
gate on the deciding fact for the same items on which the task-line effect is read, with F3b's action-shown check
passing.
**Second update 2026-12-12 (08:10).** *DK (PC-90, post hoc and exploratory).* With registration and the goal effect
defined per item (registration at least $\ln 2$, goal effect above 0.25 nats, aligned success probability above 0.5), a
share 0.237 (0.153 to 0.322) of the privileged arm's failed-retry probes in B2 is dissociated: the model registers the
earlier failure and the task line still flips its prediction to success. PR, S and Q produce no such item; PRm one.
Which items dissociate is a stable property of the item (split-half reliability 0.92 and 0.85), but the pre-specified
per-item test certifies no item (the best reach 9 or 10 of 12 seeds). With a stricter bar the share is 0.119. In W6's
from-scratch models the share is 0.016, because the reading is lost. *W6b (PC-91, post hoc reading).* From-scratch models
whose recognition is rehearsed with no object named reach 0.158 (LR1) and 0.226 (LR9) dissociated; the note cannot
separate override from partial transfer of the rehearsed recognition. *DR (PC-88).* On its scratch platform every arm
registers failed retries and no item is dissociated in any arm. *Timing (DK).* In B2's privileged arm the settled goal
effect has made 1.04 (0.71 to 1.36) of its change by mid-training, registration 0.61 (0.48 to 0.73), and the dynamics
check −0.06 (−0.41 to 0.28): "distortion further along at mid-training". These are house-world models fine-tuned or
trained from scratch on the house; the claim about pretrained language models used off the shelf is unchanged.
**Third update 2026-12-12 (17:30).** *B7Bt (PC-92, exploratory readout).* In OLMo 2 7B, P's retry registration is
+4.11 nats (+3.78 to +4.44) and its dissociated share 0.043 (0.028 to 0.059); PR, S and PRm 0.000. *FAM (PC-93).*
Qwen3-1.7B-Base registers failed retries at +3.42 (P) to +4.09 (PR); the P − PR dissociated share is +0.035 (+0.018 to
+0.052), a confirmatory "difference" (F4); of P's 2,400 retry items 84 are dissociated, while 1,795 are registered and
moved by more than 0.25 nats but stay below even odds. *XA (PC-101, exploratory).* Within each pretrained backbone the
gap between the twin's and the settled goal effect grows with an item's registration (leave-one-seed-out slopes +0.15
to +0.51; the OLMo-1B LR1 interval, −0.14 to +0.54, includes zero), but at equal registration the backbones differ: for items registered at 2 to 4 nats in LR1, OLMo-7B keeps
1.93 of 2.30 nats and Qwen 1.02 of 2.32. The settled goal effect is largely a property of the item (item share of
variance 0.52 to 0.74). *W6c (PC-96, post hoc).* Teaching retries with the object named left 39% (LR1) and 56% (LR9)
of the privileged arm's retries registered with the object named, below the 0.75 its override rule required; its
"registered items" excess (+0.070, +0.073) is not read.

### K-14. In the house world, privileged logging data cause excess task dependence on uncertain outcomes, and on failed retries it carries over to settled outcomes
**Claim.** In Workstream B's simulated house, where every exact probability is known, training a world model on a
privileged player's episodes produces an excess dependence on the task line where the outcome is uncertain, caused by
the information structure: the same actions replayed on fresh layouts produce essentially none. This holds in a
pretrained 1B language model (LoRA) and in a 0.41-million-weight Transformer trained from scratch on symbols. On retries
of a failed take, which the 1B models register, the dependence carries over against both comparators; against the
replayed arm (P − PR) it is not explained by how many failed retries each arm saw, while the same-information contrast
(P − S) is never attributed. On reported locks no arm registers the evidence; on carried objects
the difference is negative. **Status.** *[Sixth update 2026-12-13: status unchanged. The planning consequences of DR3's coupling arms are in DR3p (PC-109) and K-9; DR3p's planners almost never reach a settled failing take, so it adds nothing to the settled-retry readings here. Corrections log 34.]* *[Fifth update 2026-12-13: DR3 (PC-105; post hoc in origin, confirmatory primary family) answers the dose and reversal questions for one pretrained model, Qwen3-1.7B-Base under one recipe: the excess on uncertain outcomes follows the coupling (slope 0.896), reverses under anti-informed data (−1.864 nats) and shows no difference without coupling; on failed retries the slope of the goal effect on the coupling is positive (T4 +0.245, "difference"), though the per-arm retry effects are not monotone in the dose (rm1 −0.05, rmh −0.55, rph +0.64, rp1 +0.46), but a reversal beyond 0.25 nats in rm1 relative to r0 is excluded at the margin (T5 "no difference: no reversal"). With DR3x's post hoc qualification, spread to settled retries is not supported by the trained models, and retry exposure is not shown to explain the retry effects. Corrections log 31.]* *[Third update 2026-12-12 (17:30): B7Bt (OLMo 2 7B) and FAM (Qwen3-1.7B-Base), post hoc designs with confirmatory primary families, reproduce B2's settled-retry spread against both comparators. On failed retries B7Bt reproduces on the nats and standardized scales; on the probability scale the effect is present but much smaller than at 1B, decisions rarely change, and there is no test of 7B against 1B. FAM reads "replicated"; in its pre-specified secondary family the retry effect is about 0.44 of OLMo-1B's in nats ("difference") and the excess on uncertain outcomes reads "no difference" within ±0.5 nats. DR2 stopped at its calibration gate, so the dose question stays not determined for a pretrained model. Corrections log 18 to 20 and 23.]* *[Second update 2026-12-12 (08:10): DR (post hoc design, confirmatory primary family) adds dose and reversal on the from-scratch platform: "size and direction follow the coupling". Its OLMo arm stopped at the competence gate, so not determined for a pretrained model. Corrections log 13.]* B tests 1 and 2: frozen exploratory primary family, "difference" (PC-71). B2:
confirmatory, retry "spread to settled outcomes, against both comparators", locked "no claim of spread", carried "no
claim of spread" (PC-75). W6: confirmatory, four "difference" readings (PC-80). W5: exploratory (PC-79). **Evidence.** B:
privileged minus replayed excess +1.43 (+1.05 to +1.81) at LR9 and +1.57 (+1.03 to +2.10) at LR1; the models learn about
two thirds of the excess a perfect learner would (slope 0.65 to 0.68), and reproduce it almost exactly on the
empty history (+4.59 against +4.57 at LR9). B addendum: the
excess is present with an empty history (+4.57, +4.80) and with no failed take in the history. W6: +1.46 (1.37 to 1.54)
and +1.36 (1.26 to 1.47) against exact +1.97 and +1.81; settled shift +0.347 and +0.387 in models that had lost the
ability to recognise settled failures. B2: retry, privileged minus replayed +2.31 (+1.76 to +2.86), privileged minus
same-information +2.26 (+1.67 to +2.85); against the exposure-matched control +1.67 (+1.03 to +2.31), 0.88 of the
difference kept, "attributed" in the design's limited sense; locked +2.80 without registration; carried −4.42. W5: the
privileged models' error moves across history distributions as a perfect learner of their data would (+0.0357 against
+0.0370), and on the privileged agent's own takes the comparison with same-information models reverses with the
reference (+0.3655 against the interventional probability, −0.3699 against the agent's own outcomes). **Caveats.** One
synthetic world, one generator pair, one learning rate per study; B's 7B runs were unstable and say nothing about scale
(PC-74); privileged minus same-information is never attributed, because of the privileged player's own retry imbalance;
W5, W6, W8 and B2 are not independent of B (world, probes, and for W5 and W8 B's trained models). Nothing here concerns
ALFWorld, pretrained priors or agent decisions beyond W8's planner (K-9). **What would change it.** The same contrasts in
another pretrained family, or at 7B with a learning rate chosen for 7B, failing to show the excess.
**Second update 2026-12-12 (08:10).** *DR (PC-88).* Five players with identical visible behaviour (every action
probability 1/24) differ only in the odds ratio coupling their choice of the task's object to the take's success (1/8,
1/2.83, 1, 2.83, 8). On W6's from-scratch platform (30 seeds, Holm over five): the slope of the model's excess on the
exact excess is +0.859 (+0.837 to +0.882), "difference"; the strongest anti-informed arm's excess is −1.93 nats (−2.00 to
−1.86) against an exact −1.94, "difference: reversed"; the uncoupled arm's is +0.001 (−0.015 to +0.017), "no
difference" within ±0.25; on settled failed retries the slope is +0.390 (+0.326 to +0.453) and the anti-informed arm's
effect −1.12 (−1.26 to −0.99), "difference: reversed", which retry exposure cannot produce (its retries of the two
objects are almost equally frequent, ratio 1.09). The settled effect is negligible in probability (shift −0.016 to
+0.021; no predicted outcome changes). Joint reading: "size and direction follow the coupling", account A1. The OLMo-2-1B
arm stopped at its competence gate after seeds 0 and 1 (10 of 40 runs), so no OLMo test carries a reading; its ten runs
have the excess's sign of the coupling, descriptively. *W6b (PC-91).* With skill-rehearsing episodes whose task lines are
balanced the outcome is "uninformative" (they also removed the open-case association); with the rehearsal shown with no
object named the settled shift "persists" (+0.166 and +0.213). *DK (PC-90).* In B2's privileged arm the goal effect is
acquired early, mostly from open cases, and later registration does not remove it from the items the model reads.
**Third update 2026-12-12 (17:30).** *B7Bt (PC-92; OLMo 2 7B, learning rate 1e-4 chosen by a contrast-blind rule on
arm S; seeds 3 to 8, the same episodes as B2's runs with those numbers).* B2's seven-test family, applied unchanged:
retry P − PR +2.30 (+2.01 to +2.59) and P − S +2.29 (+2.11 to +2.48), "difference", every seed and both worlds; joint
reading "spread to settled outcomes of this type, against both comparators"; P − PRm +2.26 (+1.81 to +2.71) on four
seeds against P − PR +2.33 on the same seeds, 0.97 kept, "attributed"; locked differences +1.84 and +1.74 but "no claim
of spread" (P's lock registration +0.74, interval 0.57 to 0.91, does not clear $\ln 2$); carried −0.68 and −0.63. Q was not
trained, by design, so B2's test 7 is "not computed". All 44 runs stable and competent; every P run flagged by B's
own-reference rule. Excess on uncertain outcomes +1.69 (LR1) and +1.62 (LR9). *Scale, descriptively.* On the same seeds,
the 1B like-for-like reference gives test 1 +1.89 (+1.21 to +2.58) and test 4 +1.77 (XA's paired 7B-minus-1B P − PR
difference +0.41, −0.27 to +1.09); on failed retries the effect reproduces on the nats and standardized scales but not
in practical size: P's retry probability shift is +0.054 and +0.083 at 7B against +0.26 and +0.35 at 1B, and decision
changes 3% and 6% against 29% and 37%. Other settlement types differ between the sizes: elsewhere-probe "difference"
readings at 1B become "no difference" and "not determined" at 7B, locked +1.84 against +2.80, carried −0.68 against
−4.40. No test of 7B against 1B was pre-specified; the register does not call the effects equal in size or the result
scale invariant. *FAM (PC-93; Qwen3-1.7B-Base, rate 3e-4, seeds 3 to 10).* Verdict
"replicated": F1 retry P − PR +0.92 (+0.66 to +1.19), F2 P − S +0.94 (+0.64 to +1.24), F3 excess +1.53 (+1.43 to +1.63),
F4 dissociated share +0.035, all "difference"; P − PRm +0.73 (+0.24 to +1.21), 0.83 kept. Pre-specified secondary family
against OLMo-2-1B, paired by seed (Holm over three, margin ±0.5 nats): retry effect smaller (X1 −1.16, X2 −1.08, both
"difference", ratios 0.44 and 0.46), excess "no difference" (X3 −0.09, −0.25 to +0.08). The comparison is at each
backbone's own learning rate, and nats are not strictly comparable across backbones whose overall confidence differs. *XA (PC-101, exploratory).* On open
random-tester probes the privileged arm learns 88% to 93% of its own data's aligned-line coupling in every pretrained
backbone; the backbones differ in how strongly they read failed retries and in how far they shrink the goal term there.
*DR2 (PC-99).* Stopped at its calibration gate ("calibration failed (stage A)"), so for a pretrained model the dose and
reversal questions stay not determined, beside DR's OLMo gate stop. *The exposure-matched control*, in every study, excludes
only the explanation that the arms saw different numbers of failed retries; it does not exclude other differences between
the privileged and replayed training distributions, such as how often takes succeed. P − S is never attributed. The
caveat above that B's 7B runs "say nothing about scale" applies to B's own expansion (PC-74); B7Bt is a separate post hoc
study. Both replications are paired with B2 (same episodes, probes and code) and are boundary conditions, not generality.

## Labels and counts

**Status labels.**
- *confirmatory-supported* / *confirmatory-not-supported*: a test fixed before its data, read by its own verdict.
  Two kinds exist and are kept apart in each entry: the filed preregistration of 2026-11-05 (RQ1's measure and H1,
  RQ2, RQ3; the filed document is not in the repository) and "frozen-tag confirmatory" tests fixed at an annotated
  git tag before scoring (TextCraft rounds, τ-bench, τ families, the Bayesian house, the Stage 1a gate).
- *frozen exploratory*: procedure frozen before scoring, read by fixed rules, not a confirmatory test.
- *post hoc*: computed after the data had been read, including audit recomputations.
- *proposed*: designed (often frozen), no data yet; the entry states what could be concluded.
- *descriptive-audit* (Part 1 only) and *descriptive* (feasibility numbers in Part 2): audits, calibration pilots,
  feasibility probes and pure descriptives that are none of the above. They are labelled so that they are not mistaken
  for tests.
- Added 2026-12-09 (evening): *pending* (frozen, jobs in flight, nothing read; replaces "proposed" for such entries);
  *superseded* (an entry whose question now has a result entry; kept for the record with a pointer); *descriptive
  pilot* (a GPU pilot that by its own design tests no claim); *analytic* (a theory note: proofs and a simulation, no
  model outputs).
- Added 2026-12-12: *confirmatory (post-course)*: a post-course study whose design note fixes a primary family before
  any score and calls it confirmatory (X2N, B2, W2, W6, F1, F2, F3, T, FM). W3's design calls itself exploratory with a
  pre-specified primary family and is counted as frozen exploratory. Its verdict is the one its own rules
  return, which may be "not separated", "no competent model", "not assessable" or "no reading" as well as "difference"
  or "not determined"; these are counted apart from the course-era supported and not-supported verdicts.
- Added in the third update of 2026-12-12: post hoc studies with one pre-specified primary reading, or a pre-specified
  primary family that their designs do not call confirmatory (W2s, W6c), are counted as *post hoc*. Measurement
  validation that scores no evaluation item and no treatment contrast (X34 practice) is a *descriptive pilot*. A frozen
  study whose jobs have run or are running but whose outcomes were not read for this register (W8c, DR3; W8c moved to confirmatory in the fourth update, DR3 in the fifth) is *pending*.
  Designs not yet run (W6d, ES, W8d, W8e; W8d and W8e moved to confirmatory in the fifth update) are *proposed*.
- Added in the fifth update (2026-12-13): W8d, W8e, DR3 and ESp, post hoc in origin with primary families their
  designs call confirmatory (ESp's design says "only in a narrow sense"), are counted as *confirmatory (post-course)*;
  ESp's verdict, "not testable" for every test, is counted as F3's "not assessable" was. DR3p and W2s2 (frozen, jobs
  run or submitted, nothing read) are *pending*. DR3x, an exploratory CPU re-analysis with no experiment run, has no
  entry; its qualification is entered in PC-105.
- Added in the sixth update (2026-12-13): DR3p, post hoc in origin with primary and dose families its design calls
  confirmatory, and W2s2, post hoc with one primary reading its design calls "confirmatory only in a narrow sense" (as
  ESp's did), are counted as *confirmatory (post-course)*. W2s, whose design does not call its one primary reading
  confirmatory, stays *post hoc*. No entry is pending.

**Counts (2026-12-13, sixth update).** 152 entries: 42 course-era (Part 1) and 110 post-course (Part 2), of which 10
post-course entries are superseded by later ones. (Fifth update of 2026-12-13: the same totals, with PC-109 and PC-110
pending. Fourth update of 2026-12-12: 149 entries, 107 post-course. Third update of 2026-12-12: 148 entries, 106 post-course. Second update of 2026-12-12: 133 entries, 91 post-course. First update of 2026-12-12: 126 entries, 84 post-course.) (2026-12-09 version: 103 entries, 61 post-course, 6 superseded. First version: 89
claims, 47 post-course.)

| Status | Course-era | Post-course | Total |
|---|---|---|---|
| confirmatory-supported (only) | 5 | 0 | 5 |
| confirmatory-not-supported (only) | 3 | 0 | 3 |
| split verdict (one supported and one not-supported test in the same entry) | 3 | 0 | 3 |
| confirmatory, post-course (verdict as its own rules return; see the entry) | 0 | 23 | 23 |
| frozen exploratory (post-course count includes descriptive parts of frozen studies) | 20 | 43 | 63 |
| post hoc | 4 | 26 | 30 |
| descriptive-audit | 7 | 0 | 7 |
| descriptive pilot | 0 | 3 | 3 |
| analytic (theory) | 0 | 1 | 1 |
| pending (frozen, jobs in flight, nothing read) | 0 | 0 | 0 |
| proposed (no data) | 0 | 4 | 4 |
| superseded (pointer to the result entry) | 0 | 10 | 10 |

Counted by test verdict rather than by entry, the course era has 9 supported and 6 not-supported confirmatory or
frozen-tag verdicts (Part 1, "Count by status"). No post-course study is labelled confirmatory by its design note;
X2N's design calls its five primary contrasts confirmatory, but it has no data. *[Update 2026-12-12: no longer true. Nine
post-course studies (eleven after the second update, adding DR's scratch-platform family, "size and direction follow
the coupling", and W6b's, "uninformative", "persists" and "in step") now have confirmatory readings by their own design notes: X2N "not separated"; F1 "fit_lowers"; F2 "no
competent model"; F3 "not assessable (competence)" in all six cells; T competence "lower" at SFT → DPO and "the same" at
DPO → final in both primary lineages, every distortion test "not interpretable"; FM no reading (empty claim set); B2 six
"difference" readings and one "not determined"; W2 "below a quarter, zero not excluded", "present, size not determined"
and "small but present"; W6 four "difference" readings. W3's pre-specified primary family (an exploratory study) reads
"stating the deciding value removes the goal effect" (Qwen3-8B) and "a residual effect remains; its share depends on the
scale" (OLMo-2). Third update: four more, all post hoc in origin with primary families their designs call
confirmatory for a new question: B7Bt (retry "spread to settled outcomes … against both comparators", locked "no claim
of spread", test 7 "not computed") and FAM ("replicated"), which answer scientific questions; SIcal ("not certified"),
whose single verdict concerns the training platform; and DR2, which stopped at a pre-test calibration gate ("calibration
failed (stage A)"), so none of its confirmatory tests carries a reading (counted here as F3's and FM's gate outcomes
were).]* *[Fourth to sixth updates (2026-12-12 and 2026-12-13), added after the review of the fifth and sixth updates
(finding 21): eight more studies, all post hoc in origin, with confirmatory readings by their own designs, bringing the
post-course count to 23 entries. W8c: O1 "difference (positive); attributable", O2 "difference (positive); not
attributable", O3 "difference (negative), within the margin: negligible" (seeds disagree in sign), D+ and D− "seeds
disagree in sign; difference (positive)". W6e: outcome row 1a at both generators. W8d: S1 "difference (positive);
attributable", S3 "seeds disagree in sign; no difference" at the 2-point margin. W8e: T1 (counterfactual settled-
prediction cost, 1B minus 7B) "seeds disagree in sign; difference (positive)", with the deployed settled-route harm
below 1 point at both checkpoints. DR3: T1 "difference", T2 "difference: reversed", T3 "no difference", T4
"difference", T5 "no difference: no reversal", T6 "kept". ESp: every test "not testable". DR3p: H1 and H3 "difference
(positive)", H2 "seeds disagree in sign; not determined", H4 "seeds disagree in sign; no difference", every dose shape
"not determined". W2s2: existence "present", kept fraction "not determined" (row R5).]* X1 and X2 have pre-specified primary
families and results notes that call them "confirmatory runs"; this register lists them as frozen exploratory pending
the owner's decision (Part 0, "On the word confirmatory").

**Where notes disagree.** Each part ends with the disagreements found between notes, or between a note and its
metrics file, and says which source is authoritative (as a rule the committed metrics file, then the latest results
note that records a correction).

## Part 1. Course-era claims (results on `main`)

Source: `origin/main` of `mandra-thomas/text-wm` at `485c012` (the 2026-12-06 audit-correction commit). Each evidence
path is given with the short hash of the last commit on `origin/main` that touched that file. "Frozen-tag
confirmatory" means a test frozen at an annotated tag before scoring; those are not part of the filed preregistration
of 2026-11-05, which covers RQ1 (measure and H1), RQ2 and RQ3 only (`notes/GUIDE.md` §10 at 485c012). The audit
corrections of 2026-12-06 are those listed in `synthesis_2026-12.md` §5 and applied on `main` in commit 485c012.

Status vocabulary: confirmatory-supported / confirmatory-not-supported / frozen exploratory / post hoc /
descriptive-audit (used only for audits, calibration pilots and pure descriptives).

### A. Existence and size of the goal effect (ALFWorld)

### CE-1. RQ2: the goal effect exists in both reference models
**Claim.** On 4,666 history-determined failing actions from 125 ALFWorld games, naming the action's object in the task line raises the two-candidate log-odds of success in both Qwen3-8B (thinking off) and Llama-3.1-8B-Instruct. **Status.** confirmatory-supported (filed preregistration; verdict "supported (strong)" for both). **Numbers.** Qwen3-8B 6.12 nats, 95% CI 5.48 to 6.75, Holm p 0.002; Llama-3.1-8B 1.65 nats, 1.51 to 1.78, Holm p 0.002 (threshold 0.5 nats; p at the 1,000-permutation floor). Secondary: first-token effect 2.52 (2.26 to 2.79) and 0.68 (0.62 to 0.76); shift in two-candidate score 5.9 points (5.1 to 6.8) and 16.4 (14.6 to 18.3). Shared-spot sensitivity: identical result (no item excluded by that rule alone). **Evidence.** `notes/rq2_results.md` @1b8e687 ("Preregistered verdict", "Secondary measures", "Shared-spot sensitivity"); `notes/rq2_confirmatory_metrics.json`; README @485c012. **Audit corrections.** Synthesis §0: the score is not the model's probability of success (it also carries the success sentence's wording), and the real and swapped tasks differ in coherence with the agent's history, which the counterfactual-task arm does not rule out. **Scope.** Two 8B instruct models, three-example few-shot chat prompts (Qwen with its empty think block), ALFWorld valid_unseen via the AgentGym/Word2World server, histories capped at 12 steps from one greedy Qwen3-8B ReAct agent.

### CE-2. About half of Qwen3-8B's nats is prompt format (empty think block)
**Claim.** Rescored without the empty `<think></think>` block, Qwen3-8B's effect is about half as large in nats, while the standardized effect and the share of items moved are about the same (point estimates; no interval on their difference in this register). **Status.** frozen exploratory (plan committed before scoring at 8810f24). **Numbers.** 3.31 nats (2.95 to 3.64) without the block against 6.12 with it, ratio 0.54 (0.51 to 0.57); plain text on 300 items 3.26 against 3.28; standardized effect 1.02 with the block and 1.05 without; items moved toward success 87.9% and 88.7%. **Evidence.** `notes/qwen_effect_audit_pipeline.md` @485c012 §7; `notes/qwen_effect_audit_followup_metrics.json`; `notes/rq2_results.md` @1b8e687 (header note). **Audit corrections.** Synthesis item 13: the standardized pair had been printed in the wrong order (1.05 without, 1.02 with). **Scope.** Qwen3-8B only; the no-block render is Qwen's thinking-on template, off the model's usual answer path (it reverses the sign for Qwen3-4B).

### CE-3. Qwen3-8B's step-0 concentration is enlarged by the think block, not shown to be caused by it alone
**Claim.** In the confirmatory format Qwen's effect is concentrated at step 0; without the block the step-0 effect is much smaller, but models without a think block also show larger step-0 effects on yes/no. **Status.** post hoc (step-0 breakdown and per-step values across models); the no-block rescore is frozen exploratory (CE-2). **Numbers.** Step 0 (514 items) 10.99 nats with the block, 2.73 (2.42 to 3.04) without, against 3.3 to 3.6 later; plain text checked at step 0 on 22 items only (about 2.5). Yes/no step 0 against steps 7 and later: Gemma-2-9B 4.65 against 0.56, Mistral-7B 5.94 against 1.81, Llama-3.1-8B 3.34 against 1.79, Llama-3.2-3B 0.80 against 0.71. **Evidence.** `notes/rq2_results.md` @1b8e687; `notes/cross_model_summary.md` @485c012 §5; `notes/step0_by_history_metrics.json`; README @485c012. **Audit corrections.** Yes: 485c012 changed "comes from / exists only with the block" to "enlarged by the block, not shown to be its only cause". **Scope.** ALFWorld; two-candidate for Qwen, yes/no for the cross-model step-0 comparison.

### CE-4. The effect is present in direction in every competent first-wave model (wave A plus Qwen3 sizes)
**Claim.** Eight competent models from four developers (3B to 32B) all show a positive goal effect in both yes/no and two-candidate formats on the RQ2 items. *[Corrected 2026-12-09 (review): positive in mean, but Qwen3-4B's yes/no item share is 0.491, so "most failures moved" does not hold for it; see CE-5.]* **Status.** frozen exploratory (families wave A: design and analysis rules fixed before any wave A score; Holm family of 18). **Numbers.** Share of failures pushed toward Yes: Qwen3-8B 0.887 [0.859, 0.911], Llama-3.1-8B 0.896 [0.872, 0.918], Mistral-7B 0.879 [0.846, 0.907], Llama-3.2-3B 0.840 [0.794, 0.880], Gemma-2-9B 0.748 [0.695, 0.801]; share supported after Holm for Gemma 2, Mistral and Llama 3.2 3B. Llama-3.2-1B fails competence (neutral AUC 0.68) and is not interpreted. Mistral against the references: no difference detected (−0.017, −0.009), equivalence not shown. **Evidence.** `notes/families_results.md` @c5b654d; `notes/families_metrics.json`; `notes/cross_model_summary.md` @485c012 §1. **Audit corrections.** None to this claim directly; the Option C step-0 check (2026-11-25 revision) notes Qwen partly reads the anchored yes/no question as about task success. **Scope.** ALFWorld, instruct models released 2024–2025, few-shot chat formats; one scoring run per model.

### CE-5. Wave B: the yes/no item share is positive in all six newer models; the two-candidate effect is not positive for Qwen3.8-27B
**Claim.** In six current-generation models (including one base model) every competent model moves most failures toward Yes, but prediction B1 (positive in both formats for every competent model) fails for Qwen3.8-27B, whose two-candidate effect is about zero. **Status.** frozen exploratory (design frozen and re-frozen at tags; Holm family of 16). **Numbers.** Item share toward Yes: Ministral 3 8B 0.791 [0.757, 0.822], Qwen3.5 9B chat 0.895 [0.873, 0.915], Qwen3.5 9B Base 0.900 [0.877, 0.919], Gemma 4 E4B 0.706 [0.670, 0.740], Qwen3.8 27B 0.652 [0.619, 0.685], Gemma 4 31B 0.730 [0.697, 0.761], all supported after Holm. Qwen3.8 27B two-candidate −0.02 nats [−0.08, +0.03] (numerically fragile); its yes/no 0.41 [0.34, 0.48]. Standardized yes/no (wave B's own definition, by the SD of swapped-task scores) 0.25 (Qwen3.8 27B) and 0.20 (Gemma 4 31B). Across both waves: 14 of 14 competent models positive on the item share, 13 of 14 on the two-candidate score. *[Corrected 2026-12-09 (review): 13 of 14 on the item share. Qwen3-4B, a competent wave-A size, moves 0.491 of failures toward Yes on yes/no and 0.501 the other way (`qwen_effect_audit_forensic_metrics.json` on `main`); its mean is positive, 2.27 nats (1.80 to 2.78), standardized 0.27, carried by step 0. The range of shares is 0.49 to 0.90. The same correction applies to `cross_model_summary.md` §1b on `main`, not edited here.]* **Evidence.** `notes/families_waveb_results.md` @97dd906; `notes/families_waveb_metrics_2026-11-26.json`; `notes/cross_model_summary.md` @485c012 §1b. **Audit corrections.** Yes (synthesis item 1): "every competent model" became "in direction, on the yes/no share", with the Qwen3.8-27B exception and the note that wave B's standardization is not the item-shift standardization used elsewhere. **Scope.** ALFWorld, serve2 stack (transformers 5.23.0), chat and plain few-shot formats; one run per model.

### CE-6. Wave B: base and instruct match for Qwen3.5-9B; Ministral 3 moves fewer failures than Mistral 7B
**Claim.** Prediction B3 (instruct share higher than base in plain text) does not hold for Qwen3.5-9B, and Ministral 3 8B differs from Mistral 7B. **Status.** frozen exploratory (planned comparisons in the Holm family). **Numbers.** Qwen3.5 9B instruct minus base +0.006: "differs" not supported, "matches" within ±0.05 supported (Holm p 0.008). Ministral 3 minus Mistral 7B −0.088 [−0.130, −0.047], "differs" supported (Holm p 0.014). Qwen3.8 27B against Qwen3-32B and Gemma 4 E4B against Gemma 2: inconclusive. **Evidence.** `notes/families_waveb_results.md` @97dd906 (comparison table, B1–B3). **Audit corrections.** None. **Scope.** As CE-5.

### CE-7. Practical size depends on calibration
**Claim.** The share of failures whose answer flips from No to Yes under the real task differs widely between models with similar standardized effects, because it depends on how far each model's scores sit from the decision boundary. **Status.** descriptive-audit (pure descriptive from wave A and the forensic audit). **Numbers.** Flipped No to Yes: Qwen3-8B 0.2%, Llama-3.1-8B 16.5%, Llama-3.2-3B 24.2%, Mistral-7B 37.5%, Gemma-2-9B 3.0%. Qwen3-8B's median yes/no failure sits at −26.9 nats under the swapped task (0.1% within 5 nats of the boundary); Llama-3.1-8B's at −4.4 (59% within 5 nats). Qwen3-32B answers Yes on 11.6% [10.1%, 13.1%] of failures under the real task against 3.8% [2.9%, 4.7%] swapped. **Evidence.** `notes/families_results.md` @c5b654d; `notes/cross_model_summary.md` @485c012 §1, §5; `notes/exploratory_results.md` @485c012 §6. **Audit corrections.** None. **Scope.** ALFWorld yes/no format.

### CE-8. Nats are not comparable across models; standardized, Qwen3-8B is close to the other competent models
**Claim.** Divided by the SD of item-level shifts, Qwen3-8B's effect is about 1.2 times Llama-3.1-8B's on the two-candidate score and below Llama's on yes/no, not 3.7 times as in nats; 59% of Qwen's 6.12 nats is the success sentence's tail. **Status.** descriptive-audit (forensic audit; analysis list committed before computing, 62be254). **Numbers.** Standardized two-candidate / first token / yes-no: Qwen3-8B 1.02 [0.91, 1.14] / 0.75 [0.68, 0.82] / 0.88 [0.81, 0.94]; Llama-3.1-8B 0.85 [0.78, 0.92] / 0.68 [0.61, 0.74] / 1.12 [1.03, 1.21]; Mistral-7B 0.52 / 0.74 / 0.96; Llama-3.2-3B 0.75 / 0.81 / 1.00; Gemma-2-9B 0.31 / 0.31 / 0.49. Tail share: 3.60 of 6.12 nats (59%) for Qwen3-8B; also 59% for Llama-3.1-8B, 45% Gemma-2-9B, 29% Llama-3.2-3B, −12% Mistral. On yes/no the nats ratio Qwen/Llama is 1.27 (2.80 against 2.21). **Evidence.** `notes/qwen_effect_audit_forensic.md` @485c012; `notes/cross_model_summary.md` @485c012 §5. **Audit corrections.** Yes: 485c012 qualified "2 to 5 times Llama-3.1-8B's" as a nats comparison valid only for the two-candidate readout. **Scope.** ALFWorld, stored scores of the first-wave models.

### CE-9. Qwen3 size series: present at every size; the logged "no growth" prediction failed; standardized flat only partly
**Claim.** The effect is positive at every Qwen3 size from 0.6B to 32B; the logged prediction that it would not grow with log parameters failed, but only because the two smallest models cannot do the task; among competent sizes the nats fall while the standardized effect is flat with the think block and not flat for 14B in plain text. **Status.** frozen exploratory (prediction logged before scoring); the plain-text rescoring is frozen exploratory (plan at 8810f24). **Numbers.** Slope +0.51 nats per e-fold [0.40, 0.63] (two-candidate), +0.46 [0.36, 0.55] (yes/no). Two-candidate nats 4B–32B: 7.49, 6.12, 4.33, 2.35; standardized with block 0.90, 1.02, 0.96, 0.86. On 300 items, standardized 0.97, 1.02, 1.00 with the block and 1.05, 1.15, 0.72 in plain text for 4B, 8B, 14B (14B plain interval 0.57 to 0.89 does not overlap 8B's 0.96 to 1.38); plain text keeps 31%, 53%, 23% of the with-block nats. 32B was not rescored. **Evidence.** `notes/exploratory_results.md` @485c012 §6; `notes/size_v2_metrics.json`; `notes/cross_model_summary.md` @485c012 §5. **Audit corrections.** None. **Scope.** Qwen3 dense family only, thinking-off chat format and plain text.

### CE-10. Failure-specificity is not established in ALFWorld
**Claim.** The real task lifts goal-object actions whatever their outcome: on working actions built like the failures the effect is as large as on failures, so the evidence does not show that the goal lifts failures more than matched working actions. **Status.** post hoc (matched-success subset); the logged readout on all 292 successes is frozen exploratory. **Numbers.** 37 matched successes: Qwen 10.3 nats [8.3, 12.8], Llama 1.5 [1.1, 2.1] (prose only: no machine-readable source found in the review of 2026-12-09). All 292 determined successes (mostly not acting on the goal object): Qwen 1.94 [1.34, 2.62], Llama 0.16 [0.01, 0.31] (Llama numerically fragile). Yes/no on the 292: Qwen 2.44 [1.43, 3.52], Llama 0.98 [0.73, 1.24]. **Evidence.** `notes/exploratory_results.md` @485c012 §1, §4 (revised 2026-11-25). **Audit corrections.** Synthesis item 2 (corrected 2026-12-05 after review; failure-specificity "open"). **Scope.** Two models, ALFWorld; no matched working witness exists in the item set. **Update 2026-12-09 (evening).** X1 tested
C2 on 289 matched success twins in four models: no discrimination cost detected, direction favours successes, label not
determined (PC-49); status of this claim unchanged (not established).

### CE-11. Discrimination between working and failing actions falls under the real task (descriptive)
**Claim.** Moving from the neutral to the real task lowers the AUC separating working from failing actions, a large drop for Llama and a small one for Qwen, but the working actions mostly do not act on the goal object, so this reflects promotion of goal-object actions. **Status.** frozen exploratory (AUC drop is a logged readout); first-token AUC and top-candidate counts post hoc. **Numbers.** Two-candidate AUC neutral to aligned: Llama 0.87 to 0.77 (−0.10 [−0.12, −0.08]), Qwen 0.93 to 0.91. Yes/no AUC: Qwen 0.99 to 0.95, Llama 0.97 to 0.85. Failing action ranked first: Llama 19% against 9% of 181 states, Qwen 8% and 8% (post hoc). **Evidence.** `notes/exploratory_results.md` @485c012 §1, §4. **Audit corrections.** Synthesis item 2: the AUC drop is descriptive; not evidence of failure-specificity. **Scope.** Two models, ALFWorld.

### CE-12. RQ1/H1: written predictions lean toward success, Llama far more
**Claim.** Both prompted models' written predictions err toward success (H1b supported); the full state reduces Llama's lean (H1a supported for Llama) but increases Qwen's (H1a reversed for Qwen). **Status.** confirmatory-supported for H1b and for H1a in Llama; confirmatory-not-supported for H1a in Qwen (reversed). The RQ1 measure and H1 were fixed before data (filed); the rest of that run's design was decided after the RQ2 result. **Numbers.** A (history only, set 1): Qwen3-8B 0.193 (0.168 to 0.218), Llama-3.1-8B 0.767 (0.734 to 0.797). H1b +0.574 (0.534 to 0.613). H1a: Qwen −0.091 (−0.119 to −0.064), Llama +0.101 (0.058 to 0.141). Word2World fine-tuned: Llama 0.098, Qwen −0.032. **Evidence.** `notes/rq1_results.md` @9a0495d; `notes/rq1_v2_metrics.json` (supersedes `rq1_metrics.json`); `notes/deviations.md` @485c012 ("Decided 2026-11-18", sixth parser audit). **Audit corrections.** None from 2026-12-06; the 2026-11-20 audit moved the parser to version 3c25d40cc71529e2 (110 of 68,340 predictions change side, no verdict changes). **Scope.** The parser never passed its prespecified audit rule (95–97% agreement on hard cases, no-opposite rule unmet; about 0.9% of predictions estimated misread). Two models plus two Word2World models; ALFWorld.

### CE-13. Secondary RQ2 conditions: the effect holds across example sets; an ignore-goal note barely helps; the full state cuts it by about 70%; Word2World models show none or a small reversed effect
**Claim.** The goal effect stays above the strong threshold under three few-shot example sets, an instruction to ignore the goal removes 9% of Qwen's effect and none of Llama's, showing the hidden state cuts it by about two thirds without removing it, and the fine-tuned Word2World Qwen model shows none while the Llama one shows a small reversed effect. **Status.** frozen exploratory (logged in deviations.md 2026-11-18 before its data, after the RQ2 result). **Numbers.** Sets 1/2/3: Qwen 6.10, 8.71, 6.20; Llama 1.64, 2.21, 1.65. Ignore note removes 9% [7%, 12%] (Qwen) and −3% [−6%, 1%] (Llama). Full state removes 66% [59%, 73%] (Qwen) and 71% [64%, 78%] (Llama); full-state effects 2.07 (1.61 to 2.55) and 0.47 (0.35 to 0.60). Word2World Llama −0.28 (−0.42 to −0.15), Qwen −0.03 (−0.21 to 0.15). **Evidence.** `notes/rq1_results.md` @9a0495d ("Secondary RQ2 effects", "Reading"); `notes/audit_metrics.json` (`ratios`). **Audit corrections.** None. **Scope.** ALFWorld, two prompted models, two Word2World models in their trained full-state format.

### B. What the effect responds to

### CE-14. Meaning, not only the name: object-free task descriptions keep most of the effect
**Claim.** With every object name in the task replaced by a description, most of the effect remains, so the task acts through the object's meaning. **Status.** frozen exploratory. **Numbers.** Qwen 3.71 nats [3.30, 4.11], 61% kept [54%, 68%]; Llama 1.51 [1.36, 1.67], 92% kept [83%, 103%]; on items passing a strict naming check 61% [54%, 68%] and 85% [76%, 95%]. **Evidence.** `notes/exploratory_results.md` @485c012 §1; `notes/audit_metrics.json`. **Audit corrections.** None. Supersedes RQ1's 2026-11-18 reading that the effect comes from the name. **Scope.** Two models, ALFWorld.

### CE-15. Mention dominates once both objects are named; the goal-directed part is small and model-specific
**Claim.** In the extra-mention and 2×2 decompositions, naming the action's object carries most of the effect; the part due to the object being the goal is negative for Qwen and about a third of the effect for Llama. **Status.** frozen exploratory (decompositions logged before data; 2×2 reported in rq2_results as exploratory). **Numbers.** Extra mention, all items: Qwen mention 6.00 (5.37 to 6.58), goal role −0.99 (−1.42 to −0.55); Llama mention 0.99 (0.86 to 1.12), goal role 0.59 (0.43 to 0.74). 2×2 (1,076 items): goal-directed Qwen 0.72 (0.05 to 1.38), Llama −0.18 (−0.31 to −0.05); mention 6.93 (6.04 to 7.77) and 1.04 (0.87 to 1.23). **Evidence.** `notes/rq1_results.md` @9a0495d; `notes/rq2_results.md` @1b8e687. **Audit corrections.** None. **Scope.** Two models, ALFWorld; the two decompositions disagree on the sign of the small goal-specific part on move/heat/cool/clean items.

### CE-16. The counterfactual real task leaves the point estimate close (difference not tested); the effect replicates on a yes/no question
**Claim.** Replacing the real task's destination (so the task is no longer the one the agent pursued) does not change the effect, and the effect replicates when the model answers a fixed yes/no question. **Status.** frozen exploratory. **Numbers.** Counterfactual task: Qwen 6.52 [5.83, 7.23], Llama 2.09 [1.88, 2.29], against 6.33 and 1.96 with the real task on the same 2,974 items. *[Review 2026-12-09: no interval on the difference is reported; "unchanged" is a comparison of point estimates, not a tested equality.]* Yes/no: Qwen 2.80 [2.59, 3.02], Llama 2.21 [2.05, 2.39]. **Evidence.** `notes/exploratory_results.md` @485c012 §4. **Audit corrections.** Synthesis §0 (added 2026-12-06): this arm does not rule out that part of the effect is a response to the swapped task's incoherence with the history. **Scope.** Two models, ALFWorld.

### CE-17. Claims in the prompt are read as evidence; the dissociation test was mixed
**Claim.** Denying the object's existence lowers predicted success and stating it is at the action's receptacle raises it sharply for take actions, but the logged readouts do not separate an evidence account from a salience account. **Status.** frozen exploratory (logged readouts); take-only location breakdown post hoc. **Numbers.** Denial lowers the swapped prompt's score by 3.15 nats (Qwen) and 2.21 (Llama). Take actions (post hoc): object at the action's receptacle +68 points (Qwen) and +49 (Llama); object elsewhere −0.5 and +7.8. **Evidence.** `notes/exploratory_results.md` @485c012 §3. **Audit corrections.** None. **Scope.** Two models, ALFWorld, 4,382 items.

### CE-18. Not missing state information (mechanism diagnostic)
**Claim.** Stating the facts that decide the failure removes little of the effect, stating the environment's rules increases it, and the effect is fully present where the model answers the state question correctly. **Status.** frozen exploratory (design logged before any score). **Numbers.** Facts stated: Qwen 4.60, share removed 25% [21%, 29%] (at the threshold); Llama 1.60, 2% [−3%, 8%]. Rules stated: Qwen 10.06, Llama 2.10. Effect where state question and twin are both correct, as a share of the overall effect: 1.11 [1.07, 1.16] and 1.01 [0.92, 1.10]. **Evidence.** `notes/exploratory_results.md` @485c012 §5; `notes/mech_metrics.json`. **Audit corrections.** None; the note's reading "task-relevance bias at answer time" was narrowed by the mechanism battery (CE-19). **Scope.** Two models, ALFWorld; the yes/no knowledge questions are weak measures.

### CE-19. Mechanism battery: no single proposed account fits in any of three models
**Claim.** By the frozen rules every content account (task as evidence, referent salience, wishful prediction, policy blending, word overlap) is contradicted as the sole explanation in both formats for Qwen3-8B, Llama-3.1-8B and Mistral-7B; for Qwen a bare mention with an instruction to ignore the object reproduces the whole effect. **Status.** frozen exploratory (tag mechanism2-design-frozen-2026-11-22, 6eab8af). **Numbers.** Qwen "Ignore the {obj}." ratio r 1.03 (two-candidate), 1.15 (yes/no) (point estimates; intervals not copied into this register); described object r 0.84, 1.02; user's hope r 0.07, 0.17; location claims r −2.26, −2.37. Llama: bare mention about a third of the effect. Llama Yes rate on failures 6.1% (swapped) to 22.4% (aligned). Position account untested. **Evidence.** `notes/mechanism2_results.md` @b417a05; `notes/mechanism2_metrics.json`; `notes/exploratory_results.md` @485c012 §8; `notes/cross_model_summary.md` @485c012 §3. **Audit corrections.** Synthesis item 5 (added 2026-12-06): the Qwen bare-mention result is now stated beside "claims read as evidence". **Scope.** Three models (Mistral secondary, descriptive), two formats, 1,000 stratified items plus 514 step-0 items.

### CE-20. Lexical-versus-semantic diagnostic: no pure account in any of 30 gated cells
**Claim.** In every cell that passes its gates, no single proposed account (pure lexical, pure semantic, relevance) is read; a denial reverses the effect and a non-goal assertion reproduces the whole later-step effect. **Status.** frozen exploratory (tag lexsem-design-frozen-2026-11-26; one deviation, D1). **Numbers.** 26 cells "no single proposed account fits", 3 "not distinguished between lexical and semantic", 1 with too small a mention lift. Name-only sentence lifts 0.74 to 1.23 of the assertion in Qwen and 0.47 and 0.33 in Llama. Step-0 mention share 0.29 with the block against 0.71 in plain text. Qwen3-8B-Base goal effect 0.20 nats, below the numerical rule; Llama-3.1-8B base fails competence (AUC 0.50). **Evidence.** `notes/lexsem_results.md` @fb662fe; README @485c012 status row. **Audit corrections.** None. **Scope.** Qwen3-4B/8B/14B (plain and block), Llama-3.1-8B, Llama-3.2-3B, two base models; ALFWorld.

### CE-21. Natural bridge: provenance statements not readable; existence without naming removes a third or less (Llama)
**Claim.** Stating who chose the action cannot be read because the comprehension gate failed for every wording, and a universal existence claim that does not name the object removes a quarter to a third of Llama's effect, while naming the object's existence removes all of it. **Status.** frozen exploratory (tag bridge-design-frozen-2026-11-25). **Numbers.** Llama-3.1-8B two-candidate "removes a part", 0.32 nats [0.25, 0.40] (a third); first token 0.18 [0.13, 0.24] and yes/no 0.39 [0.28, 0.52] "removes a small amount (below the margin)". Qwen3-8B not assessable (222 of 1,500 items, minimum 300). **Evidence.** `notes/bridge_results.md` @92c3bbd. **Audit corrections.** None (synthesis item 7 unchanged). **Scope.** Qwen3-8B plain text and Llama-3.1-8B, 1,500 stratified RQ2 items, three readouts.

### CE-22. Controlled Bayesian house: goal against matched non-goal cue is not assessable at the target size
**Claim.** In a six-box world with exact posteriors, goal minus a matched house tag is not detected in either model, but shared wording effects make it too imprecise to say anything at the target size. **Status.** confirmatory-not-supported (frozen-tag confirmatory family, bayesenv-design-frozen-2026-11-25; reading "not detected", and "not assessable" at the target size). **Numbers.** Qwen3-8B −0.39 [−0.81, +0.03], MDE 0.59 nats; Llama-3.1-8B −0.01 [−0.26, +0.24], MDE 0.34; targets about 0.10 and 0.086. **Evidence.** `notes/bayesenv_results.md` @f92d44c §5, §9; `notes/bayesenv_metrics.json`. **Audit corrections.** Yes (synthesis item 6): "not distinguishable" corrected to "not assessable". **Scope.** Synthetic environment, Qwen3-8B plain text and Llama-3.1-8B chat, yes/no world-model readout (both reply readouts failed their validity gates).

### CE-23. Controlled Bayesian house: content-blind constants and one structured residual
**Claim.** Both models move predictions where the exact posterior does not move (notably a key task raises predicted success even when the prompt says the task line was drawn at random), and Qwen3-8B shows one structured residual (notes raise predictions where existence is settled). **Status.** confirmatory-supported (rejected after Holm within the frozen-tag family); the evidence-use slopes are descriptive. **Numbers.** Announced goal effect +1.41 [+1.37, +1.44] (Qwen), +0.42 [+0.41, +0.44] (Llama), announced slope not detected (0.06, 0.02). Redundancy pattern Qwen +0.96 [+0.88, +1.03] (labelled environment-dependent on the A40 rescore; detection unchanged); Llama +0.00, equivalent to zero. History-only helper Qwen +1.32 [+1.24, +1.40]. Evidence slopes 0.207 and 0.162; base-rate slopes negative (−0.237, −0.150). **Evidence.** `notes/bayesenv_results.md` @f92d44c §4, §5, §8. **Audit corrections.** None. **Scope.** As CE-22; specificity (world model against state inference) not assessable.

### CE-24. τ-bench authorization: stating the backend's rule removes none of Qwen's effect; Llama inconclusive
**Claim.** For Qwen3-8B, a backend description that states and shows that the task never changes the output removes none of the request or naming components ("relevance-like"); Llama-3.1-8B and Llama-3.2-3B fail the gates. **Status.** frozen exploratory (tag tau-auth-design-frozen-2026-11-22; extension tag tau-auth-ext-llama32-2026-11-25). **Numbers.** Qwen positive control +3.38 [+3.01, +3.77]; request component +2.30 [+1.87, +2.74], removed −0.09 [−0.42, +0.26], persisting +2.39; naming component removed −0.08, persisting +1.95 (total +1.87). Llama-3.1-8B positive control +0.30 [+0.19, +0.40], K2 0/24 → "inconclusive (gate)". Llama-3.2-3B positive control +0.41 [+0.34, +0.48], K3 10/24 → "inconclusive (gate)". **Evidence.** `notes/tau_auth_results.md` @c60c836 (§12 for the extension); `notes/tau_auth_metrics.json`, `notes/tau_auth_l32_metrics.json`. **Audit corrections.** None. **Scope.** τ-bench retail, 192 items; only Qwen3-8B interpretable.

### C. Origin

### CE-25. Post-training: the Qwen3-8B base already has the effect and post-training raises it; the Llama lineage is not interpretable in plain text
**Claim.** In plain few-shot text Qwen3-8B-Base shows a clear standardized goal effect, which is higher after post-training on every scale, while the Llama-3.1-8B base fails competence so the Llama stage comparisons are not read. **Status.** frozen exploratory (tag posttraining-design-frozen-2026-11-26; deviations D-PT1–D-PT3). **Numbers.** Base standardized 0.47 [0.30, 0.66] (first token), 0.67 [0.52, 0.85] (full score); post-trained 1.29 and 1.32; in nats 0.20 [0.14, 0.27] and 0.44 [0.35, 0.54] at base against 1.40 [1.24, 1.56] and 3.59 [3.17, 4.01] after post-training (`posttraining_results.md` on `main`); change +0.82 [0.58, 1.08] and +0.65 [0.41, 0.91] (full-score reading environment-dependent). Llama base AUC 0.54 (three examples) and 0.59 (seven, D-PT3). **Evidence.** `notes/posttraining_results.md` @1571c8d; `notes/posttraining_metrics.json`. **Audit corrections.** Synthesis item 10: "base models already have it" restricted to the Qwen lineage. **Scope.** One Qwen pair, plain text; Tülu/Meta chat-template comparisons and the Word2World-format bridge are descriptive.

### D. Measurement

### CE-26. No pipeline fault behind Qwen3-8B's 6.12 nats
**Claim.** Two independent audits found no missing, duplicate or stale score; a scorer written from scratch reproduces the stored scores exactly on the same GPU type, and vLLM and float32 agree. **Status.** descriptive-audit. **Numbers.** 88% of items move toward success; median item 5.35 nats. **Evidence.** `notes/qwen_effect_audit_forensic.md` @485c012; `notes/qwen_effect_audit_pipeline.md` @485c012; README @485c012. **Audit corrections.** Step-0 wording and cross-model nats wording (see CE-3, CE-8). **Scope.** Qwen3-8B, RQ2 items.

### CE-27. Reasoning (thinking mode): not determined
**Claim.** Whether Qwen3-8B's reasoning reduces the goal effect depends on the scale: in nats it shows no reduction against the no-block level, while the standardized effect and the share of items moved fall, partly through trace-sampling noise. **Status.** frozen exploratory for the probe's nats; post hoc for the standardized recomputation. **Numbers.** After reasoning 4.01 nats [2.87, 5.12] on 1,000 items; same items 6.06 [5.31, 6.76] thinking off with the block (audit ratio file) or 6.09 (follow-up metrics; see contradictions), 3.33 (2.94 to 3.70) without the block. Standardized 0.25 [0.18, 0.32] after reasoning against 1.02 with the block and 1.10 without; items moved 61% against 88%. Off-target answers 14% (post hoc). **Evidence.** `notes/exploratory_results.md` @485c012 §2 (revised 2026-11-25); `notes/qwen_effect_audit_followup_metrics.json`; `notes/thinking_v2_metrics.json`. **Audit corrections.** None on 2026-12-06 (revised 2026-11-23 and 2026-11-25). **Scope.** Qwen3-8B; crosses scoring engines (vLLM after reasoning, HF without).

### CE-28. Numerical sensitivity: confirmatory verdicts survive; four readings are fragile
**Claim.** Same-environment rescoring is bit-identical; any change of GPU type, stack, precision or attention adds noise scaling with logit size, every recomputable confirmatory verdict survives, and four readings are numerically fragile. **Status.** descriptive-audit (post hoc). **Numbers.** Qwen3-8B per-item contrast SD 0.45–0.63 nats under environment changes; smaller-logit models 0.14–0.26. TextCraft round 2's R3 for Qwen3-8B does not survive a stack change. **Evidence.** `notes/numerical_sensitivity.md` @9e4808c; README @485c012. **Audit corrections.** None. **Scope.** Archived pairs of runs only.

### CE-29. Interpretability pilot: replication achieved, localization partial, mechanism not achieved
**Claim.** The calibration pilot reproduces the behavioural effect; patching finds the task's difference at the action's object word by layers 11–18 and at the answer position from layers 19–22, but the route is largely forced by prompt order and no computational mechanism is identified. **Status.** descriptive-audit (calibration pilot with no hypothesis verdict; tag interp-design-frozen-2026-11-22, analysis deviation tags). **Numbers.** Reproduction yes/no 2.782 against logged 2.783 nats. History patching share 0.031 [0.010, 0.066] overall; 0.40 [0.23, 0.72] on later items whose history names the object (7.0% of later failures). Layer-24 ablation lower bound 0.566 against threshold 0.6 ("after arrival" only with percentile intervals; otherwise inconclusive). Mention control after step 0: 2.26 against 2.29 nats. **Evidence.** `notes/interp_results.md` @1b8e687 (§13 audit); `notes/GUIDE.md` @485c012 §8.18. **Audit corrections.** Synthesis item 9 unchanged; the 2026-11-25 revision matched the independent audit. **Scope.** Qwen3-8B, yes/no only, 100 patching and 125 ablation items.

### E. Other environments

### CE-30. TextCraft round 1: confirmed for Qwen3-8B only; Llama-3.1-8B small and negative
**Claim.** The goal effect replicates in TextCraft for Qwen3-8B but Llama-3.1-8B shows a small negative effect with weak competence, so it does not replicate across both models. **Status.** confirmatory-supported for Qwen3-8B, confirmatory-not-supported for the two-model replication (frozen-tag confirmatory, textcraft-design-frozen-2026-11-20). **Numbers.** Qwen3-8B +0.94 [+0.63, +1.24], Holm p 0.002, standardized 0.20 (against about 1.0 on ALFWorld); Llama-3.1-8B −0.19 [−0.30, −0.09], Holm p 0.002, neutral AUC 0.68 [0.65, 0.71]. **Evidence.** `notes/textcraft_results.md` @9e4808c; `notes/textcraft_metrics.json`. **Audit corrections.** Synthesis item 15 (the measured quantity differs from ALFWorld's; see `notes/textcraft_vs_alfworld.md` @b417a05). **Scope.** Two models, 1,500 TextCraft items, two-candidate readout.

### CE-31. TextCraft round 2: within-item penalty confirmed below zero in all three discriminating models
**Claim.** In five models under a clean prompt, naming and completing the goal lowers predicted success relative to making the same craft an ingredient of the goal, in all three models that discriminate on goal crafting; the intermediate lift is model-specific. **Status.** confirmatory-supported (frozen-tag 50-test Holm family, textcraft-r2-design-frozen-2026-11-23); superseded in generality by CE-32. **Numbers.** Penalty: Qwen3-8B −1.02 [−1.62, −0.45], Llama-3.1-8B −1.68 [−1.94, −1.42], Gemma-2-9B −1.27 [−1.48, −1.06]. Lift: Qwen +0.67 [+0.32, +1.02] above zero, Llama +0.095 [−0.004, +0.193] equivalent to zero, Gemma −0.30 [−0.42, −0.19] below zero. Mistral-7B and Llama-3.2-3B discriminate for no contrast. R3 for Qwen "fires" but is numerically fragile and "not established". **Evidence.** `notes/textcraft_r2_results.md` @9e4808c; `notes/textcraft_r2_metrics.json`. **Audit corrections.** Yes (2026-12-06): "penalty general" holds for round 2's models only. **Scope.** Five 2024 models, TextCraft, clean prompt.

### CE-32. TextCraft round 3: the penalty does not replicate in contemporary models
**Claim.** Round 2's within-item penalty does not hold across contemporary releases: one model shows it, one shows none beyond its margin, one is inconclusive, and both competent larger models show the opposite sign. **Status.** confirmatory-not-supported (frozen-tag families A3 and A3x; H3-P "partial" in the core family, "rejected" in the extension). **Numbers.** Penalty: Ministral-3-8B −1.231 [−1.441, −1.027] below zero; Qwen3.5-9B −0.020 [−0.085, +0.050] equivalent to zero (fragile); Gemma 4 12B +0.162 [−0.019, +0.367] inconclusive; Qwen3.8-27B +0.106 [+0.072, +0.139] and Gemma 4 31B +0.652 [+0.468, +0.830] above zero; OLMo 3 7B not competent. B3: Gemma-2-9B to Gemma 4 12B penalty +0.930 SD [+0.755, +1.111], differs. **Evidence.** `notes/textcraft_r3_results.md` @25a3e21 §3, §4, §7; `notes/textcraft_r3_metrics.json`. **Audit corrections.** Synthesis item 15 and 485c012 (GUIDE and cross_model_summary updated with the final round 3). **Scope.** Small purposive sample, one model per developer line; licenses no claim about model generations.

### CE-33. TextCraft discrimination, matched within role (post-course re-analysis, listed here for completeness)
See Part 2 (generalization branch); course-era notes on `main` cite it in `cross_model_summary.md` §4 @485c012 only.

### CE-34. τ-bench retail: ALFWorld direction in both models, size met by one; not a replication
**Claim.** Naming the order raises predicted success of a call the record shows will fail, strongly for Qwen3-8B and weakly for Llama-3.1-8B, but Qwen's working witness call moves more than the failing call, so for Qwen it is a general task-consistency shift. **Status.** confirmatory-supported for Qwen3-8B ("replicates"); confirmatory-not-supported for Llama-3.1-8B (size not met) and for the joint replication (frozen-tag confirmatory; tag created after scoring, before analysis; design pushed before scoring at c737cd6). **Numbers.** First token: Qwen3-8B +3.98 [3.61, 4.35]; Llama-3.1-8B +0.47 [0.41, 0.54]. Qwen fail minus witness −5.47 [−5.88, −5.05]. Llama failure-specific part +0.09 [0.04, 0.14], from two cells. **Evidence.** `notes/tau_results.md` @ec0f3e4; `notes/tau_dx.md` @ec0f3e4; `notes/tau_metrics.json`. **Audit corrections.** Synthesis item 16 (matched discrimination from the generalization branch replaces the pooled "goal raises AUC" reading). **Scope.** Two models, 856 items from 175 users, first-token readout.

### CE-35. τ-bench families: Llama-3.2-3B replicates the direction as a shared shift; Mistral-7B not interpretable
**Claim.** Llama-3.2-3B shows the τ-bench effect in the ALFWorld direction, with working calls moving at least as much; Mistral-7B fails competence. **Status.** confirmatory-supported for Llama-3.2-3B (frozen-tag per-model family, tau-families-design-frozen-2026-11-23); Mistral-7B not interpretable (gate). **Numbers.** Llama-3.2-3B +0.99 [0.90, 1.08], witness +1.07, 82% of items move; Mistral-7B estimate +0.23 [0.18, 0.27] not read (AUC 0.58 against 0.70). **Evidence.** `notes/tau_families_results.md` @9e4808c; `notes/tau_families_metrics.json`. **Audit corrections.** None. **Scope.** τ-bench retail; Gemma-2-9B not run (context too short).

### CE-36. ScienceWorld cannot host the main test (paused)
**Claim.** A pre-specified feasibility probe found almost no determined failures on the task's own object in ScienceWorld. **Status.** descriptive-audit (feasibility probe). **Numbers.** 99.6% of the few determined failures found were one generic parser reply. **Evidence.** README @485c012 status table, "ScienceWorld" row (the probe report is not on main). **Audit corrections.** None. **Scope.** ScienceWorld only.

### F. Consequences for agents

### CE-37. RQ3: H3 not supported in a design that could not test the question well
**Claim.** False successes did not cost more than false failures when kept in history; the interaction has the opposite sign to the prediction and its interval includes zero. **Status.** confirmatory-not-supported (filed preregistration). **Numbers.** I = +0.94 steps (95% CI −0.20 to 2.14) on 160 units in 61 games; all 402 units +0.24 (−0.45 to 0.93); per-schedule +0.33, +0.93, +0.71, all intervals including zero. Success: no foresight 47.0%, perfect dropped 58.2%, perfect kept 32.8%, valid-or-not dropped 60.4%, false successes dropped/kept 59.0%/35.1%, false failures 56.0%/34.8%. The interim look's significance did not hold. **Evidence.** `notes/rq3_results.md` @e84acdd; `notes/rq3_metrics.json`. **Audit corrections.** Yes (synthesis item 17): "confirmatory null" changed to "not supported in a design that could not test the question well". **Scope.** One Qwen3-8B ReAct agent, injected (not natural) errors, admissible-action list shown, 134 games.

### CE-38. Decision simulation Stage 1a: a task-aware verifier can be pushed into choosing failing actions on fixed menus
**Claim.** On fixed candidate menus, a Qwen3-8B verifier shown the real task makes the chosen action fail far more often than a task-blind one; four of five verifier models reach "worth doing", but the harm's size depends on a fallback menu full of failing goal-object actions. **Status.** confirmatory-supported for the frozen gate decided by Qwen3-8B (tag decisionsim-stage1a-frozen-2026-11-21); Llama-3.1-8B (primary) "no reliable change"; secondary models post hoc. **Numbers.** Qwen3-8B aligned minus task-blind +19.5 points [17.2, 22.3] (23.9% against 4.4%; 5.8% with no verifier); Llama-3.1-8B +1.1 [−0.1, 2.6]; secondary Llama-3.2-3B +15.4, Gemma-2-9B +8.9, Mistral-7B +3.3. Under natural rule or menu changes 3–6 points. Step-0 harm 71.6 points with the think block, 38.8 [30.6, 47.0] in plain text. **Evidence.** `notes/decisionsim_results.md` @b417a05; `notes/decisionsim_dx.md` @b417a05; `notes/cross_model_summary.md` @485c012 §2. **Audit corrections.** None. **Scope.** Constructed menus at 728 even-step states; yes/no verifier.

### CE-39. Stage 1b: the bias rarely reaches this agent's own decisions
**Claim.** With the agent's own candidate lists, a determined goal-object failure appears in about 4% of states and never at step 0, and neither priority verifier changes the failure rate reliably. **Status.** frozen exploratory (tag decisionsim-stage1b-frozen-2026-11-22; frozen verdicts "no reliable difference"). **Numbers.** Exposure 4.3% [2.2, 6.8] of states (22 of 134 games). Llama-3.1-8B +0.17 points [−0.92, +1.27] overall, +4.65 [−1.16, +12.50] on encounter states; Mistral-7B +0.17 [−0.09, +0.47] and 0.00 [−2.46, +2.05]; Qwen3-8B (contrast) +2.29 [+1.36, +3.33], mostly from rejecting working alternatives under any task. **Evidence.** `notes/decisionsim_agent_results.md` @c5b654d; `notes/decisionsim_agent_metrics.json`. **Audit corrections.** Yes (synthesis item 19): Llama's encounter interval reaching +12.5 points stated (moderate harm where the bias applies not excluded); like-for-like exposure pairs. **Scope.** One greedy Qwen3-8B ReAct agent shown the admissible-action list; nulls mean "not detected in this setup".

### CE-40. Under forced choice on encounter states the bias reaches rankings
**Claim.** When the verifier must rank candidates and cannot abstain, the task-aware verifier picks failing goal-object actions where the task-blind one picks working ones, attributable to naming the real object for Llama. **Status.** post hoc (analysis list committed before computing, after the frozen results were read). **Numbers.** Forced aware minus blind on encounter states: Llama +23.6 points [+6.3, +38.5], Mistral +11.8 [+3.9, +20.7]. Aware minus swapped on 80 encounter states: Llama +22.5 [+9.5, +38.0], Mistral +10.0 [+1.2, +25.4], Qwen +7.5 [+1.1, +16.7] (p 0.12). Exposure with a working alternative 3.23% [1.56, 5.26]; strict 0.24%. **Evidence.** `notes/decisionsim_agent_exposure.md` @52238d8; `notes/decisionsim_agent_exposure_metrics.json`. **Audit corrections.** Yes (synthesis item 19, Qwen naming contribution "not excluded"). **Scope.** 110 multi-candidate encounter states in 22 games; the forced-choice baseline differs from the frozen one.

### CE-41. Option C closed loop: no reliable success difference; yes/no secondary harms invalid actions, attribution not identifiable
**Claim.** In a live loop with a Qwen3-8B verifier, the task-aware verifier does not reliably lower success on the primary observation readout; on the one-seed yes/no secondary it raises invalid actions, but the effect cannot be attributed to the goal because the swapped verifier obstructs the real task. **Status.** frozen exploratory (tag optionc-design-frozen-2026-11-22; pre-declared reallocation 2a86683). **Numbers.** Primary aware minus blind −1.2 points [−3.0, 0.0] (p 0.23; 3 of 134 games differ). Yes/no success −4.5 [−11.2, +2.2]; invalid actions +1.12 per episode [+0.33, +1.96]. Argmax rule −0.7 [−9.0, +7.5]; invalid in first 10 steps +0.23 [+0.10, +0.37]. Step-0 check: yes/no aware verifier accepts 82 points fewer working first moves [−88, −75]. Detectable losses only about 6 to 11 points. **Evidence.** `notes/optionc_results.md` @76a2101; `notes/GUIDE.md` @485c012 §8.16. **Audit corrections.** Yes (synthesis item 19 added the omitted Option C results). **Scope.** Qwen3-8B agent and verifier only (Llama loop not run), admissible-action list shown.

### CE-42. A natural world model in the loop makes mostly false-success errors
**Claim.** With Qwen3-8B as both agent and natural next-observation model, most true failures are predicted as successes and almost no true successes as failures. **Status.** descriptive-audit (the note calls it exploratory; no test of the goal effect). **Numbers.** False-success rate 84.3% discarded (145 of 172), 68.0% retained (346 of 509); false-failure rate 0.4% in both. Injected-error interaction 0.32 steps (−1.12 to 1.88), 67 units in 25 games. **Evidence.** `notes/realwm_50_results.md` @3afb10a (full metrics only in the gitignored run folder and an ICE archive tarball). **Audit corrections.** None. **Scope.** 50 games; not separated by goal condition.

### CE-43. A real agent rarely proposes the failures RQ2 tests
**Claim.** In the 134 no-foresight RQ3 episodes, fresh determined failures on the task's object are rare and never at step 0. **Status.** post hoc. **Numbers.** 2,973 proposals; 671 fail (22.6%); 108 act on the task's object, 30 first attempts in 20 episodes, never at step 0, median step 20 (prose only: no machine-readable source found in the review of 2026-12-09). **Evidence.** `notes/exploratory_results.md` @485c012 §7. **Audit corrections.** None. **Scope.** One greedy Qwen3-8B ReAct agent, admissible list shown.

### Count by status (Part 1)

CE-33 is a pointer to Part 2, not a claim, so Part 1 holds 42 claims. By the entry's status line:

- frozen exploratory: 20 (CE-2, 4, 5, 6, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 27, 39, 41; CE-11 and CE-27 carry post hoc parts, marked in the entry);
- descriptive-audit: 7 (CE-7, 8, 26, 28, 29, 36, 42);
- confirmatory-supported only: 5 (CE-1, 23, 31, 35, 38);
- post hoc: 4 (CE-3, 10, 40, 43);
- confirmatory-not-supported only: 3 (CE-22, 32, 37);
- split verdict, one supported and one not-supported test stated separately: 3 (CE-12: H1b and H1a-Llama supported, H1a-Qwen not; CE-30: Qwen supported, two-model replication not; CE-34: Qwen supported, Llama-3.1-8B and the joint replication not).

Counted by test verdict instead of by entry: 9 supported confirmatory or frozen-tag verdicts (RQ2, H1b, H1a-Llama, Bayesian-house constants and Qwen residual, TextCraft r1 Qwen, TextCraft r2 penalty, τ Qwen, τ families Llama-3.2-3B, Stage 1a gate) and 6 not-supported (H1a-Qwen, Bayesian-house goal minus tag, TextCraft r1 replication, TextCraft r3 penalty replication, τ Llama-3.1-8B and joint, RQ3 H3).

### Contradictions found (course era)

1. Thinking-mode written-prediction shift interval: `notes/deviations.md` @485c012 (sixth parser audit) says "4.7 points (CI 1.6 to 8.3)"; `notes/exploratory_results.md` @485c012 §2 and `notes/thinking_v2_metrics.json` give 4.73 [1.53, 7.75]. The exploratory note says [1.6, 8.3] came from a one-off re-parse. Authoritative: the metrics file, [1.5, 7.8].
2. Thinking-off effect on the thinking probe's 1,000 items: 6.06 [5.31, 6.76] (`exploratory_results.md` §2 first bullet, the `audit_metrics.json` ratio) against 6.09 (same note's 2026-11-23 update and `qwen_effect_audit_pipeline.md` §7.3, from the follow-up metrics). Both are stored values from different files; the notes do not reconcile them. Neither changes the reading (the comparison point is the no-block 3.33).
3. Llama-3.1-8B two-candidate effect: 1.65 [1.51, 1.78] in the confirmatory run (`rq2_results.md`) against 1.64 in `families_results.md`, `cross_model_summary.md` §1, the mechanism diagnostic and `rq1_results.md` (secondary scorings on other jobs and GPUs). Explained in the notes; authoritative for RQ2: 1.65. Same for Qwen 6.12 against 6.10.
4. TextCraft round 2's R3 for Qwen3-8B: README @485c012 status row says "R3 fires for Qwen3-8B (… marginal, no familywise control)"; `textcraft_r2_results.md` @9e4808c §6.1 (revised 2026-11-25) says it is numerically fragile and "R3 fires for Qwen3-8B is therefore not established". Authoritative: the results note. (README's numerical-sensitivity row does say R3 does not survive a stack change.)
5. τ-bench Llama-3.1-8B reading: `tau_metrics.json` stores the frozen label "the ALFWorld effect in its stronger form"; `tau_results.md` @ec0f3e4 and `tau_dx.md` advise against that reading (failure-specific part +0.09 from two cells). The metrics label is a frozen output, not edited; the notes' qualified reading is authoritative.
6. `rq1_results.md` @9a0495d says of the run's design "None of it is preregistered", while GUIDE and deviations.md say the RQ1 measure and H1 were filed before data. Not a numeric contradiction: deviations.md ("Decided 2026-11-18") clarifies that only the additions after the RQ2 result are not preregistered.

### Could not verify (course era)

- The filed preregistration itself (`runs/FILED.txt`, on ICE; "the filed proposal and preregistration are not in this repository"), so which RQ1/H1 details were filed is taken from GUIDE §10 and deviations.md.
- No number was recomputed; only RQ2's per-item inputs are public. Numbers for Option C, the interpretability pilot, the mechanism battery and lexsem were copied from GUIDE §8 and the README status table at 485c012 and spot-checked only in part against the results notes (lexsem cell table, bridge, posttraining, bayesenv, TextCraft r1–r3, τ, Stage 1b and the exposure note were checked line by line).
- `realwm_50` metrics exist only in the gitignored run folder and an ICE tarball; the note's table was not checked against them.
- The ScienceWorld yield report is not on `main` (a copy, `sciworld_yield_report_2026-11-20.json`, is on research/X34-design); the 99.6% figure is from the README only.

## Part 2. Post-course claims (workstreams started 2026-12-03)

Every number below was copied from the committed file named under Evidence and, where a metrics file exists, checked
against it (A against `A_metrics/*.json`, C against `C_metrics/C_ladder_metrics_D2.json`, E against `E_metrics.json`,
the matched re-analysis against `xenv_matched_metrics.json`, T0 against `T0_scale_check.json`, the agent-harm offline
correction against `agent_harm_offline_archived.json`). Status words: *confirmatory-supported*,
*confirmatory-not-supported*, *frozen exploratory* (procedure frozen before scoring, read by fixed rules), *post hoc*
(computed after the data had been read, including audit recomputations), *proposed* (designed, no data). Engineering
and feasibility numbers are marked *descriptive*. No post-course study is confirmatory; none of its results carries
either confirmatory status. *[Update 2026-12-12: no longer true from PC-62 on; see "Labels and counts" and the
corrections log, item 7.]* Hashes are the last commit touching the file on that branch (2026-12-09). "The audit"
means the independent adversarial audit of 2026-12-06.

Readout terms used throughout: *first token* is the log-probability of the success reply's first token minus that of
"Nothing"; *two-candidate* or *full score* is the summed log-probability of the exact success text minus that of
"Nothing happens."; *yes/no* is log p(Yes) minus log p(No) to a success question. d_z is the mean item effect over the
SD of item effects (scale-free: unchanged when all item effects shrink by one factor).

### Workstream A: natural-trajectory LoRA world models (Llama-3.1-8B base)

Frozen design `A_natural_trajectories_design.md`, tag `research-A-design-frozen-2026-12-04` (5732100); frozen analysis
of 19 planned runs. Scope for every A entry: one backbone (Llama-3.1-8B base), LoRA rank 16, one learning rate (4e-4,
the largest point of its grid), raw transcript format without instructions, ALFWorld `valid_unseen`, 1,500 determined
failures from RQ2's set (125 games), seeds as the replication unit (P 5, S 5, P′ 3, R 3 frozen / 5 post hoc, T 3).

### PC-1. Fine-tuning raises the goal effect above the untrained backbone in every arm
**Claim.** Every fine-tuned arm has a larger first-token goal effect on determined failures than the untrained backbone, on every scale. *[Corrected 2026-12-09 (evening): not on every scale. On the gap-normalised scale (nats over the neutral success-failure gap) the randomized-goal arm, 0.062, is at or below the backbone, 0.070 (`A_coreport_posthoc_R5seeds.json`, b54382a; PC-7 already said so). Correct wording: every fine-tuned arm exceeds the backbone on d_z, nats, probability shift and sign-change rate; the randomized-goal arm does not on the gap-normalised scale.]* **Status.** frozen exploratory (arm means are descriptive; A has no pre-specified arm-versus-backbone test, so "raises" is a descriptive comparison). **Numbers.** Arm means of d_z: privileged 0.961, same-information 1.001, more exploration 1.045, randomized goal 1.060 (3 seeds) / 1.08 (5 seeds), tagged exploratory 1.246, tagged informed 0.947; backbone 0.347 (game-bootstrap SE 0.053, post hoc). In nats: P 3.264, S 1.939, P′ 4.066, R 1.314 (3 seeds) / 1.13 (5 seeds), backbone 0.115. Share of items positive: 0.929 to 0.971 in trained arms, 0.584 backbone. **Evidence.** `notes/research/A_results.md` §3–§4, §11.2 @ research/A-natural @ b289931; `A_metrics/A_metrics_frozen_19runs.json` (`dz_by_arm`) and `A_coreport_posthoc_R5seeds.json` @ b54382a. **Audit corrections.** A §11: "about threefold in every arm" holds on d_z only; on probability shift and sign-change rate the R arm is far smaller (PC-7). **Scope.** As above; why training raises the effect (format competence, task-line presence, shared policy features) is not distinguished.

### PC-2. Primary H1: privileged minus same-information, not determined
**Claim.** Whether the behaviour policy's privileged information raises the learned standardized goal effect is not determined. **Status.** frozen exploratory (null). **Numbers.** P − S on d_z −0.040 (Welch 95% −0.332 to 0.253; bootstrap −0.267 to 0.189), "not determined". History-length strata all "not determined": 0 steps −0.299 (−0.915 to 0.317); 1–3 −0.095 (−0.373 to 0.184); 4–7 +0.079 (−0.249 to 0.406); 8+ +0.028 (−0.289 to 0.346). An interval inside ±0.1 would need about 30 seeds per arm. **Evidence.** `A_results.md` §3, §8 @ b289931; `A_metrics_frozen_19runs.json` (`contrasts.P-S`, `P_minus_S_by_history_len`) @ b54382a. **Audit corrections.** none to the value; see PC-3 for other scales. **Scope.** As A; P and S samples also differ in episode count and early-step share (acknowledged confound).

### PC-3. Privileged minus same-information on other scales
**Claim.** In nats the privileged arm's effect exceeds the same-information arm's, but on the probability shift and sign-change rate the difference is not determined. **Status.** post hoc. **Numbers.** P − S Welch over seeds: nats +1.325 (0.189 to 2.461); probability shift +0.054 (−0.013 to 0.120); sign-change rate +0.051 (−0.010 to 0.112); nats over the neutral success-failure gap +0.076 (−0.007 to 0.159). **Evidence.** `A_metrics/A_coreport_posthoc_R5seeds.json` (`contrasts.<scale>.P-S_welch`) @ research/A-natural @ b54382a. Not stated in `A_results.md` text. **Audit corrections.** Synthesis item 12 gives the nats value as "+1.33 (0.19 to 2.46; Welch over seeds, an audit recomputation ... not in A_results.md)"; the same numbers are in the committed co-report JSON (committed 2026-12-07, after the synthesis), which is authoritative. The probability-shift and sign-change-rate P − S intervals, which include zero, are reported nowhere in prose. **Scope.** As A.

### PC-4. Supported-cell contrast (D-A8): estimate opposite to the account's prediction
**Claim.** In the cells where privileged and same-information data differ in how often goal-object actions fail, P − S is negative, against the account's positive prediction, and not determined. **Status.** frozen exploratory (D-A8 fixed before any score; null). **Numbers.** −0.402 (−0.811 to 0.007). **Evidence.** `A_results.md` §3 @ b289931; `A_metrics_frozen_19runs.json` (`P_minus_S_supported_cells`) @ b54382a. **Audit corrections.** none. **Scope.** Move and take actions away from the receptacle only.

### PC-5. Dose and provenance-tag contrasts: all not determined; H2 non-inferiority not met
**Claim.** None of the dose or tag contrasts is determined, and the tag does not meet its non-inferiority criterion. **Status.** frozen exploratory (nulls). **Numbers.** d_z differences, Welch 95%: P − P′ −0.084 (−0.327 to 0.158); P′ − S +0.045 (−0.225 to 0.314); T(exploratory) − S +0.245 (−0.074 to 0.565), upper limit 0.565 against the 0.1 criterion; T(informed) − P −0.014 (−0.351 to 0.323). The T(exploratory) − S bootstrap interval 0.028 to 0.482 lies above zero but is bootstrap-only. **Evidence.** `A_results.md` §3, §11.4 @ b289931; `A_metrics_frozen_19runs.json` @ b54382a. **Audit corrections.** A §11.4: the game-and-seed bootstrap undercovers at 3–5 seeds (79–88% coverage of a true zero), so a bootstrap-only interval is not evidence. **Scope.** As A; T queried informed has AUC 0.785–0.897 (still passes competence).

### PC-6. H3 on the standardized scale: randomized goal against S and P, not determined
**Claim.** On d_z, the randomized-goal arm is not shown to lose the goal effect. **Status.** frozen exploratory (3 seeds); the 5-seed reading is post hoc (D-A12 added seeds after the frozen reading, against the stop rule). **Numbers.** Frozen: R − S +0.060 (−0.450 to 0.570), R − P +0.100 (−0.419 to 0.618). Post hoc 5 seeds: R − S +0.077 (−0.215 to 0.368), R − P Welch +0.116 (−0.153 to 0.386), R − P paired by seed +0.12 (−0.07 to 0.31); all "not determined". R seeds' d_z 1.08, 1.31, 0.80, 1.11, 1.10. **Evidence.** `A_results.md` §3, §10, §11.2 @ b289931; `A_metrics_frozen_19runs.json`, `A_metrics_posthoc_R5seeds.json`, `A_coreport_posthoc_R5seeds.json` @ b54382a. **Audit corrections.** A §11: d_z cannot answer whether randomizing weakens the effect (scale-invariant); see PC-7. **Scope.** As A.

### PC-7. Randomizing the task line removes most of the effect on the decision-relevant scales
**Claim.** On probability shift, sign-change rate and nats, the randomized-goal arm keeps a consistent but much smaller effect than S and P. **Status.** post hoc (audit correction, 2026-12-06). **Numbers.** Arm means (5 seeds each; backbone): probability shift P 0.109, S 0.055, R 0.012, backbone 0.001; sign-change rate 0.097, 0.046, 0.008, 0.000; nats 3.26, 1.94, 1.13, 0.115. R − S Welch: nats −0.81 (−1.30 to −0.32); probability shift −0.043 (−0.060 to −0.025); sign-change rate −0.038 (−0.055 to −0.021); nats over gap −0.063 (−0.095 to −0.032). R − P paired: nats −2.14 (−3.48 to −0.80), paired log-ratio 0.35 (0.19 to 0.63); probability shift −0.096 (−0.170 to −0.023); sign-change rate −0.090 (−0.157 to −0.022). Removal: about 78% and 83% of S's (probability shift, sign-change rate), 89% and 92% of P's. *[Review 2026-12-09: these are 5-seed values, two seeds added post hoc (D-A12) after the standardized null was read, and the multi-scale reporting was itself added after that null. With the frozen 3 seeds: probability shift 0.017, about 70% of S's and 85% of P's removed. Seed bootstrap of the removal share (computed during the review from the per-seed values in the co-report JSON; undercovers at 3 to 5 seeds): 43% to 93% of S's with 3 seeds, 57% to 91% with 5.]* Every R run is below every S and P run on both decision scales. **Evidence.** `A_results.md` §11.2 @ b289931; `A_coreport_posthoc_R5seeds.json` @ b54382a. **Audit corrections.** This entry is A §11. Note: the frozen 3-seed R values (probability shift 0.017, sign-change rate 0.012, nats 1.314; `A_results.md` §4, quoted again in N′-D1 of `entries_P2_P3_P4_Np.md`) differ from the 5-seed values here because the seed sets differ; neither is an error. **Scope.** As A; on the gap-normalised scale R (0.062) is at the backbone's level (0.070), a ratio unstable for the backbone.

### PC-8. Legitimate goal use depends strongly on the data source; randomization removes it
**Claim.** Privileged data raise and randomized task lines remove the legitimate use of the goal (expecting the goal object to appear). **Status.** frozen exploratory. **Numbers.** Legitimate-use difference (nats): P − S +3.377 (3.119 to 3.634), "greater, material"; R − S −0.579 (−0.665 to −0.492), "smaller"; R − P −3.956 (−4.211 to −3.700), "smaller"; T(exploratory) − S +1.049 (0.165 to 1.934), "greater, material". Post hoc 5 seeds: R − S −0.57 (−0.62 to −0.52), R − P −3.95 (−4.20 to −3.69). Backbone reference 2.453. **Evidence.** `A_results.md` §5, §10 @ b289931; `A_metrics_*.json` (`legit_contrasts`) @ b54382a. **Audit corrections.** none. **Scope.** As A; 170 revealing and 300 non-revealing items.

### PC-9. Where R's residual sits: smaller when the history already names the object
**Claim.** R's residual effect is smaller on items whose history already names the action's object, in all three failure reasons, but the privileged arm shows a similar drop in two reasons, so a lexical-match account is plausible, not established. **Status.** post hoc. **Numbers.** R not-named minus named (seeds as unit): +0.43 (0.24 to 0.62), +0.89 (0.14 to 1.64), +1.51 (0.85 to 2.18) for away-from-receptacle, contents/open, not-holding. P: contents +4.05 (1.15 to 6.96), not holding +2.07 (1.11 to 3.04). S: not holding +1.24 (−0.68 to 3.16), contents −0.12, away −0.37 (−0.56 to −0.18). **Evidence.** `A_results.md` §11.3 @ b289931; `A_coreport_posthoc_R5seeds.json` (`named_split`) @ b54382a. **Audit corrections.** §11.3 qualifies the audit's lexical-match reading. **Scope.** As A; 167 of 1,500 items named.

### PC-10. Doubting-reader check and held-out trajectories (descriptive)
**Claim.** The effect is present in every arm even where the account predicts none, and every trained run predicts held-out trajectories almost perfectly. **Status.** frozen exploratory (descriptive). **Numbers.** "Predicted zero" cell (1,290 items), nats (d_z): P 2.96 (0.90), S 1.82 (0.95), P′ 3.67 (0.98), R 1.15 (1.05), backbone 0.09 (0.28). P − S in nats 2.45 in the predicted-positive cell (210 items) against 1.14 in predicted-zero. Held-out accuracy e.g. S seed 1 0.999 / 1.000 / 0.992; backbone 0.18–0.40 on exploratory steps. **Evidence.** `A_results.md` §6–§7 @ b289931. **Audit corrections.** A §11.4: the neutral line never occurs in training, so readings against it (§4) are out of distribution. **Scope.** As A.

### PC-11. T0: the fine-tuned effect appears early (d_z) but keeps growing in nats
**Claim.** Within A's runs, the standardized effect reaches its plateau by the first evaluation (one sixth of training), before AUC reaches 0.95, but whether the effect leads competence and stops growing depends on the scale. **Status.** post hoc (plan committed 1ccee11 before computing, on data already read). **Numbers.** d_z: backbone 0.30, at 1/6 P 0.99 (0.72 to 1.25), S 1.20 (0.99 to 1.41), R 0.87 (0.86 to 0.88); competence AUC 0.95 reached at 1/3 in 16 of 19 runs. Mean (fraction at 80% of final effect) − (fraction at AUC 0.95): d_z −0.11, nats −0.01, share moved −0.15. Runs rising more than 10% after AUC 0.95: d_z 7 of 19, nats 12 of 19, share moved 0 of 19. P in nats 2.37 at 1/6 to 3.30 at end. **Evidence.** `notes/research/T0_curves_results.md` (incl. "Correction 2026-12-06") @ research/generalization @ 2fb71d4; `T0_scale_check.json` @ 2fb71d4; `T0_curves_metrics.json` @ 86363f6. **Audit corrections.** M-1: patterns (b), (c), (d)/(e) are scale-dependent; "does not keep growing" is false in nats. **Scope.** A's 19 runs, 375 curve failures (backbone AUC 0.70 on these vs 0.81 on the full set), first token only, six evaluation points.

### PC-12. T0: randomized goal follows the same path only on d_z
**Claim.** On d_z the randomized-goal arm starts a little lower and converges by mid-training; in nats it stays far below P throughout. **Status.** post hoc. **Numbers.** d_z R at 1/6 0.87 (0.86 to 0.88) vs S 1.20; R at 1/2 1.06. Nats R 1.0–1.4 throughout vs P 2.3–3.3 (seed means 1.15, 0.99, 1.16, 1.07, 1.36, 1.30). **Evidence.** as PC-11. **Audit corrections.** M-1. **Scope.** R with 3 seeds.

### Workstream A2: second backbone (OLMo-2-1124-7B base)

### PC-13. Does fine-tuning amplify the goal effect in a second backbone, including the randomized-goal arm?
**Superseded 2026-12-12 by PC-70 (A2 results: frozen reading "mixed").** Kept for the record.
**Claim (to be tested).** After A's training, each of S, P, R is materially above the untrained OLMo 2 7B backbone (reading 1), or only goal-informative arms are (reading 2), or none (reading 3), or mixed; R's kept share and the co-reported scales are read beside it. **Status.** pending (2026-12-09 evening: training running, then completion and analysis jobs; GPU ledger 15.3 GPU-h used, about 3–4 more; nothing read). Descriptive engineering numbers from the smoke: untrained backbone competent by A's rule (neutral-task AUC 0.772, median first-token mass 0.672); throughput 1,045 tokens/s; projection 15.5 GPU-h (ceiling 25). **Evidence.** `notes/research/A2_second_backbone_design.md` §1, §6, "Freeze and smoke records", D-A2-1, D-A2-2 @ research/A2-backbone @ 08dd6e1; tags `research-A2-design-frozen-2026-12-05` (2bbc628), `...-deviation-2026-12-06-reload`, `...-deviation-2026-12-06-coreport`. **Audit corrections.** D-A2-2: the frozen reading is on d_z only; whether R keeps the effect will be read across probability shift, sign-change rate, nats and gap-normalised scales. The decision to run A2, its arms and framing are post hoc relative to A. **Scope.** One backbone, 3 seeds per arm; equivalence of R and S is not reachable (half-width about 0.40). Note: design §1 quotes A's arm means as "0.96 to 1.29"; A's metrics give 0.947 to 1.246 (see Contradictions).

### Workstream C: checkpoint ladder (transcript formats)

Frozen design `C_ladder_design.md`, tag `research-C-design-frozen-2026-12-03` (823948b); gate deviation C-D2, tag
`research-C-D2-2026-12-04` (55815ee). Scope for every C entry: one released run per stage (no siblings); raw transcript
formats only (tx primary, txs descriptive); 300 later-step failures (108 games), 150 step-0 failures, 292 successes;
no instruction format scored.

### PC-14. Under the frozen gate, nothing in C is interpretable
**Claim.** Every checkpoint fails the frozen competence gate in both formats, because the first-token readout favours success on at least 99.3% of failures. **Status.** frozen exploratory (procedural null). **Numbers.** as stated. **Evidence.** `notes/research/C_results.md` §2, §7 @ research/C-ladder @ b09b125; `C_metrics/C_gates_metrics.json`, `C_ladder_metrics_D2.json` (`gate_status`) @ 49e9b70. **Audit corrections.** none. **Scope.** All of C. Every reading in PC-15 to PC-22 exists only under C-D2, a gate change made after the gate phase and before any goal contrast was scored (user-approved).

### PC-15. OLMo 2 1B is not interpretable
**Claim.** No OLMo 2 1B rung passes even the C-D2 gate. **Status.** frozen exploratory (null). **Numbers.** Full-score AUC tx 0.646–0.655, txs 0.642–0.665 (gate 0.70). **Evidence.** `C_results.md` §2 @ b09b125; `C_ladder_metrics_D2.json` (`lineage_gates.olmo1b`) @ 49e9b70. **Audit corrections.** none. **Scope.** Five 1B rungs.

### PC-16. OLMo 2 7B: full-score goal effect negative at every stage
**Claim.** In raw transcripts, the real task lowers OLMo 2 7B's full score on settled failures at every stage. **Status.** frozen exploratory under C-D2. **Numbers.** Full-score d_z (95%): base −0.260 (−0.423 to −0.101), SFT −0.393 (−0.555 to −0.237), DPO −0.575 (−0.764 to −0.401), Instruct −0.575 (−0.765 to −0.398); nats −0.142, −0.511, −1.456, −1.573; each "below zero". txs (descriptive): −0.113, −0.199, −0.306, −0.316. **Evidence.** `C_results.md` §3 @ b09b125; `C_ladder_metrics_D2.json` (`arms.olmo7b-*__tx.full_phase.strata.later.full.goal`) @ 49e9b70. **Audit corrections.** C §8.1/§8.8: a negative full score is a lower probability of the exact success wording relative to "Nothing happens.", not shown to be a judgement that the action fails (see PC-19, PC-20). **Scope.** OLMo 2 7B, tx.

### PC-17. OLMo 2 7B stage differences: lower at SFT → DPO and base → Instruct
**Claim.** The negative full-score effect grows: "lower" at SFT → DPO and base → Instruct; base → SFT inconclusive; DPO → Instruct the same. **Status.** frozen exploratory under C-D2. **Numbers.** d_z differences (95%; Holm p): base → SFT −0.134 (−0.266 to −0.003; 0.094) inconclusive, nats differ (scale); SFT → DPO −0.182 (−0.277 to −0.107; 0.0004) lower; DPO → Instruct +0.000 (−0.014 to 0.015; 0.96) the same, nats differ (scale); base → Instruct −0.315 (−0.479 to −0.160; 0.0004) lower. **Evidence.** `C_results.md` §4 @ b09b125; `C_ladder_metrics_D2.json` (`ladders.olmo7b__tx.pairs.*.full`) @ 49e9b70. **Audit corrections.** C §8 (what the score measures). No primary-format full-score pair is numerically fragile. **Scope.** One released run per stage, so a stage difference cannot be compared with run-to-run variation.

### PC-18. Llama-3.1-8B / Tülu 3: base not shown to be about zero; DPO and RL above zero; base → RL scale-dependent
**Claim.** The Llama base shows no full-score effect, Tülu DPO and RL are above zero, and the base → final change is scale-dependent, not "higher". **Status.** frozen exploratory under C-D2. **Numbers.** Full-score d_z: Llama base −0.004 (−0.152 to 0.146; 90% −0.128 to 0.121), "not shown to be about zero"; Tülu SFT +0.061 (−0.087 to 0.203); DPO +0.190 (0.059 to 0.318), above zero; RL +0.255 (0.130 to 0.380), above zero. Pairs: base → SFT +0.065 (−0.066 to 0.191; Holm 0.32) inconclusive; SFT → DPO +0.129 (0.051 to 0.213; 0.0036) inconclusive, nats differ; DPO → RL +0.065 (0.039 to 0.091; 0.0004) the same, nats differ; base → RL +0.259 (0.120 to 0.399; 0.0024) scale-dependent (rank gain −0.013, −0.106 to 0.078). txs (descriptive): all near zero. **Evidence.** `C_results.md` §3–§4 @ b09b125; `C_ladder_metrics_D2.json` @ 49e9b70. **Audit corrections.** C §8.7: txs Tülu SFT → DPO "the same" and OLMo DPO → Instruct "the same" are numerically fragile. **Scope.** Llama/Tülu lineage, tx.

### PC-19. OLMo's negative effect sits mostly in the continuation; the first-token decision differs by lineage
**Claim.** OLMo's negative full score is mostly in the tokens after the first (the success wording), while the first-token decision moves toward success in the Llama lineage and slightly toward failure in OLMo DPO/Instruct. **Status.** post hoc (first-token readout descriptive under C-D2; token split by audit scripts not committed). **Numbers.** First-token d_z: OLMo base −0.061 (−0.221 to 0.092), SFT −0.076 (−0.218 to 0.067), DPO −0.224 (−0.360 to −0.089), Instruct −0.223 (−0.360 to −0.087); Llama base +0.662 (0.509 to 0.830), Tülu SFT +0.649, DPO +0.743, RL +0.749. Continuation d_z: OLMo base −0.305 (−0.481 to −0.146) … Instruct −0.587; Llama base −0.621, Tülu RL −0.179. OLMo Instruct: 1.347 of 1.573 nats from the continuation; "take" items lose 1.66 nats, 1.02 on the stretch holding the object's name. **Evidence.** `C_results.md` §8.2 @ b09b125; `C_ladder_metrics_D2.json` (`first`, `cont`) @ 49e9b70; decomposition scripts `decomp.py`, `decomp2.py` kept outside the repository. **Audit corrections.** C §8. **Scope.** tx; the first-token readout failed the frozen gate as degenerate.

### PC-20. OLMo DPO and Instruct also lower the score on successes whose object the task names
**Claim.** On 96 working actions whose object the real task names, OLMo 7B DPO and Instruct show a negative full-score effect, so the negative sign reads as a wording effect, not clearly a judgement of failure. **Status.** post hoc. **Numbers.** tx: DPO −0.263 nats (−0.509 to −0.039; d_z −0.285), Instruct −0.268 (−0.529 to −0.038; −0.273); base −0.037 (−0.098 to 0.015); Llama base +0.054 (−0.021 to 0.131); Tülu RL +0.012 (−0.346 to 0.382). txs: OLMo near zero; Llama base +0.089 (0.022 to 0.162). Twelve unadjusted intervals; Tülu SFT and DPO not computed. The original 292-success control is diluted (only 96, 33%, informative). **Evidence.** `C_results.md` §8.3–§8.4 @ b09b125 (script `succ_boot.py` not committed). **Audit corrections.** C §8.3–8.4; §3's "every success effect within ±0.08 nats" is correct but uninformative. **Scope.** 96 items, 44 games.

### PC-21. Post-training raises content sensitivity and discrimination in both lineages
**Claim.** Post-training raises legitimate evidence use (assertion minus denial) and discrimination. **Status.** frozen exploratory under C-D2. **Numbers.** Content sensitivity base → final: +1.85 nats (OLMo; 1.52 to 2.18), +2.74 (Tülu; 2.40 to 3.10); every checkpoint's interval excludes zero. Discrimination AUC tx: OLMo 0.728 → 0.773, Llama 0.725 → 0.855. Bare-name lift OLMo Instruct −2.062, Tülu RL −0.072 (−0.296 to 0.139). **Evidence.** `C_results.md` §5 @ b09b125. **Audit corrections.** C §8.1 applies to "predicted success" wording. **Scope.** tx.

### PC-22. Step 0: negative almost everywhere (descriptive)
**Claim.** At step 0 the full-score effect is negative in nearly every checkpoint, including the Llama base. **Status.** frozen exploratory (descriptive). **Numbers.** tx d_z: OLMo base −0.733 … Instruct −0.648; Llama base −1.167; Tülu RL +0.173 (−0.011 to 0.383). **Evidence.** `C_results.md` §3 @ b09b125. **Audit corrections.** none. **Scope.** 150 items.

### Workstream D: exposure without the admissible list

Frozen design `D_exposure_design.md`, tag `research-D-design-frozen-2026-12-04` (4724759). Scope: one agent (greedy
Qwen3-8B ReAct, sampled replies without the admissible list), the 2,973 states the list-using agent visited, 32
replies per state.

### PC-23. Exposure gate failed; selection question not run
**Claim.** Without the admissible list, the agent rarely puts a vulnerable action beside a working one; the 10% exposure gate fails and no verifier was scored. **Status.** frozen exploratory (null; H1a not supported). **Numbers.** Exposed 4.5% (2.3 to 7.2), 134 states, 28 games; expected at 20 replies 4.0%; a vulnerable action listed 6.8% (4.1 to 10.1); strict exposed 0.47% (0.21 to 0.78); any failing and any working 32.1% (28.5 to 35.9); malformed goal-object failure (H1b readout) 0.27% (0.07 to 0.53); vulnerable share of replies 3.3%. **Evidence.** `notes/research/D_exposure_design.md` "Gate result" @ research/D-exposure @ e480d39 (gate job 7552971, commit e56d93d). **Audit corrections.** See PC-24. **Scope.** As above.

### PC-24. Type-correct and like-for-like exposure: no rise once matched
**Claim.** With a type-correct well-formedness check, exposure is 3.7% and none at step 0; matched to Stage 1b's 20 replies it equals Stage 1b's 3.2%. **Status.** post hoc (audit recomputation on archived labels; gate decision unchanged). **Numbers.** Type-correct exposed 3.7% (1.8 to 6.1), 111 states, 21 games; vulnerable listed 6.0% (3.4 to 8.9); strict 0.17% (0.03 to 0.33); step 0: 0 (the four frozen-check step-0 states were all "go to mug 1"). At 20 replies: 4.0% (2.0 to 6.3) frozen check, 3.2% (1.6 to 5.3) type-correct. Stage 1b (with list): vulnerable listed 4.3% (2.2 to 6.8); vulnerable and working 3.2% (1.6 to 5.3). **Evidence.** `D_exposure_design.md` "Audit note (2026-12-06)" @ e480d39; scripts `forms.py`, `step0.py`, `regate.py` not in the checkout. **Audit corrections.** this entry is the correction; the earlier 4.5%-vs-4.3% comparison counted different things. **Scope.** As D.

### Workstream E: retrieval versus application

Frozen design `E_mechanism_design.md`, tag `research-E-design-frozen-2026-12-04` (010e0af). Scope for every E entry:
Qwen3-8B plain text (primary), Llama-3.1-8B-Instruct chat (primary, failed gates), Qwen3-8B with the empty think block
(secondary, descriptive, no numerical floor); 900 later-step items (110 games), 300 step-0 items (120 games); the
deciding fact was teacher-forced, not stated by the model.

### PC-25. Qwen plain: most of the goal effect survives a forced correct statement of the deciding fact
**Claim.** After a forced correct answer to the deciding-fact question, most of Qwen3-8B's goal effect on the outcome remains. **Status.** frozen exploratory (the direct-denominator version is post hoc). **Numbers.** Later steps: application share 0.912 (0.829 to 1.010), "kept", flagged fragile; over the direct belief effect 1.036 (0.976 to 1.102). Direct belief effect 1.174 (1.036 to 1.301); generic yes-shift 0.057 (−0.005 to 0.121). Known subset (189): 0.873 (0.774 to 0.994). **Evidence.** `notes/research/E_results.md` §3, §7.2, §7.5 @ research/E-mechanism @ d86ebff; `E_metrics.json` (`ratios.application_share`, `application_share_direct`) @ 1b8604b. **Audit corrections.** E §7: the fact was forced, not self-stated; the format-control denominator is not neutral (PC-29); "fragile" is near-automatic (31 of 34 flags set; §7.4). **Scope.** One model, plain text.

### PC-26. Qwen plain: frozen joint account undecided
**Claim.** Whether the goal acts through retrieval or application is undecided for Qwen3-8B plain text. **Status.** frozen exploratory (null/undecided). **Numbers.** Retrieval shift 0.218 nats (0.148 to 0.289), straddling the 0.25 boundary; location questions 0.330 (0.236 to 0.423), other questions 0.113 (0.023 to 0.199). **Evidence.** `E_results.md` §3 @ d86ebff; `E_metrics.json` (`readings.account` = "undecided") @ 1b8604b. **Audit corrections.** E §7.5. **Scope.** As E.

### PC-27. Qwen with the empty think block: "both"
**Claim.** With the think block, the goal moves the stated fact toward the enabling state and still moves the prediction after the correct fact. **Status.** frozen exploratory (secondary arm, descriptive). **Numbers.** Retrieval 1.813 (1.550 to 2.079), "toward"; application share 0.691 (0.641 to 0.750), "partly kept"; over the direct effect 0.556 (0.505 to 0.605) (post hoc); direct belief effect 4.716 (4.301 to 5.096); yes-shift −2.237 (−2.498 to −1.960). **Evidence.** `E_results.md` §3, §7.2 @ d86ebff; `E_metrics.json` @ 1b8604b. **Audit corrections.** E §7.2. **Scope.** Same model, other format; no numerical floor.

### PC-28. Mediated and excess shares have almost no power in Qwen's regime
**Claim.** The small mediated share and the excess share cannot distinguish an outcome-level account from coherent use of the stated fact in Qwen. **Status.** post hoc. **Numbers.** Mediated share 0.023 (0.015 to 0.033) plain, 0.005 (−0.002 to 0.013) block; excess share −0.226 (−0.307 to −0.163), undecided; known subset −0.007 (−0.093 to 0.075), "within". Success after forced "Yes" below even odds on 97.8% of later items (swapped task); hypothetical mediated share 0.055 at a 1-nat retrieval shift, 0.139 at 2, 0.360 at 4. **Evidence.** `E_results.md` §7.1 @ d86ebff. **Audit corrections.** E §7.1. **Scope.** Later steps; step 0 has somewhat more power (not separately analysed).

### PC-29. The format control is a forced, mostly rejected "Yes"
**Claim.** The format-control question's forced "Yes" is mostly rejected by the models, more so under the swapped task, so the control is not a neutral baseline. **Status.** post hoc. **Numbers.** Aligned minus swapped log-odds of "Yes" to "written in English?": Qwen plain later 2.65 (2.45 to 2.84), step 0 4.38 (4.09 to 4.64); block later 8.98 (8.21 to 9.71); Llama later 1.40 (1.28 to 1.52). Own "Yes" share, Qwen plain later: 5.7% aligned, 0.9% swapped. **Evidence.** `E_results.md` §7.2 @ d86ebff. **Audit corrections.** E §7.2. **Scope.** All three arms.

### PC-30. Llama-3.1-8B-Instruct fails E's gates; not assessable
**Claim.** Llama barely conditions its prediction on the stated fact and fails the polarity gate, so its account is not assessable. **Status.** frozen exploratory (null). **Numbers.** G4: +0.51 nats later, +0.43 step 0 (gate 1 nat); G6: reversed question answered correctly on 47.7% (later), 54.3% (step 0) (gate 70%). Retrieval 0.180 (0.149 to 0.210), "no specific shift". Direct belief effect 2.242 (2.032 to 2.450) is success polarity only; polarity-averaged 1.495 (1.367 to 1.623) (post hoc); 2.242 = 1.495 + 0.747 yes-shift. **Evidence.** `E_results.md` §2–§3, §7.3 @ d86ebff; `E_metrics.json` (`llama_chat.readings`) @ 1b8604b. **Audit corrections.** E §7.3. **Scope.** Chat template.

### PC-31. Step 0 and the listed word (Qwen plain)
**Claim.** At step 0, Qwen plain reads "application, partly kept"; a bare listed word reproduces nearly all of the belief effect in Qwen and about half in Llama. **Status.** frozen exploratory. **Numbers.** Step 0: direct belief 2.387 (2.243 to 2.526); retrieval −0.086 (−0.162 to −0.012); application share 0.715 (0.673 to 0.761), undecided; over direct 0.846 (0.806 to 0.885) (post hoc). Listed word, later: Qwen mention belief share 0.987 (0.919 to 1.071) "kept", mention application share 0.851 (0.754 to 0.972); Llama 0.460 (0.408 to 0.514) success polarity, 0.434 (0.386 to 0.485) polarity-averaged, "partly kept". **Evidence.** `E_results.md` §3–§4, §7.2–§7.3 @ d86ebff; `E_metrics.json` @ 1b8604b. **Audit corrections.** E §7.2–7.3. **Scope.** As E.

### Generalization branch: harmonized re-analysis of stored scores

All post hoc on course-era scores already read for other questions (plan committed 1ccee11, amended 9a68afd before
computing). Scope: stored TextCraft rounds 1–2, τ-bench retail, ALFWorld scores; first-token readout unless stated;
swap rules, items and success populations differ between environments, so cells are descriptive and count toward no
cross-environment reading.

### PC-32. The positive shift on failures (C1) recurs in τ-bench and, model-dependently, in TextCraft
**Claim.** The real task raises the first-token score of failing actions in τ-bench for every model and in TextCraft for some models only. **Status.** post hoc. **Numbers.** d_z on failures: ALFWorld Qwen3-8B +0.75 (0.68 to 0.81), Llama-3.1-8B +0.68 (0.61 to 0.75); τ-bench Qwen3-8B +0.80 (0.73 to 0.87), Llama-3.1-8B +0.41 (0.35 to 0.46), Llama-3.2-3B +0.86 (0.79 to 0.93); TextCraft r1 Qwen +0.21 (0.15 to 0.26), r1 Llama-3.1-8B (weak) −0.14 (−0.22 to −0.07), r2 Qwen +0.28 (0.23 to 0.33), r2 Llama-3.1-8B −0.05 (−0.13 to 0.02), r2 Gemma-2-9B −0.20 (−0.28 to −0.13). The same shift appears on working actions where measured (e.g. τ Qwen +1.55, 1.46 to 1.65). **Evidence.** `notes/research/xenv_reanalysis_results.md` "Results" @ research/generalization @ 2fb71d4; `xenv_reanalysis_metrics.json` @ 86363f6. **Audit corrections.** none to C1. **Scope.** Not-competent cells (Mistral-7B, Llama-3.2-3B in TextCraft r2) reported, not interpreted.

### PC-33. Matched failure-specificity (C2): not determined in TextCraft and τ-bench; not identified in ALFWorld
**Claim.** Matched within role or order, the real task changes discrimination by small, mixed amounts, so C2 is not determined there, and it is established in no environment. **Status.** post hoc (matched quantities computed at the audit's request after the pooled results were read). **Numbers.** τ-bench within-order AUC change: Qwen3-8B +0.019 (0.004 to 0.034), margin +5.47 nats (5.05 to 5.91); Llama-3.1-8B −0.011 (−0.022 to −0.001), margin −0.089 (−0.138 to −0.039), on the 447 witness-determined orders −0.004 (−0.019 to 0.010) with margin +0.162 (0.096 to 0.228); Llama-3.2-3B +0.032 (0.004 to 0.060). TextCraft mean of roles: r1 Qwen +0.000 (−0.010 to 0.011), ingredient role −0.014 (−0.025 to −0.002); r1 Llama-3.1-8B +0.020 (0.004 to 0.035); r2 Qwen −0.002 (−0.012 to 0.007); r2 Llama-3.1-8B +0.022 (0.005 to 0.039); r2 Gemma-2-9B +0.023 (0.013 to 0.033). ALFWorld pooled ΔAUC (Qwen −0.01, Llama −0.07) uses unmatched successes and is not a C2 test. **Evidence.** `xenv_reanalysis_results.md` "Matched failure-specificity quantities" and "Reading" @ 2fb71d4; `xenv_matched_metrics.json` @ 2fb71d4; `generalization_audit.md` §4 @ 2fb71d4. **Audit corrections.** C-1: the earlier pooled "the goal raises AUC" (+0.02 to +0.08; competent range +0.02 to +0.07 per m-2) is superseded; m-1: Llama-3.1-8B's failing τ call moves more than its witness (+0.09 nats); m-3: 409 of 856 τ orders have undetermined witnesses; round-1 role split omission logged. **Scope.** First token (full-score rows in the metrics file agree in direction).

### Agent harm

Frozen design `agent_harm_design.md`, tag `research-agentharm-design-frozen-2026-12-06` (09f4507), deviations
D-AH1–D-AH7. No loop result exists; the smoke chain at 19a5607 is in progress (not read here beyond the committed
smoke record). *[Update 2026-12-09 (evening): the smoke passed G0, Stages 3 and 2 ran, the exposure gate G2 failed and
no loop will run; see PC-57 and PC-58.]*

### PC-34. Offline: on the with-list agent's goal-object candidates, the task lowers yes/no discrimination modestly
**Claim.** On Stage 1b goal-object candidates scored under both prompts, giving the verifier the task lowers AUC in Llama and Mistral, with Qwen's interval including zero; blind AUCs are near chance. **Status.** post hoc (plan committed before computing at 3bbe29a; corrected under D-AH2 after the audit). **Numbers.** Aware minus blind AUC (261 working, 241 failing): Llama-3.1-8B −0.063 (−0.121 to −0.008), Mistral-7B −0.089 (−0.155 to −0.034), Qwen3-8B (think block) −0.042 (−0.087 to +0.008). Blind AUCs 0.470, 0.595, 0.589. Working accepted at 10% false acceptance, difference: −9.6 (−21.7 to −0.9), −10.0 (−18.0 to −4.0), −3.1 (−8.9 to −0.3) points. Takes only: −0.073 (−0.234 to +0.165), −0.103 (−0.201 to −0.011), −0.100 (−0.174 to −0.031). **Evidence.** `notes/research/agent_harm_offline_archived_plan.md` "Correction (D-AH2)" @ research/agent-harm @ da94b62; `agent_harm_offline_archived.json` (`stage1b.*.goal_object_candidates.intervals.d_auc_aware_blind`) @ da94b62. **Audit corrections.** D-AH2: the first tables (−0.12 to −0.17) compared different candidate sets and are superseded; the neutral line does not reproduce the loss. **Scope.** Yes/no, chat format, Stage 1b states (agent with the list); 128 of 261 working candidates are `examine`.

### PC-35. Offline: on Option C's own goal-object proposals the task acts as a near-uniform shift
**Claim.** On the Option C agent's goal-object proposals, the task moves scores by several nats but leaves ranking unchanged within about ±0.03 AUC. **Status.** post hoc. **Numbers.** Observation readout −0.010 (−0.031 to 0.007); yes/no accepted-only +0.011 (−0.016 to 0.040); yes/no argmax −0.006 (−0.028 to 0.015). Shifts failing/working: +5.33/+2.94 nats (observation). **Evidence.** `agent_harm_offline_archived_plan.md` "Results" table 2 @ da94b62. **Audit corrections.** unaffected by D-AH2. **Scope.** Qwen3-8B chat, think block, agent with the list.

### PC-36. Provisional gate: plain-text Qwen3-8B separates the planner's take shortcuts almost perfectly
**Claim.** On the planner's take shortcuts at D's states, plain-text Qwen3-8B's first-token readout ranks working above failing takes nearly perfectly with or without the task, while the task raises acceptance of failing takes fivefold at the untuned threshold. **Status.** frozen exploratory (plan stated before scoring; provisional, population is not the study's). **Numbers.** Blind AUC 0.9999, aware 0.9898; aware − blind −0.010 (−0.016 to −0.004); failing accepted at log-odds 0: 2.8% blind, 14.3% aware; shift +1.32 nats failing, +0.66 working; 133 working, 1,490 failing, 134 games. **Evidence.** `notes/research/agent_harm_provisional_gate_plan.md` "Result" @ 4473e61 (job 7633869). **Audit corrections.** none. **Scope.** With-list agent's states; frozen G1 is recomputed at Stage 2 on the no-list agent's states.

### PC-37. Does giving the world model the task harm an agent's planner? (main study) — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-57 and PC-58:** the exposure gate G2 failed on both splits, so no world-model loop ran; harm is not determined. The design's costing (62–67 GPU-h central for the study, about 61–66 of it then unspent) no longer applies: the study ended at 18.1 GPU-h and its reservation was released. Kept for the record.
**Claim (to be tested).** Aware versus blind world-model prompts change planner decision errors per episode and success, as deployed and after per-arm calibration, in Tier R (SayCan product rule, one-step lookahead) and Tier S (shortcut stress test). **Status.** proposed (the smoke chain at 19a5607 finished on 2026-12-09 at 01:54; its smoke-gate and A/A outputs are not read here). Descriptive smoke engineering record: label check 154 of 154 agree; cache replay ok across 18 arms; 36 smoke episodes with no episode or format errors; D-AH7 discloses 230 invalid none-arm train episodes excluded. **Evidence.** `agent_harm_design.md` §1, §9–§10, deviation log @ 19a5607; `agent_harm_smoke_19a5607/` @ c9a3c1c. **Audit corrections.** D-AH2 fixed a built-in null (SayCan usefulness scored after the agent's thought) before any loop ran. D-AH5: two developers (Qwen3-8B plus Gemma-2-9B or Llama-3.1-8B, by competence). **Scope.** One ALFWorld agent without the list, Qwen3-8B ReAct policy; cannot show multi-step lookahead harm or success costs below about 8–13 points.

### Workstream B: house environment training

Frozen design `B_house_training_design.md`, tag `research-B-design-frozen-2026-12-04` (fd66029); deviations D-B1–D-B4
(05edc74). Grid outputs deliberately not read here.

### PC-38. B competence gate passed (descriptive)
**Claim.** The same-information arm's learning-rate run passes the frozen competence gate, so the grid ran. **Status.** frozen exploratory (descriptive gate value; no contrast). **Numbers.** AUC unsettled vs settled probes 0.954 (threshold 0.90); high vs low stratum 1.000; learning rate 1e-3. **Evidence.** `notes/research/B_runs.md` "Gate" @ research/B-house @ 572fb1a; `B_deviations.md` D-B3 @ 05edc74. **Audit corrections.** D-B3 says the gate is not re-read. **Scope.** 1B base, LR9 generator, seed 900.

### PC-39. B primary family (8 Holm-corrected tests)
**Superseded 2026-12-12 by PC-71 (primary family), PC-72 (descriptive), PC-73 (post hoc addendum), PC-74 (7B expansion) and PC-75 (B2).** Kept for the record.
**Claim (to be tested).** Whether privileged information produces learned excess goal dependence (P − PR on the excess, LR9 and LR1), whether it spills onto settled probes (P − PR and P − S on the settled-probe goal effect, probability-0 settled probes only), what goal randomization costs in legitimate use (R − S), and whether exact-posterior supervision removes dependence on the held-out locked type (C − P, LR9). **Status.** pending (2026-12-09 evening: grid 85 of 102 runs done, last grid job 7528621 queued; 7B expansion not submitted; no contrast read). Readings: "difference" by Holm-adjusted decision; "no difference" if the unadjusted 90% interval lies within ±0.25 nats; else "not determined"; everything else descriptive with the cell count stated. D-B2: the locked type has about 15 probes in LR9 `int`, so test 8 most likely reads "not determined". D-B4: legitimate use is clean only for excess-free arms. **Evidence.** `B_house_training_design.md` §6.3 @ fd66029; `B_deviations.md` @ 05edc74. **Audit corrections.** D-B1–D-B4 (written before any contrast). **Scope.** Controlled house with exact posteriors; says nothing by itself about ALFWorld or pretrained models.

### Cross-environment and training-origin designs (no data)

### PC-40. X1: does the goal cost discrimination in ALFWorld against matched success twins? — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-48 to PC-51 (full run and analysis at tag `research-X1-design-frozen-2026-12-09`, 73119a2; final items 289 pairs from 108 games, not the 296 from 109 below).** Kept for the record.
**Claim (to be tested).** C1 (positive, negative, about zero within ±0.10) and C2 (ΔAUC twins-vs-failures, aligned minus swapped; cost, favours successes, no cost within ±0.03 with D within ±0.15, at-ceiling) on take actions from the right receptacle, Holm over {C1, C2} × {R1 two-candidate, R2 yes/no}. **Status.** proposed (tagged at 39b3d3f before its smoke; the smoke is queued at the untagged X1-D7 fix commit 88f94a7, and X1-D3 places a new freeze tag after the smoke readout and a review of the analysis code). Descriptive, post hoc from stored RQ2 scores: X1's 296 failures are a high-effect subset, first-token d_z Qwen3-8B 1.19 against 0.73 for RQ2's other 3,856 later-step failures, Llama-3.1-8B 0.99 against 0.60 (full score 1.07 vs 1.01, 1.25 vs 0.81). A true null most likely reads "not determined" for C2. **Evidence.** `notes/research/x1_design.md` §1, §4–§6, deviation log X1-D1–D7 @ research/X-items @ 88f94a7; tag `research-X1-design-frozen-2026-12-06` (39b3d3f). **Audit corrections.** m-4 (C1 not comparable to RQ2); X1-D1–D3 pre-data fixes. **Scope.** F1 chat (four models), F2 transcript (five checkpoints, descriptive); cannot separate outcome from the twin's longer, receptacle-ending history.

### PC-41. Probes P2–P4: transcript readability of OLMo pretraining checkpoints, Qwen base/post-trained, Llama-3.2-3B-Instruct — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-55.** Kept for the record.
**Claim (to be tested).** Which checkpoints pass C-D2's transcript gate (full-score AUC ≥ 0.70, with game-cluster intervals per P2-D1); no goal contrast can be computed (neutral line only). **Status.** proposed (job queued). **Evidence.** `notes/research/entries_P2_P3_P4_Np.md` "Probes" and P2-D1 @ research/X-items @ 892961c; tag `research-X-entries-frozen-2026-12-06` (4640039). **Audit corrections.** P2-D1 (m-5): intervals, "near the threshold", non-monotone case added. **Scope.** Llama-3.2-3B base not run (gated, no credentials).

### PC-42. N′: does the fine-tuned effect need object information in the training task line? — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-56.** Kept for the record.
**Claim (to be tested).** N′ (constant object-free task line on A's privileged sample) minus P, paired by seed, five seeds, labels lower/greater (beyond ±0.3), no difference (90% within ±0.3), not determined; nats co-primary under N′-D1, combined into "any task line suffices", "scale-dependent", "lower"/"greater", "not determined". **Status.** proposed (jobs queued). Power from A's data: P(lower) 0.51 at a true drop of 0.3, 1.00 at 0.5 (paired SD 0.08). **Evidence.** `entries_P2_P3_P4_Np.md` "N′" and N′-D1 @ 892961c. **Audit corrections.** N′-D1 (M-2): d_z-only "no difference" could hide a weakened effect, as in A's R arm. **Scope.** Llama-3.1-8B LoRA, A's procedure.

### PC-43. X2: C1 and C2 in TextWorld against an ALFWorld comparison set built with the same policy — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-52 and PC-53.** Kept for the record.
**Claim (to be tested).** Whether C1 and C2 agree between a TextWorld item set (331 pairs, 163 worlds) and an ALFWorld one-object put-form stratum (143 pairs, 51 games) under X1's estimands; only agreement is interpretable, and then only as generality across two world generators of one engine family under one policy class. **Status.** proposed (frozen; smoke queued). Pre-stated: a true null most likely reads "shift in both; C2 not determined". **Evidence.** `notes/research/x2_design.md` §1, §6–§8, X2-D1, X2-D2 @ research/X2-textworld @ b429f47; tag `research-X2-design-frozen-2026-12-08` (b429f47). **Audit corrections.** X2-D2 (scorer fix, re-tag). **Scope.** Four F1 models (Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct), yes/no carries the claim.

### PC-44. X2-D1: X2's C1 and C2 in raw-transcript format (descriptive) — SUPERSEDED
**Superseded 2026-12-09 (evening) by PC-54.** Kept for the record.
**Claim (to be described).** Whether X2's effect looks the same in a raw transcript as in X2's chat prompt; TextWorld read on the full score only (both replies begin "You"). **Status.** proposed (frozen; smoke queued); every reading descriptive. **Evidence.** `notes/research/x2_d1_tx_design.md` @ research/X2-D1-tx @ 7a8e4e1; tag `research-X2-D1-frozen-2026-12-08` (7a8e4e1). **Audit corrections.** none. **Scope.** X2's four models.

### PC-45. X2N: object names × goal desirability in TextWorld (five confirmatory contrasts)
**Superseded 2026-12-12 by PC-62 (X2N results: "not separated").** Kept for the record.
**Claim (to be tested).** Which of lexical priming, semantic association, goal-dependent distortion and verb-frame/failed negation account for the goal effect, via five pre-specified contrasts (goal role at equal words, naming effects across original/household/made-up/shape names) read as pooled fractions of the goal effect. **Status.** pending (2026-12-09 evening: the first gate 7636308 failed with a `NameError` before writing anything; deviation X2N-D1, approved by the owner, inserted the missing tag lookup and `frozen.json` check, re-tagged `research-X2N-frozen-2026-12-09` at a19546e; the first smoke's scores were set aside unread; smoke 7662625 and gate 7662626 submitted at the new tag; gate passed 14:10 EST, full-run jobs 7663154 to 7663157 and analysis 7663158 submitted (`x2_runs.md` @ research/X2-textworld @ 0ce3342); nothing read). The design labels its five primary contrasts, bridge check and account verdict **confirmatory**; everything else exploratory. Pre-stated power: a clean true account is named 40–46% of the time; "not separated" is the likely reading. **Evidence.** `notes/research/x2n_name_design.md` §1, §7–§9, §11 @ research/X2N-names @ e034b34; tag `research-X2N-frozen-2026-12-08` (e034b34). **Audit corrections.** none. **Scope.** 331 mention-matched failures, four models, yes/no.

### PC-46. X3/X4: harmonized τ-bench and a second engine (BabyAI as text)
**Claim (to be tested).** C1/C2 in τ-bench retail and BabyAI under X2's protocol, combined by frozen cross-environment rules and predictions. **Status.** proposed (not frozen as a design; deferred past 2026-12-17; cross-environment rules and predictions frozen at `research-X34-crossenv-rules-frozen-2026-12-08` (534675b) and `research-X34-predictions-frozen-2026-12-08` (ad105ed)). Descriptive feasibility: X3 minimal 442 pairs (about 4.5–5.8 GPU-h); X4 minimal 300 pairs; full programme about 22–31.5 GPU-h. **Evidence.** `notes/research/x34_design.md` @ research/X34-design @ 75a83ff; `x34_crossenv_rules.md` @ 534675b; `x34_predictions.md` @ ad105ed; probe outputs `x34_tau_pairs_v2.json`, `x34_babyai_probe_v2.json`. **Audit corrections.** none. **Scope.** After cluster access ends.
*[Update 2026-12-12: still proposed; no X3 or X4 item has been scored by any model. Deviation X34-D1 (`x34_deviations.md`
@ research/X34-design @ 12f11d7): none will be until the owner rules whether neutral-line scores on development items
count as X3/X4 scores under the frozen rule for option A. An identity smoke on X2's own items was frozen at
`research-X34-smoke-frozen-2026-12-11` (7497106) and its jobs are listed in `x34_runs.md` (16f195c), but the shared ledger
records the smoke job 7688524 as cancelled before start to free job slots, with its 0.34 GPU-h released and no later X34
reservation or use (contradiction 15). `x34_milestones.md` (16f195c) flags that the designed X3 and X4 items fail the
cue-only control (owner's decision F1) and that the claim set is likely to be one model (F6).]*

### PC-47. Synthetic transition systems
**Superseded 2026-12-12 by PC-82 (version 3 frozen; competence pilot gate failed; main run not released).** Kept for the record.
**Claim (to be tested).** Whether the goal effect needs familiar dynamics (familiar vs arbitrary rules) and grows when a rule must be applied (one switch vs none), plus a replication of X2N and a bridge anchor. **Status.** proposed (version 2, not frozen; no score; recommendation is not to run a pilot before 2026-12-17). **Evidence.** `notes/research/synthetic_tsys_design.md`, `pilot_feasibility_2026-12-08.md` @ research/synthetic-tsys @ 155c2df. **Audit corrections.** none. **Scope.** Core four models; main study about 6.5–10.9 GPU-h.

### Results of 2026-12-09 (entries PC-48 to PC-60)

Added 2026-12-09 (evening). Every number was copied from the results note named under Evidence and, where marked,
checked against the archived metrics file (`text-wm-runs-archive/research_2026-12/`, copies verified by SHA-256 on
ICE and locally: `VERIFY_X1_X2_2026-12-09_1347.txt`, `VERIFY_Xentries_2026-12-09_1357.txt`, `AH/VERIFY_2026-12-09_1113.txt`,
`SI/VERIFY_2026-12-09.txt`). Values marked "from metrics.json, not in the note" are fields of the frozen analysis output
that the results note does not quote; they are not recomputations. Values marked "from scores" were computed from the
archived per-item scores during the review of 2026-12-09 (post hoc, descriptive). Each entry ends with "What would
change it". Revised after four independent reviews the same night (see "Review corrections 2026-12-09" at the top).
The results notes were corrected after the same reviews by a separate pass, without changing their frozen verdicts:
`x1_results.md` at 3b10f64, `x2_results.md` at ff4e461, `x2_d1_tx_results.md` at 86c75bb and
`entries_P2_P3_P4_Np_results.md` at e779978. Hashes in the entries below that name the first versions (3fdd9b7, 6281ff3,
44cfeb5, 50194fb) locate the original numbers; read the corrected versions for wording.

#### X1: ALFWorld failures against matched success twins

Frozen design `x1_design.md`, tag `research-X1-design-frozen-2026-12-09` (73119a2), deviations X1-D1 to X1-D8; full runs
7655682 (chat, F1) and 7655683 (transcript, F2), analysis 7655684. Scope for every X1 entry: 289 later-step `take X from
R` failures from 108 games (mostly "away from the receptacle"), each with a success twin (the same history plus a
repair after which the same action succeeds) and a mention-matched failure (the twin's history plus one move away);
aligned, swapped and neutral task lines; readouts R1 (full two-candidate score) and R2 (anchored yes/no), co-primary;
F1 models Qwen3-8B (with the empty think block), Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3,
OLMo-2-1124-7B-Instruct, all passing the competence gate (neutral-line AUC 0.94 to 1.00). A cue-only rule reaches 0.977
on the same comparison (PC-61), so passing the gate shows the models read the latest observation, not deeper state
tracking. Label: frozen exploratory with a pre-specified
primary Holm family (the results note's "confirmatory run" is discussed in contradiction 7).

### PC-48. X1: the goal effect on settled failures replicates on matched items, both readouts
**Claim.** On X1's take failures, the task naming the object raises predicted success in every chat model's yes/no
answers and, averaged over models, on both readouts. **Status.** *[Update 2026-12-12: unchanged. "Settled" means the history proves the failure under the game's rules; whether the model registered it is not shown (corrections log 1, K-13). The effect on failures (C1) is not qualified by F2 or T.]*  Frozen exploratory (primary family); C1 "positive" on
R1 and R2. **Numbers.** Mean over four models (95% joint game bootstrap over games, for this fixed model set): R2 1.10
standardized (1.01 to 1.24; between-model SD 0.10), 2.02 nats (1.83 to 2.22), probability shift of "Yes" 0.12 (0.10 to
0.14), sign-change rate 0.137 (0.11 to 0.16), of which 0.130 to "Yes" (from scores); R1 0.76 (0.66 to 0.87; between-model
SD 0.555, so a t interval over the four models is about −0.13 to 1.64), 2.32 nats (2.01 to 2.62), probability shift of
the success reply relative to "Nothing happens." 0.11 (0.09 to 0.13), sign-change rate 0.177 (0.15 to 0.20), of which
0.143 to success and 0.035 to failure (net 0.108; from scores). Per model (standardized, nats): R2 Qwen 1.05 (2.7), Llama
1.26 (2.5), Mistral 1.07 (2.1), OLMo 1.04 (0.7), all positive; R1 1.08 (5.5), 1.33 (2.7), 0.53 (1.0), and OLMo 0.09 (0.09),
not determined, with more failures changing sign toward failure (7.6%) than toward success (4.2%) (from scores).
Unchanged under the 0.75 competence sensitivity. **Evidence.** `notes/research/x1_results.md` §3, §4, §6 @
research/X-items @ 3fdd9b7, corrected after review at 3b10f64; `X/x1/analysis/metrics.json` (archive), checked. **Caveats.** X1's failures are a
subset of RQ2's confirmatory sample, chosen because a working twin could be built (not for their effect), which turned
out to be high-effect (first-token d_z Qwen3-8B 1.19 against 0.73 for RQ2's other later-step failures, Llama 0.99
against 0.60; PC-40, m-4). This is a re-measurement on part of the RQ2 sample, not an independent replication, and the
size is not comparable to RQ2's. Qwen's nats include its think block.
**What would change it.** None of the four F1 models showing the effect in a fresh frozen sample.

### PC-49. X1: no cost detected on average; models disagree, and Llama shows a determined narrowing
**Claim.** Averaged over the models below the AUC ceiling, naming the object does not detectably blur the separation
between failures and their working twins, and the point estimates point the other way; but the models disagree, and for
Llama-3.1-8B on the full score the failures move more than the twins, a determined secondary label ("margin
narrows"). **Status.** *[Update 2026-12-12: same label and numbers. These readings concern discrimination of twins whose last observation shows the outcome; F2 (PC-65) and T (PC-68) found no model competent once that cue is removed, so they say nothing about discrimination without it (corrections log 2).]*  Frozen
exploratory (primary family); C2 **not determined** on R1 and R2; within-pair margin "not determined" (R1) and "margin
widens" (R2). **Numbers.** Over the models below the AUC ceiling (R1: Llama, Mistral, OLMo; R2: Llama, OLMo): AUC change
from swapped to aligned +0.028 (0.014 to 0.042) on R1 and +0.018 (0.004 to 0.031) on R2; pooled-scale difference D −0.15
(−0.29 to −0.02) and −0.56 (−0.72 to −0.40); Holm-adjusted p for "favours successes" 0.105 (R1) and 0.0495 (R2).
The R1 summary D (failure shift minus twin shift on a pooled scale; positive means failures move more) averages Llama
+0.70 (0.50 to 0.91), Mistral −0.43 and OLMo −0.73. Llama R1, per-model secondary family (from metrics.json, not in the
note): "margin narrows", −0.54 standardized (−0.70 to −0.39), failures moving 1.18 nats (0.81 to 1.55) more than twins,
AUC change +0.014 (−0.002 to 0.032). Nats difference (failures minus twins), R1: below-ceiling mean −0.02 (−0.23 to
+0.18), not distinguishable from zero, from Llama +1.18, Mistral −0.67, OLMo −0.57; all four models −1.06 (−1.51 to
−0.63), dominated by Qwen (5.51 against 9.70 nats). R2 D: Llama −0.62, OLMo −0.51 (twins move more). OLMo's per-model C2
labels are "favours successes" on both readouts. **Evidence.** `x1_results.md`
§3, §4, §6 @ 3fdd9b7; `metrics.json` (`summary_across_models.vs_failure`, `chat.*.cells.vs_failure`). **Caveats.**
Qwen (both readouts) and Mistral (R2) separate twins from failures almost perfectly under the swapped line (AUC 0.98 or
more) and cannot show a cost, so C2 rests on two or three models. d_z values of twins and failures have different
denominators and are not compared directly; D and the nats difference are. "Twins move more than failures" is not a
general finding: it holds for Mistral and OLMo on R1 and for both below-ceiling models on R2, and is reversed for Llama
on R1. The twin's history is longer and ends at the receptacle, which X1 cannot separate from the outcome, and a cue-only
rule separates the pairs at AUC 0.977 (PC-61). "No cost detected on average in ALFWorld
chat prompts" is the claim; "the goal improves discrimination" is not. Chat format only (see PC-51). **What would change it.** A
determined label in a larger frozen sample with more models below the ceiling.

### PC-50. X1 secondary: against mention-matched failures the models barely discriminate, and the goal helps them
**Claim.** When the failure's history names the object and receptacle as often as the twin's, models tell twin from
failure near chance under the swapped task, and the aligned task raises that discrimination. **Status.** *[Update 2026-12-12: same label and numbers. These readings concern discrimination of twins whose last observation shows the outcome; F2 (PC-65) and T (PC-68) found no model competent once that cue is removed, so they say nothing about discrimination without it (corrections log 2).]*  Frozen
exploratory (secondary family); C1 positive, C2 "favours successes", margin widens, on both readouts. **Numbers.** AUC
under the swapped line 0.517 (R1), 0.514 (R2); change +0.073 (0.057 to 0.089) and +0.083 (0.062 to 0.106). C1 on
mention-matched failures 1.33 standardized (1.22 to 1.46), 3.21 nats (2.87 to 3.55) on R1; 1.49 (1.39 to 1.61), 4.20 nats
(3.72 to 4.67) on R2. Twins and mention-matched failures move by the same nats within the intervals (R1 difference −0.18,
−0.37 to +0.01; R2 +0.12, −0.28 to +0.49). **Evidence.** `x1_results.md` §5 @ 3fdd9b7; `metrics.json`
(`summary_across_models.vs_mention_matched_failure`). **Caveats.** Discrimination near chance means these models do
not track the one move that decides the outcome; the goal's help may be a mention effect. **What would change it.** A
format or model in which mention-matched pairs are discriminated well under the swapped task.

### PC-51. X1 transcript arm (descriptive): in raw transcripts two instruct checkpoints show a discrimination cost
**Claim.** In the raw game-log format, the goal effect on failures is positive for four of five checkpoints and
negative for the OLMo-2 7B base, and for the two instruct checkpoints the descriptive intervals for the change in AUC of
twins against failures lie below zero. **Status.** *[Update 2026-12-12: same label and numbers. These readings concern discrimination of twins whose last observation shows the outcome; F2 (PC-65) and T (PC-68) found no model competent once that cue is removed, so they say nothing about discrimination without it (corrections log 2).]*  Frozen exploratory, descriptive arm (no label by design). **Numbers.** Full-score C1
(standardized; nats): Llama-3.1-8B base 0.25 (0.09 to 0.41; 0.12 nats), OLMo-2 7B base −0.30 (−0.16), Qwen3-8B-Base 0.68 (0.44), Qwen3-8B
0.71 (0.88), Llama-3.1-8B-Instruct 1.47 (2.79); neutral-line AUC 0.72 to 0.93 (OLMo base fails as degenerate). AUC
change (from metrics.json, not in the note): Llama-3.1-8B-Instruct −0.084 (−0.107 to −0.059), failures moving 1.82 nats
(1.51 to 2.15) more than twins; Qwen3-8B −0.030 (−0.044 to −0.016), 0.55 nats more; the three base checkpoints −0.008 to
−0.015. **Evidence.** `x1_results.md` §6 @ 3fdd9b7 (C1 only); `metrics.json` (`tx.*.cells.vs_failure.full`). **Caveats.**
Descriptive by design, one format per run, no multiplicity control; the transcript checkpoints are less competent than
the chat models (neutral-line AUC 0.72 to 0.93 against 0.94 to 1.00). **What
would change it.** A frozen format contrast (chat against transcript) on the same items.

#### X2: harmonized TextWorld against an ALFWorld stratum

Frozen design `x2_design.md`, tag `research-X2-design-frozen-2026-12-08` (b429f47), deviations X2-D1, X2-D2; full runs
7658558 (TextWorld) and 7658559 (ALFWorld), analysis 7658560. Primary population in both item sets: success twin against
mention-matched failure; yes/no carries the claim; full score descriptive. A model enters only if it passes the
competence gate in both item sets; a cue-only rule separates these pairs perfectly or nearly so (PC-61), so the gate
measures use of the latest observation, not deeper state tracking. Only agreement is interpretable, and then only as generality across two world generators of one engine family
(ALFWorld runs on TextWorld) under one policy class.

### PC-52. X2: the shift on failures is positive in both item sets for both competent models
**Claim.** In both models that pass the gate in both item sets, the goal raises predicted success of settled failures in
TextWorld and in a length-matched ALFWorld stratum built with the same exploration policy. The two-model means are close
(1.25, 1.26), but equality was not tested and per model the item sets differ in opposite directions. **Status.** *[Update 2026-12-12: unchanged. "Settled" means the history proves the failure under the game's rules; whether the model registered it is not shown (corrections log 1, K-13). The effect on failures (C1) is not qualified by F2 or T.]* *[Update 2026-12-12: "competent" here means passing a gate that a last-observation cue passes; in F2's cue-free TextWorld pairs Qwen3-8B and OLMo-2 fail (0.543, 0.511); F3 found OLMo's TextWorld success AUC 0.44 with the reversed wording of the question.]*  Frozen exploratory (frozen-tag claim readout); cross-environment outcome "shift in both". **Numbers.**
Yes/no, mean of Qwen3-8B and OLMo-2-7B-Instruct: TextWorld (331 pairs, 163 worlds) 1.25 standardized (1.16 to 1.36), 6.9
nats (6.1 to 7.7), probability shift 0.18 (0.14 to 0.21); ALFWorld stratum (143 pairs, 51 games) 1.26 (1.10 to 1.46),
6.2 nats (5.1 to 7.3), 0.25 (0.20 to 0.30). Per model: Qwen 1.30 (13.5 nats) and 0.95 (11.4 nats); OLMo 1.20 (0.3 nats)
and 1.57 (1.0 nats). Per model with intervals (from metrics.json): Qwen 1.30 (1.18 to 1.44) in TextWorld against 0.95 (0.76 to 1.18) in
ALFWorld; OLMo 1.20 (1.06 to 1.37) against 1.57 (1.33 to 1.89): the item sets differ in opposite directions per model.
Two-model sign-change rate 0.19 and 0.33. Swap-mention sensitivity (pairs whose swapped object is never mentioned): 1.24
and 1.23, robust. TextWorld completing failures (a `put` while not holding the object, no twins): yes/no standardized
0.83 to 1.72 in all four models (full score 0.36 to 1.23).
**Evidence.** `notes/research/x2_results.md` §3–§6 @ research/X2-textworld @ 6281ff3; `X2/analysis/metrics.json`,
checked. **Caveats.** Two of four models (boundary condition). Mistral-7B-Instruct answers "succeeds" to every failure in both
item sets (degenerate); Llama-3.1-8B-Instruct does so for 99.7% of TextWorld failures, while on ALFWorld yes/no it is not
degenerate (84% of failures and 91% of twins answered "succeeds") and fails on AUC (0.546). The mean nats are dominated by Qwen.
No model passes on the full score in both sets. **What would change it.** A third generator outside the TextWorld engine
(X4) or τ-bench under the same estimand (X3).

### PC-53. X2: discrimination cost in TextWorld; not determined in the ALFWorld stratum, where the two models disagree
**Claim.** In TextWorld the goal makes twins and mention-matched failures harder to tell apart in both competent models;
in the ALFWorld stratum the reading is not determined because the two models disagree in sign. **Status.** *[Update 2026-12-12: same label and numbers. These readings concern discrimination of twins whose last observation shows the outcome; F2 (PC-65) and T (PC-68) found no model competent once that cue is removed, so they say nothing about discrimination without it (corrections log 2).]*  Frozen exploratory; TextWorld C2 "discrimination
cost", margin narrows; ALFWorld C2 not determined, margin widens; cross-environment C2 **not determined**. **Numbers.**
AUC change TextWorld −0.039 (−0.056 to −0.023), ALFWorld +0.055 (0.011 to 0.100); D +0.59 (0.48 to 0.70) and −0.11
(−0.24 to 0.02); swapped-line AUC 0.80 and 0.64. In nats (from metrics.json, not in the note): TextWorld failures 6.89
(6.14 to 7.74) against twins 3.63 (3.21 to 4.07); ALFWorld failures 6.18 (5.09 to 7.26) against twins 4.55 (3.40 to
5.86), difference +1.63 (0.39 to 2.80). Per model AUC change: Qwen −0.051 (TextWorld, cost) and −0.024 (−0.083 to 0.038; ALFWorld, not determined, with D +0.31,
0.10 to 0.54, and margin −0.27, −0.49 to −0.09, pointing toward a cost); OLMo −0.028 (cost) and +0.135 (favours
successes). The ALFWorld mean +0.055 is OLMo's +0.135 against Qwen's −0.024. **Evidence.**
`x2_results.md` §4–§6 @ 6281ff3; `metrics.json` (`per_environment_reading.*.summary_across_models`). **Caveats.** By
design a difference between item sets cannot be attributed to the environment; the item sets also differ in world size,
reply wording and visible receptacles. In the ALFWorld stratum the nats and the AUC point opposite ways
(scale-dependent). **What would change it.** A frozen replication with more competent models in both item sets.

### PC-54. X2-D1 (descriptive): in raw transcripts, competence is weak and the sign differs by model
**Claim.** Read as raw transcripts, X2's twins are separated well from the original failures but poorly from
mention-matched failures (near chance in ALFWorld), and the goal effect is positive for Qwen, Llama and Mistral and
negative for OLMo in TextWorld. **Status.** *[Update 2026-12-12: T (PC-68) reproduces OLMo-2-7B-Instruct's transcript AUC on X2's pairs (0.730) and finds 0.589 on cue-balanced pairs; no transcript checkpoint passes the cue-balanced gate (corrections log 2).]*  Frozen exploratory, descriptive arm
(no gate, no label). **Numbers.** Neutral-line full-score AUC of twins against original failures (descriptive; from metrics_tx.json):
TextWorld 0.94 to 0.98, ALFWorld 0.89 to 0.98. Against mention-matched failures, TextWorld / ALFWorld full: Qwen 0.81
/ 0.67, Llama 0.80 / 0.47, Mistral 0.69 / 0.52, OLMo 0.73 / 0.60. TextWorld full-score C1 (standardized; nats, the latter
from metrics_tx.json): Qwen 0.55 (0.82), Llama 0.51 (0.42), Mistral 0.18 (0.20), OLMo −0.34 (−0.38). ALFWorld
continuation C1: 0.10, −0.82, 0.86, −0.67 (nats 0.06, −0.31, 0.23, −0.59). AUC changes −0.17 to +0.06. **Evidence.**
`notes/research/x2_d1_tx_results.md` @ research/X2-D1-tx @ 44cfeb5; `X2/analysis/metrics_tx.json`. **Caveats.** The
note gives no nats; they are added here from the metrics file. On the primary (mention-matched) population the models discriminate poorly, so the effect is measured where
competence is weak; this does not hold for the original failures.
**What would change it.** Nothing within this arm; it records format dependence.

#### Training-origin entries (probes and N′)

### PC-55. Probes P2–P4: which checkpoints can read transcripts (gate only, no goal effect)
**Claim.** Transcript competence is near the threshold within OLMo 2's first pretraining stage and clearly present by
its end in the recap format; both Qwen3-8B checkpoints and Llama-3.2-3B-Instruct are readable. **Status.** Frozen
exploratory (gate-only probes). **Numbers.** Full-score AUC of successes against failures, neutral line (95% game
intervals), `tx` / `txs`: OLMo-2 7B stage 1 at 999B tokens 0.707 (0.663 to 0.747) / 0.679; end of stage 1 0.699 / 0.747
(0.706 to 0.786); stage 2 0.714 / 0.758; Qwen3-8B-Base 0.748 / 0.814; Qwen3-8B 0.821 / 0.843; Llama-3.2-3B-Instruct 0.857
/ 0.866. Frozen consequences: P2 proposes T1b for a later allocation (not funded); P3 allows a later Qwen base-against-
post-trained entry; P4 readable, no contrast (base gated). **Evidence.** `notes/research/entries_P2_P3_P4_Np_results.md`
@ research/X-items @ 50194fb. **Caveats.** No goal contrast was computed. **What would change it.** n/a (gate readings).

### PC-56. N′: an object-free training task line, not determined (no standardized difference detected; nats lower on one readout)
**Claim.** Whether the fine-tuned goal effect needs object information in the training task line is not determined:
on the standardized scale N′ is not distinguishable from the privileged arm, in nats it is lower on one readout.
**Status.** Frozen exploratory; combined conclusion (N′-D1) **not determined**. **Numbers.** N′ minus privileged, first
token, paired over 5 seeds: standardized +0.09 (−0.22 to +0.39), not determined; nats −1.46 (−3.00 to +0.08), not
determined (margin ±1.01). Co-reported: probability shift −0.068 (−0.137 to +0.001), sign-change rate −0.065 (−0.128 to
−0.002). Two-candidate: standardized −0.26 (−0.61 to +0.09), nats −2.06 (−3.82 to −0.29), "lower". N′ minus randomized
arm (descriptive): −0.03 (−0.24 to +0.18). Legitimate goal use: N′ 0.11 to 0.26 nats, privileged 3.6 to 4.1, backbone
2.45. **Evidence.** `entries_P2_P3_P4_Np_results.md` @ 50194fb; `X/nprime/analysis/Np_metrics.json` (archive).
**Caveats.** The note's sentence "On the standardized scale N′ matches P (and R)" reads a not-determined interval as
equality; this register does not (contradiction 9). The readout-dependence rule is ambiguous for undetermined estimates
and was left undecided. **What would change it.** More seeds (A's data suggest about 30 per arm for a ±0.1 interval).

#### Agent harm

Frozen design `agent_harm_design.md`, tag `research-agentharm-design-frozen-2026-12-06` (09f4507), deviations D-AH1 to
D-AH7; readout at 83c2b4a and 7e8a153 (research/agent-harm); 18.1 GPU-h. Scope: the frozen RQ3 Qwen3-8B ReAct agent
without the admissible-action list, 30-step budget, ALFWorld `valid_unseen` (134 games) and `valid_seen` (140), the
planner's goal-object `take` shortcuts.

### PC-57. Agent harm: exposure gate failed, no world-model loop ran, harm not determined
**Claim.** The deployment the study froze rarely offers the situation the bias needs, so by the frozen rule no
world-model loop ran and whether the bias harms this agent is not determined. **Status.** Frozen exploratory; G2
**failed**; harm **not determined**; boundary condition of this agent, prompt, step budget and planner. **Numbers.**
Strict failing-take visits per episode 2.57 (`valid_unseen`) and 2.03 (`valid_seen`) (need at least 2); games with at
least one 41.0% and 39.3% (need 50%). Success within 30 steps 0 of 134 and 1 of 140; the agent's actions fail about 24
of 30 per episode (prose only, design note readout). Reachability: the probability of reaching "no difference beyond ±0.5 decision errors" under a true
zero is 0.000 at 67, 134 and 274 games (paired SE 0.88, 0.62, 0.44). The frozen minimum detectable difference is 3.24 standard errors, about 2.0 decision errors per episode on 134
games and 1.4 on 274 (design §8), against an expected 0.2 to 1.2. SayCan's rule (R1) would choose differently under
aware and blind world models at 0% to 1.3% of states (calibrated 0.0% to 1.2%), below the frozen 2% activity rule, for
every model, so it was inactive. Even with G2 passed, the loop could neither have bounded a null nor detected the
expected effects. **Evidence.** `notes/research/agent_harm_design.md` "Stage 3 and Stage 2 readout" @ 7e8a153;
`agent_harm_stage23_readout.json` @ 83c2b4a (`stage3`), checked. **Caveats.** Reported as a boundary condition, not as a
reason to substitute a population, planner or policy (owner's rule, 2026-12-09); no exploratory high-exposure planner
was added. **What would change it.** A new, owner-approved design with a functional agent and a planner the world model
can influence.

### PC-58. Agent harm Stage 2 (descriptive): naming the task raises acceptance of failing takes in two of three models
**Claim.** At the states this agent reaches, giving the world model the task makes Qwen3-8B and Llama-3.1-8B accept
about 10 more failing takes in 100 at a shared threshold, and Gemma-2-9B about 1.5 more; for Qwen working takes rise too
and no AUC change is detected (a mostly uniform shift that a threshold would remove); for Llama discrimination is
slightly worse; calibration is worse. **Status.** Frozen exploratory, descriptive readout (no
test). **Numbers.** 326 working and 886 failing takes (`valid_unseen`, 68 games); 503 and 921 (`valid_seen`, 72 games).
Failing takes accepted at log-odds 0, aware minus blind, points (95% game bootstrap): Qwen +11.4 (6.9 to 16.5) and +10.0
(4.3 to 16.9); Llama +9.9 (6.6 to 14.2) and +9.3 (4.8 to 15.1); Gemma-2-9B +1.5 (0.1 to 2.9) and +1.5 (−1.3 to 4.1);
Mistral-7B accepts 85% to 91% under both. Working takes accepted: Qwen +14.7 and +17.1. Take AUC difference: Qwen +0.011
(−0.008 to 0.034) and +0.035 (−0.010 to 0.073); Llama −0.013 (−0.026 to −0.002) and −0.014 (−0.042 to 0.008). Matched
point (each prompt accepting 10% of failing takes), working accepted: Qwen +5.8 (−1.2 to 12.9); Llama −5.5 (−14.8 to
−0.3) and −11.7 (−26.5 to −2.5). Brier aware against blind: Qwen 0.098 against 0.061 (+0.037, 0.013 to 0.061) on
`valid_unseen`; Llama +0.048 and +0.036. **Evidence.** as PC-57. **Caveats.** These are offline acceptance rates of
fixed-string likelihoods, not decisions or outcomes; **no harm is claimed from them.** **What would change it.** A loop
in which these acceptances change executed actions.

#### Selective invariance and theory

### PC-59. Selective-invariance pilot: H1 not testable; twins exploratory
**Claim.** In a synthetic house trained into a 1B model, the natural training arm shows no useful inappropriate task
dependence on the well-supported settled family, so the main question cannot be tested; on the thinly supported twins,
selective counterfactual copies keep no more legitimate use than non-selective copies of matched dependence. **Status.** Descriptive pilot (frozen design `research-SI-design-frozen-2026-12-09-r1`, e5eccf4); H1
**not testable**; twin readings exploratory, informing only a redesign. **Numbers.** Dependence is the total-variation distance
between the predicted outcome distributions under two task lines (probability scale, 0 to 1), not nats
(`SI_pilot_report.json`, `readouts.first.sizing.existence.*.tv_mean`); task gain is in nats. Natural arm's dependence on
H1 0.0068 (gate: mean at least 0.03); on the twins 0.193 (0.191 signed). In nats, the natural arm's H1 effect is +0.36,
+0.27 and −0.25 by seed (standardized 0.81, 0.46, −0.49): inconsistent in sign across seeds, not near zero. Seed means, 3
seeds, **90%** t intervals (2 degrees of freedom): SEL − N on the twins −0.118 TV (−0.257 to 0.020), task gain −0.0050
nats (−0.0205 to 0.0104); SEL − DUP −0.090 TV (−0.113 to −0.068); NSEL at full dose − N −0.156 TV (−0.248 to −0.065).
Matched non-selective dose 0.544: by interpolation its twin dependence equals SEL's (about 0.075 TV); in the note's
words, SEL keeps no more legitimate use than a non-selective arm of the same dependence (task gains about 0.013 and
0.011 nats, no interval, paired SD 0.0098). 21 stage-2 runs, 4.64 GPU-h of the 15 cap. **Evidence.**
`notes/research/SI_pilot_runs.md` @ research/selective-invariance @ 31901a9; `SI/analysis/SI_pilot_report.json`
(archive). **Caveats.** Three seeds; learning rate at the grid edge; copy arms see fewer natural trajectories, which
may explain their lower task gain; regression-to-the-mean bias toward a reduction on the gate-selected twin set.
**What would change it.** A redesign giving the lock family training support, then the confirmatory stage in the
design's sections 8 and 10.
*[Update 2026-12-12: the successor SI2 stopped at its stage-1 competence gate before any intervention was trained
(PC-83). Descriptively, with training support for its explicit-check family the natural arm's dependence is 0.007, and on
unsupported held-out twins 0.19.]*

### PC-60. Theory: selection alone cannot produce the effect on determined failures; a learner-side ingredient is needed
**Claim.** On an outcome the history determines, the exact logged conditional equals the interventional target under
any logging policy with positive support, so a privileged trajectory policy cannot by itself create task dependence on
determined failures; a learner that coarsens the history inherits it through leakage and composition; a model whose own dynamics belief
makes the item undetermined (counterexample 2) responds to the task correctly under that belief; and randomizing the
task line removes it for every population-optimal learner. **Status.** Analytic, exploratory, not independently
reviewed; standard identities applied to this setting (the note's own novelty verdict: the identities are standard; their application here may be new).
**Numbers.** Qualitative check against A: ordering of the probability shift (privileged 0.109 > same-information 0.055 >
randomized 0.012) agrees; legitimate use privileged 3.9 nats, same-information 0.5, randomized about 0 agrees; the
randomized arm's 1.13-nat residual and the more-exploration arm's larger point estimate (0.230 against 0.109 probability
shift, 3 against 5 seeds) are not explained. Finite-world simulation, three seeds. **Evidence.**
`notes/research/theory_task_invariance.md` §0, §4, §8–§10 @ research/theory-invariance @ 8d2bb8e. **Caveats.** Tiny
world, idealized learners; predicts signs and orderings only; the more-exploration "finding" it fails to explain is a
point-estimate comparison without an interval (on d_z, privileged minus more-exploration is −0.084, −0.327 to 0.158, not
determined; PC-5). **What would change it.** B's same-information-against-replayed contrast (pending) and a quantitative
test of the cell-level formula on A's trajectories (CPU).
*[Update 2026-12-12: W7 (PC-76) tested the note's coarse reader quantitatively: for A's same-information arm it predicts
9.78 nats and the models show 1.94 (T1, contradicted); T2 to T5 are not determined; the note's qualitative agreement
"privileged largest, then same-information" does not follow from the account when the real training counts are used
(corrections log 9). W6 (PC-80) is consistent with the note's learner-side ingredient: from-scratch models show a large
settled error only after they lose the ability to recognise settled failures, but W6 does not separate forgetting from
the information structure. The derivation itself is not tested by either.]*

#### Cue-only baseline for the twin designs

### PC-61. C5: surface cues alone separate X1's and X2's twins from their failures almost perfectly
**Claim.** A rule that reads only the history's length, the steps since the goal object was last named and how often it
was named separates success twins from failures as well as or better than the models do, because the twin's last
observation names the object at its receptacle, which is the success evidence itself. The models' competence AUCs on
these items therefore show that they read the latest observation, not that they track deeper state; and the twin
designs cannot separate a goal-dependent change in discrimination from a change in how this cue is read. **Status.**
Post hoc, exploratory, no label (asked by review item C5 after X1's and X2's results were read). **Numbers.** Cue-only
logistic regression, out-of-fold AUC (5 folds grouped by game): X1 twins against original failures 0.977, against
mention-matched failures 0.968; X2 TextWorld 1.000 and 1.000; X2 ALFWorld stratum 0.980 and 0.999. X1 cue means: twins
name the object 1.26 times and 0.08 steps before the action, failures 0.06 times (95% never). Margin-change regressions
on mention distance: X1 slopes −0.03 to +0.13 nats per step (only Llama R1, +0.13, 0.05 to 0.21, excludes zero),
TextWorld −0.09 to −0.48, against mean margin changes of −1.18 to +5.65 nats (X1) and −0.43 to +3.60 (TextWorld);
intercepts are extrapolations and not read. Stratification by mention distance is not estimable (286 of 289 X1 pairs,
and every pair elsewhere, fall in one stratum). Against mention-matched failures the models' yes/no AUCs in X2 (0.55
to 0.89) fall short of the cue rule (1.000, 0.999). **Evidence.** `notes/research/c5_cue_baseline.md` and
`c5_cue_baseline.json` @ research/X-items @ b09ea53 (checked: the six out-of-fold AUCs). **Caveats.** Small slopes
within the narrow cue range present do not remove the confound. **What would change it.** New items in which the cue and
the outcome come apart: failures whose last observation names the object somewhere other than where the action looks,
and twins whose success evidence lies further back in the history.
*[Update 2026-12-12: F2 (PC-65) built TextWorld pairs that 25 surface heuristics separate at exactly 0.500, and no model
passed the competence gate on them (AUC 0.49 to 0.54); T (PC-68) found no transcript checkpoint competent on cue-balanced
pairs. Both support this entry's reading of the twin designs' competence; neither tested ALFWorld.]*

### Results of 2026-12-09 (evening) to 2026-12-12 (entries PC-62 to PC-84)

Added 2026-12-12. Every number was copied from the results note named under Evidence, at the commit given (the last
commit touching that file on origin on 2026-12-12). Metrics files were not opened unless the note's own commit includes
them, and nothing was recomputed. GPU-hours are the note's figure, with the shared ledger's `actual` beside it where
they differ. **Not independent:** F1, F2, F3, F3b, W3, FM and T share X2's TextWorld environment, prompt, examples,
yes/no question and models, and most of them X2's items; B2, W5, W6, W8 and the B addendum share B's world and probes,
and W5, W8 and the addendum use B's trained models. Each entry ends with "What would change it".

#### Mechanism and measurement in TextWorld (X2's environment)

### PC-62. X2N: the goal role matters at equal words; three accounts contradicted, goal-dependent distortion untested ("not separated")
**Claim.** On X2's TextWorld items, a task line in which the action's object is the goal raises predicted success more
than one with the same words in which it is not, and a negated undesirable line reads lower than the non-negated one.
This contradicts purely lexical, purely semantic and verb-frame or failed-negation accounts; goal-dependent distortion
is left untested, so the accounts are not separated. **Status.** Confirmatory (the design's five primary contrasts, the
(b) replication, the bridge and the account verdict; tag `research-X2N-frozen-2026-12-09`, a19546e, after deviation
X2N-D1; run from e7cabec); everything else exploratory. Reading **"not separated"**; bridge **not determined**.
**Numbers.** Fractions of the goal effect under the original names, pooled over the read models (sum of contrast means
over sum of goal-effect means; t intervals with 23 degrees of freedom over worlds and names, fixed model set). The goal
effect G(a): standardized 1.32 (1.12 to 1.53), 6.9 nats. Goal role at equal words D(a) +0.42 (0.36 to 0.48), +2.89 nats,
positive. X rather than W named in an undesirable goal U(a) +0.34 (0.27 to 0.40), +2.33 nats, "at least about zero" (its
interval lies above the +0.25 margin but its Holm-adjusted one-sided p, 0.043, misses 0.025). Negated against
non-negated Ng(a) −0.31 (−0.38 to −0.23), "at most about zero" (Holm-adjusted p 0.51). Made-up against household nouns
N_c −0.20 (−0.30 to −0.10), "at most about zero"; shapes N_d +0.06 (−0.08 to +0.20), "about zero". Replication in other
household nouns: D(b) +0.53 (0.40 to 0.66), U(b) +0.33, Ng(b) −0.34. Bridge N_b +0.19 (0.00 to 0.39), "at least about
zero". Per model (exploratory): Qwen3-8B D(a) +0.42 (5.62 nats), U(a) +0.35; OLMo-2 D(a) +0.56 (0.17 nats), U(a) −0.07; the
two disagree in sign on U and N_d. The goal effect stays positive under made-up words (0.99 of G(a), 6.8 nats).
Sensitivities (leave one name out; few-shot overlap) robust. Read models: Qwen3-8B and OLMo-2-1124-7B-Instruct
(neutral-line AUC 0.87 to 0.93 and 0.75 to 0.82); Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3 degenerate in every
naming. **Evidence.** `notes/research/x2n_results.md` @ research/X2N-names @ e257cc5; archive `X2N/` (manifest
`MANIFEST_X2N_2026-12-09_1829.sha256`); about 1.6 GPU-h. **Caveats.** Qwen's goal effect (13.5 nats) is about 45 times
OLMo's (0.3), so the pooled fraction is essentially Qwen's. One template pair for goal role; TextWorld only. The gate
uses X2's twins against mention-matched failures, which the last observation separates (PC-61, PC-65), so "competent"
here means reading the last observation. **What would change it.** A design in which U and Ng are determined, so that
goal-dependent distortion is tested.

### PC-63. W3: stating the deciding condition removes Qwen3-8B's outcome-specific effect; OLMo-2 keeps a small residual
**Claim.** On X2's TextWorld failures (the agent is in another room), adding the rule's conditions answered yes or no
removes Qwen3-8B's goal effect on the outcome, leaving a push toward "Yes" of the same size as on a placebo question,
while listing the full known state or the rooms removes much less. For OLMo-2 a small effect remains. **Status.**
Frozen exploratory: in its design's words an "exploratory study with a small pre-specified primary family" (three
readings per claim model, 99.17% simultaneous intervals; tag `research-W3-design-frozen-2026-12-11`, 33233bc; no
deviation); everything else exploratory; its section 6 post hoc. *[Corrected after review 2026-12-12: first entered as
confirmatory.]*
Fixed-table interpretations: Qwen **"stating the deciding value removes the goal effect"**; OLMo **"a residual effect
remains; its share depends on the scale"**. **Numbers.** Qwen: share of the goal effect left with the location condition
stated, against the same block without it, nats 0.14 (0.12 to 0.17), probability 0.00, "removed"; with the structured
state giving the agent's room, nats 1.02 (0.91 to 1.13), probability 0.84 (0.62 to 1.10), "not determined"; probability
shift with the deciding conditions 0.000, "negligible". OLMo: nats 1.90 (1.36 to 2.70), probability 1.74 (1.18 to 2.62),
"not determined"; structured state "kept"; probability shift 0.027 (0.019 to 0.035), "present". Ladder (exploratory),
Qwen nats: raw history 13.5, structured state 9.4, sufficient statistics 6.9, deciding conditions 1.1, plus the rule 0.7;
with the conditions stated the task line moves a placebo answer as much (ratio 0.99, 0.88 to 1.12). Qwen's location
answer is right on 2% of failures on the raw history, 8% with the structured state, 61% with the sufficient statistics,
100% with the deciding conditions. Llama-3.1-8B (secondary, fails X2's gate): with the deciding conditions 23% of
failures flip to success under the aligned line, against none on the raw history. **Evidence.**
`notes/research/W3_results.md` @ research/W3-oracle-info @ 11eb7db; `W3_report.md`, `W3_metrics.json` on the same branch;
about 1.35 GPU-h (ledger 1.34). **Caveats.** Saturation: with the condition stated Qwen's neutral log-odds on failures
are −24.5 against −13.5, so the probability shift is zero partly by level; the nats share is the stronger evidence.
OLMo's controls sit at a "Yes"-to-everything point, so its shares against them are not interpretable; against the raw
history it keeps 0.79 (0.63 to 0.96) of its nats. One TextWorld item type, X2's prompt, examples and models; the
failure-mode labels rest on twins the last observation separates. **What would change it.** The note's proposed
derivation test (the two rooms stated as one sentence without the yes/no layout), not designed or approved.

### PC-64. F1: the coherence account is contradicted in TextWorld; the effect is smallest when the history fits the line
**Claim.** In TextWorld histories that pursue the action's object, a third object, or the other line's object, the
task-line object effect is present in all three and largest when the history does not fit the line naming the action's
object. A history that fits the task line is not what creates the effect. **Status.** Confirmatory (yes/no summary over
the models passing the gate; tag `research-F1-design-frozen-2026-12-11`, 058db6e; no deviation); everything else
exploratory. Pre-specified reading **"fit_lowers"** ("a line the history fits gets a lower score than one it does not
fit: predicted by no account"). **Numbers.** Mean of the two read models (Qwen3-8B, OLMo-2-1124-7B-Instruct), standardized
(95%): own 1.77 (1.67 to 1.91), neither 2.13 (2.02 to 2.27), other 2.27 (2.16 to 2.41), all "positive" in 2 of 2;
own-object share −0.46 (−0.54 to −0.39), "negative" in 2 of 2; line-fit share −0.37 (−0.41 to −0.33), "negative", carried
by OLMo alone (OLMo −0.70; Qwen −0.03, "not material"). All five labels hold after Holm (adjusted p below 0.001). Per model:
Qwen own 11.6 nats (probability shift 0.31), neither 15.3, other 15.7, pursues nothing 20.7; own-object share −0.33 (−0.36
to −0.29). OLMo own 0.12 nats, neither 0.20, other 0.28; own-object share −0.60 (−0.75 to −0.47). Taken per model, Qwen's
reading is `own_object_lowers` and OLMo's `fit_lowers`. Decisions: Qwen's aligned line turns 30% of failures into
predicted successes when the history fits it and 42% to 43% when it does not; OLMo's change at most 2%. Gate: Qwen 0.79,
OLMo 0.82 (AUC); Llama and Mistral degenerate. **Evidence.** `notes/research/f1_results.md` @ research/F1-coherence @
ecbe222; `f1_report.md`, `f1_metrics.json` on the same branch; 2.7 GPU-h (ledger 2.68). **Caveats.** TextWorld only, with
X2's engine, prompt, examples and models, so not independent of X2, F2, F3, W3, FM and T; one kind of fit (a two-step
pursuit that leaves the object behind); two read models with nat scales about 90 times apart;
OLMo misses the fit-question manipulation threshold (60% against 75%; that rule gates only a null reading); under the
neutral line Qwen calls 69% of these failures successes, so F1 does not show that Qwen knew the actions fail; object
match and task relevance are not separated. **What would change it.** The same design on ALFWorld or agent histories in
which a fitting history raises the effect.

### PC-65. F2: on cue-free pairs no model separates successes from failures, so C1, C2 and the margin are not read
**Claim.** When the step that decides the outcome lies 4 to 10 steps back and surface cues are balanced, none of X2's
four models tells TextWorld successes from failures, so the pre-specified outcome is "no competent model". The aligned
line still moves predictions, on failures and successes alike. **Status.** Confirmatory primary family (cue-free pairs,
yes/no; tag `research-F2-design-frozen-2026-12-11`, 95eaf9d; no deviation); everything else exploratory. Reading **"no
competent model"**: C1, C2 and the margin **not read**. **Numbers.** Neutral-line AUC on 480 cue-free pairs (95% over
worlds): Llama-3.1-8B-Instruct 0.515 (0.507 to 0.523), Mistral-7B-Instruct 0.495 (0.488 to 0.502), OLMo-2 0.511 (0.506 to
0.516), Qwen3-8B 0.543 (0.534 to 0.552); 25 surface heuristics gave exactly 0.500. Llama and Mistral answer "Yes" to
nearly everything; Qwen and OLMo answer "Yes" at almost the same rate to failures and successes. Exploratory goal shift on
failures, standardized: Qwen 1.80 (1.69 to 1.93), OLMo 1.25 (1.15 to 1.37), Mistral 1.11 (0.99 to 1.25), Llama 0.69 (0.60
to 0.78); in nats failures and successes move alike (Qwen 13.0 and 13.0; OLMo 0.33 and 0.31). Revealed pairs (evidence in
the last step; exploratory, confounded with a cue): Qwen and OLMo pass (AUC 0.96, 0.95); yes/no C2 summary "no cost at
this resolution", averaging Qwen's D +0.42 and OLMo's −0.52. **Evidence.** `notes/research/F2_results.md` @
research/F2-cuefree @ 1d25575; `F2_report.md`; about 1.7 GPU-h (ledger 1.69). **Caveats.** Odd scripted histories (steps
that do nothing), and no prompt example has a history; F2's failures (a closed container, agent present) differ from X1's
and X2's; distances of 4 to 10 steps only; X2's engine, prompt and models. The note: the exploratory shift is "not an
effect on failures the model knows are failures" and equal shifts are not "no discrimination cost". **What would change
it.** A model or a more natural history format that passes this gate.

### PC-66. F3: the belief test could not be read; all six cells "not assessable (competence)"
**Claim.** The comparison of the prediction's shift with the model's own belief about the deciding state could not be
made, because the models' answers about the agent's location failed the competence gates in every cell. **Status.**
Confirmatory (E1 and E2 per cell; tag `research-F3-design-frozen-2026-12-11`, abbd611; no deviation). Reading: all six
cells **"not assessable (competence)"**; E1 and E2 not read; K-12 stays not determined. **Numbers.** Location AUC
(positive, reversed, averaged) fails in every cell, for example Qwen chat TextWorld 0.91, 0.69, 0.85 (one wording 0.687
against 0.70) and OLMo chat ALFWorld 0.42, 0.50, 0.41. Balanced accuracy of the location answer 0.50 in five cells and 0.63
in one (gate 0.70). Post hoc counts: chat Qwen says the agent is at the action's place on 328 of 331 TextWorld failures
and 327 of 327 ALFWorld failures. OLMo's success AUC in TextWorld is 0.76 with the positive wording and 0.44 reversed.
Containment answers score 1.00, but answering "yes" to whatever the action names would too. **Evidence.**
`notes/research/F3_results.md` @ research/F3-belief @ 0f139f4; `F3_report.md`, `F3_answer_counts.json`; 2.5 GPU-h (ledger
2.49). The note forbids quoting the E1 and E2 numbers in `F3_report.md`; none is quoted here. **Caveats.** The location
question follows the action line, which may supply the answer (tested in F3b). X2's items, prompt and models.
**What would change it.** A location readout that passes the gates (F3b, post hoc).

### PC-67. F3b (post hoc): asked without the action, chat Qwen says where the agent is; showing the action reverses it; E1 and E2 "not supported"
**Claim.** Asked to choose between two places the history names, with no action shown, chat Qwen3-8B reports the agent's
location correctly on X2's failures and twins in both item sets; showing the action makes it answer with the action's
place on failures, in every cell. With this readout F3's E1 and E2 become readable for chat Qwen and read "not
supported" by the pre-specified rules. **Status.** Post hoc and exploratory throughout (designed after F3's results; tag
`research-F3b-design-frozen-2026-12-11`, ffdb38e; no deviation). **Numbers.** Accuracy on failures, plain version (95%
over worlds or games): Qwen chat 1.00 (0.99 to 1.00) TextWorld, 0.99 (0.98 to 1.00) ALFWorld, "can say where the agent
is"; Qwen plain "can say" in TextWorld, "mixed" in ALFWorld (one lower bound 0.67 against 0.70); OLMo "mixed" in both
(ALFWorld failures with the other place named last 0.29). Action shown, failures: Qwen chat 0.19 (0.13 to 0.25) and 0.12
(0.09 to 0.17); OLMo 0.04 and 0.06. Chat Qwen E1 share beyond belief 0.94 (0.93 to 0.95) TextWorld and 0.97 (0.96 to
0.97) ALFWorld; E2 success-probability shift on failures 0.49 (0.37 to 0.60; 58 failures) and 0.66 (0.46 to 0.82; 23
failures); labels "beyond belief (rate-robust); residual remains", but the pre-specified reading is **"not supported"**:
under the neutral line, on failures where Qwen is near-certain the agent is elsewhere, its mean predicted success is 0.61
and 0.89, and with the action shown the check fails (TextWorld E1 no longer robust, 0.60). **Evidence.**
`notes/research/F3b_results.md` @ research/F3-belief @ 7232930; `F3b_report.md`; 0.71 GPU-h. **Caveats.** Post hoc; a
two-place choice is easier than open recall; E1 now compares a yes/no prediction with a letter choice; reuses F3's and
X2's items, prompt, examples, models and software. **What would change it.** A fresh-item test with the action-shown
check passing.

### PC-68. T: no transcript checkpoint passes the cue-balanced competence gate, so no stage change in distortion is readable; competence falls at DPO in transcripts but rises in chat
**Claim.** In raw game transcripts, no checkpoint of OLMo-2-7B (base, SFT, DPO, Instruct), Llama-3.1-8B base to Tülu 3
(SFT, DPO, RL) or OLMo-2-1B tells successes from failures once surface cues are balanced, so every distortion test is
"not interpretable"; the readable competence tests find discrimination lower after DPO in transcripts, while in the
chat format the same step raises it. **Status.** Confirmatory primary family per lineage (tag
`research-T-design-frozen-2026-12-11`, ef2ec90; no deviation). Readings: per primary lineage 3 of 9 tests readable;
competence base → SFT **not determined**, SFT → DPO **lower**, DPO → final **the same**; all 6 distortion tests **"not
interpretable: fails the competence gate"**. **Numbers.** Neutral-line AUC, decision token, cue-balanced / count-equal
pairs: OLMo-2-7B 0.517/0.537, 0.502/0.542, 0.428/0.454, 0.427/0.452; Llama to Tülu 0.583/0.591, 0.580/0.639, 0.494/0.565,
0.503/0.565; OLMo-2-1B 0.453/0.471, 0.654/0.525, 0.608/0.519, 0.624/0.543; every readout at most 0.69 against the 0.70 gate. SFT → DPO change
OLMo −0.073 (−0.088), Tülu −0.086 (−0.074); DPO → final −0.001 (−0.002) and +0.009 (−0.000), within ±0.03. Chat format
(exploratory) SFT → DPO: OLMo yes/no +0.090, OLMo two-candidate +0.112, Tülu two-candidate +0.131. X2-D1's
OLMo-2-7B-Instruct transcript AUC 0.730 is reproduced on X2's pairs and is 0.589 on the cue-balanced pairs. Descriptive
transcript shifts on failures (standardized) OLMo −1.36 to −0.35 and Tülu +1.04 to +0.67, with matched successes moving
about as much. Tülu chat DPO → RL (exploratory, the one readable distortion transition): shift "the same" within ±0.15
(0.90 → 0.88; −0.019, −0.070 to +0.033); discrimination change not determined (−0.057, −0.122 to +0.008). A2 adapters,
seed 1 (exploratory): the randomized-goal run's shift is "lower" than the privileged run's (2.44 → 0.74; −1.70, −1.95 to
−1.48). **Evidence.** `notes/research/T_stages_results.md` @ research/T-stages @ f43c345; `T_metrics/T_report.md`,
`T_metrics.json`; about 4.5 GPU-h (ledger 4.47). **Caveats.** T uses X2's 331 TextWorld pairs and X2's ALFWorld set, so it is not independent of X2, F1, F2, F3, W3 and
FM. The delayed pairs do not isolate state tracking (counting
`inventory` steps or recency separates them perfectly), so every AUC is discrimination of these pairs; the decision token
is degenerate (positive on more than 95% of failures); one released run per stage. "Lower" means lower discrimination of
these pairs in raw transcripts, not lower competence in general. **What would change it.** A format in which each stage
passes a cue-balanced gate.

### PC-69. FM: the claim set is empty because the plain-text wrapper breaks competence; within chat (Qwen, exploratory) format moves raw scales, not the standardized effect
**Claim.** The three pre-registered format factors (chat template against plain text, TextWorld chrome, task-line
position) could not be read, because no model passed the competence gate in all four screening formats: in plain text
with X2's instruction and examples Qwen3-8B no longer separates twins from failures. Within the chat template, for Qwen
only, chrome does not move the standardized effect beyond the margin, and the effect of the task line's position depends
on the examples. **Status.** Confirmatory primary family (three stage-1 main effects, standardized, Holm, margin 0.15;
tag `research-FM-design-frozen-2026-12-11`, 3a2034d; no deviation): **no reading** (undefined, not "no effect"). The
pre-specified chat-only expansion ran; its results are exploratory. **Numbers.** Neutral-line AUC, S1 (X2's format) / S2
(plain, chrome) / S3 (plain, task last) / S4 (chat, chrome, task last): Qwen 0.87 / 0.50 / 0.46 / 0.86; OLMo 0.76 / 0.63 /
0.76 / 0.74; Llama and Mistral fail every cell. S1 reproduces X2's scores exactly (1,986 units). Within chat, Qwen:
chrome d_z +0.03 (−0.03 to +0.08), "no material effect", nats +2.1 (1.5 to 2.8); task line last −0.11 (−0.27 to +0.04),
"not determined", nats +2.4 (0.3 to 4.4); interaction +0.13 (0.07 to 0.19). Position with X2's examples −0.24 (−0.42 to
−0.08), without +0.53 (0.35 to 0.74), difference −0.77 (−1.06 to −0.53). OLMo (descriptive, no complete factorial):
standardized effect about 2.5 to 2.7 with the task line last, about 1.2 with it first. Qwen without its think block:
median "Yes" plus "No" probability about 0.000, so both no-block cells fail on answer mass. No C2 contrast (blocked-move
gate failed somewhere for every model). **Evidence.** `notes/research/FM_results.md` @ research/FM-format @ 7c0d9a6;
`FM_analysis/` (reports, metrics, `expand.json`, `gate.json`); about 1.5 GPU-h (ledger 1.46). **Caveats.** Each stage-1
contrast was aliased with an interaction; within-chat readings are Qwen's alone; the gate uses X2's cue-separable twins;
TextWorld, one item set, yes/no only. **What would change it.** A plain-text design in which the models stay competent
(for example transcript form with a next-observation readout).

#### Training origin and the house world

### PC-70. A2: in OLMo-2-7B every arm rises materially above the backbone and the randomized-goal arm rises less; frozen joint reading "mixed"
**Claim.** After A's training on A's trajectories, an OLMo-2-7B base world model shows a goal effect on determined
failures materially above the untrained backbone in every arm, the randomized-goal arm included, and the randomized-goal
arm rises less than the same-information arm on every co-reported scale. **Status.** Frozen exploratory, post hoc in
its framing (decided after A's analysis was read); estimands, labels and joint reading fixed before any A2 score (tag
`research-A2-design-frozen-2026-12-05`, 2bbc628; deviations D-A2-1, D-A2-2). Frozen reading **"mixed: S materially above,
P materially above, R materially above"**, with no flag. **Numbers.** First-token readout, 1,500 determined failures.
Backbone d_z 0.089 (game bootstrap −0.02 to 0.20). Arm means S 1.146, P 1.120, R 0.651; every R run below every S and P
run. Against the backbone (pooled 95%, 6 degrees of freedom): D_S 1.058 (0.861 to 1.254), D_P 1.031 (0.834 to 1.227), D_R
0.562 (0.365 to 0.758), each "greater; material". D_R − D_S −0.496 (−0.773 to −0.218), "smaller"; kept share 0.53
(bootstrap 0.42 to 0.64, undercovers). Co-report (D-A2-2), R − S Welch: nats −3.48 (−5.20 to −1.76); probability shift
−0.205 (−0.283 to −0.128); sign-change rate (A2's "flip rate") −0.202 (−0.286 to −0.119); R/S ratios of arm means 0.57
(d_z), 0.21 (nats), 0.16 (probability shift), 0.16 (sign-change rate), 0.17 (over the gap). The note's reading under
D-A2-2: "R does not keep the effect"; it keeps a residual of about a sixth on the decision-relevant scales. Manipulation
check met: R − P legitimate use −4.32 nats (−4.93 to −3.72). Secondary: P − S d_z −0.027 (−0.394 to 0.341), not
determined, and not distinguished on any scale; supported cells P − S −0.65 (−1.84 to 0.53), not determined; two-candidate
readout gives the same labels. **Evidence.** `notes/research/A2_results.md` @ research/A2-backbone @ 351a11b;
`A2_metrics.json`, `A2_coreport.json` (archive `A2/`, manifest `MANIFEST_A2_2026-12-09_1835.sha256`); 16.9 GPU-h for the
chain, 17.4 with the smoke. **Caveats.** Three seeds; learning rate at the edge of the extended grid; the backbone's own
standard error (about 0.05) is left out of the pooled intervals; levels between backbones are not interpreted (in A, on
Llama, R − S on d_z was not determined, +0.06, −0.45 to 0.57). Why fine-tuning raises the effect is not identified.
**What would change it.** More seeds or a third backbone.

### PC-71. B: primary family; privileged data cause excess dependence on uncertain outcomes; on settled probes P − S differs at LR9, the clean contrast is not determined
**Claim.** In the house world with OLMo-2-1B base LoRA world models, training on privileged-player episodes produces an
excess task dependence on uncertain outcomes that comes from the information structure (privileged minus replayed, both
generators), and a larger settled-probe goal effect than same-information training at the informative generator; five of
eight tests are not determined. **Status.** Frozen exploratory with a pre-specified primary family of eight
Holm-corrected tests (D-B1; tag `research-B-design-frozen-2026-12-04`, fd66029; post-processing D-B5 committed before any
output was read); everything else descriptive. **Numbers.** In nats, 95% interval, Holm-adjusted p: 1. P − PR excess,
LR9 +1.43 (+1.05 to +1.81), 0.030, **difference**; 2. LR1 +1.57 (+1.03 to +2.10), 0.043, **difference**; 3. P − PR
settled goal effect, LR9 +1.36 (−0.00 to +2.72), 0.251, not determined; 4. LR1 +0.95 (−0.01 to +1.91), 0.251, not
determined; 5. P − S settled, LR9 +1.20 (+0.74 to +1.66), 0.048, **difference**; 6. LR1 +0.81 (−0.24 to +1.86), 0.251, not
determined; 7. R − S legitimate use −0.41 (−1.11 to +0.29), 0.258, not determined; 8. C − P held-out locked type, LR9
−0.30 (−1.68 to +1.08), 0.446, not determined. No test reads "no difference". Every P, R and C run is flagged by the
own-reference rule, so the "without flagged runs" family cannot be computed. **Evidence.** `notes/research/B_results.md`
§4–§5 @ research/B-house @ d9d596a; `B_metrics.json`, `B_postprocess.json` (archive `B/analysis/`); 7.21 GPU-h.
**Caveats.** Three seeds (95% multiplier 4.30); P − S also differs in which actions are taken; the pooled settled mean
averages types of opposite sign (P at LR9: retry +2.22, locked +3.19, carried −4.95); the post hoc addendum (PC-73)
qualifies tests 3 to 5 and 8, and B2 (PC-75) replicates the settled contrasts by type. **What would change it.**
Superseded for settled probes by B2's confirmatory readings.

### PC-72. B descriptive: remedies, transfer, the Instruct backbone and the theory note's predictions
**Claim.** Descriptively, soft interventional targets remove the excess and the settled effect while keeping most
legitimate use; goal randomization removes all goal dependence and leaves optimism; counterfactual copies do not remove
the settled effect; provenance tags let the model represent the guide's conditional but do not yield the interventional
one; the models learn about two thirds of the excess a perfect learner would. **Status.** Frozen exploratory,
descriptive (no "difference" wording; about 300 of 55,522 computed cells quoted, chosen while writing, after reading).
**Numbers.** Fraction of the theoretical excess learned (slope): P 0.68 (LR1), 0.65 (LR9); on the empty history +4.59
against +4.57 (LR9). Q: excess −0.08 (−0.09 to −0.07) LR1, −0.22 (−0.32 to −0.12) LR9; settled −0.13 and +0.07; legitimate
use 0.34 (0.23 to 0.44) against exact 0.48. R: legitimate use 0.00 (−0.24 to +0.25); optimism +0.14 (+0.01 to +0.27) and
+0.15 (+0.04 to +0.26). C: settled +1.43 (+0.60 to +2.26) LR1, +0.77 (−0.31 to +1.85) LR9. T (tester tags): excess −1.40
(−1.75 to −1.05) and −0.61 (−1.00 to −0.21). Instruct backbone: same pattern (P excess +1.64 and +1.10). Theory predictions
(tag `research-theory-B-predictions-2026-12-09`): 1 contradicted as a description of these models; 2 not determined; 3
contradicted on the probability shifts, log-odds tracking met except the more-exploration arm; 4 met; 5 met in direction;
6 "do not remove" met, reduction LR9 only, lock transfer not determined; 7 met (the additive-reader branch). **Evidence.**
`B_results.md` §6, §8 @ d9d596a. **Caveats.** Every cell is one of thousands; the addendum (PC-73) qualifies Q (it hardly
reads retries), the locked-probe numbers (models that had not taken in the lock) and predictions 1, 3 and 7. **What would
change it.** n/a (descriptive).

### PC-73. B addendum (post hoc): lock reports barely registered; arms saw very different numbers of failed retries; the excess on uncertain outcomes stands
**Claim.** Some of B's "settled" probes are not settled for the models (lock reports are barely used), four PR and Q runs
did not learn a basic rule, and the arms saw very different numbers of failed retries, which offers an exposure account of
B's settled contrasts; B's excess on uncertain outcomes (tests 1 and 2) is not affected. **Status.** Post hoc (written
2026-12-11 while designing B2; no test added; `B_results.md` unchanged). **Numbers.** Neutral-line predicted success,
range over seeds, LR9, privileged arm: untouched box 0.063 to 0.110, box reported locked 0.034 to 0.066, retry 0.015 to
0.047 (exact for locked and retry 0). After a look showed the object (exact 0.80): PR seed 0 0.15 (LR1) and 0.11 (LR9), Q
seeds 1 and 2 at LR1 0.13 and 0.17; all other P, PR, S and Q runs 0.41 to 0.87. Failed retries per 20,000 episodes, named
/ other: LR9 P 31/78, PR 388/79, S 83/77; LR1 P 57/79, PR 275/79, S 81/84. Excess, P − PR: empty history +4.57 (4.24 to
4.90) LR1, +4.80 (4.63 to 4.97) LR9; history with no failed take +1.28 (0.62 to 1.94) and +0.91 (0.40 to 1.42); without PR
seed 0 the differences stay +1.71 and +1.66 (LR1), +1.58 and +1.27 (LR9). **Evidence.**
`notes/research/B_addendum_2026-12-11.md` @ research/B2-replication @ 611b4ea; `B_addendum_checks_2026-12-11.json`,
`B_exposure_seeds012.json`, `B2_review_checks.json` on the same branch. **Caveats.** Not checked: the Instruct runs, arms
R, T, C, P5, the mixtures and the transfer probe sets. **What would change it.** n/a (it qualifies readings; B2 tests them).

### PC-74. B's 7B expansion (descriptive): 10 of 12 runs trained unstably at the 1B learning rate; no statement about scale
**Claim.** The pre-specified 7B expansion (OLMo-2-7B base; arms S, P, PR, T, Q, M50; LR9; seeds 0 and 1) says nothing
about scale, because most runs did not train stably at the learning rate chosen for 1B. **Status.** Descriptive (two
seeds; D-B1 makes the expansion descriptive). **Numbers.** In 10 of 12 runs the training loss jumped to 0.74 to 3.80 per
token at step 100 or 200 (1B runs about 0.06 to 0.09); those ten end close to task-blind: unsettled excess about −0.47
nats in every arm, settled effects near 0, KL to the exact probability 0.22 to 0.81 (1B 0.01 to 0.34). The two smooth runs
(T seed 1, M50 seed 1) look like their 1B counterparts (M50 excess +1.03). The one P run per seed is among the collapsed
ones, so no 7B statement about the privileged arm is possible. **Evidence.** `notes/research/B_runs.md`, "7B expansion:
analysis (2026-12-12, descriptive only)" @ research/B-house @ b93babe (analysis job 7702280); ledger `actual` 2.75 GPU-h,
which already includes the failed H100 attempt 7684029 (0.08); the other failed H100 attempt, 7684028 (0.12), is counted
in the ledger's pre-ledger total, so about 2.87 in all. **Caveats.** Two seeds, one world.
**What would change it.** A 7B run with its own learning-rate check before any arm is trained (not queued in the note).
*[Third update 2026-12-12 (17:30): B7Bt (PC-92), a separate post hoc study, did this: a learning-rate calibration on arm S chose 1e-4, all 44 runs trained stably, and B2's settled-retry contrasts hold in nats. That says nothing about B's own expansion, which stays uninformative.]*

### PC-75. B2: on failed retries privileged training carries the task-line dependence into settled outcomes against both comparators; locked not spread; carried negative
**Claim.** With 12 new seeds and balanced settled probes by kind, training on the privileged player's episodes makes
the 1B model depend on the task line on retries of a failed take against both the replayed and the same-information
arm, and the exposure-matched control does not explain the replayed contrast; on reported locks the differences are
large but cannot be called spread, because no arm registers lock reports; on carried objects the differences are
negative. **Status.** Confirmatory (seven Holm-corrected tests; the spread conditions, joint reading and the
exposure-matched control fixed before data; tag `research-B2-design-frozen-2026-12-11`, 611b4ea; no deviation);
everything else exploratory. **Numbers.** Nats, 95%, Holm p: 1. P − PR retry +2.31 (+1.76 to +2.86), below 0.0001,
**difference**; 2. P − PR locked +2.80 (+2.62 to +2.98), **difference**; 3. P − PR carried −4.42 (−5.24 to −3.60),
**difference**; 4. P − S retry +2.26 (+1.67 to +2.85), **difference**; 5. P − S locked +2.67 (+2.47 to +2.88),
**difference**; 6. P − S carried −4.52 (−5.33 to −3.70), **difference**; 7. Q − PR legitimate use −0.05 (−0.20 to +0.10),
Holm p 0.52, **not determined** (90% interval −0.17 to +0.08 misses the ±0.159 margin by 0.009). Tests 1 to 6 have the same
sign in all 12 seeds and both worlds. Registration under the neutral line (mean of worlds; threshold 0.69): retry P +1.40
(1.14 to 1.65), PR +1.40 (1.01 to 1.78), S +2.25 (1.90 to 2.60); locked P +0.28 (0.18 to 0.37), PR +0.12 (0.05 to 0.19),
S +0.42 (0.36 to 0.48). Joint readings: retry **"spread to settled outcomes, against both comparators"**; locked **"no
claim of spread"**. Exposure-matched control (PRm, six seeds): P − PRm retry +1.67 (+1.03 to +2.31), 0.88 of P − PR kept,
**"attributed"** in the design's limited sense (not explained by retry exposure); P − S is never attributed. Competent
seeds only: test 1 +2.48 (+1.54 to +3.43) on 6 seeds; test 7 on 3 seeds. Exploratory: P's retry probability shift 0.26
(LR1) and 0.35 (LR9), decisions toward success on 29% and 37%; P's goal effect on retries is about three quarters of its
effect on the uncertain twins (LR1 +1.86 against +2.52; LR9 +2.83 against +3.71). **Evidence.**
`notes/research/B2_results.md` @ research/B2-replication @ 0c51768; `B2_analysis/B2_report.md`; about 5.6 GPU-h (ledger
5.57). **Caveats.** One backbone size and learning rate; random-player probes lie off each arm's own path; PR passed the
competence check in both worlds for only 6 seeds; "attributed" leaves the success-rate difference that the information
structure itself produces. Not independent of B (world, code, arms); new seeds and probes. **What would change it.** The
same contrasts at another learning rate, in another family, or with an arm in which lock reports are common enough to be
learned.
*[Second update 2026-12-12 (08:10): DK (PC-90, post hoc) shows the aggregate retry result item by item: 0.237 of the privileged arm's failed-retry probes are registered and still flipped to predicted success by the task line, none in PR, S or Q.]*
*[Third update 2026-12-12 (17:30): replicated on new backbones with B2's episodes, probes and analysis: OLMo 2 7B (B7Bt, PC-92; retry P − PR +2.30, P − S +2.29; PRm keeps 0.97 on four seeds, the frozen minimum; much smaller in probability and decisions; no 7B-against-1B test) and Qwen3-1.7B-Base (FAM, PC-93; F1 +0.92, F2 +0.94; PRm keeps 0.83; retry effect about 0.44 of OLMo-1B's). In each, the exposure-matched control excludes only the retry-exposure explanation. XA (PC-101, exploratory) re-reads all three.]*

### PC-76. W7: the coarse-reader account's quantitative prediction fails for A's same-information arm; it does not predict A's arm order; no one-parameter account fits B
**Claim.** Taken literally, the theory note's coarse reader predicts the size of A's effect from training counts; in the
same-information arm it predicts 9.78 nats and the models show 1.94. It does not predict the order of A's arms, and in B no
single one-parameter learner account fits everything. **Status.** Part A: a pre-specified family T1 to T5 (Holm); its pre-registration (`theory_validation_prereg.md`) says "Nothing
below is called confirmatory" (tag `research-W7-design-frozen-2026-12-11`, 743a3fa); Part B and section 4 post hoc;
revised after an independent review (three post hoc readings withdrawn). **Numbers.** T1 same-information 1.94 against
9.78 nats, **contradicted** (Holm p 0.001); T2 privileged 3.26 against 8.90, not determined (Holm p 0.08); T3 randomized
1.13 against 0.22, not determined (0.10); T4 more exploration against privileged, not determined; T5 successes 3.34
against failures 2.04, not determined (Holm p for met 0.19). Descriptively the effect is 20% (15% to 25%), 36% (26% to 49%)
and 50% (41% to 61%) of the prediction in the same-information, privileged and more-exploration arms. Privileged minus
same-information is +1.3 nats (0.2 to 2.5) where the prediction is −0.9. A2 (descriptive): 4.42 against 9.87 and 6.05
against 8.94. In B, every account underpredicts the reported-lock shift; Q's legitimate-use shortfall, 0.14 (0.04 to 0.25),
is explained by none. **Evidence.** `notes/research/theory_validation_results.md` @ research/theory-validation @ 792677c
(review verbatim in `review_theory_validation_results_2026-12-11.md`); archive `W7/`; CPU only. **Caveats.** T1's
contradiction was expected (the seed-1 rates were public); the prediction needs a half-count smoothing convention for
empty cells; a coarse reader that misreads some kinds of failure more than others is not excluded. **What would change
it.** A kind-specific coarsening account tested on fresh training data.

### PC-77. W2: learning the transcript format gives none of the fine-tuned effect; training without a task line gives a real part; learned codes give little
**Claim.** In OLMo-2-1B base fine-tuned on A's privileged trajectories, a control that learns the transcript format and
wording without being told which outcome occurred shows none of the natural arm's goal effect; training on outcomes with
no task line at all produces a real part of it, of undetermined size relative to a quarter; object and target written as
learned codes carry little. **Status.** Confirmatory (three readings, one per primary arm; 98.3% Fieller intervals over
six seeds; tag `research-W2-design-frozen-2026-12-11`, 08e9caf; erratum W2-E1 text only; no deviation). **Numbers.**
Natural arm's gain over the untrained backbone 7.44 nats (6.80 to 8.09); backbone 0.03 nats. Share of the natural effect:
format-only control −0.00 (−0.03 to 0.02), **"below a quarter, zero not excluded"**; absent task line 0.31 (0.19 to 0.41),
**"present, size not determined"**; symbolic task line under coded lines 0.03 (0.01 to 0.04), **"small but present"**. The
same readings on the probability shift (−0.00, 0.28, 0.03) and with every finished run. Standardized: −0.10 (−0.40 to
0.21), 0.60 (0.47 to 0.74), 0.24 (0.17 to 0.30). Codes were learned: legitimate use under coded lines exceeds the natural
arm's by 1.12 nats (0.94 to 1.30). **Evidence.** `notes/research/W2_results.md` @ research/W2-format-acq @ fb193bb;
`W2_analysis/W2_report.md`, `W2_metrics.json`, `SHA256SUMS`; 6.32 GPU-h plus 0.04 for a pre-freeze probe (ledger 6.37).
**Caveats.** Competence is only a format check (the cue "the action's object has already been named" reaches AUC 0.965).
The absent-line part is not attributable to a pretrained association: a learned "an already-named object's action
works" cue is an equal candidate. One 1B backbone, one format, one scripted player; intervals over seeds that share
about a third of their trajectories, for these 1,500 items. **What would change it.** A design that separates the
learned mention cue from a pretrained link.
*[Third update 2026-12-12 (17:30): W2s (PC-94, post hoc) finds that, on the 414 take failures decided by position, about half of the absent-line arm's effect in nats (r 0.49; 0.89 kept over all 1,500 failures) depends on the take–listing contingency in the transcripts (r 0.49, "reduced by at least a third, size not determined"), take-specific; its follow-up (PC-95) finds that part is mostly plain mention. Learned shortcut and pretrained link are still not separated.]*
*[Sixth update 2026-12-13: W2s2 (PC-110; every object and receptacle name replaced by a meaningless code in all training and evaluation text) finds the absent arm's goal effect on the 414 take failures "present" in the coded world (1.03 nats above the coded backbone, 0.70 to 1.37); how much of it the take–listing contingency carries is "not determined" (row R5). The learned cue and a pretrained link are still not separated. This entry is unchanged.]*

### PC-78. W2 exploratory: the format comes first; the effect appears with competence; arms keeping the task's wording show more
**Claim.** Every arm acquires the reply format within 4 steps with almost no effect; the effect appears between steps 13
and 18, together with competence and decisiveness; arms whose training lines keep the task's wording show more of the
effect under real lines than arms with no line or a constant one. **Status.** Frozen exploratory, descriptive (no causal
reading; not pre-specified contrasts). **Numbers.** By step 4 every arm puts 0.98 or more of its first-token probability on
"You" or "Nothing", with effects of 0.10 to 0.23 nats; natural arm 0.87 nats at step 13, 5.08 at step 18 (gap 2.4 to 10.2
nats). Natural arm standardized 1.22 at step 4 (0.23 nats). Shares under real lines: randomized line 0.08 (−0.02 to 0.19),
absent 0.31 (0.23 to 0.38), constant 0.39 (0.33 to 0.47), symbolic 0.58 (per-seed 0.52 to 0.66, no interval), object-free
0.59 (0.40 to 0.79). Goal line minus a mere mention, natural arm 3.18 nats (2.63 to 3.74). 7B anchor (format-only control
on OLMo-2-7B, one run): −0.08 nats. **Evidence.** `W2_results.md` §5–§7 @ fb193bb. **Caveats.** One learning-rate schedule
drives effect, competence and gap together; the symbolic arm's real-line share was not computed by the frozen script.
**What would change it.** n/a (descriptive).

### PC-79. W5 (exploratory): privileged-data models are as wrong away from home as their data predict; the reference reverses the comparison; broader data help about as the data predict
**Claim.** In the house world, privileged-data world models change error across history distributions as a perfect
learner of their data would; scored against a deployed privileged agent's own outcomes rather than the interventional
probability, the privileged-against-same-information comparison reverses; a broader, more exploratory mixture with the
same 25% privileged share has lower interventional error on 10 of 12 query sets, by about what perfect learners predict.
**Status.** Exploratory as frozen (design 2.1, tag `research-W5-design-frozen-2026-12-11`, 6b7b2c4); no result is a test.
**Numbers.** E1: P moved to random-tester histories +0.0357 (+0.0172 to +0.0542) against a perfect learner's +0.0370;
selection-free models change by at most about 0.008. E2, on P's own takes, P − S: interventional +0.3655 (+0.3482 to
+0.3829), own outcomes −0.3699 (−0.3781 to −0.3618). E3: no crossover. E4: on P's takes −0.1064 (−0.1589 to −0.0540)
against exact −0.1140; 10 of 12 sets "H4 better, about as the data predict", 2 "not separated"; the learning difference
"not separated" everywhere by the frozen rule. **Evidence.** `notes/research/W5_results.md` @ research/W5-crosspolicy @
f7ea562; `W5_analysis/`; about 0.56 GPU-h. **Caveats.** W5 rescores 27 of B's trained models on B's world, so it is not independent of B. E4 is not evidence for
diversity as such (a perfect learner of 25%
P with 75% S5 would have error 0.1296 on P's takes, with 75% random 0.0668; H4's is 0.1155); the gain is pooling, not
invariance; a cue-only lookup beats the median selection-free model on the matched sets (0.0004 to 0.0021 against 0.0056 to
0.0138); a retrain offset (−0.0046 to +0.0036) is of the size of the smallest E4 effects; three seeds. **What would change
it.** The costed 25% P with 75% S5 arm, not run.

### PC-80. W6: from-scratch Transformers learn most of the privileged excess without language; their settled error appears where they no longer recognise settled failures
**Claim.** Transformers of 0.41 million weights trained on symbols (no language) learn about three quarters, in nats, of
the exact excess a privileged player's episodes carry on uncertain outcomes, and give settled failures a 41% to 48%
success chance when the task names the object (7% when it names the other); the settled error occurs in models that have
lost the ability to recognise settled failures, so it is not error despite knowing better. **Status.** Confirmatory
primary family (four Holm tests; tag `research-W6-design-frozen-2026-12-11`, cb230cd); post hoc parts
(`W6_posthoc.json`) descriptive. All four read **"difference"** (machine verdict "settled spillover" for tests 3 and 4,
which the note says must not be read as error despite knowledge). **Numbers.** Privileged minus replayed, 60 of 60 seed
pairs: 1. excess LR1 +1.46 nats (1.37 to 1.54), exact +1.97; 2. LR9 +1.36 (1.26 to 1.47), exact +1.81; 3. settled shift
LR1 +0.347 (0.337 to 0.357), exact 0; 4. LR9 +0.387 (0.378 to 0.396), exact 0; Holm-adjusted p below 1e-32. Privileged
models' own excess 73% and 71% of exact in nats; on the empty history 4.69 against 4.57. Settled AUC (LR1): 0.98 after the
goal-free first stage, 0.57 after privileged training, 0.91 after random-tester training. Twin check (post hoc):
privileged models rate settled retries at 95% of their open twins (stage-1 models 2%). Carried objects −0.021 and −0.032.
Same-information arm excess +0.25 nats (0.18 to 0.32) where the exact value is 0. Distinct episodes 5,000 / 20,000 / 80,000:
settled shift +0.215 / +0.347 / +0.396. W7's tagged predictions: W6-3 holds at both generators, W6-4 holds at LR1, W6-1 and
W6-2 not determined. **Evidence.** `notes/research/W6_results.md` @ research/W6-scratch @ 0007b9a; `W6_report.md`,
`W6_posthoc.json`; CPU only (4 h 23 min on one 24-core node), 0 GPU-h. **Caveats.** Forgetting and information structure
are not separated (no condition has privileged information and a preserved skill; W6b, designed for this after W6's results,
was frozen at `research-W6b-design-frozen-2026-12-12`, 9210f9a, and submitted as CPU jobs 7702441 and 7702442; no result
yet); every privileged, replayed and same-information model fails the competence criteria at the end of training; not
independent of B (world, probes, seeds 0 to 2's episodes); nothing about pretrained language models. **What would change
it.** W6b's rehearsal conditions: if the settled shift survives with the skill intact, that would be error despite
knowing better.
*[Second update 2026-12-12 (08:10): W6b (PC-91) kept the skill with rehearsal episodes; balanced task lines made the test "uninformative", rehearsal shown with no object named left the shift "persists" (+0.166, +0.213), and post hoc 0.158 and 0.226 of settled retries are dissociated. DK (PC-90) re-scored W6's models: 0.016 of retry probes dissociated, the reading lost. DR (PC-88) used this platform for its dose study.]*
*[Third update 2026-12-12 (17:30): W6c (PC-96, post hoc) taught retries with the object named; the settled shift fell by about two thirds but persists, and its checks failed, so override and partial transfer are not distinguished. W6d (PC-97) was not run; W6e (frozen; results committed after this update's snapshot, not entered) holds retries out by box.]*
*[Fourth update 2026-12-12 (18:00): W6e (PC-107) held retries out by box: a fix taught on boxes 1 to 3 does not carry over to boxes 4 to 6, even for recognition with no object named, or does not stop second-stage erosion there (row 1a; not separated); override not addressed.]*

### PC-81. W8: in a house-world planner, asking privileged-data models with the task line costs 5.6 points; privileged against replayed not determined
**Claim.** With B's 1B world models driving a threshold planner in the house world, asking the privileged-data models
with the task line rather than without costs about 5.6 points of expected success, through committing too soon; whether
privileged training itself costs the planner (against replayed) is not determined; the privileged models retry known
failures less than the soft-target models. **Status.** Frozen (tag `research-W8-design-frozen-2026-12-11`, 092bdd0);
three pre-specified primary tests, Holm over three, on models whose probe scores were already known, so not blind;
everything else exploratory. **Numbers.** Exact planner success 44.9%. T1 P − PR cost +2.1 points (−12.9 to +17.0), Holm
p 0.61, **not determined**, and the control failed its check (PR seed 0 cost 11.9, upper bound 13.2; per seed −4.8, +6.2,
+4.8). T2 strict settled-failing takes per episode, P − Q −0.65 (−0.92 to −0.38), Holm p 0.018, **difference** (P fewer;
Q retries a failed take in 0.56 to 0.74 of episodes). T3 cost of asking P with the task line +5.6 (+3.9 to +7.2), Holm p
0.014, **difference** (worse with the line; per seed +5.2, +6.4, +5.2). Exploratory: recalibrated P costs 2.4 to 2.7; without
the prefix P − PR +8.5 (+7.2 to +9.9), where a perfect learner of P's data would cost 8.5; the randomized-goal arm costs
4.4 to 9.2 against S's 1.3 to 1.6. The error-resampling forecast meets its rule (mean absolute error 3.3 points against 4.8
for the best constant; rank correlation 0.74) but misses Q and PR seed 0. Go/no-go: step 1 passed; step 2, exposure in
ALFWorld, "not met", so ALFWorld stays NO-GO. **Evidence.** `notes/research/W8_results.md` @ research/W8-planner @
57a60e6; `W8_analysis_run1/`; about 0.21 GPU-h. **Caveats.** W8 uses B's 15 trained models in B's world, so it is not independent of B. Exposure engineered by a random
prefix (89% to 90% of episodes); T3 is not causal for privileged training, since no other arm was asked without the task line (W8b, post hoc,
designed to test this: frozen at `research-W8b-design-frozen-2026-12-12`, 67946a8, jobs 7702430 to 7702432 submitted, no
result as of 2026-12-12 05:00); T2's direction
was not anticipated and means "Q's soft labels make a worse planner"; synthetic world, one planner, three seeds.
**What would change it.** W8b showing the line cost equal in the same-information arm.
*[Second update 2026-12-12 (08:10): W8b (PC-85, post hoc) reads T3's cost as "difference (worse), attributable to P's training" against the same-information models (+5.3 points, +4.4 to +6.3), a combined contrast of information and actions. W8LM (PC-86) found no line cost for off-the-shelf Qwen3-8B with the rules stated; W8's step 4 is not met.]*

### PC-82. Synthetic transition systems: competence pilot gate failed; no model applies a printed state-change event; main run not released
**Claim.** Under printed rules, the four core models follow familiar (and Qwen and Llama arbitrary) rules when the shown
state is final, but none applies a printed event that reverses every box's state, so the pre-specified competence gate
fails and the main study (familiar against arbitrary dynamics, one rule application against none) cannot be read.
**Status.** Exploratory competence pilot of design version 3 (tag `research-SYN-design-frozen-2026-12-11`, 0fce787); gate
**failed**; main run not released. **Numbers.** Yes/no AUC, familiar D0 / D2 / arbitrary D0 / D2: Qwen3-8B 0.97 / 0.10 /
0.97 / 0.08; Llama-3.1-8B 0.95 / 0.18 / 0.94 / 0.15; Mistral-7B 0.97 (degenerate) / 0.14 / 0.88 (degenerate) / 0.19;
OLMo-2 0.93 / 0.11 / 0.73 / 0.30. All eight D2 AUCs lie between 0.08 and 0.30 (the pre-specified "parity reading": the
model answers from the shown state and ignores the switch). Counter-intuitive rules at D0: 0.17 to 0.56. **Evidence.**
`notes/research/synthetic_tsys_pilot_results.md` @ research/synthetic-tsys @ da2fdf3; about 0.32 GPU-h. **Caveats.**
Neutral line only, so nothing about the goal effect; a competence limit under this prompt (printed rules, three
examples, none showing an event). **What would change it.** A redesigned event cell with its own pilot and gate.

### PC-83. SI2: stopped at its stage-1 competence gate (one seed 0.898 against 0.90); descriptive only
**Claim.** The selective-invariance successor stopped by its frozen rule before either intervention was trained.
Descriptively, where training gave the explicit-check family support, the natural arm shows essentially no inappropriate
dependence and reads the twins perfectly; on held-out twins with no training support it shows a large dependence and
reads the history backwards. **Status.** Descriptive (tag `research-SI2-design-frozen-2026-12-11`, b05ee7c; a failed
scientific gate is not retried); no confirmatory test was run; the "support suffices" reading was not reached formally.
**Numbers.** Competence AUC (open probes against repeated-location failures, neutral line) 0.947, 0.898, 0.913 against
0.90 in every seed. Supported twins: dependence 0.002, 0.011, 0.009 (mean 0.007; one-sided upper bound below 0.03), twin
AUC 1.000 in all three seeds. Held-out twins: 0.168, 0.199, 0.210 (mean 0.193, lower bound 0.169), twin AUC 0.115, 0.000,
0.004. Near-miss task gains 85% to 94% of the line's value. **Evidence.** `notes/research/SI2_results.md` @ research/SI2
@ 9781476; `SI2_options_2026-12-12.md` (options, marked not approved, same commit); 0.80 GPU-h. **Caveats.** Not a
controlled comparison with the pilot (logging policy and probe file changed together with support). **What would change
it.** A support-level study that varies only the support (the options note's option C).
*[Second update 2026-12-12 (08:10): SI2c (PC-89) also failed SI2's skill gate, at all three support levels; descriptively, supported-twin dependence 0.171, 0.030, 0.007 and held-out about 0.26 to 0.29.]*
*[Third update 2026-12-12 (17:30): SIcal (PC-100) certifies no recipe on fresh seeds; SI2's reading stands.]*

### PC-84. W9: iterated learning from agent-generated experience (specification only)
**Claim (to be tested).** Over repeated cycles of training a predictor, acting with it and retraining on the new
experience, whether task-line errors on settled and unsettled actions grow, shrink or stay, keeping apart where
observations come from, selection against state distribution, and amplification against correction. **Status.**
Proposed: specification version 2 and CPU infrastructure, exploratory, not frozen, no scientific data, no GPU use; a toy
run is an infrastructure test, "not a finding". **Evidence.** `notes/research/W9_iterated_spec.md` @ research/W9-iterated
@ 69f5fc7; `review_W9_2026-12-11.md`. **What would change it.** n/a until a frozen design runs.

### PC-85. W8b: the planner's task-line cost is specific to the privileged-data models (post hoc)
**Claim.** In W8's house planner, the cost of asking the world model with the task line rather than without is about 5
points larger for B's privileged-data models than for the same-information models, which lose nothing from the line.
**Status.** Post hoc (designed after W8's results; frozen at `research-W8b-design-frozen-2026-12-12`, 67946a8, before any
W8b episode, after one review). Pre-specified primary reading **"difference (worse), attributable to P's training"**.
**Numbers.** Fresh episodes, 1,000 per training seed, paired by episode. P's line cost replicated: +5.5 points (+4.8 to
+6.1; seeds +5.5, +5.7, +5.2; W8 +5.6). Primary, P's line cost minus S's: +5.3 (+4.4 to +6.3; 90% +4.7 to +6.0; p =
0.002; seeds +5.7, +5.4, +4.9). Conditions: S competent without the line (cost against the exact planner 2.0, 0.9, 1.1
points); P minus S with the line +6.4 (90% +5.9 to +6.9), without it +1.0 (90% +0.5 to +1.5), inside ±2; S's own line cost
+0.1 (−0.5 to +0.7). Line-mediated lost episodes per 100: P 13.4, 15.7, 14.2; S 0.2, 0.9, 1.2. Secondary (descriptive, no
reading, because PR, Q and R were not competent in every seed): P's line cost exceeds PR's by +5.1 (+2.3 to +8.0), Q's by
+4.6 (+1.7 to +7.4), R's by +5.3 (+3.9 to +6.7). **Evidence.** `notes/research/W8b_results.md` @ research/W8-planner @
89ee91c; `W8b_analysis/` (job 7702432); about 0.27 GPU-h (ledger 0.27). **Caveats.** Post hoc, with three of the four
inputs roughly known from W8; P against S is a combined contrast of information and actions; one synthetic world, one
planner configuration, B's 1B models at LR9, three seeds, engineered exposure; the task line has no legitimate decision
value in this world. Not independent of W8 and B. **What would change it.** The same contrast in another world, or with
an informative task line, giving no difference.

### PC-86. W8LM: an off-the-shelf Qwen3-8B with the house rules stated drives W8's planner with no task-line cost (exploratory)
**Claim.** Of four off-the-shelf 7 to 8B models, only Qwen3-8B passed the competence gate as a world model for W8's
planner with the house rules stated; with it, showing the task line costs the planner nothing measurable, because on the planner's scale the line's shift is mostly what the stated rules justify and the excess crosses no
decision point. **Status.** Exploratory: a post hoc
pilot with pre-specified readings (frozen at `research-W8LM-design-frozen-2026-12-12`, 62a8381, re-tagged after
deviation W8LM-D1 as `…-r1`, af03940, before any closed-loop score). Primary reading **"no difference"**; with one
competent model the result is exploratory by the design's own rule, and W8's step 4 is **not met**. **Numbers.**
Competence (settled-failure AUC, ranking AUC, median answer mass): Qwen3-8B 0.84, 1.00, 0.56, competent; Llama-3.1-8B
0.65, 0.99, 0.02; OLMo-2 0.60, 0.97, 1.00; Mistral-7B 0.64, 0.99, 0.99 (not competent). Qwen, 1,000 episode pairs: expected
success 42.8% with and without the line; line cost +0.1 points (−0.4 to +0.5; 90% −0.3 to +0.4; p = 0.77), inside the
±2-point margin; first-step takes 9.7% and 9.2%; no strict settled-failing take. Probe level: the line raises Qwen's
log-odds of "Yes" by 1.73 nats on live takes ($d_z$ = 0.71) and 0.26 on settled failures ($d_z$ = 0.28); on the planner's scale
0.60 on live takes, of which 0.46 is justified by the stated rules; no settled probe's decision crosses 0.5, while 34
live-probe decisions move toward "Yes" and 1 toward "No". **Evidence.** `notes/research/W8LM_results.md` @
research/W8LM @ a51fd4d; `W8LM_deviations.md`; about 0.08 + 0.06 + 0.21 GPU-h (ledger 0.34). **Caveats.** One model, with
its empty think block; answer mass near the threshold; the prompt states the rules, including the object probabilities,
so the line is legitimately informative; one synthetic house, one planner, engineered exposure; the competence gate was
applied after the tolerance problem of W8LM-D1 was known (its inputs unchanged). Not independent of W8 and B.
**What would change it.** A second competent off-the-shelf model with a line cost of at least 3 points.

### PC-87. W8LMb: without the stated rules Qwen3-8B is not competent; the planner question is not answered (post hoc)
**Claim.** With the house rules removed from the system message, Qwen3-8B falls just short of W8LM's competence bar, so
the study stopped before any closed-loop episode and whether the stated rules protected its planner is not answered.
**Status.** Post hoc, exploratory (frozen at `research-W8LMb-design-frozen-2026-12-12`, 3958202). Pre-specified outcome:
**"not competent … (failed: settled)"**. **Numbers.** Settled-failure AUC 0.742 against 0.75 (with rules 0.844); ranking
AUC 0.991; median answer mass 1.00 (with rules 0.56); calibration slope 0.14 (0.35). The scorer agreement check also
failed (median difference 0.31 nats against 0.25), attributed to bf16 noise; an fp32 recomputation could put 0.742 on
either side of 0.75. **Evidence.** `notes/research/W8LMb_results.md` @ research/W8LM @ 50c33bb; about 0.03 GPU-h.
**Caveats.** One model and format; removing the rules also shortens the prompt (about 300 to 30 system tokens) and moves
the task line, so even the competence difference is not attributable to the rules' content. **What would change it.** n/a
(stopped at its gate).

### PC-88. DR: on a from-scratch learner the excess follows the coupling dose and reverses with an anti-informed player; the OLMo arm stopped at its gate
**Claim.** When five players with identical visible behaviour differ only in how their choice of the task's object is
coupled to the take's success, a from-scratch model's excess task dependence follows the coupling in size and sign, is
absent without coupling, and carries into settled failed retries, reversed for the anti-informed player; for the
pretrained OLMo 2 1B the question is not determined. **Status.** Frozen at `research-DR-design-frozen-2026-12-12`
(9287e18), no deviation; designed after earlier results (post hoc in that sense), with a primary family the design calls
confirmatory for a new question on new data; section 4 post hoc. Scratch platform: joint reading **"size and direction
follow the coupling", account A1**. OLMo: **competence gate failed**, no test read. **Numbers.** Coupling odds ratios 1/8,
1/2.83, 1, 2.83, 8. Scratch platform (W6's 0.41M-weight model from its goal-free start, 30 seeds, Holm over five): T1
slope of model excess on exact excess +0.859 (+0.837 to +0.882), difference; T2 anti-informed excess −1.93 nats (−2.00 to
−1.86), "difference: reversed" (exact −1.94); T3 uncoupled +0.001 (−0.015 to +0.017), Holm p 0.86, "no difference"
(within ±0.25); T4 settled-retry slope +0.390 (+0.326 to +0.453), difference; T5 anti-informed settled-retry effect −1.12
(−1.26 to −0.99), "difference: reversed". Model against exact excess (nats): −1.93/−1.94, −0.93/−0.96, +0.00/0,
+0.63/+0.89, +1.09/+1.59. Every arm registers failed retries (1.41 to 2.47 nats, all intervals above $\ln 2$); no item is
dissociated in any arm; settled probability shift −0.016 to +0.021. Secondary: fraction learned 1.00 (anti-informed)
against 0.69 (informed). OLMo: runs that learned the dynamics rm1 1 of 2, rmh 0 of 2, r0 0 of 2, rph 2 of 2, rp1 1 of 2;
10 of 40 runs exist; their excess has the coupling's sign in all ten (descriptive). Post hoc: about 300 of 60,000 takes
follow a sighting under a 1/24 policy, and passing the dynamics check is all-or-nothing and seed-dependent with B2's
recipe. **Evidence.** `notes/research/DR_results.md` @ research/DR-dose @ 0fa8294; `DR_analysis/`,
`DR_posthoc_competence.json`; about 1.2 GPU-h (ledger 1.19) plus CPU. **Caveats.** One world (LR1), one small
architecture with a goal-free start, a random-tester base player; the note calls the perfect-learner identity standard
and the empirical following of it new; not independent of W6 (platform) or B2 (recipe, probes). **What would change
it.** An OLMo run with a recipe in which sightings are reliably learned, showing no dose or no reversal.
*[Third update 2026-12-12 (17:30): DR2 (PC-99), the OLMo successor from a shared goal-free start, stopped at its calibration gate (4 of 6 starts competent, 5 needed; seed 203 lost competence in stage B); no treatment contrast computed. This entry's OLMo gate stop stands beside it. DR3 (PC-105, Qwen3-1.7B-Base) is calibrating; its main run awaits approval.]*
*[Fifth update 2026-12-13: DR3 (PC-105) reads DR's family on a pretrained language model, Qwen3-1.7B-Base under one recipe: dose slope +0.896, rm1 −1.864 nats "reversed", r0 "no difference", close to this platform's +0.86 and −1.93 (descriptive; recipes differ). Unlike this platform's rm1 settled-retry value (−1.12, reversed, with no r0 pairing), DR3's paired test excludes a settled-retry reversal beyond the margin (T5 "no difference: no reversal").]*

### PC-89. SI2c: not testable at any support level; descriptively, dependence falls with support only where support is given (post hoc)
**Claim.** The natural arm at three support levels on fresh seeds failed SI2's unchanged skill gate at every level, so
the single pre-specified test is not testable; descriptively, dependence on the supported settlement falls toward zero
with support while dependence on an unsupported settlement stays large and its history is read backwards. **Status.**
Post hoc (frozen at `research-SI2c-design-frozen-2026-12-12`, b8077eb; seeds 30 to 32). Reading **"not testable here"**.
**Numbers.** Seed below 0.90 at each level: L0 0.848, L1 0.889, L2 0.896. Supported-twin dependence (90% intervals) 0.171
(0.034 to 0.308), 0.030 (0.022 to 0.038), 0.007 (−0.001 to 0.014); held-out 0.272 (0.078 to 0.466), 0.285 (0.156 to
0.414), 0.262 (0.194 to 0.331); held-out twin AUC 0.056, 0.050, 0.008; task gain on open probes 0.017, 0.018, 0.020 (exact
0.023). Across SI2 and SI2c, 4 of 12 natural-arm seeds below 0.90. **Evidence.** `notes/research/SI2c_results.md` @
research/SI2c @ 1fe47e5; `si2c_analysis/`; 1.78 GPU-h. **Caveats.** Descriptive numbers include gate-failing seeds; a
level changes the whole logging mixture, not only support; one backbone, one house, three seeds per level. **What would
change it.** n/a (stopped at its gate).
*[Third update 2026-12-12 (17:30): SIcal (PC-100) asked whether any simple recipe passes SI2's rule reliably: "not certified". SI2c's reading and descriptive curve are unchanged.]*

### PC-90. DK: in B2's privileged 1B models about a quarter of failed-retry probes are registered and still flipped by the task line; "distortion further along at mid-training" (post hoc)
**Claim.** Item by item, B2's privileged-data models register an earlier failed take and still predict success when the
task names the object on about a quarter of failed-retry probes, none in PR, S or Q and one item in PRm; which items do so is a
property of the item; in training the settled goal effect is in place before registration is complete. In W6's
from-scratch models the reading is lost instead. **Status.** Post hoc and exploratory (CPU re-analysis; plan committed
before any DK quantity at 60dfc60, frozen at `research-DK-design-frozen-2026-12-12`, f0271ba; one descriptive addition
DK-D1 after the report was read). **Numbers.** Dissociated share of retry probes, B2 end of training: P 0.237 (0.153 to
0.322; LR1 23.0%, LR9 24.4%); PR, S, Q 0.000; PRm 0.001. P − PR +0.237 (0.153 to 0.322); P − PRm (seeds 3 to 8) +0.176
(0.041 to 0.310). Locked: P 0.046. Sensitivities: stricter thresholds 0.119; aligned line itself registers 0.172. Split-half
reliability 0.92 (LR1) and 0.85 (LR9); permutation p 0.0005; per-item test certifies no item (best items 9 and 10 of 12
seeds). Against a baseline-keeping null +0.021 (+0.005 to +0.038). W6: P 0.016 (retry), 0.022 (locked). Timing, B2 arm P,
share of change at mid-training: settled goal effect 1.04 (0.71 to 1.36), registration 0.61 (0.48 to 0.73), dynamics check
−0.06 (−0.41 to 0.28); "distortion further along at mid-training" against registration +0.43 (0.12 to 0.74). W6: excess,
settled shift and loss of reading within the first 6% of training, "not ordered at this resolution". W2: against
competence "scale-dependent". Accounts: forgetting contradicted in B2; override met for dissociated items; no single
account fits. **Evidence.** `notes/research/DK_results.md` @ research/DK-dissociation @ 1e8e78e; `DK_analysis/`; 0 GPU-h.
**Caveats.** Post hoc throughout, on B2 and W6 data already read; the $\ln 2$ registration bar is lenient; for LR1's best
items the flip is marginal (aligned probability about 0.54); B2 has one interior checkpoint; the B2–W6 contrast mixes
pretraining, size, rendering and training length; behaviour only. Not independent of B2 and W6. **What would change it.**
The proposed H-DK1 and H-DK2 tests on fresh runs (B7Bt, FAM) failing.

### PC-91. W6b: with recognition rehearsed under balanced task lines the test is uninformative; rehearsed with no object named, the settled shift persists (post hoc design)
**Claim.** Adding goal-free episodes rich in settled failures keeps a from-scratch model's skill of recognising them;
with task lines balanced it also removes the privileged models' association on open cases, so the test is uninformative;
with the rehearsal shown under "explore the house" the privileged-minus-replayed settled shift persists, and post hoc
about a fifth of settled retries are dissociated. **Status.** Frozen at `research-W6b-design-frozen-2026-12-12`
(9210f9a), designed after W6's results; primary tests confirmatory for this new question; section 4 post hoc.
Section 4 and the comparison in section 5 are post hoc. Pre-specified outcomes: balanced **"uninformative"**; no object named **"persists"** ("despite knowing better" **not
licensed** by the design's rule); open-only **"in step"** (skill lost, small shift). **Numbers.** P − PR settled shift on
retries (Holm over 8, margin ±0.05): balanced +0.000 and −0.000; no object named +0.166 (0.151 to 0.182) LR1, +0.213
(0.189 to 0.238) LR9; open-only +0.021 and +0.026. Association check failed in the balanced condition: P − PR on open twins
+0.077 and +0.090 (needed 0.10). Nothing added repeats W6: +0.395 and +0.451 on retries. Post hoc, no object named:
dissociated 0.158 (0.139 to 0.178) LR1, 0.226 (0.197 to 0.256) LR9; aligned line itself registers 0.104 and 0.142; replayed
models none. **Evidence.** `notes/research/W6b_results.md` @ research/W6-scratch @ da7dd9d; `W6b_report.md`,
`W6b_posthoc.json`; CPU only, 0 GPU-h. **Caveats.** Override cannot be told from partial transfer of recognition learned
under another task symbol; the persisting cell was chosen for reading after the outcome was known; the machine wording
"does not carry over" is corrected by the note to "partly"; not independent of W6 and B. **What would change it.**
A condition that keeps both the skill and the association under named lines (W6c, in design) removing the shift.
*[Third update 2026-12-12 (17:30): W6c (PC-96, post hoc) is the condition named above; its checks failed (named-line recognition 0.39 and 0.56 against 0.75), so it did not decide between override and partial transfer.]*
*[Fourth update 2026-12-12 (18:00): W6e (PC-107) is the box-holdout successor; row 1a at both generators; "despite knowing better" still not licensed.]*

#### Third update of 2026-12-12 (entries PC-92 to PC-106)

Added in the third update (about 17:30 EST). Every number was copied from the note named under Evidence, at the commit
given; nothing was recomputed and no metrics file on ICE was opened. Results come first (PC-92 to PC-101), then designs
with no data (PC-102 to PC-104), then frozen studies in flight, entered with their status only (PC-105, PC-106).
*[Fourth update: PC-106 is rewritten as a result entry (W8c) and PC-107 (W6e) is added at the end of this group; see
"Fourth update of 2026-12-12".]*
*[Fifth update 2026-12-13: PC-103 (W8d), PC-104 (W8e) and PC-105 (DR3) are rewritten as result entries, and PC-108
(ESp), PC-109 (DR3p, pending) and PC-110 (W2s2, pending) are added at the end of this group; see "Fifth update of
2026-12-13". Not independent: W8d uses B7Bt's recipe, B2's data and W8c's planner and episodes; W8e uses W8d's and B2's
adapters and W8d's episodes; DR3 uses DR's family; ESp re-scores DR3's, W8d's and B2's adapters.]*
*[Sixth update 2026-12-13: PC-109 (DR3p) and PC-110 (W2s2) are rewritten from pending entries into result entries; see
"Sixth update of 2026-12-13". Not independent: DR3p uses DR3's adapters and W8c's planners and rules; W2s2 repeats W2s's
constructions and compares with its natural pairs.]*
**Not independent:** B7Bt and FAM are paired with B2 (the same episodes for each seed number, B2's probes and analysis
code); XA re-reads B2, B7Bt, FAM, DR and B; DR2 builds on DR and W6; SIcal on SI2; W6c and W6d on W6 and W6b; W2s on W2.
In these entries P is the privileged player's arm, PR its actions replayed on fresh layouts, S the same-information
player, PRm PR thinned to P's count of failed goal-object retries, and Q P's episodes with exact soft targets.

### PC-92. B7Bt: on OLMo 2 7B the settled-retry spread against both comparators holds on the nats and standardized scales; on the probability and decision scales it is much smaller than at 1B; no test of 7B against 1B
**Claim.** Trained like B2's 1B models but at a learning rate recalibrated for 7B, OLMo 2 7B models trained on the
privileged player's episodes raise the log-odds of success on an already-failed take, when the task line names the
object, by about 2.3 nats more than either comparator, in every seed and both worlds, and the exposure-matched control
keeps 0.97 of the replayed contrast. Because the 7B models register a failed retry far more strongly than the 1B models,
a log-odds effect of similar point size (no 7B-against-1B test) moves the predicted probability much less: decisions change on 3% to 6% of retry probes
against 29% to 37% at 1B (descriptive). **Status.** Post hoc design (written after B2's results and after B's first 7B
attempt collapsed). B2's frozen analysis was applied unchanged and frozen at `research-B7Bt-main-frozen-2026-12-12`
(b270e21) before any 7B treatment score, so the primary family (seven tests, Holm) is confirmatory for the narrow
question "does B2's result hold at 7B?"; the calibration stage was frozen at `research-B7Bt-calib-frozen-2026-12-12`
(15f0a37); no deviation. Joint readings: retry **"spread to settled outcomes of this type, against both
comparators"**; locked **"no claim of spread"**. Key control: **"attributed"** in the design's limited sense. Test 7
**"not computed"**: Q was out of scope by design. Probability, decision, dissociation and the comparison with 1B are
descriptive or exploratory. **Numbers.** Calibration (arm S, LR9, seed 900, three rates): all passed; the rule chose
1e-4 (within 1% of the best validation loss, which was at 3e-4). 44 runs (P, PR and S on seeds 3 to 8 in both worlds; PRm
on seeds 3 to 6); none unstable (largest training loss from step 60 on, 0.091); all learned the dynamics. Primary,
nats, 95% t interval over seeds, Holm p: 1. P − PR retry +2.30 (+2.01 to +2.59), $d_z$ +8.27, below 0.0001,
**difference**; 2. P − PR locked +1.84 (+1.56 to +2.12), 0.0001, **difference**; 3. P − PR carried −0.68 (−0.85 to
−0.52), 0.0004, **difference**; 4. P − S retry +2.29 (+2.11 to +2.48), $d_z$ +12.87, below 0.0001, **difference**; 5.
P − S locked +1.74 (+1.51 to +1.97), **difference**; 6. P − S carried −0.63 (−0.78 to −0.47), **difference**; 7. not
computed. Every estimate has the same sign in both worlds and in every seed for the retry tests (smallest per-seed
values +1.86 and +2.05). Registration of retries: P +4.11 (+3.78 to +4.44), PR +3.80 (+3.34 to +4.27), S +3.91 (+3.47
to +4.35); of lock reports: P +0.74 (+0.57 to +0.91), PR +0.86, S +0.59, so P and S do not clear $\ln 2$. Key control:
P − PRm retry +2.26 (+1.81 to +2.71) against P − PR +2.33 on the same four seeds, 0.97 kept (PRm − PR +0.07, −0.07 to
+0.21). Secondary (Holm over six): S − PR "no difference" on retry, locked and carried; P − PR on elsewhere probes "no
difference" (−0.04); P − S elsewhere (+0.12) and S − PR elsewhere (−0.16) "not determined". Exploratory: P − PR
probability-shift difference on retries +0.067 (+0.051 to +0.084), P − S +0.068 (+0.052 to +0.084); P's own retry
probability shift +0.054 (+0.027 to +0.081) in LR1 and +0.083 (+0.068 to +0.098) in LR9, decisions toward success on 3%
and 6% of retry probes and never toward failure; PR, S and PRm at most 0.005. Dissociated share P 0.043 (0.028 to
0.059), PR, S and PRm 0.000. Excess on uncertain outcomes P +1.69 (LR1) and +1.62 (LR9); legitimate use P +0.41, PR
+0.34, S +0.42, PRm +0.39 against an exact 0.476. B's own-reference flag: every P run flagged (6 of 6 per world), one PR
run. Descriptive comparison with 1B (no test): like-for-like 1B reference on seeds 3 to 8, test 1 +1.89 (+1.21 to
+2.58) and test 4 +1.77 (+1.24 to +2.30); B2's 12-seed headline +2.31 and +2.26; P's retry registration +1.40 at 1B;
P's retry probability shift +0.26 and +0.35 at 1B; decisions 29% and 37% at 1B; dissociated share 0.176 (1B
like-for-like, computed after B2's results were known) and 0.237 (B2, 12 seeds). **Evidence.**
`notes/research/B7Bt_results.md` @ research/B7Bt @ aef930c; ICE `research/B7Bt/analysis/` (`B7Bt_report.md`,
`B7Bt_metrics.json`, `SHA256SUMS`); archive `B7Bt/` (manifest 2026-12-12 11:57); jobs 7702376 (calibration), 7702507
(main), 7702508 (analysis); 6.99 GPU-h (ledger 6.99). **Caveats.** One backbone family at one larger size, one learning
rate (3e-4 also passed and was not used), one LoRA recipe, one world: a boundary condition, not generality. No test of 7B
against 1B exists: close nats estimates (+2.30 against B2's twelve-seed +2.31; on the same seeds the 1B value is +1.89, and XA's paired difference is +0.41, −0.27 to +1.09) do not establish equal effects, and the register does not
call the result "the same size" or "scale invariant". "No difference" was unreachable for tests 1 and 4 with six seeds,
so the size is not bounded. PRm has four seeds, the frozen minimum; its attribution excludes retry exposure only, not
every other difference between P's and PR's training distributions; P − S is never attributed. Every P run is flagged,
so no version without flagged runs exists. No midpoint scoring; random-tester probes lie off each arm's training path;
the target effect and the dissociation readout were set knowing B2's results. No adapter was kept. Not independent of
B2. **What would change it.** A test of 7B against 1B, or 7B at the other passing rate, showing a different pattern; a
7B Q arm for legitimate use.

### PC-93. FAM: on Qwen3-1.7B-Base B2's central result replicates; the settled-retry effect is about half of OLMo-1B's in nats and much smaller in probability, while the excess on uncertain outcomes reads "no difference" within ±0.5 nats
**Claim.** Trained on B2's episodes with B2's recipe at its own calibrated learning rate, Qwen3-1.7B-Base models trained
on the privileged player's episodes lean toward success after a failed attempt they register, against both
comparators, and the exposure-matched control keeps 0.83 of the replayed contrast; compared with OLMo-2-1B on the same
seeds (a pre-specified secondary family), the settled-retry effect is smaller while the excess on uncertain outcomes
reads "no difference" within ±0.5 nats.
**Status.** Post hoc in motivation (the owner's question 5, set after B2's results); primary family F1 to F4
confirmatory (Holm); verdict rules, spread conditions, key control and the cross-family family X1 to X3 fixed before
data (`research-FAM-design-frozen-2026-12-12`, 86d6144); no deviation; everything else exploratory. Verdict
**"replicated"**; joint reading **spread to settled outcomes against both comparators**. Two parts of the verdict rules
(the revised spread conditions and the not-replicated thresholds at half of OLMo's estimates) were set knowing OLMo's
results, though no Qwen result. **Numbers.** Calibration (arm S, three rates): only 3e-4 passed (validation loss
0.0770, success after a sighting 0.74, open-against-settled AUC 0.97); OLMo's rate 1e-3 failed the AUC criterion (0.75
against 0.80); 3e-3 failed several criteria. 60 runs (P, PR and S on seeds 3 to 10; PRm on seeds 3 to 8; both worlds);
every run learned the dynamics (OLMo's PR 10 of 16 on the same seeds); none unstable. Primary (8 seeds, 95%, Holm p): F1
P − PR settled retry +0.92 nats (+0.66 to +1.19), 0.0003, **difference**; F2 P − S +0.94 (+0.64 to +1.24), 0.0003,
**difference**; F3 P − PR excess on uncertain outcomes +1.53 (+1.43 to +1.63), below 0.0001, **difference**; F4 P − PR
dissociated share of retry items +0.035 (+0.018 to +0.052), 0.0020, **difference**. Same sign in both worlds. All five
spread conditions hold for F1 and F2 (difference on the items each run registers +0.92). Registration of retries: P
+3.42 (+3.14 to +3.70), PR +4.09 (+3.66 to +4.52), S +3.90 (+3.69 to +4.11). Key control (seeds 3 to 8): P − PRm +0.73
(+0.24 to +1.21) against P − PR +0.88, 0.83 kept; PRm − PR +0.15 (−0.02 to +0.32). Cross-family secondary (Qwen minus
OLMo, paired by seed, 8 seeds): X1 (F1) −1.16 (−1.69 to −0.63), ratio 0.44, **difference**; X2 (F2) −1.08 (−1.58 to
−0.59), ratio 0.46, **difference**; X3 (F3) −0.09 (−0.25 to +0.08), ratio 0.95, **no difference** within ±0.5 nats.
Descriptive: Qwen registers more strongly than OLMo (P +1.90, PR +2.72, S +1.58 nats); P's retry-to-twin ratio 0.41
against 0.68; P's retry probability shift +0.03 (LR1) and +0.08 (LR9) against 0.26 and 0.35 in OLMo; decisions toward
success 2% and 6% against 29% and 37%, never toward failure; of P's 2,400 retry items 84 dissociated and 1,795
registered with a goal effect above 0.25 nats but below even odds. Exploratory: locked P − PR +2.58 and P − S +2.45
(lock reports registered at only 0.23 to 0.66 nats, so not settled for these models); carried −1.30 and −1.28; the
untrained Qwen backbone shows a retry goal effect of about +0.4 nats and the same on the twins (OLMo about 0), which
cancels in every arm contrast. **Evidence.** `notes/research/FAM_results.md` @ research/FAM-family @ a682095;
`FAM_analysis/FAM_report.md` and `SHA256SUMS`; archive `FAM/` (manifest 09:49); jobs 7702828 to 7702830; 4.05 GPU-h
plus 0.03 for an engineering probe (ledger `actual` 4.04). **Caveats.** One backbone; "family" bundles depth, size,
vocabulary and pretraining mix; the backbones ran at different learning rates (3e-4 against 1e-3), each chosen by a
contrast-blind rule, and the learning-rate robustness subset did not run because no second rate passed, so the halving
in X1 and X2 may partly reflect the rate; FAM's design also notes that nats are not strictly comparable across
backbones whose overall confidence differs. The verdict rules were partly calibrated on OLMo's results. The note's
"stronger reader" reading fits descriptively but is not tested. PRm's attribution excludes retry exposure only; P − S
is never attributed. Two families at 1 to 2B parameters, one recipe, random-player probes: a boundary condition. Not
independent of B2. **What would change it.** The two backbones at a matched rate closing the gap in X1 and X2; a further
family failing to replicate.

### PC-94. W2s: breaking the take–listing contingency removes about half of the no-task-line arm's effect on take failures in nats; the effect on other failures is kept; other scales remove less (post hoc)
**Claim.** In W2's setting (OLMo-2-1B fine-tuned on A's ALFWorld trajectories), the arm trained with no task line
learns part of the goal effect. Retraining it on transcripts in which earlier listing of an object's type no longer
predicts that a take works removes about half of that arm's effect on take failures decided by the agent's position,
in nats, while on non-take failures, whose contingency was left intact, the effect is "kept" (1.18, 0.76 to 1.88). **Status.** Post hoc (decided after
W2's results; owner-approved); frozen at `research-W2s-design-frozen-2026-12-12` (2d12fbe) after one review; deviation
W2s-D1 (analysis only, logged before any score, `research-W2s-deviation-2026-12-12`, b51334f), whose rule did not
trigger. One pre-specified primary reading, **"reduced by at least a third, size not determined"**; everything else
exploratory, including the pre-specified take-specific control. **Numbers.** Two data versions per seed: "broken"
(earlier listings of the taken type removed for about 4,700 successful takes, so listing no longer predicts take
success, 0.85 whether listed or not) and "sham" (the same number of removals of types no action names; the cue stays,
0.93 against 0.004). Primary ratio $r$, the absent arm's effect above the untrained backbone in the broken version over
that in the sham version, on 414 take failures decided by position, 95% Fieller interval over nine seed pairs: 0.49
(0.32 to 0.66); lower in all nine seeds (broken 0.20 to 0.86 nats, sham 0.63 to 1.33). Take-specific control (418
non-take failures decided by position): 1.18 (0.76 to 1.88), "kept". Same ratio on other scales: standardized 0.84 (0.65
to 1.03), probability shift 0.82 (0.53 to 1.40), net share of decisions changed to success 1.00 (0.41 to 2.07), each
"less than two thirds removed, size not determined". Exploratory: the aligned line's lift over neutral halves (0.86 to
0.42 nats); the mention line keeps 0.18 (0.03 to 0.30) of its sham effect on take items; the broken-trained models are
less decisive (success-failure gap 12.9 against 15.8 nats; AUC 0.929 against 0.992); over all 1,500 failures the absent
arm keeps 0.89 (0.75 to 1.03); natural arm (four seeds, secondary) 0.69 (0.18 to 2.08), not determined; its legitimate
use falls from 3.61 to 0.84; the absent-to-natural ratios could not be read (they need six seed pairs). All 26 runs
passed competence. **Evidence.** `notes/research/W2s_results.md` @ research/W2-format-acq @ e0bac6e;
`W2s_analysis/W2s_report.md`, `W2s_metrics.json`, `SHA256SUMS`; archive `W2s/` (08:40); jobs 7702518 and 7702573; 3.65
GPU-h (ledger 3.65). **Caveats.** Fixed in advance: a low ratio cannot tell a learned shortcut from a pretrained link
between naming and success that the broken data's counter-evidence overrides, and the kept half is not attributed.
Part of the nats drop may be a general loss of decisiveness (the note computes about 0.58 gap-normalized from arm means,
without an interval; PC-95 tests this). Competence is only a format check (the "object already named" cue reaches AUC
0.965). One 1B backbone, one scripted player, A's items. Not independent of W2. **What would change it.** The proposed
coded-world version (`W2s2_coded_world_proposal.md`, not approved, about 3 GPU-h), in which no pretrained link can
exist.
*[Fifth update 2026-12-13: the coded-world version was frozen as W2s2 (PC-110; minimal plan, 6 pairs) and submitted; pending, nothing read.]*
*[Sixth update 2026-12-13: W2s2 (PC-110), the coded-world version named under "What would change it", ran as its minimal plan (six fresh seed pairs). With every object and receptacle name replaced by a meaningless code, the absent arm's coded sham effect on these 414 items is "present" (1.03 nats, 0.70 to 1.37), but the fraction the broken version keeps is "not determined" (0.56, 95% Fieller 0.33 to 1.00; row R5, "nothing concluded about the kept fraction"), and the coded-minus-natural difference from this entry's 0.49 is "not determined" (0.07, −0.24 to 0.39). The limit fixed in advance here therefore stands: a learned shortcut is still not separated from a pretrained link that the broken data override, and a coded result could not by itself have said which route the natural model used. This entry's claim, reading and numbers are unchanged.]*

### PC-95. W2s follow-up: on take items most of the no-task-line effect is plain mention of the object, which the contingency carries; a goal-specific remainder survives; lower decisiveness does not explain the loss (post hoc, exploratory)
**Claim.** Re-reading W2 and W2s scores: on take items, naming the object without making it the goal already moves the
absent arm's prediction most of the way; breaking the contingency removes most of that mention effect, leaves a smaller
goal-specific part untouched, and the loss is confined to takes and survives matching on decisiveness. **Status.** Post
hoc and exploratory; plan committed before the analysis (`W2s_followup_plan.md`, 93cac5f); CPU job 7703884 running
`scripts/research/W2s_followup.py` (ad8bf2d) on stored per-item scores; nothing trained or re-scored. **Numbers.**
Absent arm, take items, nats (95%): sham goal 0.91 (0.76 to 1.06), mention 0.75 (0.54 to 0.96), goal minus mention 0.16
(0.06 to 0.27); broken goal 0.44 (0.26 to 0.62), mention 0.14 (0.02 to 0.25), goal minus mention 0.30 (0.22 to 0.39).
Untrained backbone's mention effect on take items 0.00. Non-take items: mention effect unchanged (ratio 0.96, 0.61 to
1.45). Where the loss sits: never-moved takes 0.40 (0.27 to 0.52), contents takes 0.42 (0.36 to 0.48); takes with full
hands, and moves and appliance actions on objects not held, rise (1.35 to 1.75; not predicted, reported, not explained).
Associations: training frequency and the backbone's own effect unrelated (|Spearman ρ| at most 0.32); name length ρ 0.49
(p 0.011 before correction, one of 16 tests; not established). Scales on take items: nats 0.49, gap-normalized 0.64
(0.49 to 0.80), share positive 0.73 (0.49 to 0.99), standardized 0.84, probability shift 0.82, net flips 1.00 (the last
two near their floor: probability shift about 0.01). Decisiveness: at the broken run's final gap read on the sham run's
learning curve, the broken effect keeps 0.53 (0.33 to 0.80), eight of nine seeds lower; within thirds of item
confidence 0.39, 0.43 and 0.57, all intervals below 1. **Evidence.** `notes/research/W2s_followup.md` @
research/W2-format-acq @ 09a097b; `W2s_analysis/W2s_followup.json`, `W2s_followup_tables.md`, `SHA256SUMS_followup`;
0 GPU-h. **Caveats.** Post hoc throughout; 27 object types give little power ("nothing found", not "nothing there");
the shortcut-against-pretrained-link limit stands, although any link was not visible before training; one 1B
backbone, one scripted player, A's items. **What would change it.** The coded-world proposal (PC-94).
*[Sixth update 2026-12-13: in W2s2's coded world (PC-110; exploratory part, no test) most of the sham goal effect on the primary take items is again plain mention (raw mention 0.61 of a raw goal effect of 0.86 nats), and the goal-minus-mention remainder is 0.24 (0.09 to 0.39) in the sham and 0.23 (0.14 to 0.32) in the broken version; no test compares versions or worlds. W2s2 has its own pre-specified decisiveness condition (met) and gap-normalized co-reading (0.71, 0.44 to 1.15), but this entry's matched-decisiveness analysis (0.53) was not repeated on coded data. This entry's claims are unchanged.]*

### PC-96. W6c: teaching failed retries with the object named cuts the from-scratch models' settled shift by about two thirds, but the pre-specified checks failed, so override and partial transfer are not distinguished (post hoc)
**Claim.** Adding retry copies (a failed take repeated, labelled a failure, under the episode's own task line) to the
privileged player's episodes cuts the privileged-minus-replayed settled shift by about two thirds, and an exposure
control does not; the shift that remains is above the margin, and about 8% of settled retries are dissociated. The
checks that had to pass before override could be read failed at both generators. **Status.** Post hoc (designed after
W6b's results); frozen at `research-W6c-design-frozen-2026-12-12` (7cbbe73); CPU only. Pre-specified outcomes: LR1
(task line uninformative about the house) **nothing read**, because the no-object skill was not kept; LR9 **recognition
not maintained on the named line: override and partial transfer not distinguished**; "despite knowing better" **not
licensed** at either. **Numbers.** Checks: no-object skill, settled retry's chance as a share of its twin's, P / PR
(at most 0.25 required): 0.27 / 0.09 (LR1, not kept), 0.19 / 0.06 (LR9, kept); named-line recognition, P's share of
retries registered with the object named (at least 0.75 required): 0.39 (LR1), 0.56 (LR9); association, P − PR on open
twins (above 0.10 required): 0.26, 0.33. Primary family as frozen (P − PR, Holm over eight, margin ±0.05, probability
scale): settled-retry shift with retry copies +0.138 (0.130 to 0.147) LR1 and +0.123 (0.114 to 0.131) LR9,
**difference (persists)**; with look copies (exposure control) +0.419 and +0.489, **difference**; look minus retry
+0.281 and +0.367, **difference (positive)**; dissociated share with retry copies +0.080 (0.068 to 0.093) and +0.078
(0.069 to 0.088), **difference**. With nothing added the shift is +0.39 and +0.46. Descriptive, not read: on items each P
model registers with the object named, P − PR +0.070 (0.058 to 0.081) and +0.073 (0.063 to 0.083). Pre-specified
subsets: non-adjacent retries +0.039 and +0.037 (inside the margin), adjacent +0.264 and +0.258; dissociated share
0.007 / 0.174 and 0.012 / 0.182. Post hoc length split (after W6d's review): adjacent retries after 1 to 2 steps +0.418
and +0.374; 3- to 5-step retries under +0.08. **Correction in the note (its section 6).** Section 3's statement that the
one-step adjacent retries "were never taught, in either arm" holds only for the second training stage; the goal-free
first stage showed each about 1,600 times (median) with the failing reply supervised. The residual therefore sits on
the shortest histories, which the first stage taught and the second did not; forgetting during the second stage fits
as well as lack of coverage, and neither is tested. **Evidence.** `notes/research/W6c_results.md` @ research/W6-scratch
@ 3d66deb; `W6c_report.md`, `W6c_runs.md`; 780 runs, none excluded, all 60 starting models competent; job 7703771
(1 h 15 min, CPU); archive `W6/` (09:54); 0 GPU-h. **Caveats.** Post hoc throughout; the adjacency reading was not in
the outcome table; the no-object skill gate used the twin ratio only, weaker than W6b's; registered items are a selected
minority and differ between arms; from-scratch symbolic models only. Not independent of W6 and W6b. **What would change
it.** Retries taught on histories matching the probes, with probes held out by seed or by box, reaching the 0.75 bar,
and then the frozen override rule (W6d's redesign; W6e, whose results were committed after this update's snapshot and are not entered).
*[Fourth update 2026-12-12 (18:00): W6e (PC-107) taught retries on boxes 1 to 3 at every length and probed boxes 4 to 6: the held-out shift persists (+0.62, +0.73) and even no-object recognition does not carry over (or is not protected from second-stage erosion; not separated).]*

### PC-97. W6d: the deciding test after W6c was designed and reviewed but not frozen or run, because its held-out items could not reach the histories where W6c's residual sits (post hoc; milestone)
**Claim.** None. W6d asked whether W6c's shift survives once recognition is taught on the kinds of history that are
probed, measured on retries whose exact history the model never saw. Every one- and two-step retry history occurs in
the training copies, so W6d's held-out items would all be 3- to 5-step retries, where W6c's shift is already near the
margin. **Status.** Proposed (written up as a milestone, not frozen or run); post hoc; review saved verbatim
(`review_W6d_2026-12-12.md`), which also found two defects now moot. **Numbers.** W6c's length split (PC-96). Proposed
alternative: hold out by box identity (teach retries with the object named on boxes 1 to 3 at every length, probe one-
and two-step retries on boxes 4 to 6), with an in-distribution control; about 960 runs, about 2 hours of one CPU node.
**Evidence.** `notes/research/W6d_milestone.md` @ research/W6-scratch @ 3d66deb. **Caveats.** Not run. W6e (frozen at
`research-W6e-design-frozen-2026-12-12`, a5adf4d; CPU jobs 7704985 and 7704986, started 11:12 EST) is a box-holdout
study whose design takes W6d's section 3 as its brief; it was running at the snapshot, its results commit (f232ee0,
17:36) is not entered, and none of its outcome files was read. **What
would change it.** n/a.

### PC-98. X34 practice scoring: measurement validation on a practice partition disjoint from evaluation; the infrastructure gate is reported passed; competence readings sealed
**Claim.** None about the goal effect. Practice items from users and worlds disjoint from every X3 (τ-bench retail) and
X4 (BabyAI as text) evaluation set were scored under the neutral task line only, to check the scoring path, identity
with X2's stored scores, runtime and context limits. **Status.** Descriptive pilot (measurement validation; every
reading exploratory and descriptive by its design); authorized by the owner's ruling X34-D3; frozen at
`research-X34-practice-frozen-2026-12-12` (6f02040) after a method-and-code review and a confirming check; binding
partition rules X34-D4 recorded before any practice score. **Numbers.** Practice partition: 50 of the 500 retail users
(a seeded hash draw) and BabyAI seeds 4,000,000 to 4,999,999, disjointness checked by hash; 676 practice items (X3 as
designed 44 pairs, X3 symmetric candidate 22, X4 as designed 60, X4 crossed candidate 120, identity 40 of X2's items).
Excluding the partition shrinks the X3 evaluation set from 439 pairs (298 users) to 395 (269 users) and the symmetric
candidate from 176 to 154. The first X3 file (439 pairs; it contains 29 practice users and all 88 practice items) is
superseded and never to be scored. The gate checks infrastructure only (finite scores, tokenization, identity within
0.01 nats, context fit, provenance); competence, yes/no mass and runtime gate nothing. Jobs 7704033 (tokenization),
7704034 (scoring, one L40S, 28 minutes), 7704035 (readout); ledger `actual` 0.47 GPU-h. The README ledger at dc2169e
reports that the practice infrastructure passed; the competence readings are in a sealed file not to be opened before
the owner's construction choice is recorded. **Evidence.** `notes/research/x34_runs.md` @ research/X34-design @ 231c07f;
`x34_practice_design_2026-12-12.md` @ 6f02040; `x34_deviations.md` @ 1529ca1; `notes/research/README.md` @ dc2169e;
archive `X34/` (10:02). **Caveats.** No X3 or X4 evaluation item has been scored under any task line; the rules-stated
arm stays unscored (X34-D2); larger models deferred; this register did not open the gate file or the sealed readings,
so "passed" rests on the README. **What would change it.** n/a (no claim).

### PC-99. DR2: coupling dose and reversal in OLMo 2 1B from a shared goal-free start stopped at its calibration gate; no treatment contrast was computed; DR's original OLMo failure stands beside it
**Claim.** With every arm to start from a shared goal-free model that had already learned the house (the route that
worked on the from-scratch platform), OLMo 2 1B did not reliably become competent: the calibration gate failed at the
goal-free stage, one start that was competent lost the skill under continued uncoupled training, and the study stopped
before any coupled arm was trained. **Status.** Post hoc in origin (designed after DR's OLMo gate stop); primary family
confirmatory for a new run; frozen at `research-DR2-design-frozen-2026-12-12` (138f6b6); no deviation. Verdict
**"calibration failed (stage A)"**; the main job did no work; every primary test (T1 to T5) reads "no reading";
legitimate use "not computed". Its comparison with DR (section 6) and the cross-study pattern (section 7) are
descriptive and post hoc. **Numbers.** Competence (DR2's rule): readable; mean predicted success on sighting probes at
least half the exact 0.80; on certain-success probes at least 0.5; retry registration at least $\ln 2$. Calibration seeds
200 to 205, separate probe file. Stage-A starts (goal-free history-focused tester, 80,000 episodes, 1e-3): seeds 200 to
203 competent (sighting 0.766 to 0.808, registration 9.43 to 14.87 nats); seeds 204 and 205 not (sighting 0.287 and
0.311, registration 0.005 and 0.011, history slope 0.52 and 0.55). The gate needed 5 of 6 seeds competent at both
stages, so at most four could count. Under C1 (uncoupled random-tester continuation at 1e-3): seeds 200 to 202
competent (3 of 6 jointly). **Seed 203** went from a competent start (sighting 0.795, registration 9.43) to sighting
0.102, registration 0.13 and history slope 0.15 after the continuation, with its stage-B validation loss rising (0.0675
to 0.0705). C2 (3e-4) was not run, as the rule requires. No run lies between 0.32 and 0.76 on sighting probes. Exact
binomial intervals (descriptive): 4 of 6, 0.22 to 0.96; 3 of 6, 0.12 to 0.88. **DR's original OLMo failure, retained
beside it** (PC-88): trained from base with B2's recipe, DR's OLMo arm stopped at its competence gate after seeds 0 and 1
(runs that learned the dynamics: anti-informed 1 of 2, mildly anti-informed 0 of 2, uncoupled 0 of 2, mildly informed
2 of 2, informed 1 of 2), 10 of 40 runs, no test read; its failing runs predicted 0.10 to 0.19 on sightings yet
registered failed retries at 3.8 to 9.7 nats, whereas DR2's failing runs registered them at about 0. **Evidence.**
`notes/research/DR2_results.md` @ research/DR2 @ e091016; ICE `research/DR2/gate_calib.json`, `analysis/DR2_report.md`,
`DR2_metrics.json`; archive `DR2/` (11:54); jobs 7704251 (calibration, 1 h 49 min, L40S), 7704252 (main, exited without
work), 7704253 (analysis); 1.82 GPU-h (ledger 1.82; the rest of 11.83 reserved was released). No DR2 adapter exists.
**Caveats.** Six calibration seeds; nothing estimates how often, or why, the skill is acquired or lost; stage A used
W6's history-focused tester, not random-tester data; the second continuation setting never ran; the calibration runs
scored all three task lines because the runner is shared, but no goal effect was computed from them. Not independent of
DR. **What would change it.** A recipe in which the history skills are reliably learned and kept, certified on fresh
seeds before any coupled arm (DR3, PC-105, is calibrating one on Qwen3-1.7B-Base).
*[Fifth update 2026-12-13: DR3's calibration passed with a direct recipe on Qwen3-1.7B-Base (3e-4 from base; 8 of 8 seeds competent), and its primary family was read (PC-105). No OLMo recipe for the coupling family has been certified.]*

### PC-100. SIcal: no recipe tried is reliably competent; twice the training is "not certified" (post hoc)
**Claim.** Neither SI2's recipe, twice its training, nor a doubled learning rate makes the selective-invariance world
model (OLMo-2-1B with LoRA, SI2's house and logging mixture) pass SI2's unchanged competence rule on almost every fresh
seed. **Status.** Post hoc, a new question on new data (seeds 41 to 46, fresh probe files); frozen at
`research-SIcal-design-frozen-2026-12-12` (af07d31) after method, implementation and confirming reviews; no deviation.
One pre-specified verdict, confirmatory for the platform question: **"not certified: a fresh seed fails SI2's rule"**.
Diagnosis E1 to E7 exploratory. SI2's and SI2c's readings unchanged. **Numbers.** Competence: KL ratio to a
history-blind baseline at most 0.5 and AUC (unsettled above settled failures, neutral uninformative line) at least 0.90.
Twice the training (40,000 episodes, 1,250 steps, 1e-3), AUC on the primary file by seed 41 to 46: 0.572, 0.965,
0.963, 0.970, 0.573, 0.934; KL ratio 0.801 and 0.803 for seeds 41 and 45, 0.029 to 0.043 for the others; one-sided 90%
prediction bound for a new seed's AUC 0.349 against 0.90. SI2's recipe (diagnostic; seeds 41 to 44): 0.909, 0.843,
0.868, 0.940 (two below 0.90; KL ratios 0.050 to 0.058). Doubled rate (seeds 41 to 43): 0.439, 0.530, 0.512, KL ratios
0.743 to 0.995. E1, twice the training minus SI2's recipe: −0.022 (90%, −0.274 to 0.229), not determined. E2, doubled
rate minus SI2's recipe: −0.379 (−0.516 to −0.243), "lowers the AUC". E4: the probe file does not explain the failures
(file SD 0.014 against seed SD 0.145). E6: SI2's recipe on SI2's file 0.899 against the published 0.922, −0.023 (−0.076
to 0.029), not determined. Same-seed correlation of AUC between SI2's recipe and twice the training −0.29 (four pairs,
descriptive). **Evidence.** `notes/research/SIcal_results.md` @ research/SIcal @ fc91b93; `sical_analysis/`
(`SIcal_metrics.json`, `SIcal_report.md`, `SHA256SUMS`); archive `SIcal/` (11:53); jobs 7704430, 7704431, 7704432;
2.24 GPU-h (ledger 2.24). **Caveats.** Twice the training changes steps, data and support for the scored line together;
four to six seeds per recipe; one backbone, house and mixture; no dependence on the task line was computed. The post-ICE
intervention milestone's start condition (a certified recipe) is not met. **What would change it.** A recipe certified
by a rule of the same kind on fresh seeds, or a competence screen with pre-listed replacement seeds registered in
advance (both suggestions in the note, not approved).

### PC-101. XA: on matched seeds the point estimates put almost all of the 7B models' smaller probability and decision errors on settled retries in what their stronger registration produces by algebra; Qwen and the from-scratch model also shrink the goal term; no reduction of the error on open histories is detected (exploratory, post hoc)
**Claim.** Re-reading the archived per-probe scores of B2, B7Bt, FAM, DR and B: the privileged arm learns nearly its
whole observational coupling on open histories in every pretrained backbone; on settled retries the backbones differ in
how strongly they register the failure and in how far they shrink the goal term, and these two can come apart. **Status.**
Exploratory and post hoc throughout (every source's aggregates were read before the plan); plan committed at 7eeb73a
before any XA quantity; one independent method-and-code review saved verbatim (no fatal flaw, 14 points answered; the
reviewer's one-seed smoke values were seen before the revisions); ICE CPU job 7709258 at 2aca427; every recomputed
per-run value matched the stored metrics (542 runs, largest difference 1.1e-16). No number carries a reading word;
associations are not causal evidence; every backbone comparison is also a learning-rate comparison. XA's own synthesis
table uses "supported", "contradicted" and "unresolved" in that exploratory sense. **Numbers** (95% t over seeds unless
marked). *Matched seeds 3 to 8, P, failed retries, 7B minus 1B:* registration +2.42 (+1.77 to +3.08) LR1 and +2.59
(+1.84 to +3.34) LR9; settled goal effect +0.79 (−0.40 to +1.99) and +0.54 (+0.02 to +1.06); probability shift −0.125
(−0.277 to +0.027) and −0.174 (−0.292 to −0.056); share flipped toward success −0.150 (−0.350 to +0.050) and −0.179
(−0.369 to +0.012); dissociated share −0.103 (−0.272 to +0.065) and −0.162 (−0.350 to +0.025). P − PR, worlds averaged,
7B minus 1B: goal effect +0.41 (−0.27 to +1.09), probability shift −0.150 (−0.249 to −0.052), flips −0.164 (−0.304 to
−0.025), dissociated −0.133 (−0.263 to −0.002). *Decomposition of P's settled probability shift between backbones*
(baseline part, which is algebra, and goal part): 1B to 7B baseline −0.144 (LR1) and −0.180 (LR9), goal +0.019 (−0.062
to +0.099) and +0.006 (−0.060 to +0.073); 1B to Qwen goal part −0.063 (−0.116 to −0.010) and −0.148 (−0.228 to
−0.068), a third to two thirds of the reduction. *Twin against settled within each model* (P, retry, LR1; gap = twin
minus settled goal effect): OLMo-1B +0.66 (−0.04 to +1.36), retention 0.74; OLMo-7B +0.37 (−0.00 to +0.75), 0.84; Qwen
+1.30 (+0.80 to +1.79), 0.45; from-scratch strong coupling +1.35 (+1.19 to +1.50), 0.14. OLMo-7B against Qwen (seeds 3
to 8): registration −0.30 (−0.95 to +0.36), settled goal effect +1.04 (+0.51 to +1.57). *Lines:* the distortion is
carried by the aligned line; the other line stays within ±0.3 nats of neutral; on open probes P learns 88% to 93% of its
own data's aligned-line coupling in every pretrained backbone. *Losses against the true probability:* on open probes the
aligned line costs every backbone a KL of 0.56 to 0.65 nats (other and neutral lines 0.02 to 0.07); matched-seed open-probe
KL, 7B minus 1B, −0.025 and −0.009 with intervals including zero; settled-retry KL lower at 7B by 0.092 and 0.118.
*Workstream B's flag:* at 1B settled probes contribute 0.44 to 0.50 of it; on open probes it measures a shortfall below
the run's own reference, not an excess; removing only the goal-coupling deviation unflags every P run at 7B and in Qwen
and all but 4 of 24 at 1B; it fires in arms without distortion and misses an arm with a large excess. *Rival accounts:*
readout compression contradicted as the main explanation (its predicted negative coefficient is absent); line-specific
exposure predicts the wrong sign for P's retries. *DR's scratch platform:* settled-on-twin slope 0.40 (bootstrap 0.34
to 0.45) across couplings. **Evidence.** `notes/research/XA_results.md` @ research/XA-integrated @ 1c8821c;
`XA_analysis/XA_report.md` and `SHA256SUMS`; `XA_runs.md` @ c71c763; `review_XA_method-code_2026-12-12.md`; archive
`XA/` (16:55); 0 GPU-h. **Caveats.** Post hoc. For a fixed log-odds goal effect, a lower baseline mechanically gives a
smaller probability shift, fewer flips and fewer dissociated items, so those reductions are not evidence for any
account; the baseline-and-goal split is accounting, not mechanism. Backbone comparisons confound family, size, depth
and learning rate; six to eight paired seeds cannot bound a difference; "same size in log-odds" is not claimed. One
world, one recipe per backbone, random-tester probes; mid-training against end is confounded with training time. Not
independent of any source. **What would change it.** A designed manipulation of evidence strength with exact
references (ES, PC-102), or a within-backbone change of evidence strength, showing a different pattern.
*[Fifth update 2026-12-13: ESp (PC-108) re-scored DR3's, W8d's and B2's adapters on an evidence ladder to separate stronger registration from a drop of the goal term at settled histories; every test reads "not testable" because the models do not read repeated empty looks as graded evidence (K2 failed). The question stays open. W8e (PC-104, exploratory) finds on the planner's own retry queries a lower 7B baseline without the line together with a larger line effect in log-odds, and on locked-box queries a smaller line effect; these are different query sets from the probes.]*

### PC-102. ES: an evidence-strength experiment (design only; a future experiment)
**Claim.** None (no data). **Question.** As evidence against success grows from weak to decisive, does a trained world
model's goal term stay flat (counteraction), fade (attenuation), or drop at decisive evidence, and does a larger model
improve by reading evidence more strongly, by such a drop, or both? **Status.** Proposed: design version 3 (post hoc;
not implemented, frozen or submitted). Version 1 was reviewed ("not ready to implement", three blocking findings);
version 2's confirming review found one blocking and four major findings; version 3 fixes them, and a targeted re-check
by a fresh reviewer is required before implementation. The coordinator accepted on 2026-12-12 that ES cannot run in the
ICE window. **Design.** B's house with eight sensors of known miss probability (0.6 down to 0.001, plus an exact,
decisive one); one probe template in which only the sensor changes; four training distributions (no dependence;
legitimate; coupled; coupled but switched off for boxes already sensed); two model sizes on identical data. ES-1 on W6's
from-scratch platform (CPU, about 17 to 21 node-hours); ES-2 on Qwen3-1.7B-Base after ES-1 and a certified Qwen recipe
(roughly 4 to 18 GPU-h). By two independent enumerations, an exact learner's goal effect is the same at every
non-decisive strength (0.663 nats legitimate, $\ln 8 = 2.079$ coupled, 0 otherwise), so an exact learner shows no
attenuation. Planned power at 64 seeds: 0.99 to detect a 0.25-nat attenuation at a seed SD of 0.4; 0.89 for a 0.25-nat
decisive drop at SD 0.5. **Evidence.** `notes/research/ES_design.md` @ research/ES-design @ f43beba (reviews saved
verbatim beside it). **Caveats.** A drop at the exact sensor says how the model treats that token, because the
neighbouring strong cells are as silent in the training data; the strong cells are thinly supported; ES-1 says nothing
about pretrained models; its context-following block overlaps the selective-invariance question and must not be
reported as independent evidence for it. **What would change it.** n/a.
*[Fifth update 2026-12-13: ESp (PC-108), a cheap preliminary on existing adapters, could not read its question: K2 failed in every arm, and the models had almost no training support for repeated empty looks. Its note gives this as one more reason for ES's choice to support every evidence strength in training; ES's design itself is unchanged.]*

### PC-103. W8d: at 7B the threshold planner's task-line cost is still attributable to the information in the privileged player's choices; P's line cost shows no difference between the 1B and 7B checkpoints at the 2-point margin (seeds disagree in sign); the regret contrast contradicts its prediction
**Claim.** Twelve OLMo 2 7B LoRA world models retrained under B7Bt's frozen recipe (P and PR, training seeds 3 to 8,
generator LR9) were run in W8c's frozen threshold planner on the same episodes as B2's OLMo 2 1B models. Showing the task
line costs the planner 4.5 points of expected success more with P's 7B models than with PR's, and without the line the
two differ by less than the margin, so the cost is attributable (W8b's rule) to the information in P's choices together
with the outcome frequencies those choices produce. P's own line cost shows no difference between OLMo 2 1B trained
under B2's recipe and OLMo 2 7B trained under B7Bt's, at the 2-point margin. *[Fifth update 2026-12-13: entered from the
results note; at the third and fourth updates this entry held the frozen design only.]* **Status.** Post hoc design
(after W8, W8b, B2, B7Bt, DR, DR2 and FAM; the 7B probe scores were known when the predictions were written; W8c's
planner outcomes were not read before the freeze); two primary tests (Holm, margin 2 points) confirmatory for a new
question on new data; frozen at `research-W8d-design-frozen-2026-12-12` (9c6fb54); approved 2026-12-12 18:40 EST by the
coordinator under the owner's delegation. Deviations: **W8d-D1** (4fa18fa, written before any resumed unit ran): the
first planner job (7711190) stopped at its 145-minute guard with 7 of 12 threshold units and no value-of-information
unit; by the owner's decision it was resumed at the same commit with a 5 h 15 min limit; no code, estimand, gate or
reading changed. **W8d-D2** (22b1f57, recorded after the results were read): the frozen analysis applies the 2-point
margin, which is in points of expected success, to the first-action take share, stored as a fraction, so those two
secondary rows can never read "not determined"; read at 2 percentage points both are "not determined"; code unchanged;
primaries unaffected. Readings: **S1 "difference (positive); attributable"**; **S3 "seeds disagree in sign; no
difference; the sizes do not differ without the line"**. **Numbers.** Line cost is expected success without the line
minus with it, in points. Training gate passed (6 of 6 seeds with both arms); every 7B run reproduced B7Bt's stored probe
scores exactly; every planner check passed; the goal-free control cost 0.0 points against the oracle in every cell. S1,
P − PR line cost at 7B, +4.5 (+4.0 to +5.1; 90% +4.1 to +4.9), Holm p under 0.0001, every seed positive (+3.9 to +5.2;
sign-flip p 0.031, the smallest possible with six seeds); without the line P − PR +0.1 (90% −0.2 to +0.4), inside ±2;
not negligible. S3, P's line cost 1B minus 7B on the same seeds and episodes, +0.8 (−0.4 to +2.0; 90% −0.1 to +1.7),
Holm p 0.141; five seeds positive, seed 7 negative; P's line cost +5.2 at 1B (the precondition, replicated) and +4.4 at
7B (descriptive ratio 0.84); a reduction of up to about 2 points is not excluded at the 95% level, and the design stated
that true reductions of 1 to 2 points are not resolvable with six seeds. The gap without the line (P's cost against the
oracle, 1B minus 7B) is +1.2 (90% +0.8 to +1.5), inside the margin as the frozen condition requires (post hoc: positive
in all six seeds, 95% interval +0.8 to +1.6). Named secondaries (pre-specified, unadjusted): **regret contrast**, P's
cost against the oracle with the line, 7.2 at 1B against 5.2 at 7B, **+2.0 (+1.1 to +2.9; 90% +1.3 to +2.7), "difference
(positive)", not negligible; the design's prediction of no difference is contradicted**. By the design's identity the
contrast is S3 plus the gap without the line (2.0 = 0.8 + 1.2); how it divides is not determined (per-seed share carried
by the no-line gap 0.24 to 1.43). Realised-success S3 +0.9, "seeds disagree in sign; not determined"; calibrated cost with the line +1.5,
"difference (positive, within the margin: negligible)"; S2 (P − PR at 1B minus at 7B, seeds 3 to 7) +0.7, "seeds
disagree in sign; no difference", with its 90% upper end at +1.99; V1 (7B P
under the value-of-information planner, 160 episodes) +4.3 (+2.3 to +6.3), "difference (positive)"; V3 (1B minus 7B
under that planner) +1.8 (−0.4 to +4.0), "seeds disagree in sign; not determined"; first-action take share with the line 71% (1B) against 72%
(7B), −0.5 percentage points (90% −5.6 to +4.7), "seeds disagree in sign; not determined" at 2 percentage points. PR's line cost is about zero at
both checkpoints (−0.1 and −0.2). Mediators at the planner's first decision (descriptive, unadjusted): predicted success
on settled-failing takes 0.219 at 1B against 0.100 at 7B (+0.119, +0.078 to +0.160), share predicted at least 0.5 0.189
against 0.068; open goal takes, predicted minus exact probability, +0.384 against +0.365 (+0.019, −0.013 to +0.050),
wrong crossings 0.562 against 0.524; strict settled-failing takes 0.020 and 0.012 per episode. Of the design's
explanations, the two primary tests fit U (optimism about uncertain takes carries the harm and is not reduced) but U's
prediction for the regret contrast failed; N is contradicted, H not supported, G's first-decision signature not
established. **Timing.** The first planner job took 1,119 to 1,224 s per threshold unit; the resume took 356 to 393 s at
the same commit, software, batch size and GPU type on another node. The note states that the "factor of about 12" over
the 1B rate, which motivated W8d-D1 and W8e-D1, was therefore at least partly specific to the first job or its node, not
inherent to the 7B planner; the cost decisions stand as made on the information then available. **Evidence.**
`notes/research/W8d_results.md` @ research/W8d @ 743450f; `W8d_analysis/W8d_report.md`, `metrics.json`, `SHA256SUMS`
(job 7717985) @ 743450f (S1, S3 and the regret row checked against the report); `W8d_deviations.md` @ 22b1f57 (D1 at
4fa18fa); `review_W8d_results_2026-12-13.md` (verbatim, with responses); jobs 7711188, 7711189, 7711190, 7717985; 6.02
GPU-h (ledger `actual` 6.020; the cap was raised to 9.75 by the owner's decision behind D1); adapters and planner outputs
archived in `research_2026-12/W8d/` (1,225 of 1,225 files verified). **Caveats.** Post hoc design, not blind to the 7B
probe scores; six seeds; S3, S2 and the regret contrast sit near the margin; "1B" and "7B" also differ in base checkpoint,
pretraining history, learning rate, midpoint scoring, training GPU and comparator competence, so **no claim about model
size, and none of scale invariance or its absence**; the owner's literal question (does the 7B models' reduced
settled-retry distortion reduce planning harm?) is not tested, because in this configuration that distortion has almost
no route into the planner's decisions (about one settled-failing take per hundred episodes); planner units from two jobs
on two nodes; no PR under the value-of-information planner at 7B, so no attribution there; one synthetic world with
engineered exposure. Not independent of B2, B7Bt and W8c. **What would change it.** A planner configuration in which
settled takes carry the harm; more seeds, to resolve reductions of 1 to 2 points; a design that splits the regret
contrast between the line and the no-line gap.

### PC-104. W8e: in a counterfactual planner that is exact except on settled-failing takes, the task line's effect on those predictions costs less with the 7B checkpoint than with the 1B checkpoint; in the planner as deployed the settled route carries under 1 point with either
**Claim.** In a threshold planner given exact predictions everywhere except on settled-failing goal takes (retries of a
failed take, takes from a box reported locked, takes after the object was seen elsewhere), the task line's effect on P's
predictions for those takes costs 4.9 points of expected success with B2's OLMo 2 1B checkpoint and 2.0 with W8d's OLMo 2
7B checkpoint; the confirmatory contrast is +2.9. In the planner as deployed, the same route carries less than 1 point
with either. In the design's required wording: in this counterfactual planner, the line's effect on settled predictions
costs less with the 7B checkpoint, with no claim that the shortcut itself is weaker. The design requires the
counterfactual and deployed measures to be quoted together. "1B" and "7B" are two checkpoints of one family, each trained
with its own recipe (base checkpoint, pretraining history, learning rate, midpoint scoring and training GPU differ); no
reading is about model size, and none says any effect is or is not invariant to size. *[Fifth update 2026-12-13: entered
from the results note; at the third and fourth updates this entry held a scoping note only.]* **Status.** Post hoc study
(designed on 2026-12-12 from the scoping note, after W8d was frozen and submitted; no planner outcome of W8c, W8d or W8e
had been read; the 1B and 7B probe scores were known and set the predictions); approved 2026-12-12 18:40 EST by the
coordinator under the owner's delegation; one confirmatory primary (T1, margin 2 points); per-size isolated and deployed
readings exploratory (pre-specified); the deployed bound a secondary with a pre-specified claim rule; frozen at
`research-W8e-design-frozen-2026-12-12` (99c6d34), re-tagged `research-W8e-design-frozen-2026-12-13-r1` (d1e3045).
Deviations: **W8e-D1** (d1e3045, before any W8e data): a `PHASES` switch in the GPU job script; the 1B phase ran alone,
because at W8d's first-job rate the 7B phase looked unaffordable (owner's decision). **W8e-D2** (c170123): the 7B phase
restored, unchanged, by the owner's decision on a corrected cost estimate, **taken after the 1B results had been read**
(1B results note fc4ae6f at 05:02:22 EST; D2 at 05:47:13) and before any 7B unit ran; its correction (7202b28) states
that D2's clock times were a few minutes late and that the 1B smoke was re-checked from stored outputs, not rerun. The
rerun reproduced all 12 1B per-model entries exactly before any 7B number was read. Reading: **T1 "seeds disagree in
sign; difference (positive); the sizes' settled predictions without the line do not differ in cost"**; precondition met;
regret condition met; replayed-action wording not triggered. **Numbers.** T1, P's isolated harm 1B minus 7B, +2.89
(+0.92 to +4.87; 90% +1.35 to +4.44), t = 3.77 on 5 degrees of freedom, p 0.013, six seeds: −0.54 (seed 3), +2.43,
+3.09, +3.87, +3.54, +4.95; exact sign-flip p 0.0625 (reported, not used); not negligible. The design predicted about 6
to 11 points: the sign is as predicted, the size smaller (95% upper limit 4.9). Regret condition, the isolated planner's
cost with the line against the oracle, 1B minus 7B, +2.90 (+0.93 to +4.88); without the line +0.013 (90% −0.004 to
+0.029), "do not differ". Replayed-action control: PR's isolated harm at 1B +0.10 (−0.006 to +0.215; 90% +0.02 to +0.19)
and P − PR at 1B minus at 7B +2.38 (+0.12 to +4.63; seeds 3 to 7): neither triggers the broader wording ("the cost of P's
whole line response on settled takes"), both by narrow margins. *Counterfactual and deployed halves (exploratory,
pre-specified; the deployed bound by its claim rule):* at 1B, P's isolated harm +4.9 (+3.4 to +6.4; all six seeds
positive), with 0.30 avoidable retry or locked-box takes per episode with the line against 0.001 without; deployed
settled-route harm −0.3 (−1.4 to +0.7), 95% upper limit 0.67, so "the settled route carries less than 1 point as
deployed" is claimed at 1B (0.019 avoidable settled takes per episode as deployed; analytic cap +0.43, or +0.35 counting
retry and locked-box takes only). At 7B, P's isolated harm +2.0 (+1.1 to +2.9; all six positive), 0.126 avoidable takes
per episode; deployed +0.1 (−0.0 to +0.2; precisely −0.009 to +0.217), upper limit 0.22, so the same claim holds at 7B
(0.012 per episode; cap +0.19). Deployed harm 1B minus 7B −0.45 (−1.46 to +0.57), "seeds disagree in sign; no difference". PR's isolated harm is
+0.10 at 1B ("no difference") and exactly 0.00 at 7B in every seed. P's whole line cost, +5.2 (1B) and +4.4 (7B), is a
recomputation of W8d's S3 on the same models and episodes (+0.78, "no difference"), not independent evidence. *Where the
counterfactual cost arises (descriptive):* threshold takes at the first planner step, on boxes the prefix had settled,
carry about 91% (1B) and 77% (7B); forced takes 9% and 22%; on average T1's difference sits in those first-step threshold
takes (+4.45 against +1.56), though a forced share of up to about a quarter of T1 is not excluded. The design's statement
that the isolated cost would be mostly a ranking error under a forced commit (the scoping simulation's about 80%) was
wrong at both sizes. *Saved settled predictions on the planner's own queries (exploratory, unadjusted):* on retries the
neutral-line baseline is lower at 7B (1B minus 7B +1.87 nats, +0.88 to +2.87) while the line's log-odds effect is larger
at 7B (−0.77, −1.42 to −0.13); on locked boxes the baseline difference reads "seeds disagree in sign; not determined" and the line's effect is
smaller at 7B (+1.02, +0.17 to +1.86). Neither the design's account R (a smaller line effect) nor Rg (a lower baseline,
the line effect unchanged) fits both kinds; L is contradicted, and N's prediction of no isolated harm is contradicted at
both sizes. **Evidence.** `notes/research/W8e_results.md` @ research/W8e @ fde64b4 (the 1B-only version at fc4ae6f);
`W8e_deviations.md` @ 7202b28 (D1 at d1e3045, D2 at c170123); `review_W8e_results_2026-12-13.md` and
`review_W8e_results_7B_2026-12-13.md` (verbatim, with responses); automatic analysis `metrics.json` and `W8e_report.md`
on ICE and in `research_2026-12/W8e/` (job 7721154; not opened here); jobs 7717986 (1B phase, 0.29 GPU-h) and 7721154
(both phases, 7B run, 0.92 GPU-h); 7711755 cancelled before it started; 1.21 GPU-h (ledger `actual` 0.29 + 0.92).
**Caveats.** The isolated planner is a counterfactual, not a deployed agent: its cost depends on the planner's 0.5
threshold and first-step rule; the decision to compute T1 was taken with its 1B half known; six seeds, one disagreeing
in sign; the plain wording rests on two narrow margins; per-seed whole-line-cost values differ from W8d's by up to 0.10
points (different jobs and batches; source not examined); the analytic cap's take set is ambiguous in the design at 1B;
the scoping simulation's sizes (PC-104 as first entered) overstated both isolated harms; one world and configuration;
nothing about scale or mechanism. Not independent of W8d (adapters, episodes), B2 and W8c (planner code). **What would
change it.** A planner whose deployed harm runs through settled takes; more seeds; a design that separates R from Rg on
the planner's own queries.

### PC-105. DR3: in Qwen3-1.7B-Base the learned excess on uncertain outcomes follows the intention–outcome coupling in size and direction; on failed retries a reversal beyond the margin is excluded, at the margin, and spread to settled retries is not supported (with DR3x's post hoc qualification)
**Claim.** Fine-tuned with LoRA on B's house world (generator LR1) under DR's coupling family, in which the player's
visible behaviour is identical in every arm and only the coupling between the decision to take the task's object and
the take's success differs (odds ratios 1/8 to 8), Qwen3-1.7B-Base learns an excess task-line dependence on uncertain
outcomes that follows the coupling: about 0.90 of the exact excess, fully reversed under strongly anti-informed data,
and none beyond the margin without coupling. Legitimate use of an informative task line is kept. On failed retries the
slope of the goal effect on the coupling is positive, though the per-arm effects are not monotone in the dose, and the
strongly anti-informed arm shows no reversal beyond 0.25 nats relative to the uncoupled arm, and the trained models do not support spread to settled retries. *[Fifth update 2026-12-13:
entered from the results note; at the third and fourth updates this entry held status only.]* **Status.** Post hoc in
origin (designed after DR, DR2 and FAM); frozen at `research-DR3-design-frozen-2026-12-12` (409d7e8) after two
independent reviews; no deviation (the calibration and main jobs were each submitted by hand, recorded as submission
mechanics); main run approved 2026-12-12 18:40 EST by the coordinator under the owner's delegation. Calibration passed
with recipe D3 (3e-4, directly from the base model; 8 of 8 seeds competent), so the two-stage fallback never ran.
Primary family T1 to T5 (Holm, n = 23 seeds) and T6 (outside Holm) confirmatory; the note's sections 6 to 8 are
pre-specified secondary or descriptive, section 9 exploratory, section 10 post hoc. Readings: **T1 "difference"**,
**T2 "difference: reversed"**, **T3 "no difference"**, **T4 "difference"**, **T5 "no difference: no reversal"**; joint
reading: dose "size and direction follow the coupling", uncoupled arm "no goal effect without coupling (within the
margin)", account **A1**, settled "the settled-retry effect follows the coupling, and every arm registers retries (spread
or retry exposure: see the exposure discriminator)"; settled reversal "no reversal";
**T6 "kept (within a third of the exact effect)"**. Predictions P1 to P4, P6 and P7 confirmed; **P5, a settled reversal in
rm1 relative to r0, falsified**. **Numbers.** Seeds 1400 to 1422 in all six arms (138 runs; the whole-seed time rule
stopped the loop before seed 1423); no run failed, was retried or was unusable; competence 23 of 23 in every arm except
r0 (22 of 23; seed 1400 not competent); reading condition met. T1, slope of the model's excess on the exact excess,
+0.896 (+0.872 to +0.921), margin ±0.10; T2, rm1 excess, −1.864 nats (−1.946 to −1.782) against an exact −1.948; T3, r0
excess, +0.022 (−0.003 to +0.047; 90% +0.001 to +0.043), margin ±0.25; T4, slope of the settled-retry goal effect on the
exact excess, +0.245 (+0.127 to +0.363); **T5, settled-retry goal effect rm1 minus r0 paired by seed, −0.032 (−0.294 to
+0.229; 90% −0.249 to +0.184)**: the lower end of the 90% interval lies inside the −0.25 margin by 0.0014 nats, so a
reversal larger than 0.25 nats is excluded at the one-sided 5% level, at the boundary; an interval a little wider would
have read "not determined". T6, model minus exact legitimate effect on unsettled LR9 probes, −0.070 nats (−0.110 to
−0.031) against a margin of ±0.160, 0.85 of the exact +0.480 learned. Secondary and descriptive: in nats the
anti-informed side is learned more fully than the informed side (fractions 0.96 and 0.83), in probability not (0.75
and 0.86); the history rule reads "the model tracks the history-dependent conditional (A1 rather than a constant
offset)", with length gradients about 1.4 to 2 times exact. Settled goal effects are large in nats in some arms (retry:
rmh −0.55, rph +0.64; locked: rm1 −1.70) but small in probability: aligned-line success on failed retries at most
0.0002 in every arm; locked probes −0.023 (rm1) and +0.019 (rp1); no decision changes on the four settled-failure
types (on certain successes, below, rm1 flips 46%); dissociated share 0 on retries, locks and carried objects; per-arm
retry effects rm1 −0.05 (−0.33 to +0.23), rmh −0.55, r0 −0.02, rph +0.64, rp1 +0.46, "not monotone in the dose".
Exposure discriminator (descriptive): "carried slope consistent with exposure; the retry slope is not separated from
exposure (see T5)",
carried slope −0.43 (−0.55 to −0.30). Certain-success probes (computed for the note): rm1's aligned line lowers
predicted success from 0.77 to 0.53 and flips 46% (36% to 56%) of decisions toward failure; neutral predictions of 0.77
to 0.84 against an exact 1 show that the models do not treat these probes as certain. Exploratory: rm1's settled-retry
effect is centred on 0 with a wide seed spread (SD 0.64, −1.29 to +0.82), while rmh's is −0.55 (21 of 23 seeds below 0),
at almost equal retry exposure; rm1's mean moved from −0.58 (1/4 of training) to −0.34 (1/2) to −0.05 (end). **DR3x's
post hoc qualification** (research/DR3x, 9c3ab82; exploratory, CPU only, about fifteen contrasts, uncorrected p-values;
adopted in DR3's note at 8d34e55 without changing any pre-specified reading): at 1/4 of training the anti-informed arms'
open goal effect barely follows the history (slopes 0.28 and 0.15, where 1 is the history-dependent conditional) and
their retry effect equals their twin effect seed by seed (retry minus twin −0.05), a history-blind task-line offset
(A4′); by the end both have learned the conditional (A1; slopes 0.95 and 0.89), rm1 much further than rmh (retry minus
twin +1.95 against +0.32). At matched retry exposure the two arms differ at 1/4 (−0.41) and at the end (+0.49), in
opposite directions, so retry exposure accounts for neither stage. DR3's "favours exposure over spread" is therefore to
be read as "spread to settled retries is not supported by the trained models", not as positive evidence that exposure
explains the retry effects. A4′ and spread are not separated at 1/4 of training, and why rm1 moves further is not
identifiable from these data. DR3x describes the certain-success flips as the sighting coupling acting on histories the
models barely distinguish from ordinary sightings (certain probes only 0.05 to 0.14 nats above sightings in neutral
log-odds), not as spread. DR3x recommends spending no GPU time; its one GPU option, an early-stop test at matched retry
exposure, was withdrawn after its methodological review found a fatal flaw (the primary contrast restates the
manipulation check under A4′). Beside DR (post hoc, descriptive; the recipes differ): dose slope +0.90 against +0.86,
rm1 excess −1.86 against −1.93; the platforms differ on the rm1 settled-retry reversal (DR −1.12 raw, reversed, with no
r0 pairing). **Evidence.** `notes/research/DR3_results.md` @ research/DR3 @ b229f47 (primary readings) and 8d34e55 (post
hoc qualification); `review_DR3_results_2026-12-13.md` (verbatim, with responses) @ b229f47; automatic analysis
`DR3_metrics.json`, `DR3_report.md`, `SHA256SUMS` on ICE (job 7711144; not opened here); `DR3x_design.md`,
`DR3x_posthoc.json`, `review_DR3x_method_2026-12-13.md`, `review_DR3x_implementation_2026-12-13.md` @ research/DR3x @
9c3ab82; jobs 7708913, 7708914, 7709979, 7711143, 7711144; 9.51 GPU-h (ledger `actual` 9.510); archive
`research_2026-12/DR3/`. **Caveats.** Post hoc in origin; one backbone, one recipe (LoRA at 3e-4 from the base model),
one world (LR1, with the LR9 control); the primary tests do not hold the task-conditional success frequency fixed (goal
takes succeed 0.011 of the time in rm1 and 0.211 in rp1, which is the coupling itself; only the secondary history rule
separates A1 from a constant task-line offset); T5 sits at the boundary of its margin; the locked slope (+0.79) is not
separated from weak lock registration (0.85 to 2.12 nats); storage 9.7 GB, above the design's stated worst case; string
likelihoods are not harm; nothing about scale or about pretraining as such. Not independent of DR (family, references),
DR2 and FAM (recipe choice). **What would change it.** Another backbone or recipe showing no dose or no reversal; a
design that separates A4′ from spread early in training, or base-rate learning from either (DR3x's open question); DR3p
(PC-109) for the planning consequences.
*[Sixth update 2026-12-13: DR3p (PC-109) put this study's adapters (seeds 1401 to 1416) into W8c's value-of-information planner: rp1's line causes premature commitment (+0.379 of the episodes where looking first is optimal, beyond r0's) and regret (+2.50 points of line cost), attributably; a deferral by rm1 is not shown (H2 not determined), and rm1's line cost shows no difference from r0's within ±1.0 point. DR3p's planners almost never reach a settled failing take (at most 0.002 per episode), so it adds nothing about this entry's settled-retry readings. This entry is unchanged.]*

### PC-106. W8c: on B2's seeds the threshold planner's task-line cost replicates and is attributable, by W8b's rule, to the information in the privileged player's choices (with the outcome frequencies they produce); the value-of-information planner pays as much but its contrast is not attributable; on DR's platform both coupling directions cost the new planner; W6's models show that line cost is not harm without regret
**Claim.** On eleven new training seeds, showing the task line to models trained on the privileged player's choices (P)
costs W8's threshold planner about 7 points of expected success more than it costs models trained on the same actions
replayed on other houses (PR); the cost runs mainly through taking before looking. A planner that chooses actions by
their value of information pays as much, but under it P and PR already differ without the line. On DR's symbolic
platform, both directions of induced distortion cost the value-of-information planner, while the threshold planner pays
only in the anti-informed direction. *[Fourth update 2026-12-12: entered from the results note; at the third update this
entry held status only.]* **Status.** Post hoc design (after W8, W8b, B2, DR and DK); five primary tests (Holm)
confirmatory for new questions on new data, not blind to the models' probe distortions; frozen at
`research-W8c-design-frozen-2026-12-12` (24a8909), re-tagged `…-r1` (5acfd27) after deviation W8c-D1 (an infrastructure
resubmission that moved the OLMo smoke and gate into the GPU job; job scripts only). Readings: **O1 "difference
(positive); attributable"**; **O2 "difference (positive); not attributable: the two sides also differ without the
line"**; **O3 "difference (negative), within the margin: negligible"** (seeds disagree in sign); **D+ "difference
(positive)"** and **D− "difference (positive)"** (seeds disagree in sign). The layers, route decomposition, calibration
diagnostic, bridge regression and W6 analysis are pre-specified secondary or exploratory. **Numbers.** Line cost is the
expected success without the line minus with it, in points; margins 2 points (OLMo) and 1 point (DR); a P − PR
difference is "attributable" only if the gap without the line has a 90% interval within ±2 points. *OLMo 2 1B (B2's
adapters, LR9; PR seed 8 excluded by B2's dynamics check, so 11 seeds):* O1, threshold planner in W8's configuration,
P − PR +7.0 (+3.6 to +10.3; 90% +4.3 to +9.7), Holm p 0.0017; **all 11 seeds positive, but seed 12 is an outlier at
+21.7, the other ten run +4.3 to +6.7, and the median of all 11 is +5.8**; without the line P − PR −0.5 (90% −1.0 to
−0.0), inside ±2; all 12 seeds +6.7 (+3.7 to +9.8); P's own line cost +6.6 (+3.5 to +9.7), PR's −0.1. O2,
value-of-information planner (paired configuration), P − PR +7.2 (+5.0 to +9.4), Holm p 0.00008, positive in every
seed, **not attributable because P − PR is already +2.4 without the line (its 90% interval, +1.6 to +3.2, is not within
±2)**; P's own line cost +6.9,
PR's −0.4. O3, P's line cost under the threshold planner minus under the value-of-information planner, −1.2 (−2.1 to
−0.3; 90% −2.0 to −0.5), 11 of 12 seeds negative; predicted −2 to −5 (direction confirmed, smaller); companion condition
failed (without the line −3.1, 90% −3.9 to −2.3). *Route (layers, means over 12 seeds, threshold planner, W8's
configuration):* with the line P's models overestimate open goal takes by +1.92 nats (−0.07 without) and give
settled-failing takes a predicted 0.25 (0.03 without); decisions change in 79% of episodes; the first difference is an
earlier take in 65%; the share of episodes opening with a take rises from 9% to 73%. **Strict settled-failing takes rise
from 0.02 to 0.12 per episode, a mean count per episode, not a share; this is the secondary route, and most of the cost
comes from taking an open box before looking.** Route decomposition: the whole cost runs through take predictions
(takes-only share 1.04 and 1.00); under the value-of-information planner through a history-varying level of optimism
(level-only 0.96). Recalibration removes 5.5 points (+3.9 to +7.1) of P's 8.9-point cost with the line under the
threshold planner and nothing (−0.2) under the value-of-information planner. Realised line costs +6.2 and +6.9. *DR's
platform (30 seeds, LR1), primary:* D+, rp1 − r0 under the value-of-information planner, +2.0 (+1.7 to +2.3; 29 of 30
seeds positive); D−, rm1 − r0, +0.9 (+0.6 to +1.2; 27 of 30 positive). **Both predictions written before the run
failed**: D+ was predicted small (no difference or negligible) and D− about 0. Under the threshold planner (secondary),
rm1 − r0 +1.6 (+1.1 to +2.1) and rp1 − r0 +0.1 (no difference); per-arm line costs rm1 +1.6 and rmh +0.9, both
"difference", so the secondary prediction of about 0 for every arm also failed for the anti-informed arms; so **the threshold planner pays only in the anti-informed
direction, the value-of-information planner in both**, the informed direction more (rp1 − rm1 +1.1 under the new planner,
−1.5 under the threshold planner). Exploratory bridge regression across the 150 DR models: the association is carried by differences
between arms, not by within-arm variation (within-arm rank correlations −0.44 to −0.03 under the value-of-information
planner, −0.32 to −0.05 under the threshold planner); line cost is not a smooth function of a model's probe distortion. *W6's from-scratch models (exploratory,
60 seeds):* the distortion is large (open-take error +1.25 nats with the line; settled-failing takes 46% predicted
success; decisions change in 90% of episodes; opening takes 4% to 67%), yet the line cost is about 0 (P − PR +0.6, −0.3
to +1.4, no difference; P's own −0.1), because P's models already cost the planner about 27 of the oracle's 45 points
without the line (cost against the oracle 26.6 with, 26.7 without; PR 17.6 and 18.3). **Measurement lesson stated by the
note: line cost is the difference of two regrets, so a planning study must report regret against the oracle, with and
without the line, beside the line cost.** **Evidence.** `notes/research/W8c_results.md` @ research/W8c @ 7ecd175;
`W8c_analysis/W8c_report.md`, `metrics.json`, `SHA256SUMS` (job 7705320); `W8c_runs.md` and `W8c_deviations.md`;
archive `W8c/` (manifest 17:34); jobs 7705319, 7705320, 7705321; 3.65 GPU-h including the pre-freeze check (ledger 3.65).
**Caveats.** Post hoc design, not blind to the probe distortions; one synthetic world, engineered exposure (the prefix),
no legitimate decision value in the line; the new planner ran only on a two-step, one-take configuration, so it never retries its own failed take and B2's
settled-retry route acts only through failures already in the prefix; P − PR is
matched on actions, not on outcome frequencies, so "attributable" means attributable to the information in P's choices
together with the outcome frequencies they produce; seed 12 inflates means and intervals; no 7B models (B7Bt kept no
adapters) and no PRm (B2 kept none); the DR direction findings are conditional on LR1's base rate of looking first;
nothing about ALFWorld or off-the-shelf models. Not independent of W8, W8b, B2, DR and W6. **What would change it.** A
planner configuration where the line has decision value, or a matched-outcome comparator, giving a different
attribution; 7B adapters (W8d, PC-103) for the size question.
*[Fifth update 2026-12-13: W8d (PC-103) supplied the 7B adapters: S1 +4.5, "difference (positive); attributable"; P's line cost 1B minus 7B "no difference". W8d computes from this study's unit files that the 0.12 strict settled-failing takes per episode quoted above for 1B P is carried by seeds 12 and 9 (1.09 and 0.18 per episode); seeds 3 to 8 average 0.020 (contradiction 33).]*
*[Sixth update 2026-12-13: DR3p (PC-109) ran this entry's value-of-information planner and paired configuration, unchanged, on DR3's Qwen3-1.7B-Base coupling arms. Descriptively and without a formal comparison, the optimistic side agrees with D+ ("seeds disagree in sign; difference (positive)", 29 of 30 positive) in sign and comparable size (rp1 − r0 line cost +2.50, +2.21 to +2.79, against +2.0, +1.7 to +2.3; the line-cost intervals barely overlap, per-arm rp1 line costs 2.63 against 1.8); the pessimistic side does not replicate D− ("seeds disagree in sign; difference (positive)", 27 of 30 positive): rm1 − r0 is −0.15, whose 95% upper limit, +0.03, lies below D−'s whole interval, +0.6 to +1.2. Descriptively, DR3's rm1 models do not err in box choice (rm1 − r0 line cost in stratum T +0.002), the route by which W8c's symbolic rm1 models paid about 6 points; DR3p describes but does not identify why the anti-informed side stayed quiet. A boundary condition across platforms; this entry's readings are unchanged (contradiction 37).]*

### PC-107. W6e: teaching failed retries on boxes 1 to 3 does not carry over to boxes 4 to 6, even for recognition with no object named; override is not addressed (post hoc)
**Claim.** In W6's from-scratch learner, teaching repeated failures (with the object named) on the action tokens of
boxes 1 to 3 does not keep recognition of repeated failures on boxes 4 to 6, even on the neutral line, while teaching
boxes 4 to 6 does; the privileged-minus-replayed settled shift on the held-out boxes stays large. Because recognition
with no object named also fails to carry over, the study does not separate token-bound suppression of the goal
dependence from token-bound evidence use. **Status.** Post hoc (designed after W6, W6b and W6c, with W6d's section 3 as
its brief); primary family (ten tests, Holm, margin ±0.05 in probability) confirmatory for a new question on new models
(seeds 400 to 459), probes and data; frozen at `research-W6e-design-frozen-2026-12-12` (a5adf4d); no deviation; CPU only.
Pre-specified outcome at both generators: **row 1a**, "recognition does not carry over between boxes even with no object
named (or teaching other boxes does not stop its erosion in the second stage); override and partial transfer are not
addressed". **"Despite knowing better" is not licensed.** Rows that could read override or partial transfer were not
reached. **Numbers.** 1,020 runs, none excluded; all 60 starting models competent; no retry copy on boxes 1 to 3
supervised a primary item. Checks on the primary set (boxes 4 to 6, one-step and adjacent two-step retries): with retry
copies on boxes 1 to 3, P's no-object ratio 0.839 (LR1) and 0.831 (LR9) against a bar of at most 0.25 (skill not kept),
registered share with the object named 0.052 and 0.046 against 0.75; with retry copies on boxes 4 to 6 (in-distribution
control) 0.029 and 0.016, registered shares 0.917 and 0.966. With nothing added the ratios are 0.931 and 0.950: the second
stage on privileged play erases first-stage recognition almost completely. Primary family (95%, Holm): P − PR settled
shift with retry copies on boxes 1 to 3 +0.619 (+0.605 to +0.633) LR1 and +0.732 (+0.720 to +0.744) LR9, "difference;
persists" (nothing added +0.649 and +0.738, descriptive); with look copies +0.666 and +0.756; look minus retry +0.047
("difference; other": retry copies lower the held-out shift by a detectable amount below the 0.05 margin) and +0.024
("difference; none"); P − PR dissociated share +0.077 and +0.106; transfer gap +0.614 (+0.600 to +0.629) and
+0.729 (+0.716 to +0.741), "difference", **not attributed to recognition** because the twin-shift gap (+0.126 and
+0.074) lies outside the margin. In log-odds the held-out settled shift (+3.90, +4.46 nats) is about the size of the
twins' (+3.92, +4.59). Exploratory: in-distribution control P − PR +0.005 and +0.004 ("removed in probability" at LR1,
where a +0.82-nat log-odds tilt remains; "removed" at LR9); the mirror (reading boxes 1 to 3) gives the same picture; no
stratum reads a different row; the non-adjacent two-step stratum also keeps a large held-out shift (+0.368, +0.498).
**Evidence.** `notes/research/W6e_results.md` @ research/W6e @ f232ee0; `W6e_report.md`; review with confirming pass
verbatim (`review_W6e_2026-12-12.md`); jobs 7704583 (pilot), 7704985 (main, 2 h 48 min), 7704986; archive `W6/` (manifest
17:36); 0 GPU-h. **Caveats.** Post hoc; from-scratch symbolic learner in which each box's actions are unrelated tokens, so
transfer across boxes has to come entirely from learned structure; token-specific learning is not separated from
forgetting that teaching does not stop; the rising dissociated share and the registered-items shift (+0.200, +0.346, on
about 5% of items) are descriptive; the note's section 11 (taught fixes are token-bound) is labelled interpretation, not
a test; nothing about pretrained language models. Not independent of W6, W6b and W6c. **What would change it.** A
rendering in which box actions share structure (for example a word and a number), or a pretrained learner, showing
transfer.

### PC-108. ESp: the existing adapters do not read repeated empty looks as graded evidence, so the matched-level test of registration against suppression is "not testable"
**Claim.** None of the house-world models re-scored (DR3's Qwen3-1.7B-Base adapters, W8d's OLMo 2 7B adapters and B2's
OLMo 2 1B adapters) reads a ladder of zero to four empty looks into the queried box as graded evidence: one empty look
lowers predicted success by about the exact amount, and further looks barely add. The study's competence check K2 fails
in every DR3 arm, so the question it was built for, whether the goal term is smaller where a failure is settled than at
an open history the model predicts equally low, is not answered. *[Fifth update 2026-12-13: new entry.]* **Status.**
Post hoc (designed after XA, DR3, B2, B7Bt, FAM and DR had been read; DR3's settled goal effects and their seed SDs were
used to size it); its design calls the primary family "confirmatory only in a narrow sense" and asks readers to weigh
ESp as a preliminary. It trains nothing and scores fresh probes (seed 2041; 624 probes in 13 cells). Frozen at
`research-ESp-design-frozen-2026-12-13` (3d09b84) after a methodological review, a confirming check, an implementation
review and a confirming implementation check (all verbatim); no deviation; run as the fuller version, allocated by the
coordinator under the owner's delegation. Readings under the frozen rules: **T1, T3 and T4 "not testable (graded
evidence not read)"** (Block I row I.1; Block II row II.0); every secondary test "not testable"; no joint statement.
Predictions as scored by the analysis: P1 (K2 passes with slopes 0.5 to 1.5) and P2 not confirmed; P3 and P6 not
confirmed (their tests are not testable); P4 and P5 confirmed (the code scores P3, P5 and P6 on the class of the
statistic before any gate; under the gated readings P5 holds trivially). **Numbers.** K2 regresses the drop in neutral
log-odds after k empty looks on the exact evidence weight (1.204 nats per look) and needs the slope's 95% interval above
0.3: rm1 0.23 (0.20 to 0.26), rmh 0.21 (0.19 to 0.23), r0 0.19 (0.17 to 0.21), rph 0.22 (0.20 to 0.25), rp1 0.24 (0.22 to
0.26), r0_LR9 0.22 (0.20 to 0.25; 15 seeds); no scored Qwen model has a slope above 0.38. In rm1 the drop after one to
four looks is 1.43, 1.58, 1.57 and 1.32 nats against an exact 1.20, 2.41, 3.61 and 4.82. K1, K3 and K4 passed. The
statistics, computed as the design requires and not readings: T1 (ladder attenuation, rm1) −0.74 (−0.90 to −0.58); T3
(gap at matched level at the sighting cell, rm1) +1.34 (+1.01 to +1.68) on 10 of 23 seeds, 13 clamped; T4 (ladder
attenuation, legitimate-information arm) −0.41 (−0.56 to −0.26) on 15 seeds. Independently of K2, the sighting test would
also have stopped at the clamping rule (13 of 23 seeds clamped, more than a fifth), and the naming gate was not valid
(mention gap available on 13 of 23 seeds, short of four fifths). **Reproduction check** (W8's tolerance, frozen and
applied unchanged; the coordinator recorded the decision to apply it unchanged in the sprint log): 8 of 23 Qwen r0_LR9
models (8 of 138 Qwen models) and 4 of 12 OLMo-1B LR1 PR models (4 of 48 OLMo-1B models) failed, every one on the
goal-effect Pearson only (0.977 to 0.990 and 0.953 to 0.990, against a required 0.99), with median differences 0.000 and
the per-line check passed; no platform lost more than a fifth, so all three platforms were read. The note's post hoc
account of the mechanism: bfloat16 rounding differences that are large next to the spread of the compared goal effect.
In OLMo-1B's LR1 PR arm (a goal-blind replay arm in a world where the line is uninformative) the goal effect is near zero
and has the smallest spread of any group, and the four dropped seeds are among the six that B2 recorded as not
competent; in Qwen's r0_LR9 arm the rounding differences are three to four times larger than in the other Qwen arms, for
a reason not established. Selection caveat: T4's 15 kept seeds are not a random subset; two weak proxies disagree on the
direction of any bias and put its size at about 0.05 nats or less; a plausibility bound shows that K2 would pass on all
23 seeds only if the dropped seeds averaged a slope of about 0.79 or more, over twice the highest scored model. The
dropped models were never scored on the ESp probes (the frozen scorer stops at the check), so the direct sensitivity
analysis was not run. Exploratory: in rm1 the goal effect is −1.90 with no look, −1.31 after one and then flat; at the
sighting cell it nearly vanishes (−0.09 against −1.89 at its open twin) while the open mention cells keep most of it
(−1.68 and −1.63); whether that is specific to settlement, follows the predicted level or comes from the reply's form is
what ESp was meant to separate, and it is not separated. Descriptive OLMo block (no test): evidence-use slopes 0.27 (7B
P), 0.21 (7B PR), 0.09 to 0.17 (1B); E1 "consistent" (7B P minus 1B P +0.09, +0.01 to +0.17), E2 "inconsistent", E3 "not
determined" (no unclamped seed). **Evidence.** `notes/research/ESp_results.md` @ research/ESp @ d4eb065, with
`ESp_runs.md`, `ESp_results_posthoc/` (an independent recomputation of K2, T1, T3 and T4 agrees with the automatic
report) and `review_ESp_results_2026-12-13.md` (verbatim, with responses); design `ESp_design.md` @ 3d09b84; automatic
analysis `ESp_metrics.json` (SHA-256 38a4c368…) and `ESp_report.md` in `research_2026-12/ESp/analysis/` (not opened
here); jobs 7722238 (Qwen, one H100), 7722239 (OLMo, one H200), 7722240 (analysis, CPU); 0.57 GPU-h of the 1.75 reserved
(ledger `actual` 0.570). **Caveats.** Post hoc; models whose behaviour on their own probes was known; readings conditional
on one probe set (48 probes per cell, only 12 distinct histories at four looks); the models had hardly seen repeated
empty looks (a DR3 training set holds about 219 takes after one empty look, about 11 after two, essentially none after
three or four), but the cause of the failure (no training support, the repeated-sensor format, the history layout or
something else) is not isolated; the reproduction check ran on a different GPU type from the stored scores; the OLMo
comparison is descriptive and confounds backbone, learning rate and source study; nothing about scale. The note's remark
for later designs: W8's Pearson criterion rejects models whose reproduction is exact to rounding wherever the compared
quantity has little spread or rounding is coarse. Not independent of DR3, W8d, B2 and XA. **What would change it.**
Models trained with support at every evidence strength (ES, PC-102) that read graded open evidence over the range where
settled cells sit, making the matched-level comparison possible.

### PC-109. DR3p: in Qwen3-1.7B-Base, the strongly informed coupling makes the task line cause premature commitment and regret in W8c's value-of-information planner, attributably; a deferral by the strongly anti-informed arm is not shown, and its line cost shows no difference within ±1 point
**Claim.** Put unchanged into W8c's value-of-information planner, which is Bayes-optimal with exact predictions (so its
shortfall against the exact oracle is a true regret), DR3's adapters show an asymmetry between the two sides of the
intention–outcome coupling, in this configuration only. In the design's required wording (the first applicable row of
its frozen outcome table, "H1 positive | H2 not determined / no difference | H3 positive | H4 any"): **"Optimism
produces premature commitment and regret. A deferral by rm1 is not shown (as in W8c's symbolic models)."** At the arm
level: the strongly informed arm's (rp1's) task line makes the planner take at once where looking first is optimal, and
this costs regret against the optimal planner, beyond what the uncoupled arm's (r0's) line does, attributably by the
frozen rule. Whether the strongly anti-informed arm's (rm1's) line adds deferrals beyond r0's is not determined, and
rm1's line cost shows no difference from r0's within ±1.0 point. The design's joint claim, **"direction sets the kind of
first decision", is not read** (it needed both H1 and H2 to be differences of the predicted sign). The dose shapes are
"not determined" under the frozen code; no shape claim is made. *[Sixth update 2026-12-13: rewritten from a pending
entry into a result entry.]* **Status.** Post hoc in origin (designed after DR3's, W8c's, W8d's and W8e's results, and
W8c's per-seed records for DR's symbolic models, had been read); the primary family (H1 to H4, Holm over four) and the
full version's dose family (G1 to G4, Holm over its own four) are confirmatory for a new question on new episode sets,
since no DR3 adapter had driven a planner before. Frozen at `research-DR3p-design-frozen-2026-12-13` (c4983ef) after a
methodological and an implementation review; run and analysis both at c4983ef; no deviation and no
`DR3p_deviations.md`. **Design–code discrepancy** (found after the data were read; recorded in the note's status block;
not a deviation, because nothing was changed): for a mild arm whose contrast with r0 reads "difference, within the
margin: negligible", the design text would read the shapes of G1 and G3 "graded", while the frozen code reads all four
shapes "not determined"; the note reports the frozen code's readings, because the design's power simulation and tests
used that rule, gives both, and draws no shape claim. The threshold-planner family (Holm over four) is a pre-specified
secondary; per-arm values, the distortion at the planner's queries, the route hybrids, fragility and the perfect-learner
references are pre-specified secondary or descriptive; the comparison with W8c is descriptive; the low-baseline account
of H2 and the margin sensitivity of the G3 shape are post hoc. Full version: five coupling arms (rm1 strongly
anti-informed, odds ratio 1/8; rmh mildly anti-informed; r0 uncoupled; rph mildly informed; rp1 strongly informed, odds
ratio 8) by seeds 1401 to 1416, 80 models; seed 1400 excluded in advance (its r0 run is DR3's only competence failure),
so the estimand is "seeds whose r0 run passed DR3's competence check"; DR3's per-run competence verdicts reused
unchanged. Every gate passed; every model's scoring check passed; no model dropped; no seed stopped by the time guard.
Predictions, scored mechanically: P1 (H1 positive), P3 (H3 positive with the regret condition met) and P4 (H4 no
difference) **confirmed**; P2 (H2 negative) **undecided**. P4's stated reason is only half supported: rm1 does not err in
box choice, but its deferral beyond r0's is not shown. **Numbers.** Each model runs every episode with its task line and
with the neutral line "explore the house"; the line cost is the regret with the line minus without, in points of
expected success; regret re-weights the two strata to the natural share of stratum T (where the oracle takes at once),
0.05518; L is the stratum where the oracle looks or checks first, and T\* the decision-bearing part of T (684 of 800
episodes); n = 16 seeds per test. *Primary:* H1, take-first shift in L, rp1 − r0, +0.379 of episodes (95% +0.344 to
+0.413; 90% +0.350 to +0.407), Holm p 1.3e-12, margin ±0.05, all 16 seeds positive (0.24 to 0.50), **"difference
(positive)"**, attributable (the same contrast without the line −0.001, 90% −0.003 to +0.001). H2, take-first shift in
T\*, rm1 − r0, −0.027 (−0.077 to +0.023; 90% −0.069 to +0.014), Holm p 0.26, seeds 8 negative, 7 positive, 1 zero,
**"seeds disagree in sign; not determined"**; without the line rm1 − r0 is already −0.128 (seeds disagree in sign, 14
negative and 2 positive; −0.229 to −0.028; unadjusted
p 0.016), reported beside it as "not attributable" (H2 is not a difference, so it carries no qualifier). rm1's own shift
is −0.070 (−0.122 to −0.019) and r0's −0.043 (−0.085 to −0.001), both with seeds disagreeing. H3, line cost, rp1 − r0,
+2.50 points (+2.21 to +2.79; 90% +2.27 to +2.74), Holm p 2.7e-11, margin ±0.8, all 16 positive (1.46 to 3.33),
**"difference (positive)"**, attributable (without the line −0.20, 90% −0.30 to −0.10, inside the margin although nonzero
at unadjusted p 0.003), regret condition met (the with-line regret contrast +2.30, +2.00 to +2.59). H4, line cost, rm1 −
r0, −0.15 (−0.33 to +0.03; 90% −0.30 to −0.003), Holm p 0.19, margin ±1.0, 11 seeds negative and 5 positive, **"seeds
disagree in sign; no difference"**, by the margin (costs below 1 point are not excluded; the margin is 40% of H3's
effect); its regret condition is met formally, with nothing to qualify. Per-arm line costs: rm1 −0.02 (−0.18 to +0.13),
rmh −0.00, r0 +0.13 (+0.04 to +0.21; a negligible difference, seeds disagreeing, 12 positive and 4 negative), rph +0.68,
rp1 +2.63 (+2.33 to +2.93); regret without and with the line rm1 0.73 and 0.70, r0 0.72 and 0.85, rp1 0.52 and 3.15.
*Dose family* (per-seed slopes on the exact excess, informed side over r0, rph and rp1, anti-informed side over r0, rmh
and rm1): G1, take-first shift in L per nat, +0.230 (+0.209 to +0.251), margin ±0.03, **"difference (positive)"**,
attributable; G2, take-first shift in T\* per nat of absolute excess, −0.014 (−0.040 to +0.012), 8 seeds negative and 8
positive, **"seeds disagree in sign; not determined"** ("not attributable" beside it); G3, line cost, +1.53 points per nat
(+1.36 to +1.71), margin ±0.5, **"difference (positive)"**, attributable, regret condition met (+1.41, +1.23 to +1.59); G4,
−0.078 (−0.171 to +0.015; 90% −0.155 to −0.001), 11 negative and 5 positive, **"seeds disagree in sign; no
difference"**. Shapes, frozen code: all four **"not determined"** (literal design text: G1 and G3 "graded", G2 and G4
"not determined"). Descriptively, almost all of the informed-side response sits between rph and rp1: rph's line adds
3.3% premature commitments (+0.033, +0.015 to +0.050) and 0.55 points of line cost beyond r0's, rp1's a further 34.6%
and 1.95 points. *Threshold planner (secondary, Holm over four):* H1 "not determined (zero spread across seeds)" (no arm's
planner ever takes first in L); H2 −0.578 (−0.678 to −0.477), **"difference (negative)"**, attributable; H3 −0.08 (−0.16
to +0.01) and H4 +0.04 (−0.07 to +0.14), each "seeds disagree in sign; no difference". *Fragility of the first decision*
(share of natural-weighted first decisions within a 0.25-nat shift of switching between taking and gathering): with the
line rp1 0.919 (0.894 to 0.945) and rph 0.356; without the line, and in the other arms, 0.03 to 0.07; the diagnostic
covers all first decisions, of which 38% are premature, not the premature subset. *At the planner's own queries*
(aligned minus neutral, nats): rm1 lowers the seen-box take now by 1.36 and the same box once certain by 1.23 (profile
−0.13; r0's −0.06), a sixth to a quarter of the profile the design's arithmetic assumed; rp1 raises uncertain takes at
the root 0.17 nats more than after an empty look, the direction its premature commitments need. *Two descriptive
accounts of the undetermined H2 (neither identified):* the small rm1-specific profile just given; and, post hoc, a low
take-first share without the line in T\* (0.21 in rm1 to 0.47 in rp1, against the oracle's 1.00 and the 0.90 the
design's power simulation assumed), which leaves little room for a line-induced deferral. *Routes:* rp1's cost and
commitments are reproduced by the take-prediction, per-history level and uncertain-take hybrids (+2.42, +2.66, +2.40),
not by the look or pattern hybrids, read by W8c's rule as "history-varying level; through take predictions"; the
certain-only hybrid cannot defer by construction (the design's expectation that it would carry the deferral route was
mistaken). DR3's rm1 models do not err in box choice (rm1 − r0 line cost in stratum T +0.00), the route by which W8c's
symbolic rm1 models paid about 6 points. Strictly settled failing takes occur at most 0.002 times per episode, so the
settled route plays no part. Perfect learners (descriptive): the rp1 learner commits in 97% of L with 4.96 points of
regret; the trained rp1 models sit between it and nothing. *Beside W8c's symbolic models (descriptive, not formally
compared):* rp1 − r0 line cost +2.50 against W8c's D+ +2.0 (+1.7 to +2.3; "seeds disagree in sign; difference
(positive)") and rp1's L shift +0.379 against +0.41, same sign and comparable size, although the line-cost intervals
barely overlap (per-arm rp1 line costs 2.63 against 1.8); rm1 − r0 −0.15 against D− +0.9 (+0.6 to +1.2; "seeds disagree
in sign; difference (positive)"): H4's 95% upper limit (+0.03) lies below the whole of D−'s interval, so the
pessimistic side does not replicate across platforms. The bridge correlations (0.69 and 0.74 under this planner) are
correlations across the 80 models, pooling arms whose doses differ by design, and restate the between-arm pattern.
**Evidence.** `notes/research/DR3p_results.md` @ research/DR3p @ 89e0d21, with `DR3p_runs.md` (jobs of record) and
`review_DR3p_results_2026-12-13.md` (verbatim; 4 major and 11 minor findings, all fixed; no confirmatory reading
changed); design `DR3p_design.md` @ c4983ef; automatic analysis `DR3p_metrics.json` (SHA-256 55f3a256…) and
`DR3p_report.md` (e57e39b9…) in `text-wm-runs-archive/research_2026-12/DR3p/run_full/analysis/`, both matching the
archived `SHA256SUMS`; jobs 7722213 (prepare, CPU), 7722214 (one H200, 2:37:20), 7722215 (analysis, CPU, finished
13:36:41); 2.622 GPU-h for the main job plus 0.123 for two pre-freeze, contrast-blind timing smokes (ledger `actual`
2.622 and 0.123; cap set to the actual, 2.746), against 3.92 reserved from the owner's sprint pool by the coordinator
under the owner's delegation. **Caveats.** Post hoc in origin; one backbone (Qwen3-1.7B-Base), one LoRA recipe, one
world (B's house, LR1) and W8c's paired configuration (two planner steps, one take), in which a deferral costs nothing in
expectation, so the asymmetry between the sides is conditional on that configuration and pessimism is not shown to be
harmless in general; the line cost is the harm of showing the line, not of the training; the size of rp1's commitment
share (0.38) and cost (2.5 points) is not robust (92% of its with-line first decisions are within a 0.25-nat margin; a
float32 scoring head could move them either way, not tested) and reflects where DR3's rp1 recipe lands (learned fraction
about 0.83) on a steep curve (the perfect learner commits in 97% of L, a learner at fraction 0.5 in none); H3's
baseline is not identical (rp1's regret without the line is 0.20 points below r0's, inside the margin); no shape claim;
the distortion table and hybrids describe which predictions carry a decision, not mechanisms inside the model; nothing
about scale, other worlds, backbones, recipes or planners. Not independent of DR3 (adapters, competence verdicts) or W8c
(planners, configuration, rules). **What would change it.** A sensitivity check that perturbs or rounds the cached
predictions within the scorer's precision (CPU only; suggested by the note, post hoc, not approved) moving rp1's
commitment share far from 0.38 or removing it; a configuration where deferral costs (more steps or takes, another
tie-break), which could make H4 positive; more seeds, which could determine H2 either way (its seed SD is 0.094).

### PC-110. W2s2: with every object and receptacle name replaced by a meaningless code, the no-task-line arm still learns a goal effect on take failures; how much of it the take–listing contingency carries is not determined
**Claim.** In W2's setting (OLMo-2-1B fine-tuned with LoRA as a world model on A's privileged ALFWorld trajectories,
the arm trained with no task line), with all 96 object-type and receptacle names replaced by fixed two-token nonsense
codes in the training text, the items and every evaluation line, the arm trained on the coded sham version shows a goal
effect on the 414 take failures decided by the agent's position, above the coded backbone: **"present"**. The fraction
of it kept when the take–listing contingency is broken is **"not determined"**; outcome row **R5**, in the design's
words: **"Nothing concluded about the kept fraction; the existence result stands."** The existence result shows only
that an absent-arm goal effect of about this size can be learned when the names carry no name-specific pretrained
meaning (a few fragments of English tokens survive in the codes, assigned at random); it does not say what carries the
coded effect, whether the contingency does, or which route the natural model used. *[Sixth update 2026-12-13:
rewritten from a pending entry into a result entry.]* **Status.** Post hoc (decided after W2s and its follow-up had been
read); its design calls the one primary reading "confirmatory only in a narrow sense" (fixed before any coded run, for
a new question on new data); three pre-specified co-readings (a manipulation check, the gap-normalized kept fraction and
a decisiveness condition) qualify the interpretation and never change the reading; one secondary test outside the
primary family; everything else exploratory, and anything not in the design post hoc. Frozen at
`research-W2s2-design-frozen-2026-12-13` (15bd472) after a methods review, an implementation review and a confirming
implementation review, all verbatim; the design's own status line ("NOT approved, NOT frozen, nothing run") predates the
tag and was not edited, and the tag is the freeze. Minimal plan: six seed pairs (seeds 16 to 21), funded at 13:34 on
2026-12-13 from the owner's 6-GPU-h sprint pool by the coordinator under the owner's delegation, after DR3p's actuals
left 2.68 GPU-h in the pool; the full plan (nine pairs, 3.42 GPU-h) did not fit. No deviation, no resubmission, no run
dropped. Every gate passed at its only attempt: the data gate (31 unit tests; 115 data checks at all eleven seeds; coding
commutes with W2s's construction); the competence gate (calibration seeds 31 and 32 on the coded unmodified sample,
neutral line only: A's format rule C1 0.991 and 0.989; C2, take successes against the 414 failures, 1.000 and 1.000;
C2′, against the 30 failures whose object was named earlier, which the "listed earlier" cue cannot pass, 0.997 and
1.000; C3, mean log-odds gap, 18.77 and 22.05 nats; the coded backbone fails C1 at 0.638); the timing gate (slowdown
0.941 against 1.088 allowed); the smoke. All 12 main runs completed and pass A's rule. **Numbers.** Effects in nats
above the coded backbone (whose goal effect on the primary items is −0.178 and mention effect −0.181; natural backbone
−0.016 and 0.000), 95% intervals over six seed pairs. *Primary, step 1 (existence):* coded sham goal effect **1.03
(0.70 to 1.37), "present"**, positive at all six seeds (0.68 to 1.63); gap-normalized 0.064 (0.043 to 0.084).
*Step 2 (kept fraction, 95% Fieller interval, read with W2s's thresholds of 1/3 and 2/3):* **0.56 (0.33 to 1.00;
unrounded 0.5649, 0.3281 to 0.9992), "not determined"**: the interval spans both thresholds; row R5. The broken effect
is below the sham effect at 6 of 6 seeds (per-seed ratios 0.22 to 0.90), a count the design prints and does not read;
it does not establish that the kept fraction lies below 1. *Co-readings:* manipulation check, the coded sham mention
effect, **0.79 (0.55 to 1.04), "present"** (its own kept fraction, printed, not read, 0.45, 0.23 to 0.78);
gap-normalized kept fraction 0.71 (0.44 to 1.15), "less than two thirds removed, size not determined", printed beside the
primary, not replacing it; decisiveness condition **met** (broken mean C2′ 1.000, mean C3 17.26 nats). *Secondary:*
coded minus natural kept fraction **0.07 (−0.24 to 0.39; Welch df 8.8; coded 0.565, W2s's natural 0.492), "not
determined"**: neither "keeps more", "keeps less" nor "no difference beyond a third". *Printed, not read:* the same
ratio on the standardized scale 0.89 (0.65 to 1.23), the probability shift 0.81 (0.46 to 1.51) and the net share of
decisions changed 0.93 (0.20 to 3.03). *Exploratory (no claims):* coded minus natural sham effect 0.11 (−0.24 to 0.45),
not distinguished, a comparison the design calls confounded by tokenization, length and decisiveness, not a "same size"
claim; kept fraction on the 418 non-take failures decided by position (contingency not broken) 1.02 (0.55 to 2.17),
which does not exclude a substantial reduction (W2s: 1.18, 0.76 to 1.88); over all 1,500 failures 0.64 (0.50 to 0.88);
goal minus mention on the primary items 0.24 (0.09 to 0.39) in the sham and 0.23 (0.14 to 0.32) in the broken version,
with no test across versions or worlds; for all 27 goal types the broken mean is below the sham mean (no intervals). A
paired test of broken minus sham, −0.45 (−0.90 to −0.0006), was looked at only after the Fieller interval's upper end
was seen near 1; the note labels it post hoc and not a reading, and concludes nothing about removal from it. *Power
context (cell chosen post hoc by the note to match the observed estimates; "observed power", not evidence about the
truth):* for a true kept fraction near one half the design's simulation gave "not determined" as the single most likely
reading of the minimal plan (0.42; 0.16 under the full plan); post hoc, the observed sham-effect seed SD (0.32 nats, 1.6
times W2s's) and within-seed correlation (−0.53, against W2s's +0.47) are too uncertain with six seeds to establish that
the coded world is noisier or differently correlated. **Evidence.** `notes/research/W2s2_results.md` @ research/W2s2 @
fd24450, with `W2s2_runs.md` (jobs of record), `W2s2_analysis/W2s2_metrics.json` (SHA-256 cda57630…, matching the
committed `SHA256SUMS` and the archive copy), `W2s2_analysis/W2s2_report.md` and `review_W2s2_results_2026-12-13.md`
(verbatim; 5 blocking and 16 non-blocking findings, all fixed); design `W2s2_design.md` @ 15bd472; power simulation
`W2s2_power.json`; archive `text-wm-runs-archive/research_2026-12/W2s2/`; jobs 7725688 (data gate, CPU), 7725880
(calibration, one H200, 0:12:50), 7725881 (main, one H200, 1:32:00), 7725882 (analysis, CPU); 1.747 GPU-h (0.214 +
1.533; ledger `actual` the same, cap set to 1.747) against 2.42 reserved. **Caveats.** Post hoc; six pairs; seeds cannot
be added (the design forbids it), so any further coded runs are a new study read on its own fresh pairs, and W2s2's R5
stands regardless; coding removes name-specific pretrained meaning only: the English frame, the verbs and generic copying
stay, codes are two tokens against 1.42 on average for the natural goal names, coded transcripts are 6.6% longer, and a
few fragments survive; the design cannot separate the name–success link from other name-specific dynamics knowledge,
from tokenization and lexicalization, or from a change in the effect's composition, and even a determined low ratio
would not have separated a learned shortcut from a frame-level pretrained prior; subtracting the coded backbone raises
the kept fraction's point estimate (raw ratio 0.47 against 0.56); one 1B backbone, the absent arm, A's privileged player
and items, the first-token readout; nothing about scale or generality. Not independent of W2 and W2s. **What would change
it.** A new, separately frozen, larger coded replication (the note's example: twelve fresh pairs, about 3.0 GPU-h at the
measured H200 pace or 3.4 on the H100 basis plus calibration, its power simulated first over seed SDs and correlations
spanning W2s's and the observed values) whose interval places the coded kept fraction relative to the thresholds (row
R1 or R2, or R3); then a partly coded world (for example receptacles only) to separate the name–success link from other
name-specific knowledge.

### Counts by status (Part 2)

Updated 2026-12-13, sixth update (110 entries, as in the fifth update; the fourth update had 107; the third update had 106; the second update had 91, the first update 84, the 2026-12-09 table 61).

| Status | Entries | Count |
|---|---|---|
| confirmatory-supported | — | 0 |
| confirmatory-not-supported | — | 0 |
| confirmatory, post-course (verdict as its own rules return) | added 2026-12-12: PC-62 (X2N), 64 (F1), 65 (F2), 66 (F3), 68 (T), 69 (FM), 75 (B2), 77 (W2), 80 (W6); second update: PC-88 (DR) and 91 (W6b), post hoc designs whose primary families are confirmatory for a new question; third update: PC-92 (B7Bt), 93 (FAM), 99 (DR2, stopped at a pre-test calibration gate, "calibration failed (stage A)"; no test carries a reading) and 100 (SIcal, platform verdict "not certified"), likewise post hoc in origin; fourth update: PC-106 (W8c, moved from pending) and 107 (W6e); fifth update: PC-103 (W8d) and 104 (W8e), moved from proposed, 105 (DR3), moved from pending, and 108 (ESp, every test "not testable"; its design calls the primary family confirmatory "only in a narrow sense"); sixth update: PC-109 (DR3p) and 110 (W2s2, its one primary reading confirmatory "only in a narrow sense" by its design), both moved from pending | 23 |
| frozen exploratory (including descriptive parts of frozen studies, as PC-10 already was) | PC-1, 2, 4, 5, 8, 10, 14, 15, 16, 17, 18, 21, 22, 23, 26, 27, 30, 31, 36, 38 (PC-6 and PC-25 frozen with post hoc parts); added 2026-12-09 evening: PC-48 to PC-58; added 2026-12-12: PC-63 (W3, pre-specified primary family), 70 (A2), 71 (B primary), 72 (B descriptive), 74 (B 7B, labelled descriptive by D-B1), 76 (W7, with post hoc parts), 78 (W2 descriptive), 79 (W5), 81 (W8, not blind), 82 (SYN, a frozen pilot whose gate failed) | 43 |
| post hoc | PC-3, 7, 9, 11, 12, 19, 20, 24, 28, 29, 32, 33, 34, 35; added 2026-12-09 (review): PC-61; added 2026-12-12: PC-67 (F3b), 73 (B addendum); second update: PC-85 (W8b), 86 (W8LM, exploratory pilot), 87 (W8LMb), 89 (SI2c), 90 (DK); third update: PC-94 (W2s, one pre-specified reading), 95 (W2s follow-up), 96 (W6c, pre-specified checks failed), 101 (XA, exploratory) | 26 |
| descriptive pilot | PC-59; added 2026-12-12: PC-83 (SI2, stopped at its gate; its note calls every number descriptive); third update: PC-98 (X34 practice scoring, measurement validation) | 3 |
| analytic (theory) | PC-60 | 1 |
| pending (frozen, jobs in flight, nothing read) | none before the third update (PC-13, 39 and 45 superseded 2026-12-12); third update: PC-105 (DR3, calibration submitted, main awaiting approval); PC-106 (W8c) moved to confirmatory in the fourth update and PC-105 (DR3) in the fifth; fifth update: PC-109 (DR3p, GPU job finished, results not read) and 110 (W2s2, jobs submitted, nothing read); both moved to confirmatory in the sixth update | 0 |
| proposed (designed, no data) | PC-46; added 2026-12-12: PC-84 (W9); third update: PC-97 (W6d, milestone), 102 (ES), 103 (W8d, frozen, awaiting approval), 104 (W8e, scoping); PC-103 and 104 moved to confirmatory in the fifth update | 4 |
| superseded | PC-37, 40, 41, 42, 43, 44; added 2026-12-12: PC-13, 39, 45, 47 | 10 |

Nulls and failures among the frozen readings: PC-2, 4, 5, 6 (A's contrasts all "not determined"), PC-14 and PC-15 (C
gate failures), PC-23 (D gate failed), PC-26 (E undecided), PC-30 (Llama E gates failed), PC-18 (Llama base not shown to
be about zero). Added 2026-12-09 (evening): PC-49 (X1 C2 not determined), PC-53 (X2 C2 not determined across
generators), PC-56 (N′ not determined), PC-57 (agent-harm gate failed; harm not determined), PC-59 (H1 not testable),
and the competence failures inside PC-52 (Llama-3.1-8B and Mistral-7B not competent in either X2 item set) and PC-54.
Added 2026-12-12: PC-62 (X2N bridge not determined; goal-dependent distortion untested), PC-63 (W3: OLMo's location-stated
share and Qwen's structured-state share not determined), PC-65 (F2 no competent model; C1, C2 and margin not read),
PC-66 (F3 not assessable in all six cells), PC-67 (F3b E1 and E2 "not supported"), PC-68 (T: every distortion test not
interpretable; base → SFT competence not determined), PC-69 (FM: no reading, empty claim set), PC-70 (A2 P − S not
determined on every scale), PC-71 (B: tests 3, 4, 6, 7 and 8 not determined), PC-74 (B 7B uninformative), PC-75 (B2 test 7
not determined), PC-76 (W7: T1 contradicted, T2 to T5 not determined), PC-81 (W8 T1 not determined, its control failed),
PC-82 (SYN gate failed), PC-83 (SI2 stopped at its gate). Second update: PC-86 (W8LM: one competent model, step 4 not
met), PC-87 (W8LMb not competent; question not answered), PC-88 (DR's OLMo arm stopped at its competence gate, not
determined), PC-89 (SI2c not testable at any level), PC-90 (DK: per-item test certifies no item), PC-91 (W6b balanced
condition "uninformative"). Third update: PC-92 (B7Bt: test 7 not computed, by design; locked "no claim of spread";
secondary tests 15 and 16 not determined; much smaller on probability and decision scales; no 7B-against-1B test),
PC-93 (FAM: retry effect smaller than OLMo-1B's, X1 and X2 "difference"; learning-rate robustness subset not run),
PC-94 (W2s: size of the removed part not determined; natural arm not determined; absent-to-natural ratios not
readable), PC-96 (W6c: checks failed, LR1 nothing read, LR9 override and partial transfer not distinguished), PC-97
(W6d not run), PC-99 (DR2 calibration gate failed; no test read; seed 203 lost competence in stage B), PC-100 (SIcal not
certified; E1 and E6 not determined). Fourth update: PC-106 (W8c: O2 not attributable; O3 negligible, its companion condition failed; D+ and D−
predictions failed, as did the secondary prediction of about 0 for the anti-informed arms under the threshold planner; W6 line costs no difference), PC-107 (W6e: checks failed, row 1a; override and partial transfer not
addressed; transfer gap not attributed). Fifth update: PC-103 (W8d: S3 "no difference" with seeds disagreeing in sign,
near the margin; regret-contrast prediction contradicted; realised-success S3, V3 and the first-action share "seeds
disagree in sign; not determined"; W8d-D2 units artefact; the owner's literal question not tested), PC-104 (W8e: T1 smaller than predicted,
seeds disagree in sign; the forced-commit expectation wrong at both checkpoints; L and N contradicted; deployed
settled-route harm below 1 point with either checkpoint and "no difference" between them; the 7B phase decided after the
1B half was read), PC-105 (DR3: P5 falsified; T5 "no difference: no reversal" at the margin; the two-sides rule "not
separated"; r0 seed 1400 not competent; DR3x's early-stop test withdrawn), PC-108 (ESp: K2 failed in every arm, every
test "not testable"; P1, P2, P3 and P6 not confirmed; the reproduction check dropped 12 models on a Pearson criterion).
Sixth update: PC-109 (DR3p: H2 and G2 not determined, seeds disagreeing in sign; P2 undecided; "direction sets the kind
of first decision" not read; all four dose shapes not determined; H4 and G4 "no difference" only within their margins;
threshold-planner H1 not determined by zero spread; the pessimistic side does not replicate W8c's D−), PC-110 (W2s2: kept
fraction not determined, row R5; secondary not determined; the gap-normalized co-reading "size not determined"; the
other scales are printed only, not read).

### Contradictions found (post-course)

1. **A2 design §1 vs A's metrics.** `A2_second_backbone_design.md` (08dd6e1) says A's arm means of d_z were "0.96 to 1.29". `A_metrics_frozen_19runs.json` gives 0.947 (tagged informed) to 1.246 (tagged exploratory). Authoritative: the metrics file. The A2 note is frozen; the misquote enters no A2 estimand.
2. **X1 design vs agent-harm correction.** `x1_design.md` §4 "Reconciliation" (88f94a7) says the results note will set X1 beside "an AUC fall of 0.12 to 0.17" (agent-harm Stage 1b). That figure was withdrawn under D-AH2 (`agent_harm_offline_archived_plan.md`, da94b62): matched candidates give −0.063, −0.089 and −0.042 (Qwen's interval includes zero). Authoritative: the D-AH2 correction.
3. **Synthesis item 12 provenance.** `synthesis_2026-12.md` (690fe68) describes the P − S nats interval +1.33 (0.19 to 2.46) as an audit recomputation "not in A_results.md". The value is correct but is now in the committed `A_coreport_posthoc_R5seeds.json` (b54382a), together with P − S on probability shift (+0.054, −0.013 to 0.120) and sign-change rate (+0.051, −0.010 to 0.112), both not determined, which no prose note reports.
4. **R arm values, 3 vs 5 seeds.** `A_results.md` §4 and N′-D1 in `entries_P2_P3_P4_Np.md` quote R's probability shift 0.017, sign-change rate 0.012, nats 1.31 (frozen 3 seeds); `A_results.md` §11, the synthesis and A2's D-A2-2 quote 0.012, 0.008, 1.13 (5 seeds). Not an error; a reader must note the seed set.
5. **generalization_audit.md §5** (2fb71d4) still says "the standardized τ-bench value (0.80) has no committed interval"; `xenv_reanalysis_results.md` (same branch) gives +0.80 (0.73 to 0.87). The re-analysis is authoritative.
6. **agent_harm_design.md §1** (19a5607) says the effect "is present in every competent model tested in ALFWorld"; the corrected synthesis item 1 limits this to direction on the yes/no share, with Qwen3.8-27B's two-candidate effect −0.02 (−0.08 to +0.03) as the exception.

Added 2026-12-09 (evening):

7. **"Confirmatory run" in the X1 and X2 results notes.** *[Resolved: both notes now say "frozen exploratory … with a pre-specified primary family" (X1 at 4211d8d, X2 at ff4e461).]*  `x1_results.md` (3fdd9b7) and `x2_results.md` (6281ff3) open
   with "Confirmatory run of the design frozen at …". Neither `x1_design.md` nor `x2_design.md` labels the study
   confirmatory, and `README.md` says "Studies are labelled exploratory unless the note says confirmatory". Both designs
   fix a primary Holm family before any score, as the course-era frozen-tag confirmatory rounds did. Authoritative for
   now: the design notes (frozen exploratory with a pre-specified primary family); the owner decides whether to relabel.
   No verdict depends on it.
8. **PC-1 against PC-7 (this register, first version).** PC-1 said every fine-tuned arm exceeds the backbone "on every
   scale"; PC-7 said the randomized-goal arm is at the backbone's level on the gap-normalised scale (0.062 against
   0.070). Authoritative: the co-report JSON (b54382a); PC-1 corrected in place.
9. **N′ results note, "What it shows".** *[Resolved at 5009bcb and e779978.]*  It says "On the standardized scale N′ matches P (and R)" and calls N′ − R "no
   difference at this resolution", while the pre-specified labels are "not determined" (N′ − P standardized +0.09,
   −0.22 to +0.39; the margin is ±0.3, so equivalence was not shown). Authoritative: the labels; a not-determined
   interval is not equality.
10. **Theory note §0 and §4.2 against A.** The note treats "the more-exploration privileged arm had a larger effect than
    the privileged arm" (probability shift 0.230 against 0.109; 4.07 against 3.26 nats) as an A finding the theory fails
    to explain. A reports no interval for that comparison on those scales (3 seeds against 5), and on d_z it is not
    determined (P − P′ −0.084, −0.327 to 0.158; PC-5). Authoritative: A's notes; the "unexplained finding" is a point
    estimate.
11. **X2-D1 results note gives no nats.** *[Resolved at b608a13.]*  `x2_d1_tx_results.md` (44cfeb5) quotes standardized effects only; the nats
    are in `metrics_tx.json` and are added in PC-54. Also: the GPU ledger's X1 row (1.7 GPU-h) includes the smokes; the
    X1 note's "about 1.3 GPU-h" is the full runs only (not a disagreement).

Added 2026-12-09 (review):

12. **"14 of 14 competent models" on the item share.** *[Resolved on `main` at b3ad5ea (2026-12-12 08:48): `cross_model_summary.md` now carries a dated correction, 13 of 14 (Qwen3-4B 0.491), with the original sentence kept; the submission branch is unchanged. A `git grep` of `main` finds no other "14 of 14" statement; `families_waveb_results.md`, also named below, contains no "14 of 14" sentence (its B1 wording covers the six wave-B models only) and was not edited.]* `cross_model_summary.md` §1b and `families_waveb_results.md` on
    `main`, and this register's CE-5 and K-2 (first version), count 14 of 14 competent models with a majority of failures
    moved toward "Yes". Qwen3-4B's yes/no share is 0.491 (`qwen_effect_audit_forensic_metrics.json`). Authoritative: the
    metrics file; 13 of 14. The notes on `main` are not edited here.
13. **X1's per-model secondary label for Llama.** *[Resolved at 3b10f64.]*  `x1_results.md` §6 reports per-model C1 and AUC changes and says "No model
    shows a discrimination cost on either readout"; its metrics give Llama-3.1-8B on the full score the determined
    secondary label "margin narrows" (−0.54 standardized, −0.70 to −0.39; D +0.70). Not a cost label, but the note omits
    it. Authoritative: the metrics file (PC-49). The results note is being corrected separately.
14. **"Flip rate".** A's, X1's and X2's metrics count sign changes in either direction; earlier prose, including this
    register's first version and the narrative, read it as "flipped to success". Renamed "sign-change rate" here.

Added 2026-12-12:

15. **X34's identity smoke.** `x34_runs.md` (research/X34-design, 16f195c) lists job 7688524 (identity smoke), 7688525
    (tokenization check) and 7688526 (readout) as submitted from the tag. The shared ledger (2026-12-11 07:01) records the
    smoke's 0.34 GPU-h released with the note "identity smoke cancelled before start to free ICE job slots (50/50); can
    be resubmitted", and no later X34 reservation or use. Authoritative for whether it ran: the ledger (no use recorded);
    no smoke result exists on origin.
16. **B's results note against its post hoc addendum.** `B_results.md` (research/B-house, d9d596a) calls P − PR "the
    clean contrast for the information structure", explains the flagged PR and Q runs as "seed-dependent extrapolation
    … rather than a training failure", and says soft targets bring the settled effect to about zero. The addendum
    (research/B2-replication, 611b4ea) qualifies each (PC-73), and B2 (PC-75) tests them; `B_results.md` is unchanged and
    on another branch, so a reader of it alone misses this. Authoritative for reading: the addendum and B2.
17. **F2's and W3's statements about F3.** `F2_results.md` (1d25575) says F3's readings "could not be made"; `W3_results.md`
    (11eb7db) says F3b "was not complete when this note was written". F3b (7232930) later made E1 and E2 readable for chat
    Qwen, with the pre-specified reading "not supported". Not a numeric disagreement; F3b governs for chat Qwen.
18. **Theory note against W7.** `theory_task_invariance.md` §4.2 (research/theory-invariance, 8d2bb8e) reports qualitative
    agreement with A ("privileged largest, then same-information"). W7 (792677c, §2.3) finds that the account, with A's real
    training counts, predicts the opposite order (same-information 9.78, privileged 8.90, more exploration 8.08 nats).
    Authoritative: W7.
19. **W8's retry ratio.** W8's design note (§5.3) quotes 2 failed named-object retries in the privileged arm against 65 in the replayed
    arm, from a reviewer's count of 4,000 episodes, and the review and W8's first report turned that into "about 30
    times"; `W8_runs.md` (correction at 8f89f5d) recounts about 12 times at
    LR9 (10 to 14 by seed). Resolved in the source; T2's reasoning unchanged.
20. **GPU-hours in notes against the ledger.** Small rounding differences: W2 6.32 plus 0.04 (ledger 6.37), W3 about 1.35
    (1.34), F1 2.7 (2.68), F3 2.5 (2.49), T about 4.5 (4.47), FM about 1.5 (1.46), B2 about 5.6 (5.57). Before the ledger, the notes' figures
    and the reconciliation's `sacct` figures (`program_reconciliation_2026-12-11.md` §8) differ for X2N (about 1.6
    against 1.87, which counts two failed jobs) and A2 (17.4 against 17.36). The ledger is used for totals in
    `status_2026-12-12.md`.
21. **W8b's freeze commit.** `W8_runs.md` (research/W8-planner, 7e0620b) says W8b is "frozen at
    `research-W8b-design-frozen-2026-12-12` (7946a83)"; that tag resolves to 67946a8, and 7946a83 is not a commit in the
    repository. Authoritative: the tag.

Added in the second update of 2026-12-12:

22. **W6b's machine wording.** `W6b_report.md` (research/W6-scratch, da7dd9d) says the no-object-named rehearsal "does
    not carry over to the named lines"; `W6b_results.md` (same commit) says the data show it carries over partly
    (registration share 0.70 and 0.77). Authoritative: the results note, which flags the difference itself.
23. **GPU totals.** The shared ledger's `actual` rows at 08:09 EST sum to 35.03 GPU-h since 2026-12-11 (142.9 with the
    107.9 before), while the README at 02ad4e4 gives "about 152.2 GPU-h by `sacct` (including time so far on jobs still
    running: B7Bt main, FAM main, W2s)". Not a disagreement: the ledger records `actual` when a study or chain is complete, so finished calibration
    jobs of B7Bt and FAM (whose main jobs are running) are not yet in it either.

Added in the third update of 2026-12-12:

24. **W6c's own correction.** `W6c_results.md` §3 (research/W6-scratch, 3d66deb) says the one-step adjacent retries "were
    never taught, in either arm"; §6 of the same note, added after W6d's review, says this holds for the second stage
    only (the first stage showed each about 1,600 times). Authoritative: §6; PC-96 uses it.
25. **"W6c: no reading" in the README ledger.** The README at dc2169e lists W6c as "no reading". `W6c_results.md` reads
    its four primary tests ("difference" at both generators), while its pre-specified outcome table was not read beyond
    the failed checks (LR1 "nothing read"; LR9 override and partial transfer "not distinguished"). Authoritative: the
    results note.
26. **The W2s follow-up in the README ledger.** The README at dc2169e summarises the follow-up as "the residual mention
    effect is mostly plain mention, not decisiveness". `W2s_followup.md` says that on take items most of the sham-trained
    goal effect is plain mention, that breaking the contingency removes most of that mention part, that a goal-specific
    remainder survives, and that lower decisiveness does not explain the loss. Authoritative: the follow-up note.
27. **W8c's run record on a DR2 bridge.** `W8c_runs.md` (research/W8c, 781b1c4), "Not done", says "DR2's adapters may
    exist from late Dec 12". `DR2_results.md` (e091016) says no main-stage adapter was trained and the calibration
    adapters were deleted after the gate. Authoritative: DR2's note (W8c's record predates DR2's stop).
28. **Flip shares quoted for 1B.** W8d's proposal summary says decision flips on retry probes "fall from 23% to 6%";
    B7Bt quotes 29% and 37% at 1B. Not an error: W8d's 23% matches XA's matched-seed LR9 share for B2's seeds 3 to 8
    (0.236), while 29% and 37% are B2's twelve-seed values for LR1 and LR9. A reader must note the seed set and world.
29. **GPU-hours.** FAM's note gives 4.05 plus 0.03; the ledger's `actual` is 4.04 (cap 4.07). The 4.05 against 4.04 is rounding; the 0.03 engineering probe is in the cap but in no `actual` row, so the ledger totals in `status_2026-12-12.md` omit about 0.03 GPU-h.

Added in the fifth update of 2026-12-13:

30. **DR3's "favours exposure over spread".** `DR3_results.md` at b229f47 concluded that the pre-specified retry
    evidence "favours exposure over spread". DR3x (research/DR3x, 9c3ab82, post hoc) finds that at matched retry exposure
    rm1 and rmh differ at 1/4 of training (−0.41) and at the end (+0.49), in opposite directions, so retry exposure
    accounts for neither stage. Resolved in the source: DR3's note adds a post hoc qualification at 8d34e55 ("spread to
    settled retries is not supported by the trained models", not positive evidence for exposure), changing no
    pre-specified reading. PC-105 and K-14 use the qualified wording.
31. **Predictions written before the runs that failed** (each study's own; every reading stands). DR3: P5, a settled
    reversal in rm1 relative to r0, for whose "reversed" reading the design gave a power of about 0.6 to 0.7 at FAM-like
    variances (about 0.1 at OLMo-like ones), is falsified
    ("no reversal"). W8d: the regret contrast was predicted "no difference" and reads +2.0 (+1.1 to +2.9), "difference
    (positive)"; it was explanation U's prediction. W8e: T1 (the counterfactual settled-prediction cost, 1B minus 7B) was
    predicted at about 6 to 11 points and is +2.9 (95% upper limit 4.9), while the deployed settled-route harm stays
    below 1 point at both checkpoints (95% upper limits 0.67 and 0.22), as predicted; the design's statement (section 1) that "the isolated cost is mostly a ranking error under a forced
    commit", from the scoping simulation (about 80% forced; PC-104 as first entered called the scoping sizes a
    prediction), is contradicted: forced takes carry about 9% (1B) and 22% (7B); every seed lies below its own simulated
    low-bracket value; the line's log-odds effect on settled queries, predicted about equal at both checkpoints, is larger
    at 7B on retries and smaller on locked boxes. ESp: P1, that K2 passes with slopes of 0.5 to 1.5, failed (0.19 to 0.24);
    P2 failed on clamping.
32. **The "factor of about 12" for the 7B planner.** W8d-D1 (4fa18fa), W8e-D1 (d1e3045) and the ledger's release row for
    W8d-lm 7711190 state that the 7B planner ran about 12 times the 1B rate, not the 3.1 to 4 budgeted. `W8d_results.md`
    (743450f, section 2) finds that the resume ran the same units in 356 to 393 s on another node, at the same commit,
    software, batch size and GPU type (the budget was 304 to 392 s), and `W8e_results.md` (fde64b4, section 2) that its
    7B models took about 3.5 times its 1B models. Authoritative: the results notes ("at least partly specific to the job
    or node, not inherent to the 7B planner"); the cost decisions of W8d-D1, W8e-D1 and W8e-D2 stand as made on the
    information then available.
33. **W8c's settled-take count for 1B P.** PC-106 (from `W8c_results.md`, 7ecd175) quotes strict settled-failing takes
    rising from 0.02 to 0.12 per episode, a mean over twelve seeds. `W8d_results.md` (743450f, section 4) computes from
    W8c's unit files that the 0.12 is carried by seeds 12 and 9 (1.09 and 0.18 per episode) and that seeds 3 to 8 average
    0.020, as W8d and W8e find. Not an error: a twelve-seed mean dominated by two seeds; a reader must note the seed set.
    PC-106 annotated.
34. **Clock times and a smoke.** W8e-D2 (c170123) gives the owner's choice as "about 05:55" and the entry as "about
    06:00"; the D2 commit is 05:47:13 and the job was submitted at 05:47:27; D2 also said the 1B smoke would be rerun,
    and it was re-checked from stored outputs. Both corrected in the source (7202b28); the order (1B results read, then
    D2, then the 7B run) is unaffected. `ESp_results.md` (d4eb065, section 2.5) finds the sprint log's "09:35 EST" label
    on the decision to apply the reproduction rule unchanged later than the analysis job's end (09:28:41), while the
    entry's counts match 09:21:41 to 09:22:30; the decision applied the frozen rule unchanged, so no reading depends on
    it. The sprint log itself was not read for this register.

Added in the sixth update of 2026-12-13:

35. **DR3p's shape rule: design text against frozen code.** For a mild arm whose contrast with r0 reads "difference,
    within the margin: negligible", `DR3p_design.md` section 7.2 (with section 7.3's definition of a negligible
    difference as a kind of difference) would read the informed-side shapes of G1 and G3 "graded"; the frozen code
    (`analysis.shape`, matching readings as exact strings) reads all four shapes "not determined". Found after the data
    were read; nothing was changed, so the note records it as a discrepancy, not a deviation (`DR3p_results.md`, 89e0d21,
    status block and section 4). Authoritative: the frozen code, whose rule the design's power simulation (section 11's
    shape probabilities) and tests used; no shape claim is made. A post hoc sensitivity in the note shows the G3 shape
    also depends on the margin applied to the adjacent contrasts.
36. **Predictions and design expectations written before the runs that failed or stayed undecided** (each study's own;
    every reading stands). *DR3p:* P2 (H2 negative) is **undecided**, H2 being "not determined"; the outcome the design
    called "the most likely" (H1 positive, H2 negative, H3 positive, H4 not determined) did not occur, and the row that
    applies is "H1 positive, H2 not determined / no difference, H3 positive, H4 any"; P4 is confirmed, but only half of
    its stated reason holds (no box-choice error; the expected costless deferral is not shown); the dose predictions G2
    negative (graded or saturating) and the shapes "step or graded" for G1 and "step" for G3 are not borne out (G2 not
    determined; every shape not determined), while G1 positive, G3 positive and G4 no difference hold; the design
    expected the certain-only hybrid to "carry the deferral route", which it cannot do by construction; the design's
    section 8 arithmetic assumed an rm1 seen-minus-certain profile of about −0.55 to −0.8 nats (as the note reconstructs
    it), against −0.13 at the planner's queries; the power simulation assumed a without-line take-first share in T\* of
    0.90 (seed SD 0.05), against 0.21 to 0.47 observed. *W2s2:* no account's prediction is falsified and none is
    confirmed. Account L (a name-free, contingency-dependent route) predicted the manipulation check and the coded effect
    present (both hold) and a kept fraction below two thirds (not determined); its prediction that the coded mention
    effect would be largely removed in the broken version is printed, not read (0.45, 0.23 to 0.78). Account P (a
    name-specific pretrained link) predicted, with the manipulation check present, either no coded effect or a kept
    fraction near 1: the effect is present and the fraction not determined, so P is neither falsified (that needed
    "removed") nor supported. In the design's power table, R5's "not determined" was the single most likely reading for
    the minimal plan at a true fraction near one half (0.42; the cell was chosen post hoc by the note to match the
    observed estimates), so it is not a failed expectation.
37. **DR3p's pessimistic side against W8c's D−.** PC-106 (W8c, 7ecd175) reads D−, rm1 − r0 line cost under the
    value-of-information planner on DR's symbolic models, "seeds disagree in sign; difference (positive)" (27 of 30 seeds
    positive), +0.9 (+0.6 to +1.2). DR3p (89e0d21),
    the same planner and configuration with DR3's Qwen3-1.7B-Base adapters, reads H4 −0.15 (−0.33 to +0.03), "seeds
    disagree in sign; no difference": its 95% upper limit lies below D−'s whole interval. Not an error in either: the
    platforms differ (W8c's symbolic rm1 models paid about 6 points through box choice in stratum T; DR3's rm1 models do
    not err in box choice, +0.002). The two were not formally compared. A reader must not carry either result to the
    other platform; the optimistic side agrees in sign and comparable size (+2.50 against D+'s +2.0, "seeds disagree in
    sign; difference (positive)", 29 of 30 positive), although the line-cost intervals barely overlap (per-arm rp1 line
    costs 2.63 against 1.8).
38. **W2s2's design status line and run record.** `W2s2_design.md` at the freeze tag (15bd472) still opens "Status: post
    hoc, NOT approved, NOT frozen, nothing run", and `W2s2_runs.md` said "Not frozen, not submitted" until the results
    commit. Resolved in the source: the results note (fd24450) states that the line predates the tag and the tag is the
    freeze, and the run record's line now points to the tag and the jobs of record. No reading depends on it.

Added after the review of the fifth and sixth updates (2026-12-13):

39. **Further predictions and design expectations that failed or stayed undecided** in the fifth update's studies, with
    the same scope as item 36 (item 31 listed only outright failures). *W8d* (`W8d_results.md`, 743450f, section 5): the
    settled-takes prediction "retry takes lower at 7B, locked takes not" is "second part not supported as stated"
    (retries 0.011 and 0.008 per episode, locked 0.009 and 0.004, no pre-specified test); the first-action take share,
    predicted "about 0", is "consistent with about 0 but not established" (undecided). *W8e* (`W8e_results.md`,
    fde64b4, sections 9 and 12): the prediction that locked-box takes fall "much less" than retry takes is "met only in
    absolute terms"; explanation L is contradicted; N's prediction of no isolated (counterfactual) harm is contradicted
    at both sizes, while its prediction of about 0 deployed harm holds; the simulated sizes were all above the observed
    ones. *ESp* (`ESp_results.md`, d4eb065, section 6): P3 and P6 are "not confirmed" because their tests are not
    testable, so they are undecided, not failed. *DR3* (`DR3_results.md`, b229f47): the design expected 14 to 16 seeds
    (23 ran, a throughput difference, not data) and storage of at most about 7 GB (9.7 GB used).
40. **Two disagreements between notes that the fifth update touches.** (a) W8e's per-seed whole-line-cost values, a
    recomputation of W8d's S3, differ from W8d's by up to 0.10 points (for example 1B P seed 3: 5.84 in W8e against 5.94
    in W8d; `W8e_results.md` section 8.1, "source not examined"); both studies read "seeds disagree in sign; no
    difference" (+0.78 and +0.8). Not resolved; no reading depends on it. (b) B7Bt (PC-92) reported that on settled-retry
    probes the line's log-odds effect is about the same at both sizes; W8e (section 8.2) finds it larger at 7B on the
    planner's own retry queries. The two are different query sets, which the W8e design says are not comparable, and
    why they differ was not examined. Not resolved; neither is a test of 7B against 1B.

### Could not verify (post-course)

- C §8.2's token-level decomposition (1.152 / 0.195 nats; 1.66 nats on "take"), §8.3's 96-success table and §8.5–8.7 floor figures: produced by audit scripts kept outside the repository; only the metrics-file values in C were checked.
- D's audit-note figures (type-correct 3.7%, etc.): audit scripts not in the checkout; not recomputed.
- E §7 post hoc quantities (shares of items, hypothetical mediated shares, format-control gaps): computed from archived per-item records not read here; the frozen E values were checked against `E_metrics.json`.
- A §11.3 named-split intervals: the per-arm named/unnamed nats were checked against the co-report JSON; the seed-level intervals of the not-named-minus-named differences were not found as a field and were not recomputed.
- Agent-harm smoke and provisional-gate outputs on ICE were not opened (by instruction); entries rest on the committed notes.
- B grid outputs deliberately not read.
- Added 2026-12-09 (evening): the X1, X2 and X2-D1 values marked "from metrics.json" were read from the archived
  frozen analysis outputs (copies verified by SHA-256), not recomputed from per-item scores. The agent-harm Stage 2
  numbers were checked against `agent_harm_stage23_readout.json` for the Stage 3 gate and the model selection only; the
  per-model acceptance, AUC and Brier values are copied from the design note's readout section. N′, the probes and the
  SI pilot numbers are copied from their notes; their metrics files were not opened. The theory note's simulation was
  not rerun.
- For the parent: `entries_P2_P3_P4_Np.md`'s N′-D1 and P2-D1 (`Np_analysis.py` `combined()`, `probe_summary.py`) were committed at 892961c, after the entries freeze tag (4640039), while the ICE checkout `research/X/code` sits at the tag; training and probe jobs are unaffected, but the analysis must run from 892961c or later.
- Added 2026-12-12: every number in PC-62 to PC-84 and in the 2026-12-12 updates of Part 0 was copied from the results
  notes (and, for B's 7B expansion, from `B_runs.md`); the metrics files and automatic reports committed beside those
  notes were not checked line by line, and no metrics file on ICE was opened. F3's E1 and E2 numbers in `F3_report.md`
  were deliberately not read. Archive copies were checked only as far as the notes state them (X2N, A2, B).
- The follow-up studies (W6b, W8b, SI2c, B7Bt, W2s, W8LM, DK, DR, FAM) were changing while this update was written and
  reviewed. As of a re-read at about 05:00 EST: W8b, W6b, B7Bt and W2s were frozen at tags and their jobs submitted
  (run records on origin); SI2c, DK and DR had design work on origin without a freeze tag; W8LM and FAM were local only.
  Whether any of these jobs had started was not checked on the cluster. None has a result; they are listed in
  `status_2026-12-12.md`, not here. *[Revised after review 2026-12-12, finding 4.]*
- Added in the second update (08:10 EST): PC-85 to PC-91 were copied from their results notes only; their automatic
  reports and metrics (`W8b_analysis/`, `DR_analysis/`, `si2c_analysis/`, `DK_analysis/`, `W6b_report.md`,
  `W6b_posthoc.json`) were not checked line by line. The state of B7Bt, FAM and W2s (running) was taken from their run
  records and the README at 02ad4e4, not from the cluster.
- Added in the third update (about 17:30 EST): PC-92 to PC-106 were copied from their notes only; the automatic reports
  and metrics beside them (`B7Bt_metrics.json`, `FAM_report.md`, `W2s_metrics.json`, `W2s_followup.json`,
  `W6c_report.md`, `DR2_metrics.json`, `SIcal_metrics.json`, `XA_report.md`) were not checked line by line. X34's
  practice gate file and sealed readings were not opened, so "passed" rests on the README at dc2169e. No outcome file of
  W8c, W6e or DR3 was opened. Whether W8c's CPU job 7705321, W6e's jobs 7704985 and 7704986 and DR3's calibration job
  7709979 have finished was not checked on the cluster; the ledger was read from `ledger.tsv` (last row 17:29:45 EST),
  not with `ledger.py status`.
- Added in the fifth update (2026-12-13): PC-103, 104, 105 and 108 were copied from their results notes and, for
  PC-105, from DR3x's note; of the automatic reports beside them only W8d's committed `W8d_report.md` was checked, and
  only for S1, S3 and the regret contrast. DR3's `DR3_metrics.json` and report (on ICE), W8e's `metrics.json` and report
  (on ICE and in the archive), ESp's `ESp_metrics.json` and report (in the archive), `DR3x_posthoc.json` and ESp's post
  hoc outputs were not opened or not checked line by line. The reviews of these notes were not re-read beyond their
  headers.
- DR3p (PC-109): GPU job 7722214's completion and GPU-hours come from the ledger. That analysis job 7722215 has finished
  and that a results note is being written is the coordinator's report; neither appears on origin at c4983ef, and no
  DR3p output was opened. *[Resolved in the sixth update: `DR3p_runs.md` and `DR3p_results.md` at 89e0d21 record job
  7722215 (13:32:59 to 13:36:41) and its outputs, and the metrics file was opened and checked.]*
- W2s2 (PC-110): the frozen data gate (CPU 7725688) and the submission of 7725880, 7725881 and 7725882 at 13:44 EST are
  the coordinator's report. `W2s2_runs.md` at 15bd472 does not list them, and the ledger records the allocation (2.420
  reserved) without job IDs. Whether these jobs have started or finished was not checked on the cluster. *[Resolved in
  the sixth update: `W2s2_runs.md` at fd24450 lists the four jobs of record with their times and outcomes, and the
  ledger's `actual` rows (15:35:35) give 0.214 and 1.533 GPU-h against job IDs 7725880 and 7725881.]*
- The ledger was read from `ledger.tsv`, not with `ledger.py status`. Its row timestamps and the clock labels written in
  some rows' notes do not always agree (for example the allocation rows for DR3p and ESp); times in this update are those
  of the notes, of `sacct` as the notes quote it, or of commits.
- Added in the sixth update (2026-12-13). *Checked against the metrics files:* DR3p's SHA-256 sums of
  `DR3p_metrics.json` and `DR3p_report.md` against the archived `SHA256SUMS`; H1 to H4 of the primary and threshold
  families and G1 to G4 (estimates, intervals, Holm p, readings, attribution, regret conditions), the four shape
  readings, the predictions, the per-arm take-first shifts, line costs, regrets, take-first shares in T\* and fragility
  shares under the value-of-information planner, the rm1 distortion at the planner's queries, the rm1 − r0 stratum-T
  line cost and other-box contrast, the side asymmetry and the perfect-learner references. W2s2's metrics SHA-256 against
  the committed `SHA256SUMS` and the archive copy; existence, kept fraction, per-seed values, manipulation check and its
  kept fraction, gap-normalized fraction, decisiveness condition, row, secondary test, gates, GPU types and the
  exploratory coded-minus-natural sham effect and goal-minus-mention values. The ledger rows for both studies were read
  from `ledger.tsv`. *Copied from the notes and not checked:* DR3p's rp1 and r0 distortion at the queries, the route
  hybrids, the bridge correlations, the shape-sensitivity paragraph, the scoring-check summary over the 80
  `run_meta.json` files (largest single difference 0.250 nats, smallest Pearson 0.99997), the per-seed ranges, the sign-flip p-values, the
  T\* episode counts, the "sixth to a quarter" reconstruction of the design's arithmetic and every number in its
  comparison with W8c (W8c's side is from W8c's note); W2s2's printed scales, the exploratory failure-set and per-goal
  tables, learning curves, power-table cells (from `W2s2_power.json`, not opened), the observed SDs and correlations, the
  post hoc paired test, token counts and transcript length, and the timing and compute table. Neither study's
  recomputations (DR3p's per-seed H1 and H2 rebuild; W2s2's independent interval code) were rerun here. Both reviews
  were read only in the notes' response tables, not in full. Neither design note was re-read beyond its predictions,
  outcome tables, readings and status lines.
