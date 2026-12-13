# Review of the fifth and sixth updates to `claims_register_2026-12.md` (5c8ae66, b991067)

## Summary

I checked the changed text against each source at its cited commit, the DR3p and W2s2 metrics files, W8d's committed report and the shared ledger. Nearly all numbers, intervals, job IDs, commits, tags, clock times and GPU-hours match. The DR3p and W2s2 primary and dose numbers also match their metrics files. The count tables are arithmetically consistent: the 110 Part 2 entries are each counted once, 23 + 43 + 26 + 3 + 1 + 0 + 4 + 10 = 110, and the totals table gives 152. W2s2's label follows the stated ESp rule.

I found seven blocking problems:
- one misquote that creates a false statement about W2s2's broken version;
- an unqualified "no settled decision changed" for DR3, which its own note contradicts for certain successes;
- a causal "because" in the PC-106 note that DR3p explicitly does not license;
- "follows the coupling in sign" for DR3's settled retries, which the per-arm values do not support;
- sign-disagreement prefixes dropped from several W8d, W8e and W8c labels;
- W8e's counterfactual and deployed measures quoted alone in four places;
- gaps in the contradictions list: undecided and failed predictions for W8d, W8e and ESp, and one numeric disagreement between W8d and W8e.

The rest are non-blocking precision and labelling issues.

## Blocking

**1. W2s2 composition misquoted ("in both versions").**
- **Where:** Sixth update B.5: "In both versions most of the coded sham goal effect is plain mention (raw sham mention 0.61 of a raw goal effect of 0.86 nats)".
- **Source:** `W2s2_results.md` @ fd24450, §7, says: "In both worlds the sham mention effect is most of the sham goal effect." In its composition table, coded broken has raw goal 0.41 and raw mention 0.18. In the broken version mention is less than half the goal effect.
- **Why it matters:** "versions" (broken and sham) replaced "worlds" (coded and natural). The sentence is now self-contradictory and implies that mention dominates in the broken version too, which is false. PC-95's own note (line 3011) has it right.
- **Fix:** "In both worlds most of the sham goal effect is plain mention (coded: raw mention 0.61 of a raw goal effect of 0.86 nats; natural: 0.75 of 0.91)".

**2. DR3: "no settled decision changed" without the restriction to settled failures.**
- **Where:** Fifth update A.1: "Settled effects are large in nats but at most about 0.02 in probability, with no settled decision changed." PC-105 says the same: "…small in probability…; no settled decision changes".
- **Source:** `DR3_results.md` @ 8d34e55, §11. It says "On the four settled-failure types … at most about 0.02 … with no decision changes." It goes on: "Certain successes. These are settled successes … rm1's aligned line lowers predicted success by 0.26 and flips 46% of decisions toward failure … the largest decision consequence on probes whose outcome is settled."
- **Why it matters:** On certain successes the probability effect is −0.257 and 46% of decisions flip, so the unqualified sentence is contradicted by its own source. The B section mentions the certain-success flips, but the A-section sentence still asserts the opposite.
- **Fix:** In both places write "settled failures (retries, locks, carried, elsewhere)", and add "on certain successes, which the models do not treat as certain, rm1 flips 46%".

**3. PC-106 sixth-update note states a cause DR3p does not identify.**
- **Where:** PC-106 note: "the pessimistic side does not replicate D− (…), because DR3's rm1 models do not err in box choice."
- **Source:** `DR3p_results.md` @ 89e0d21, §10: "Why the anti-informed side stayed quiet is described, not identified." §8 says only that "W8c's symbolic rm1 models paid through box choice … and DR3's rm1 models do not." §11's "does not show" list includes mechanisms.
- **Why it matters:** This is a causal attribution beyond the note. Contradiction 37 and section B.3 word the same fact descriptively.
- **Fix:** "…below D−'s whole interval; descriptively, DR3's rm1 models do not err in box choice (rm1 − r0 line cost in stratum T +0.002), the route by which W8c's symbolic rm1 models paid about 6 points."

**4. DR3: "follows the coupling in sign" on failed retries.**
- **Where:**
  - K-14 fifth-update note: "on failed retries the effect follows the coupling in sign (T4)".
  - PC-105 Claim: "On failed retries the goal effect follows the coupling in sign, but the strongly anti-informed arm shows no reversal…".
- **Source:** `DR3_results.md` §3 reads T4, the slope +0.245, as "difference", with the joint reading "the settled-retry effect follows the coupling … (spread or retry exposure: see the exposure discriminator)". §7 and §9 give the per-arm retry effects as rm1 −0.05 (−0.33 to +0.23), rmh −0.55, r0 −0.02, rph +0.64 and rp1 +0.46. The note says: "Settled retries are not monotone in the dose."
- **Why it matters:** rm1, the strongest anti-informed arm, does not have the coupling's sign, and rp1 sits below rph. "In sign" turns a positive slope into a per-arm claim that the data contradict. The PC-105 sentence also contradicts itself.
- **Fix:** Use the pre-specified wording, "the settled-retry slope on the coupling is positive (T4 +0.245, 'difference')", and add "not monotone across arms (rm1 −0.05, rmh −0.55, rph +0.64, rp1 +0.46)".

**5. Sign-disagreement prefixes dropped from labels.** The register says every reading must be quoted with its prefix. Sources: `W8d_results.md` @ 743450f §4, `W8e_results.md` @ fde64b4 §8.1–8.2, `W8c_results.md` via PC-106, `DR3p_results.md` §3.
- **PC-103, from W8d:**
  - "Realised-success S3 +0.9, 'not determined'": the source reads "seeds disagree in sign; not determined".
  - "S2 … +0.7, 'no difference'": the source reads "seeds disagree in sign; no difference".
  - "V3 … +1.8 (−0.4 to +4.0), 'not determined'": the source reads "seeds disagree in sign; not determined".
  - The first-action share: "'not determined' at 2 percentage points": the source reads "seeds disagree in sign; not determined".
  - "calibrated cost … 'negligible'": the source reads "difference (positive, within the margin: negligible)".
- **Fifth update B.3:** "V3 not determined" and "First-action take share: not determined", with the same omissions.
- **PC-104, from W8e:** "Deployed harm 1B minus 7B −0.45 (−1.46 to +0.57), 'no difference'": the source reads "seeds disagree in sign; no difference". Fifth update B.4 says "on locked boxes the baseline difference is not determined": the source reads "seeds disagree in sign; not determined".
- **Contradiction 37:** it quotes W8c's D− as "'difference (positive)', +0.9 (+0.6 to +1.2)". PC-106 and W8c give "seeds disagree in sign" (27 of 30 positive). D+ in B.3 and the PC-106 and PC-109 notes has the same omission (29 of 30 positive).
- **PC-109 and sixth update B.2:** H2's without-line contrast (−0.128) is quoted without the note's "seeds disagree in sign, 14 negative and 2 positive".
- **Fix:** Restore each prefix as quoted above.

**6. W8e's two measures are quoted apart.** The design, as `W8e_results.md` §1 states, "requires every report to quote the two together".
- **Status-changes table (fifth update), row PC-104:** "confirmatory (post-course): T1 'seeds disagree in sign; difference (positive)'". Counterfactual only.
- **Fifth update D.3:** "the settled route carries under 1 point with either checkpoint (W8e)". Deployed only.
- **Contradiction 31:** "W8e: T1 … +2.9 (95% upper limit 4.9)". Counterfactual only.
- **Fifth update B.4:** counterfactual cost shares only.
- **Fix:** At each place add the other half. For example, in the table row: "T1 (counterfactual settled-prediction cost, 1B − 7B) +2.9, 'seeds disagree in sign; difference (positive)'; deployed settled-route harm below 1 point at both checkpoints (95% upper limits 0.67, 0.22)."

**7. Contradictions list incomplete for these updates.** Item 36 lists predictions that "failed or stayed undecided" for DR3p and W2s2. Item 31 lists only outright failures for DR3, W8d, W8e and ESp, and misses some of those too.
- **W8d** (`W8d_results.md` §5): two predictions are missing.
  - The settled-takes prediction "retry takes lower at 7B, locked takes not". The result is locked 0.009 and 0.004, retries 0.011 and 0.008, recorded as "second part not supported as stated".
  - The first-action take share predicted "about 0". The result is "consistent with about 0 but not established" (undecided).
- **W8e** (§9 and §12):
  - The prediction that locked-box takes fall "much less" than retry takes is "met only in absolute terms".
  - Explanation L "is contradicted".
  - N's prediction of no isolated harm "is contradicted at both sizes". This is in PC-104 but missing from the list.
- **ESp** (§6): P3 and P6 are "not confirmed" because their tests are not testable (undecided). Only P1 and P2 are listed.
- **A disagreement between notes:** W8e's whole-line-cost per-seed values differ from W8d's by up to 0.10 points (1B P seed 3: 5.84 against 5.94), "source not examined" (`W8e_results.md` §8.1). The changed text touches this in PC-104's caveats, but it is not in the list.
- **Fix:** Extend item 31, or add an item 39, with these entries, keeping the "failed or undecided" scope of item 36.

## Non-blocking

**8. W2s2 nulls list treats printed-only quantities as readings.** The list says "PC-110 (… the gap-normalized co-reading and the printed scales size not determined)". The note says the standardized, probability and net-decision ratios are "printed, not read". Drop "and the printed scales", or say "printed only, not read".

**9. The sixth update's opening sentence overstates what was checked.** It says "Every number was copied … and then checked against the study's metrics file", while "Could not verify" lists many numbers copied and not checked. The DR3p scoring-check summary (smallest Pearson 0.99997, largest single difference 0.250) comes from the note's summary of the 80 `run_meta.json` files and is not in either list. Reword to "and, where listed under 'Could not verify', checked", and add the scoring-check summary as copied from the note.

**10. The power-context wording loses the post hoc label.**
- **Where:** PC-110 ("the design's simulation gave 'not determined' as the single most likely reading … (0.42; 0.16 …)"), sixth update C.2 ("the design had stated that …") and contradiction 36.
- **Source:** `W2s2_results.md` §6 says "The choice of cell below is post hoc … 'observed power'". The design's table only lists the cells.
- **Fix:** Add "(cell chosen post hoc to match the observed estimates)".

**11. The PC-95 note's "the decisiveness explanation was not re-examined on coded data" is misleading.** W2s2 has a pre-specified decisiveness condition (met) and a gap-normalized co-reading (0.71). The note's "not re-examined" refers to W2s's explanation of the higher ratios on other scales. Say that W2s's matched-decisiveness analysis (0.53) was not repeated, and point to the gap-normalized co-reading.

**12. Missing stratum.** The K-9 and PC-105 notes say "+0.379 of episodes beyond the uncoupled arm's". It is a share of stratum L, the episodes where looking first is optimal. Add "of the episodes where looking first is optimal".

**13. Correlations mislabelled.** PC-109 says "Arm-level bridge correlations (0.69 and 0.74 …)". They are correlations across the 80 models, pooling arms (note §9). Write "correlations across the 80 models, pooling arms".

**14. K-8 note.**
- It says "can be learned without name-specific pretrained meaning" and drops the code-fragment caveat that PC-110 keeps.
- "the coded-against-natural comparison is 'not determined'" is ambiguous, because there is also an exploratory sham-effect comparison. Write "the coded-minus-natural kept fraction".

**15. PC-103's title says "no difference" without its margin.** Add "at the 2-point margin", as the claim body does.

**16. DR3's joint settled reading is truncated.** In PC-105 it is cut before "(spread or retry exposure: see the exposure discriminator)". That clause is the reading's own warning, so keep it. The exposure-discriminator reading is also truncated: the source continues "the retry slope is not separated from exposure (see T5)".

**17. Contradiction 31's P5 figure.**
- **Where:** "which the design gave a probability of about 0.7".
- **Source:** `DR3_design.md` @ 409d7e8 says "about 0.6 to 0.7 at FAM-like variances, about 0.1 at OLMo-like ones". This is the power to read "reversed", not a probability that the reversal is true.
- **Fix:** Use the design's range and call it power.

**18. Item 36's parity for DR3.** Item 36 lists DR3p's design expectations that missed (power assumptions, the hybrid). By the same standard, DR3's design expectations of 14 to 16 seeds (23 ran) and at most about 7 GB of storage (9.7 GB) belong in the contradictions list. They are currently only in C.4.

**19. Missing caveat in the W8c comparison.** For "comparable size" between DR3p's H3 (+2.50) and W8c's D+ (+2.0), the note adds that "the line-cost intervals barely overlap (per-arm rp1 line costs 2.63 against 1.8)". B.3, PC-109 and contradiction 37 omit this.

**20. A second disagreement between notes is not listed.** B7Bt says the line's log-odds effect on settled-retry probes is about equal at both sizes. W8e finds it larger at 7B on the planner's retry queries; W8e §8.2 says why "was not examined". The PC-101 note touches this; add it to the contradictions list as a note-against-note item.

**21. A stale paragraph.** The "Counted by test verdict" paragraph under the totals table still lists post-course confirmatory readings only to the third update. W8c, W6e, W8d, W8e, DR3, ESp, DR3p and W2s2 are absent, so it no longer matches the 23 counted. The staleness predates these updates, but both of them extended it.

## Checked and correct

- **DR3p (PC-109, sixth update A, B and C):**
  - H1 to H4, G1 to G4, the threshold-planner H1 to H4, readings, attribution, regret conditions, shapes (code against design text), predictions and the outcome row all match `DR3p_metrics.json`. Its SHA-256 (55f3a256…) and the report's (e57e39b9…) match `SHA256SUMS`.
  - Per-arm line costs and regrets, fragility (0.919, 0.356), query profiles (−1.36 and −1.23, −0.13 against −0.06), take-first shares in T* (0.21 to 0.47), hybrids (+2.42, +2.66, +2.40), stratum-T line cost +0.002, perfect learners (97%, 4.96) and the mild-arm contrasts (+0.033, +0.55, +0.346, +1.95) all match.
  - The runs match: jobs 7722213, 7722214 and 7722215, 2:37:20, 13:36:41, 2.622 + 0.123 GPU-h, cap 2.746 and 3.92 reserved. The ledger rows match. The review counts (4 major, 11 minor) match.
- **W2s2 (PC-110, sixth update):**
  - Existence 1.03 (0.70 to 1.37), the kept fraction 0.5649 (0.3281 to 0.9992), R5, the manipulation check 0.79 with its kept fraction 0.45 (0.23 to 0.78), gap-normalized 0.71 (0.44 to 1.15), decisiveness (0.9997, 17.26) and the secondary 0.07 (−0.242 to 0.389, df 8.8, 0.565 against 0.492) match the metrics file. Its hash cda57630… matches the committed `SHA256SUMS` and the archive copy.
  - Gates, jobs, times, 1.747 GPU-h, 2.42 reserved and the 13:34 funding (ledger and note) match.
  - The design's "confirmatory only in a narrow sense" wording, the stale status line and the power cell 0.42 match. W2s's design contains no "confirmatory".
- **DR3 and DR3x (PC-105, fifth update):** T1 to T6, the Holm readings, P1 to P7, seeds 1400 to 1422, the r0 1400 failure, the scale fractions, certain-success values, length gradients, exploratory retry values and the DR comparison match. So do DR3x's slopes (0.28, 0.15; 0.95, 0.89), retry minus twin (−0.05; +1.95, +0.32), matched-exposure −0.41 and +0.49, 0.05 to 0.14 nats, and the withdrawn option at 2.17 GPU-h. The ledger shows 9.510 GPU-h.
- **W8d (PC-103):** S1, S3, conditions, per-seed values, regret +2.0 (= 0.8 + 1.2), the secondaries' numbers, mediators, D1 and D2 (commits and content), timings (1,119 to 1,224 s against 356 to 393 s) and 6.02 GPU-h match. S1, S3 and regret also match `W8d_report.md`.
- **W8e (PC-104):**
  - T1 and its conditions, per-seed values, both halves at both sizes, caps and counts, the step and rule decomposition (91%/77%, 9%/22%, +4.45/+1.56) and the R/Rg readouts match.
  - The D1 and D2 commit times (05:02:22, 05:47:13) and the correction 7202b28 match.
  - 0.29 + 0.92 = 1.21 GPU-h and the tags 99c6d34 and d1e3045 match.
- **ESp (PC-108):** K2 slopes, the rm1 ladder drops, T1, T3 and T4 statistics, clamping (13 of 23), the reproduction drops (8 of 138, 4 of 48; Pearson ranges), the bound of 0.79, 219 and 11 takes, 624 probes and seed 2041, the OLMo slopes, E1 to E3, the 09:35 against 09:28:41 times and 0.57 GPU-h match.
- **Structure:** Counts by status (Part 2) and the totals table are consistent, with each entry counted once. Correction numbering (31 to 36) and contradiction numbering (30 to 38) are continuous. The annotated entries listed in the status tables match the annotations present: K-8, K-9, K-13, K-14 and PC-77, 88, 94, 95, 99, 101, 102, 105, 106.
- **Scale claims:** No claim about model size or scale appears in the changed text.
