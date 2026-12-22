# Review of PB_SC0 (fresh agent, given file paths only), 2026-12-22: text as delivered (list layout compacted)

Answers: `PB_SC0_posthoc.md`, section 3.

---

Review of PB_SC0 post hoc analysis (worktree text-wm-research-PB-SC0, commits 040bbe6 → ae21802). No files edited. Spot-check script: /private/tmp/claude-501/s/817369473670/scratchpad/spot.py (reads 8 cells × 2 arms × 8 seeds from the archive; loading is fast, ~0.4 s/file, so the 65 min was the bootstrap).

**Verified correct:** twins (192/242, 1–11 each, all twins open); Y, X, R and additive formulas match §1.3; competence sets; seed-cluster bootstrap with the same draw for every cell; cell fixed effects; two-factor Shapley formula; loading check. My recomputed cell values match report.md (ref Y 2.307, X 2.370; hist5 Y −0.352, X 0.844, R 1.369). The hist5 log-odds reversal is P's own (−0.316), not a PR artefact (+0.036).

**Findings**

1. **Major (code bug that changes a fixed reading).** The rule for "mean of hist and rand cells" uses the ref-to-hist5 drop (2.660) (PB_SC0_posthoc.py:366-369), while §1.5 says "the observed ref-to-cell drop". For the mean that drop is 2.307 − (−0.135) = 2.442, quarter 0.611; M1 residual −0.649 (−0.728 to −0.575) → "not explained", not "not determined". M2 mean is "explained" under either bound, so the fixed M2 rule ("M2 turns not explained into explained → attributed to registration") now fires for the mean; §2.3's decision not to use it becomes an override of a fixed rule and must be labelled as a deviation. Overall reading unchanged (keys on hist5).

2. **Major (untested equality, wrong numbers in §2.2/§2.4).** "the ratio is 1", "ratios 0.92 to 1.05 along the episode, step, capacity and share rows", "a ratio of 1 across every resource". The table shows E2500 0.80 (0.65–0.94), E5000 0.88 (0.77–0.99), E10000 0.87 (0.74–0.97), N10000 0.92 (0.85–0.97), T500 0.94 (0.91–0.97), cap_d1 0.89 (0.83–0.97), P5 0.66: intervals exclude 1; share5 0.84 and T8000 0.87 are outside the quoted range. And the hold-out M2 fit on the 34 non-goal-free cells gives registration −0.413 (−0.606 to −0.234): by the note's own rule, registration adds there too. So §2.3's "the across coefficient is driven by the goal-free cells" is wrong (without them it is larger in magnitude, −0.41 vs −0.24), and §2.2's "registration adds nothing" (within) breaks the spec's "not 'none'" wording.

3. **Major (tracking identified almost only by the share cells).** Non-share, non-goal-free cells have X in 2.1–2.9 nats; on those 24 cells M1 gives intercept −1.72, slope 1.65 (point, cell means). Unreported family slopes say the same: episodes 1.48 (0.75–1.77) and 1.53 (0.56–1.86); steps at 320k 0.22 (−0.54 to 0.80), which excludes 1; capacity probability 3.12 with CI (−1.07 to 3.02) not containing the estimate (unstable). "Whatever resource changed it" is untested for most resources: they don't move X; what they show is Y≈X cell by cell (near box-blindness), not tracking. Only the share-family slope (1.00) is quoted.

4. **Major (D1 attribution to registration is wrong).** From N10000 to N320000, P's retry neutral level rises +1.71 nats, of which +1.24 is the twins' own neutral level rising (−3.92 → −2.68) and only +0.46 lost registration (PR: +2.11 = +1.34 + 0.78). The "via retries' neutral level" (−0.139) is mostly a general rise of base level reducing saturation: consistent with H-carry, not "mostly the model losing its registration". The same applies to ref→hist5: about 36% of the level change (−0.75 of −2.05) is the twins' neutral level falling, not registration. Also, the D1 and hist25 splits are not in the spec (which names ref–hist5 and ref–rand25) and are presented unlabelled; the D1 one supports a headline "correction" of the plan.

5. **Major (§2.3 heading and §2.4 mix scales).** Spec §1.1 assigns registration-through-level/saturation to H-carry. In probability the additive (H-carry) check accounts for 0.362 of 0.415 at hist5 (87%) and 0.425 of 0.445 at hist25 (96%); the non-additive remainder is 0.05 and 0.02. So "about half carry-over, the rest a non-additive suppression" and §2.4's "the other half is a departure from additivity" are wrong as written: the half-half split is offsets vs level, both additive. Non-additivity is large only in log-odds (56% explained). "Removed or reversed" holds only in log-odds; P's probability shift stays positive at hist5 (+0.034).

6. **Major ("goes with registration" is undercut by a matched cell).** E2500 has the same registration as hist5 (1.395 vs 1.369) and the same retry neutral level (−4.83 vs −4.77), yet its ratio is 0.80 vs −0.42. Registration as measured does not account for the reversal; the coded "by registration" rests on a coefficient fitted over all primary cells, including the held-out goal-free ones. Also, PR registers as much as or more than P in the goal-free cells (R_PR 1.73 vs 1.37 at hist5; 3.16 vs 2.80 at hist25); not mentioned.

7. **Major (rand50 omitted from the hist-vs-random contrast).** rand50 has a ratio of −0.03 (Y −0.009, X 0.32) at registration 0.82: the same log-odds removal as the hist cells, at low registration. This contradicts "random episodes mostly dilute the open association" and weakens §2.4's pointer toward H-support/H-path. "Random episodes have few retries" is unmeasured, while §2.7 says exposure was not counted: internally inconsistent.

8. **Minor (exploratory).** Within ref, the lowest-neutral-level third of retries has ratio 0.76 vs about 1.0 for the rest; E2500's lowest third 0.69. So the log-odds departure at low levels exists outside the goal-free cells too. The hist cells put 47–62% of retries below p=0.01 on the named line, against 5% in ref. Part of the reversal may be tail sensitivity; this does not explain the negative ratios.

9. **Minor.** "thirtyfold (0.13 to 2.12)" is about 16-fold.

10. **Minor (spec/code items).** R_diff is computed but never reported (spec §1.3 asks for it). The T32000 failed-cell row averages all 8 seeds, including its 1 competent one. R mixes resolving the failed-take box with resolving where looks went: twins can differ from the retry in which box was looked in (example: the retry looked in its queried box, the twin did not).

11. **Minor.** The intervals are conditional on the fixed probe set (items not resampled, twins reused across retries): a further reason they are too narrow, beyond the 8 clusters.

12. **Minor (honestly labelled).** The M2 hist5 reading is knife-edge (0.658 vs a bound of 0.665, and the bound is itself uncertain: the drop's interval gives quarters of 0.58–0.74).

**Bottom line.** No blocking computational bug; the numbers are right apart from finding 1. §2.2–2.4 need rewriting before they inform the next freeze: the ratio-1 claims (2, 3), the D1 registration attribution (4), the "half non-additive" framing (5), "goes with registration" (6), the rand50 omission (7), and the M2 mean override must be labelled once 1 is fixed. The defensible summary is narrower. In log-odds, the goal-free cells show a retry shift reduced well below the twins' open excess, not seen at matched registration (E2500). In probability, carry-over plus saturation explains most of the drop. Confidence is high on 1–7 (computed from metrics.json or recomputed from the archive); 8 is exploratory.
