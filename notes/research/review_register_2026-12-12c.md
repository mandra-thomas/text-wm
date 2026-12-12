# Review of the third update of 2026-12-12 (claims register and status note)

**Scope.** I read the uncommitted diff of `notes/research/claims_register_2026-12.md` and `notes/research/status_2026-12-12.md` on `research/post-course-2026-12`, and checked it against these sources:

- the notes for B7Bt, FAM (with `FAM_design.md`), W2s and its follow-up, W6c, W6d, the three X34 notes, DR2, SIcal, XA, ES, W8d, W8e and DR3;
- the W8c run record at 781b1c4 and its deviation log at 5acfd27;
- the README at dc2169e and the correction commit b3ad5ea;
- the shared `ledger.tsv`;
- the file names of the archive manifests;
- every freeze tag the update quotes.

**Not opened.** I did not open any outcome file of W8c, W6e or DR3, nor X34's gate file or sealed readings. I edited nothing.

Overall, the numbers, intervals, commits, tags, job ids and GPU-hours copied from the source notes are accurate. The problems are in the wording of the 7B-against-1B comparison, in the item-level dissociation summary, in one subset-versus-whole statement about W2s, and in the running-study status, which went stale minutes after the snapshot.

## Findings

### 1. Major: the 7B-against-1B comparison claims equality or "at least as large" without a test, and the goal-part intervals are dropped

**Where.**
- Register §B.3 says the 7B models "keep a settled goal effect at least as large in log-odds (higher point estimates; the LR1 interval includes zero)".
- §B.3 continues: "By XA's accounting, the whole 1B-to-7B reduction in probability shift and flips is the part that stronger registration produces by algebra; the goal part is +0.019 (LR1) and +0.006 (LR9)".
- The PC-101 title reads "the 7B models' smaller probability and decision errors on settled retries are, by accounting, what their stronger registration produces".
- The status note's XA row says "1B to 7B: reductions in probability and flips are the algebraic baseline part, the goal effect in nats is not lower".

**What the source says.** `XA_results.md` §2 gives the 7B-minus-1B settled goal effect as +0.79 (−0.40 to +1.99) in LR1 and +0.54 (+0.02 to +1.06) in LR9. Its limits section says "Six to eight paired seeds cannot bound a difference", and its status line says every 7B-against-1B difference is "descriptive". In §3.4 the goal parts are +0.019 (−0.062 to +0.099) and +0.006 (−0.060 to +0.073). The total reductions they belong to are 0.125 and 0.174.

**Why it matters.**
- An LR1 lower bound of −0.40 nats means the data do not exclude a smaller 7B goal effect. "At least as large" and "not lower" are therefore non-inferiority claims that no test supports.
- The goal-part intervals reach about −0.06. That is roughly half of the LR1 reduction and a third of the LR9 reduction. So "the whole reduction is the baseline part" is a point-estimate statement only. XA's own sentence "its goal effect is unchanged" overreaches in the same way, and the register should not carry it forward.

**Correction.**
- Write: "point estimates of the 7B settled goal effect are higher (+0.79, −0.40 to +1.99, LR1; +0.54, +0.02 to +1.06, LR9); no 7B-against-1B bound exists".
- Give the goal-part intervals beside +0.019 and +0.006, with: "the point estimates put almost all of the reduction in the baseline part; the intervals allow up to about half (LR1) or a third (LR9) to be a change in the goal term".
- Retitle PC-101 to match.
- Change the status row to "the goal effect in nats shows no detected reduction (no bound)".

### 2. Major: §B.3 and §D.2 say OLMo-7B and Qwen "register equally strongly"

**Where.** Register §B.3: "OLMo-7B and Qwen register equally strongly yet differ in the settled goal effect by +1.04 nats". The same contrast underlies §D.2.

**What the source says.** `XA_results.md` §2 reports the registration difference as "−0.30 nats (−0.95 to +0.36)", in LR1 only. Its synthesis table words this as "interval includes 0". No equivalence test or margin exists.

**Correction.** Write: "registration does not differ detectably in LR1 (−0.30, −0.95 to +0.36; no equivalence test), yet the settled goal effect differs by +1.04 (+0.51 to +1.57)". Keep the existing confound statement.

### 3. Major: PC-92 asserts "the same log-odds effect", which contradicts the register's own guarantee

**Where.** The PC-92 Claim says: "Because the 7B models register a failed retry far more strongly than the 1B models, the same log-odds effect moves the predicted probability much less".

**Why it conflicts.**
- Correction 18 says "The register never says 'the same size' or 'scale invariant'".
- PC-92's own caveat says close nats estimates "do not establish equal effects".
- `B7Bt_results.md` §12–13 says "Close point estimates are therefore not evidence that the effects are equal".

**Correction.** Write: "a log-odds effect of similar point size (no 7B-against-1B test) moves the predicted probability much less, because…".

### 4. Major: "Item-level dissociation is smaller where registration is stronger" is stated as a finding, on the wrong seed set and without its caveats

**Where.**
- The K-13 status bracket: "Item-level dissociation is smaller where registration is stronger: 0.043 in B7Bt's 7B models and 0.035 in FAM's Qwen models (F4 "difference" against replayed), against 0.237 in B2's 1B models."
- §B.4 makes the same comparison against 0.237.

**What the sources say.**
- `B7Bt_results.md` §12 gives the like-for-like 1B value on the same seeds as 0.176 (0.042 to 0.310). The 0.237 is B2's 12-seed value.
- XA's matched-seed 7B-minus-1B differences for P's own dissociated share are −0.103 (−0.272 to +0.065) in LR1 and −0.162 (−0.350 to +0.025) in LR9. Both intervals include zero. Only the P − PR contrast, worlds averaged, excludes zero, and barely: −0.133 (−0.263 to −0.002).
- XA §3.1: the dissociated share "falls mechanically as registration strengthens". It is algebra, not evidence for any account.
- FAM's F4 "difference" is P against PR within Qwen, not a comparison with OLMo.
- FAM §4: "DK reports 0.237 for OLMo; that figure comes from DK's analysis, not FAM's".

**Why it matters.** Placing F4's confirmatory word next to a cross-study comparison invites a reader to take the comparison as tested.

**Correction.** Write: "Descriptively (no test), the dissociated share is 0.043 at 7B against 0.176 for 1B on the same seeds (0.237 over B2's 12 seeds) and 0.035 in Qwen. On matched seeds the P-only differences have intervals including zero. A lower share is what stronger registration produces by algebra (XA §3.1)." Keep F4 described only as Qwen P − PR.

### 5. Major: the W2s result is generalised from a subset to "W2's no-task-line part"

**Where.**
- K-8 bracket: "about half of W2's no-task-line part on take failures, in nats, depends on a take–listing contingency".
- §D.7: "about half of it on take failures (in nats) depends on the take–listing contingency".
- The PC-77 note and the status-change row for K-8 carry the same wording.

**What the source says.** `W2s_results.md` §2–3 measures the primary ratio on "the 414 take failures decided by the agent's position". It reports separately: "Over all 1,500 failures the absent arm keeps 0.89 (0.75 to 1.03)". W2's no-task-line part (0.31 of the natural arm) was measured over all failures. PC-94 quotes the 0.89, but the summaries drop it.

**Correction.** Write: "on the 414 take failures decided by position, about half (r 0.49, 0.32 to 0.66, 'reduced by at least a third, size not determined'); over all 1,500 failures the arm keeps 0.89 (0.75 to 1.03)". Apply this in K-8, §D.7, the PC-77 note and the K-8 status-change row.

### 6. Major: the running-study status was already stale when written

**Where.**
- PC-106: "No W8c results note exists on origin".
- PC-97, §C.5, §D.5 and §D.3 call W6e and W8c "running".
- Status §2 has W8c "no results note on origin" and W6e "state not checked".
- Status §5: "There is no archive folder yet for W8c, W6e or DR3 (running)".

**What I found.** I read only commit times and file names.
- `origin/research/W8c` now has a results commit (7ecd175) dated 17:37:35 EST.
- `research/W6e` has a results commit (f232ee0) dated 17:36:11 EST.
- The archive holds `MANIFEST_W8c_2026-12-12_1734.sha256` and `MANIFEST_W6_2026-12-12_1736.sha256`; the second lists W6e files.
- W6e's run record (6837e37) expected about 2 hours of runtime from 11:12 EST.

The update's stated fetch time is about 17:35, so these statements may have held at the snapshot. Committed as they stand, they would be false.

**Correction.** Either re-fetch and enter both results with the same care as PC-92 to PC-101, which needs a separate read I did not do, or add a dated line: "results commits for W8c (17:37) and W6e (17:36) and archive manifests (17:34, 17:36) appeared after this snapshot and are not entered here". Remove "no results note exists on origin" and "no archive folder yet".

### 7. Minor: "nats only" and "nats and standardized" are used inconsistently, and "only" can be misread

**Where.**
- §A.1: "replicates on the log-odds (nats) and standardized scales only".
- The K-14 bracket, the status §1 B7Bt row and status §4: "replicates in nats only".

**What the source says.** `B7Bt_results.md` §12: "On the nats and d_z scales the result reproduces". The exploratory probability-scale P − PR difference is present but small: +0.067 (+0.051 to +0.084).

**Correction.** Use one wording everywhere: "reproduces on the nats and standardized scales; on the probability scale it is present but much smaller (exploratory), and decisions move on 3% and 6% of retry probes".

### 8. Minor: FAM's cross-family family is placed under "Confirmatory", and two caveats are missing

**Where.**
- §A.2 lists X1 to X3 under "A. Confirmatory results" as "the pre-specified comparison with OLMo-2-1B".
- K-14, correction 19 and the PC-93 title say "the same within the margin" without giving the margin.

**What the sources say.**
- `FAM_design.md` §7 calls X1 to X3 a "secondary family, pre-specified", with a margin of ±0.5 nats. That is twice the ±0.25 settled margin.
- The same section says "Nats are not strictly comparable across backbones whose overall confidence differs". PC-93's caveats omit this; they mention only the learning-rate confound.

**Correction.**
- Label X1 to X3 "pre-specified secondary family (Holm over three)".
- Write "the same within ±0.5 nats (X3, 90% interval −0.25 to +0.08 inside the margin)". The X3 numbers I can check are the 95% interval −0.25 to +0.08; the register should quote whichever interval the reading used.
- Add the design's cross-backbone comparability caveat to PC-93 and §A.2.

### 9. Minor: correction 20 says "every place" carries the PRm caveat, but two places do not

**Where.**
- §A.2: "the exposure-matched control keeps 0.83".
- Status §1 FAM row: "PRm keeps 0.83".

Neither says the control excludes retry exposure only. Both studies' notes say "attributed … in B2's limited sense".

Two further details are also missing:
- B7Bt's control rests on 4 seeds, the frozen minimum.
- FAM's P − PRm interval, +0.24 to +1.21, is wide.

**Correction.** Add "(excludes retry exposure only)" in both places. Mention the 4-seed minimum wherever 0.97 is quoted outside PC-92.

### 10. Minor: the "+2.30 against +2.31" comparison uses an unpaired seed set

**Where.** PC-92 caveat: "close nats estimates (+2.30 against +2.31) do not establish equal effects".

**Why it matters.** The +2.31 is B2's 12-seed headline. On the same seeds 3 to 8, the like-for-like 1B value is +1.89 (+1.21 to +2.58), and XA's paired difference is +0.41 (−0.27 to +1.09). The 12-seed comparison makes the two sizes look more similar than the paired data do.

**Correction.** Quote the like-for-like +1.89 and XA's paired +0.41 (−0.27 to +1.09) beside the headline.

### 11. Minor: the 7B-against-1B description drops the settlement types where 7B and 1B differ in nats

**Where.** PC-92's descriptive comparison and §A.1.

**What the source says.** `B7Bt_results.md` §12:
- On elsewhere probes, B2 at 1B read "difference" for P − PR (+0.95) and P − S (+1.14). At 7B they read "no difference" (−0.04) and "not determined" (+0.12).
- Locked differences are +1.84 at 7B against +2.80 at 1B; carried are −0.68 against −4.40.
- The like-for-like 1B joint reading on the same seeds was "not shown against PR, not called spread".

**Correction.** Add one sentence to PC-92's descriptive comparison listing these. "Replicates in nats" applies to retries only.

### 12. Minor: the range of XA slopes is misquoted, and "within every pretrained backbone" is too broad

**Where.** K-13 third-update paragraph: "Within every pretrained backbone the gap … grows with an item's registration (leave-one-seed-out slopes +0.20 to +0.51)".

**What the source says.** `XA_results.md` §3.5 gives OLMo-1B +0.20 (−0.14 to +0.54) and +0.19, OLMo-7B +0.37 and +0.15, and Qwen +0.48 and +0.51. The range is therefore +0.15 to +0.51, and the OLMo-1B LR1 interval includes zero.

**Correction.** Write "+0.15 to +0.51; the OLMo-1B LR1 interval includes zero". Apply the same qualifier to the K-13 status-change row ("in every pretrained backbone").

### 13. Minor: "error on open histories … not reduced" reads a null result as an absence

**Where.**
- §B.3: "is not reduced in either the larger or the other backbone".
- §D.9: "not reduced by size or family".
- The PC-101 title: "the error on open histories is not reduced".

**What the source says.** XA §6 gives matched-seed open-probe KL, 7B minus 1B, of −0.025 and −0.009, with intervals including zero. Those figures cover all lines, not the aligned line alone. For Qwen, XA gives only descriptive ranges and no matched comparison.

**Correction.** Write "no reduction detected (7B minus 1B open-probe KL −0.025 and −0.009, intervals include zero; Qwen descriptive only)".

### 14. Minor: DR2 is counted as a confirmatory entry, unlike earlier studies that stopped at a gate

**Where.**
- The counts row "confirmatory, post-course … 99 (DR2, platform verdict 'calibration failed (stage A)')".
- The Part 1 text "DR2 … and SIcal …, whose verdicts concern the training platform".

**What the sources say.**
- `DR2_results.md`: "no confirmatory test of DR2 carries a reading". Its gate outcome is a pre-test gate. Unlike SIcal's note, the DR2 note never calls it a confirmatory verdict.
- Earlier, the register counted SI2, which also stopped at its gate, as a "descriptive pilot", and SI2c as "post hoc".

**Correction.** Either count PC-99 with the gate stops (for example "confirmatory design, stopped at gate, no reading") or footnote the 15 with "of which DR2 has no reading". Do not call DR2's gate outcome a "platform verdict" in the same sense as SIcal's.

### 15. Minor: parts of the W2s follow-up are compressed out

**Where.**
- §B.1: "so 'about half' holds in nats only".
- §B.2: "lower decisiveness does not explain the loss".

**What the source says.**
- `W2s_followup.md` §4: "about half" holds on the log-odds scales, meaning nats 0.49, gap-normalized 0.64 and share positive 0.73. The bounded decision scales are near their floor on these items (probability shift about 0.01).
- §5 adds that decisiveness "accounts at most for the gap between 0.49 (nats) and 0.64 (gap-normalized)".

**Correction.** Add the gap-normalized 0.64 and the floor caveat to §B.1, and the "accounts at most for 0.49 to 0.64" qualifier to §B.2.

### 16. Minor: PC-94's "none of it" is stronger than its reading word

**Where.** PC-94 Claim: "removes … none of it on non-take failures".

**What the source says.** The pre-specified exploratory reading is "kept", with r 1.18 (0.76 to 1.88). An interval reaching 0.76 allows up to about a quarter to have been removed.

**Correction.** Write "'kept' (1.18, 0.76 to 1.88)".

### 17. Nit: C.3's "withdraws" should be "qualifies"

**Where.** §C.3: "A post hoc correction … withdraws W6c's statement that the shortest retries 'were never taught'."

**What the source says.** `W6c_results.md` §6: the statement "holds only for the second training stage".

**Correction.** Write "qualifies: true only of the second training stage".

### 18. Nit: contradiction 12's resolution does not mention the second file it named

**Where.** The resolution note on contradiction 12.

**What I found.** Contradiction 12 named `families_waveb_results.md` on `main` as well as `cross_model_summary.md`. The resolution covers only the latter. A `git grep` of `origin/main` finds no "14 of 14" sentence in `families_waveb_results.md`. Its B1 heading ("for every model that passes the competence gate") covers the six wave-B models only.

**Correction.** Say so explicitly in the resolution note.

### 19. Nit: contradiction 29 ("Rounding") hides an omitted 0.03 GPU-h

**What the ledger shows.** The FAM rows are `actual` 4.04 and `cap` 4.07, the cap noted "cap set to actual". The cap equals 4.04 plus the 0.03 engineering probe, so the probe appears in the cap but in no `actual` row. The 57.89 and about 165.8 GPU-h totals therefore omit about 0.03 GPU-h. The 4.05 against 4.04 difference itself is rounding.

**Correction.** Say both parts.

## Checked and found correct

**Counts tables.**
- Part 2: 91 + 15 = 106. The rows are 0, 0, 15, 43, 26, 3, 1, 2, 6 and 10, which sum to 106.
- Overall: course-era column 42, post-course 106, total 148.
- Each status row's increment matches the entries listed in it.

**Ledger arithmetic.**
- 35.03 recorded by 08:09.
- 22.86 recorded after, made up of W2s 3.65, FAM 4.04, X34 0.47, B7Bt 6.99, DR2 1.82, SIcal 2.24 and W8c 3.65.
- Total 57.89, plus 107.9 gives about 165.8.
- Every per-study line in status §3 matches `ledger.tsv`, as do DR3's 0.075 smoke, 0.08 left from it and 2.67 reserved, W8c's 3.65 "complete", and X34's 28 minutes.

**Tags and commits.** Every freeze tag resolves to the quoted commit: B7Bt 15f0a37 and b270e21, FAM 86d6144, W2s 2d12fbe and b51334f, W6c 7cbbe73, X34 6f02040, DR2 138f6b6, SIcal af07d31, W8c 24a8909 and r1 5acfd27, W8d 9c6fb54, DR3 409d7e8, W6e a5adf4d. The source-note commits in the sources table match each file's last commit.

**B7Bt numbers.** All primary and secondary estimates, intervals, d_z values and Holm readings match. So do the calibration choice of 1e-4 (3e-4 best, 3e-5 outside 1%), the 44 runs and largest loss 0.091, the registration figures, the PRm 0.97 on four seeds, the probability and decision figures, dissociation 0.043, the flags (6 of 6 P runs, 1 PR run) and 6.99 GPU-h.

**FAM numbers.** F1 to F4, X1 to X3 with their ratios, registration, PRm 0.83, the calibration table, the 84 and 1,795 items, the untrained offset of +0.4 and the learning-rate and outcome-informed-rule caveats all match.

**W2s and its follow-up.** The primary ratio, the nine-seed tables, the scale ratios, the mention and goal-minus-mention values, the decisiveness checks (0.53, eight of nine seeds) and the job and commit ids all match.

**W6c and W6d.** The check values, the primary family, the subsets, the length split, the section 6 correction and the W6d reasons and cost match.

**X34.** The partition sizes (439 to 395 pairs, 176 to 154), the superseded file, the jobs, the gate criteria and the sealing all match, and "passed" is correctly attributed to the README.

**DR2.** The per-seed values, the verdict, seed 203, the DR comparison, the binomial intervals and the absence of adapters all match.

**SIcal.** The per-seed AUCs and KL ratios, the 0.349 bound, E1, E2, E4 and E6, and the −0.29 correlation all match.

**XA (other than findings 1, 2, 12 and 13).** The registration differences, the decompositions, the twin-against-settled table, the B-flag figures (including 4 of 24) and the DR slope of 0.40 match.

**ES, W8d, W8e and DR3.** Status, costs, power figures and caveats match their notes.

**W8c.** The deviation D1 description and the "not in W8c" list match.

**Contradictions 24 to 28.** Each matches its sources. README dc2169e's 162.1 GPU-h and its wording are quoted correctly.

**Content checks.**
- No venue, plan or travel narrative appears in either diff.
- No outcome of W8c, W6e or DR3 is entered.
- "Boundary condition, not generality" is applied to B7Bt and FAM.
- The status note's ten new rows match the ten studies named in its header.
