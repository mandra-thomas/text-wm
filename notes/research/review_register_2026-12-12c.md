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

---

# Appended: quick check of the fourth update (W8c and W6e rows), by a second fresh reviewer, verbatim

Review of the fourth update of 2026-12-12 (W8c and W6e entries), uncommitted diff on research/post-course-2026-12

I read only the parts I was asked to check. I compared them against W8c_results.md at research/W8c (7ecd175) and W6e_results.md at research/W6e (f232ee0), and opened W6e_design.md only to confirm the "W6d's section 3 as its brief" statement. I found no major errors. Every number, interval, seed count, commit and test reading I checked matches the source. The findings below are minor: dropped caveats and qualifiers, one interpretation sitting in the confirmatory list, and section pointers or labels that the new entries made stale.

## Findings

1. **Minor. The W6e row 1a summaries drop the forgetting half of the row's wording.**
   - Where: fourth-update item A4 ("teaching the fix on boxes 1 to 3 does not carry over to boxes 4 to 6, even for recognition with no object named"). The same shortening appears in the K-13 bracket ("a retry fix taught on some boxes does not carry over to others"), the PC-80 note, the PC-96 note ("even no-object recognition does not carry over") and the W6e row of the status note ("not even no-object recognition carries over").
   - What the source says: the pre-specified wording of row 1a is "recognition does not carry over between boxes even with no object named (or teaching other boxes does not stop its erosion in the second stage)". Section 8 of the note says the data cannot tell token-by-token learning apart from copies that protect first-stage recognition only on the taught tokens while the second stage erodes it everywhere else. With nothing added, the no-object ratio is 0.93 and 0.95, so recognition is almost entirely erased.
   - Why it matters: PC-107 keeps the parenthesis and lists the caveat, but the five short summaries make "does not carry over" read as a failure of transfer alone. "Does not carry over" is in the note's own licensed text (section 10), so the phrase can stay.
   - Correction: in at least A4 and the status row, add "(or the teaching does not stop second-stage erosion on the other boxes; not separated)".

2. **Minor. An interpretation and an exploratory result are listed under "A. Confirmatory results" (item A4).**
   - Where: A4 says "Because evidence use itself fails to transfer, token-bound suppression and token-bound evidence use are not separated" and "teaching boxes 4 to 6 removes it (+0.005, +0.004)".
   - What the source says: the token-bound framing comes from section 11, which the note labels "Interpretation, not a test". The in-distribution control comes from section 6, labelled exploratory. At LR1 the control reads only "removed in probability": a +0.82-nat log-odds tilt remains, against the twins' +3.53.
   - Correction: mark the first sentence "(the note's interpretation, section 11)". Mark the second "(exploratory; at LR1 removed in probability only, +0.82 nats remain)". PC-107 already states both correctly; the status row should get the LR1 qualifier too.

3. **Minor. O3's failed companion condition and its smaller-than-predicted size are missing from the summaries.**
   - Where: A2 says "O3: the two planners pay about equally (−1.2, "negligible"; seeds disagree in sign)". Section C lists only "W8c's attribution condition failed for O2". The failed-checks list says "O3 negligible".
   - What the source says: the O3 reading in the table ends "...negligible; the two planners' costs also differ without the line". The note adds that "the companion condition fails": without the line, the threshold planner's cost is 3.1 points below the value-of-information planner's (90% interval −3.9 to −2.3). The prediction was −2 to −5, so the result has the predicted direction but is smaller.
   - Correction: add the failed companion condition (−3.1 without the line) to PC-106, to section C and to the failed-checks list. Add "direction as predicted, smaller than predicted (−2 to −5)".

4. **Minor. A third failed prediction of W8c is not recorded as failed.**
   - Where: A3, PC-106 and the failed-checks list ("D+ and D− predictions failed").
   - What the source says: the prediction table also lists "DR under the threshold planner (secondary): about 0 for every arm". The outcome was "not confirmed for the anti-informed arms": rm1 +1.6 and rmh +0.9, both "difference". The register reports rm1's +1.6 but never says this prediction failed, and it does not mention rmh's +0.9.
   - Correction: in PC-106 and the failed-checks list, add "the secondary prediction of about 0 for every arm under the threshold planner also failed for the anti-informed arms (rm1 +1.6, rmh +0.9)".

5. **Minor. "Attributable" appears without its qualifier in the PC-106 title and the K-9 bracket.**
   - Where: the PC-106 title says "attributable to the privileged player's information". The K-9 bracket says "+7.0 (median of seeds +5.8), "attributable"".
   - What the source says (section 9): the cost is "attributable to the information in P's choices (together with the outcome frequencies those choices produce)", because P and PR are matched on actions only. A1, the PC-106 caveats and the PC-106 claim body do carry the qualifier.
   - Correction: add "(with the outcome frequencies P's choices produce)" to the title, or shorten the title to "attributable by W8b's rule". In K-9, write "attributable (matched on actions, not outcomes)". K-9 should also say "11 seeds".

6. **Minor. The O2 attribution sentence says the interval is "outside ±2", but it is not wholly outside.**
   - Where: A2 says "P − PR is already +2.4 points without the line (90% +1.6 to +3.2), outside ±2". PC-106 says the same in substance.
   - What the source says: the note uses the same words, but the frozen rule is "attributable only if the 90% interval lies within ±2". The interval from +1.6 to +3.2 crosses +2: it is not within the margin, but it is not entirely outside it either.
   - Correction: "its 90% interval (+1.6 to +3.2) is not within ±2".

7. **Minor. The range quoted for the bridge regression's within-arm correlations is for one planner only, and it is not labelled exploratory.**
   - Where: PC-106 says "Across the 150 DR models the bridge association is carried by differences between arms, not by within-arm variation (within-arm rank correlations −0.44 to −0.03)".
   - What the source says: −0.44 to −0.03 is the value-of-information planner's range. The threshold planner's is −0.32 to −0.05. Section 6 labels the bridge regression "exploratory, descriptive", and the note concludes that "line cost is not a smooth function of a model's measured probe distortion".
   - Correction: write "(exploratory; within-arm rank correlations −0.44 to −0.03 under the value-of-information planner, −0.32 to −0.05 under the threshold planner)".

8. **Minor. A consequence of the short-horizon caveat for the new planner is dropped.**
   - Where: the PC-106 caveats say "the new planner ran only on a two-step, one-take configuration".
   - What the source says: "With one take it never retries its own failed take, so B2's settled-retry route acts only through failures already in the prefix."
   - Why it matters: this bears on how the 0.06 settled-failing takes per episode under the value-of-information planner should be read.
   - Correction: append the note's sentence.

9. **Minor. Section pointers and headings in the register are now inconsistent.**
   - The intro paragraph now places both the third update ("second section below", correct) and the second update ("08:10 EST, second section below") in the same position. The second update is now the third update section. The first update's "(next section)" was already stale before this change and is more so now.
   - PC-107 sits under the heading "#### Third update of 2026-12-12 (entries PC-92 to PC-106)". That heading's lead text still says "then frozen studies in flight, entered with their status only (PC-105, PC-106)", which is no longer true for PC-106.
   - The label definitions under "Labels and counts" still name "(W8c, DR3)" as the examples of *pending*.
   - Correction: fix the intro pointers. Add a "#### Fourth update of 2026-12-12 (PC-106 rewritten, PC-107)" heading, or bracket the third-update lead text. Add "(W8c moved to confirmatory in the fourth update)" to the pending definition.

10. **Minor (nit). Some reading words are given without explaining them.**
    - Where: PC-107 says "look minus retry +0.047 ("other") and +0.024 ("none")". The status row's "Next" column for W8c says "The note: none run; W8d awaits approval".
    - What the source says: "other" at LR1 means the retry copies on boxes 1 to 3 lower the held-out shift by a detectable amount that stays below the margin (some effect, under 0.05). The frozen readings are "difference; other" and "difference; none". The W8c note has no next-steps section, so "The note: none run" does not match anything in it.
    - Correction: explain "other" in a few words. In the status row, write "None in the note; W8d (PC-103) awaits approval".

## Checked and found correct

- **W8c O1:** +7.0 (+3.6 to +10.3), 90% interval +4.3 to +9.7, Holm p 0.0017, 11 seeds with PR seed 8 excluded, all 11 seeds positive. Seed 12 is an outlier at +21.7, the other ten run +4.3 to +6.7, the median is +5.8, and the prediction was about +5. Gap without the line −0.5 (90% −1.0 to −0.0). All 12 seeds: +6.7 (+3.7 to +9.8). P's own line cost +6.6 (+3.5 to +9.7); PR's −0.1. The seed-12 inflation caveat is present.
- **W8c O2:** +7.2 (+5.0 to +9.4), Holm p 0.00008, positive in every seed. It is not attributable because the gap without the line is +2.4 (90% +1.6 to +3.2). P's own line cost +6.9; PR's −0.4.
- **O3 numbers:** −1.2 (−2.1 to −0.3; 90% −2.0 to −0.5), 11 of 12 seeds negative, reading "negligible".
- **Harm route:** open-take error +1.92 nats with the line against −0.07 without; settled-failing takes predicted 0.25 against 0.03; decisions change in 79% of episodes; the first difference is an earlier take in 65%; episodes opening with a take rise from 9% to 73%. Strict settled-failing takes rise from 0.02 to 0.12, correctly called a mean count per episode, not a share, and the secondary route. "Most of the cost comes from taking an open box before looking" matches the note.
- **Decomposition, recalibration and realised costs:** takes-only shares 1.04 and 1.00; level-only 0.96. Recalibration removes 5.5 (+3.9 to +7.1) of 8.9 points under the threshold planner and −0.2 under the value-of-information planner. Realised line costs +6.2 and +6.9.
- **DR bridge:** D+ +2.0 (+1.7 to +2.3; 29 of 30 seeds positive); D− +0.9 (+0.6 to +1.2; 27 of 30). Both pre-written predictions failed (D+ predicted small, D− about 0). Under the threshold planner rm1 − r0 is +1.6 (+1.1 to +2.1) and rp1 − r0 is +0.1. The threshold planner pays only in the anti-informed direction; the value-of-information planner pays in both, the informed direction more (rp1 − rm1 +1.1 against −1.5). The caveat that the direction findings depend on LR1's base rate is present.
- **W6's models (exploratory, 60 seeds):** open-take error +1.25 nats; 46% predicted success for settled-failing takes; decisions change in 90%; opening takes rise from 4% to 67%. P − PR +0.6 (−0.3 to +1.4), "no difference"; P's own line cost −0.1. Cost against the oracle: P 26.6 with the line and 26.7 without, PR 17.6 and 18.3, of about 45 points. The lesson that line cost is a difference of two regrets, so regret should be reported beside it, is stated as the note's lesson, not as a test.
- **W8c provenance:** freeze tags 24a8909 and 5acfd27 (deviation W8c-D1, job scripts only); jobs 7705319, 7705320 and 7705321; 3.65 GPU-h including the pre-freeze check.
- **W6e checks:** seeds 400 to 459; ten-test primary family under Holm with a ±0.05 margin; freeze a5adf4d; no deviation; 1,020 runs, none excluded; all 60 starting models competent; leakage count 0. No-object ratios 0.839 and 0.831 against a bar of at most 0.25. Registered shares 0.052 and 0.046 against 0.75. In-distribution control ratios 0.029 and 0.016, registered shares 0.917 and 0.966. Nothing-added ratios 0.931 and 0.950.
- **W6e primary values and readings:** held-out shift +0.619 (+0.605 to +0.633) and +0.732 (+0.720 to +0.744), "persists". Nothing added +0.649 and +0.738; look copies +0.666 and +0.756. Look minus retry +0.047 and +0.024. Dissociated share +0.077 and +0.106. Transfer gap +0.614 and +0.729, not attributed to recognition because the twin-shift gap (+0.126 and +0.074) lies outside the margin. Held-out log-odds +3.90 and +4.46 against the twins' +3.92 and +4.59.
- **W6e exploratory values:** control +0.005 and +0.004, with the LR1 log-odds caveat stated in PC-107. Mirror and strata as reported. Non-adjacent two-step stratum +0.368 and +0.498. Registered-items shift +0.200 and +0.346 on about 5% of items, descriptive. Main job about 2 h 48 min.
- **What W6e licenses:** "Despite knowing better" is correctly stated as not licensed; override and partial transfer are "not addressed"; token-bound suppression and token-bound evidence use are correctly stated as not separated. "W6d's section 3 as its brief" is confirmed by W6e_design.md.
- **Count arithmetic:** In "Labels and counts", the course-era column sums to 42, the post-course column to 107 and the total to 149. In "Counts by status (Part 2)", the rows sum to 107. Confirmatory post-course is 17 (15 + PC-106 + PC-107); pending is 1 (PC-105).
- **Consistency between files:** the K-9 and K-13 brackets and the PC-80, PC-91 and PC-96 notes agree with PC-106 and PC-107 on every number they quote. The two status-note rows agree with the register. Section 2 of the status note now lists DR3, W8d, W8e, ES and W2s2 only, as its header says.
