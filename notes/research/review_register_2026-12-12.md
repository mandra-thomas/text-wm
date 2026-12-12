# Review of the 2026-12-12 claims-register update and status note

## (a) What I checked

I ran `git fetch origin` (read-only) and read every source note you listed in full from its `origin/research/*` branch. Against those notes I checked line by line:

- every changed part of `notes/research/claims_register_2026-12.md` (the working-tree diff: the new "Update of 2026-12-12" and "Corrections log", the bracketed status notes and update paragraphs in K-1 and K-3 to K-12, the new K-13 and K-14, "Labels and counts", the notes on PC-13, 39, 45, 46, 47, 48 to 54, 59, 60 and 61, the new PC-62 to PC-84, the Part 2 counts table, contradictions 15 to 20, and the additions to "Could not verify");
- all of `notes/research/status_2026-12-12.md`.

I also did four mechanical checks:

- **Commit hashes.** For each cited results note I ran `git log -1 --format=%h origin/research/<branch> -- <path>`. All 27 cited hashes match.
- **Freeze tags.** I resolved every cited tag with `git rev-parse --short <tag>^{commit}`. All 21 resolve to the cited commits.
- **Ledger.** I read `ledger.py status` and `ledger.tsv`. The 31.42 GPU-h actual total, the 139.3 post-course total, the 73.7 / 181.6 / 13.4 status line, the 41.9 headroom sum, and every per-study actual agree with the ledger as it stood at 04:31.
- **Archive and branches.** I listed the archive folders and manifests, and inspected the branches and worktrees of the follow-up studies.

Almost every quoted number, interval, scale and verdict word matches its source exactly. The discrepancies fall into three groups:

- one labelling error that repeats in many places: W3 is called confirmatory, but its own design note does not say so;
- one framing problem in K-13 and corrections-log item 1 (W3's OLMo residual is left out);
- a "running or queued" section, plus several archive and ledger statements, that were already out of date when the files were saved. The files were written at 04:45–04:46; the ledger, the branches and the tags changed between 04:33 and 04:54.

Arithmetic I re-checked and found correct:

- the Part 2 counts: 84 entries = 10 + 42 + 17 + 2 + 1 + 0 + 2 + 10;
- the totals table: 126 entries;
- the headroom sum: 12 + 7 + 6 + 5 + 5 + 2.5 + 2 + 1 + 0.75 + 0.6 = 41.85.

## (b) Findings

1. **W3 is labelled "confirmatory", but neither its design note nor its results note says so. Severity: error.**
   - **Where it appears in the claims register.**
     - The Sources table: "W3 … | confirmatory (three readings per claim model) | PC-63".
     - The "On the word confirmatory" paragraph: "the design notes of X2N, B2, W2, W3, W6, F1, F2, F3, T and FM fix a primary family before any score and call it confirmatory".
     - PC-63's status: "Confirmatory primary family (three readings per claim model, 99.17% simultaneous intervals …)".
     - K-7's status note: "W3 (confirmatory) reads …".
     - "Labels and counts": "confirmatory (post-course) … (X2N, B2, W2, W3, W6, F1, F2, F3, T, FM)".
     - The Part 2 counts row: "PC-62 (X2N), 63 (W3), … | 10".
     - The bracketed update: "Ten post-course studies now have confirmatory readings …; W3 'stating the deciding value removes the goal effect' …".
   - **Where it appears in the status note.**
     - The W3 row: "**Finished; confirmatory.**"
     - Section 4: "Ten post-course studies are now confirmatory by their own design notes (X2N, B2, W2, W3, …)".
     - This also contradicts the status note's own definition of confirmatory: "the study's own design note … calls it confirmatory".
   - **What the source says.**
     - `W3_oracle_info_design.md` (research/W3-oracle-info, tag 33233bc), line 4: "Exploratory study with a small pre-specified primary family". The word "confirmatory" does not occur anywhere in that design note.
     - `W3_results.md` @ 11eb7db: "The three readings per claim model are the pre-specified primary family (99.17% simultaneous intervals); everything else here is exploratory".
     - The other nine studies' design notes do say confirmatory (I checked X2N, B2, W2, W6 §6.1, F1, F2, F3, T and FM).
   - **Consequence.** The count should be 9, not 10. PC-63 belongs with the frozen-exploratory entries that have a pre-specified family, as B's primary family does, and the frozen-exploratory count becomes 43.

2. **K-13 and corrections-log item 1 leave out W3's OLMo residual. Severity: misleading.**
   - **Register text (K-13).** "In the pretrained language models tested, no study showed, by a pre-specified reading, a model that registers the deciding fact and is still moved by the task line on the same items."
   - **Register text (corrections log 1).** "The sentence 'the model knew the action would fail and the task line overrode it' is established in no language-model setting tested".
   - **What the source says.** `W3_results.md` @ 11eb7db, §2–§3: for OLMo-2, once the deciding conditions are stated, the location answer is right on "100%" of failures and OLMo becomes competent ("AUC 1.00, 3% of failures answered 'Yes'"). Yet the pre-specified primary reading is "**a residual effect remains; its share depends on the scale**", with a probability shift of "0.027 (0.019 to 0.035): **present**". §5 adds: "For OLMo-2 it points to a residual bias: the deciding facts make it competent but leave a log-odds effect (probability shift 0.027) that rarely changes a decision."
   - **Caveats that should go with it.** The fact was handed to the model rather than inferred from the history. The effect is tiny and rarely changes a decision. Because of finding 1, the reading is "pre-specified", not "confirmatory".
   - **Suggested fix.** K-13 lists W3 only for Qwen. It should state this OLMo case with those caveats rather than claim that no pre-specified reading exists.

3. **The status table gives the wrong "next step" for W8. Severity: misleading.**
   - **Status text.** The W8 row's column "Next step stated in the note" reads "W8b (section 2)". The column header promises "only what the study's note or its frozen rules say".
   - **What the source says.** `W8_results.md` @ 57a60e6, §5: "The next justified step is step 4: a house pilot with at least two language models, 1,000 episodes each, with prompts stating the world's rules." The note does not mention W8b; W8b was designed afterwards (8691dd5).

4. **The "Running or queued" section (status §2), corrections-log item 5, PC-81's caveat and the "Could not verify" bullets were out of date before the files were saved. Severity: misleading.** The files' modification times are 04:45 (register) and 04:46 (status). Each item below gives the document's wording, then what origin and the ledger show at 04:48–04:54.
   - **W6b.**
     - Document: "on research/W6-scratch at 7fb549d, commit message 'for review; not frozen' … No freeze tag; no job recorded".
     - Now: `W6b_design.md`'s last commit on origin is 9210f9a (04:47), after four review commits starting at f164b7a (04:38). Tag `research-W6b-design-frozen-2026-12-12` points to 9210f9a (tagged 04:49). Origin's tip f6f71a5 (04:50) reads "W6b: run record (submitted 7702441, continuation 7702442)".
   - **W8b.**
     - Document: "at 8691dd5, 'not yet reviewed' … no freeze tag … no reservation". Corrections log 5 says the same ("'not yet reviewed' (8691dd5) … no freeze tag"), as do PC-81's caveat ("design and code on origin at 8691dd5, 'not yet reviewed', no freeze tag") and the "Could not verify" bullet ("records no W8b reservation or use").
     - Now: `W8b_design.md` was last touched by 67946a8 (04:46, "response to the pre-freeze review"). Its §6 says "One independent review before the freeze … all adopted". Tag `research-W8b-design-frozen-2026-12-12` points to 67946a8 (04:48). The ledger has "04:48:40 reserve W8 0.580 … W8b closed loop". Origin's tip 7e0620b (04:49) reads "W8b: run record (7702430 to 7702432)".
     - Consequence: status §3's W8 headroom of 0.6 is now about 0.02.
   - **SI2c.**
     - Document: "No: local branch only, at SI2's tip; … No design committed".
     - Now: origin/research/SI2c has ad9bda9 (04:34, "owner-approved option C … design draft for review") and ed3a44e (04:45).
   - **B7Bt.**
     - Document: "No: local branch only, at B2's tip, no commit of its own | Nothing committed or submitted | 12.0 / 0 / 0".
     - Now: origin/research/B7Bt has 5bcb4ec (04:33), 759463b and 15f0a37. Tag `research-B7Bt-calib-frozen-2026-12-12` points to 15f0a37 (tagged 04:41). The ledger has "04:42:50 reserve B7Bt 1.250 … stage A", so B7Bt now stands at 12.0 cap / 1.25 reserved / 0 actual. The local branch is further ahead (abee388).
   - **W2s.**
     - Document: "No branch found, local or on origin | Nothing committed or submitted".
     - Now: W2s lives on research/W2-format-acq. Commit 50cf474 (04:41, "W2s (post hoc) …") preceded the file write. 2d12fbe (04:53) and tag `research-W2s-design-frozen-2026-12-12` are now on origin.
   - **DR, FAM, DK.**
     - Document: "No branch found | Nothing committed or submitted | 6.0, 7.0, 2.0 / 0 / 0".
     - Now:
       - DK: origin/research/DK-dissociation has 60dfc60 (04:41).
       - DR: origin/research/DR-dose has 0ad3b10 (04:47).
       - FAM: there is a local research/FAM-family at faaf076 (04:42). The ledger shows "04:42:59 reserve FAM 0.250" and "04:46:28 release FAM 0.220 7702377 engineering probe …", so a FAM GPU job ran and 0.03 stays reserved.
   - **W8LM.**
     - Document: "local branch only, at W8's tip, no commit of its own".
     - Now: the local branch has 1aa6cc6 (04:48) and 5c6a1a9 (04:52).
   - **Ledger snapshot.**
     - Document: "last entry 2026-12-12 04:31 EST".
     - Now: there are entries at 04:42:50, 04:42:59, 04:46:28 and 04:48:40.
   - **Suggested fix.** Either re-snapshot, or state explicitly that the section is as of 04:31 and has since been overtaken.

5. **The archive statements in status §5 are out of date. Severity: minor.**
   - **"No folder was found for W2 …".** `research_2026-12/W2/` now exists, together with `MANIFEST_W2_2026-12-12_0445.sha256`, both written at 04:45–04:46, the same minute as the status file.
   - **"B (… 102 adapter files listed as on ICE only)".** All 102 files listed in `research_2026-12/ADAPTERS_B_remaining_2026-12-10.sha256` (written 2026-12-10 12:32) are present under `B/runs/`. I checked presence only, not hashes.
   - **"Whether F3b's outputs … and B's 7B analysis are in the F3 and B folders was not checked."** I checked: neither is present. There is no f3b directory under `F3/` and no `*7b*` file under `B/`.

6. **The 7B expansion's GPU-hours omit a second failed attempt. Severity: minor (misleading).**
   - **Register text (PC-74).** "ledger `actual` 2.75 GPU-h (the failed H100 attempt 7684028, 0.12, is counted in the ledger's pre-ledger total)".
   - **Status text.** "2.75 (ledger; plus 0.12 for the failed first attempt, counted before the ledger)".
   - **What the sources say.** There were two failed H100 attempts. `B_runs.md` @ b93babe: "Job 7684028 (seed 0) … FAILED after 7 min 28 s (0.12 GPU-h)" and "job 7684029 … FAILED with the same out-of-memory error (5 min, 0.08 GPU-h)". The ledger's 2.75 is itself 0.08 (7684029, "failed OOM on H100") plus 2.67 for the two H200 runs. So 2.75 already contains one failed attempt.

7. **The pre-ledger GPU breakdown cites the wrong section and the note's X2N figure. Severity: minor.**
   - **Status text.** "107.9, which by `program_reconciliation_2026-12-11.md` §2 covers all post-course use before then, including A2 (17.4 …), X2N (about 1.6), the B grid (7.2) and the failed first 7B attempt (0.12)".
   - **What the source says.** §2 of the reconciliation gives only the 107.9 total and the 0.12. The per-study breakdown is in §8 (sacct), and there X2N is **1.87** GPU-h ("X2N | 13 | completed 11, failed 2 | 1.87"), not 1.6. A2 is 17.36 and B is 7.21.
   - **Further gap.** The status table's X2N row gives "about 1.6 (note; before the ledger)" and does not show the reconciliation's differing sacct figure beside it, although the note's own rule says differing figures are shown side by side. Contradiction 20 also omits it.

8. **K-11 calls the position effect a null when FM's own table says "not determined". Severity: minor (misleading).**
   - **Register text (K-11 update).** "FM (PC-69), where chrome and the task line's position raise Qwen's raw scales but not its standardized effect beyond the margin".
   - **What the source says.** `FM_results.md` @ 7c0d9a6, §3 table: "C, task line last | −0.11 (−0.27 to +0.04), not determined". That interval crosses the ±0.15 margin. The register's wording copies FM's own §4 caveat ("chrome and position move Qwen's raw scales but not its standardized effect beyond the margin"), which conflicts with the note's own table.
   - **Suggested fix.** For position, quote "not determined", not a within-margin null.

9. **K-14's claim sentence extends the B2 attribution to both comparators. Severity: minor (misleading).**
   - **Register text (K-14).** "the dependence carries over against both comparators and is not explained by how many failed retries each arm saw".
   - **What the source says.** `B2_results.md` @ 0c51768: the exposure-matched control applies to P − PR only, and "**P − S (tests 4 to 6) is never attributed**". K-14's own caveat says this, but the claim sentence reads as if both comparators were attributed.
   - **Same issue in the status note.** "'attributed' in the limited sense that retry exposure does not explain it" (B2 row), and section 4's "does not explain the retry difference". Both should say "P − PR".

10. **Contradiction 19 attributes the "about 30 times" wording to the design note. Severity: minor.**
    - **Register text.** "W8's design note (§5.3) and first report said the replayed arm saw 'about 30 times' as many …".
    - **What the source says.** `W8_runs.md` @ 57a60e6, correction: "The frozen design note (section 5.3) quotes 2 failed retries of the named object in P against 65 in PR, from a reviewer's count of 4,000 episodes; the review and W8's first report turned that into 'about 30 times'."
    - **Correct reading.** The design note gave the counts; the ratio wording came from the review and the first report.

11. **PC-68's OLMo-2-1B AUC range understates the maximum. Severity: minor.**
    - **Register text.** "OLMo-2-1B 0.453/0.471 to 0.624/0.543".
    - **What the source says.** `T_stages_results.md` @ f43c345: base 0.453/0.471, SFT **0.654**/0.525, DPO 0.608/0.519, final 0.624/0.543. Written as a "to" range it hides the highest value (SFT 0.654).

12. **K-7's status note shortens OLMo's fixed-table reading. Severity: minor.**
    - **Register text.** "for OLMo-2, 'a residual effect remains'".
    - **What the source says.** `W3_results.md` §2: "**a residual effect remains; its share depends on the scale**". PC-63 quotes it in full.

13. **Non-independence is flagged only in the section preamble for several entries. Severity: minor.**
    - **Which entries.** The preamble to PC-62 to PC-84 and status §4 flag shared environments correctly. But the Caveats of PC-64 (F1, X2's engine, prompt and models), PC-68 (T, X2's 331 pairs), PC-79 (W5, uses 27 of B's trained models) and PC-81 (W8, uses B's 15 models) do not say so.
    - **Contrast.** PC-63, 65, 66, 67, 75 and 80 do say it.
    - **Why it matters.** A reader of a single entry misses the link.

14. **The status note attributes the ICE-access date to the options note. Severity: minor.**
    - **Status text.** "The cluster rules quoted in `SI2_options_2026-12-12.md`: the latest submission is 2026-12-15 12:00 EST, and jobs not started by 2026-12-16 12:00 are cancelled. Outputs must be copied off ICE and verified before access ends on 2026-12-17."
    - **What the source says.** The first sentence matches the options note ("The latest submission is 15 December 12:00 EST, and jobs not started by 16 December 12:00 are cancelled"). The 2026-12-17 access-end sentence is not in that note.
    - **Suggested fix.** Cite where the 17 December date comes from, or detach the sentence from the citation.

15. **PC-74 is counted under a label other than the one it is given. Severity: minor.**
    - **Register text.** The Sources table and PC-74's status say "descriptive". The Part 2 counts table puts PC-74 in the "frozen exploratory" row ("74 (B 7B, descriptive)").
    - **What the source says.** `B_runs.md` @ b93babe: "D-B1 makes the expansion descriptive".
    - **Note.** The count total is unaffected. The row assignment is inconsistent with the label (as is PC-82's: SYN is an "exploratory pilot" counted as frozen exploratory, while SI2's stopped pilot is counted as "descriptive pilot").

16. **PC-76 quotes the pre-registration, not the results note. Severity: minor.**
    - **Register text.** PC-76's status: "'nothing below is called confirmatory'".
    - **What the source says.** The phrase is not in `theory_validation_results.md` @ 792677c. It is line 21 of `theory_validation_prereg.md` ("Nothing below is called confirmatory."). The attribution should say so.

**Verified with no discrepancy** (listed so that the absence of a finding is informative):

- **TextWorld mechanism and format studies.** Every number, interval and verdict word in PC-62 (X2N), PC-63 (W3, apart from findings 1, 2 and 12), PC-64 (F1), PC-65 (F2), PC-66 (F3), PC-67 (F3b), PC-68 (T, apart from finding 11) and PC-69 (FM).
- **Training origin.** PC-70 (A2), PC-71 to PC-73 (B and its addendum), PC-75 (B2), PC-76 (W7, apart from finding 16) and PC-77 to PC-78 (W2).
- **House world and remaining entries.** PC-79 (W5), PC-80 (W6), PC-81 (W8, apart from finding 4), PC-82 (SYN), PC-83 (SI2) and PC-84 (W9).
- **Core-claim updates and register sections.** The K-1, K-3 to K-12 update paragraphs and status notes (apart from findings 2, 8, 9 and 12), the PC-46 and PC-59 to PC-61 notes, contradictions 15 to 18 and 20 (20's rounding pairs match the notes and the ledger), and the status changes table.
- **Status table.** Every row's numbers, labels, tags and hashes (apart from findings 1, 3, 4, 6 and 7).
- **Formatting rules.** The only LaTeX is K-13's display equation, which sits in a paragraph. No equations appear in bullets or table cells. No venue plans, paper narratives or goals appear.

## (c) What I could not verify, and why

- **Metrics files and automatic reports.** I did not open the metrics files or automatic reports committed beside the notes (for example `W3_metrics.json`, `f1_metrics.json`, `B2_report.md`), and I opened nothing on ICE. Every number was checked against the results notes only, as both documents say they were sourced.
- **Cluster state.** I did not query the cluster, so I cannot confirm whether the W8b jobs (7702430 to 7702432), the W6b jobs (7702441 and 7702442), B7Bt stage A or the X34 readout job 7688526 ran or are pending. The X34 readout depended on job 7688524 ending "either way", so it may have run even though the smoke was cancelled. The W8b and W6b evidence is commit messages and the ledger only.
- **Archive integrity.** I did not re-verify archive hashes. For the 102 B adapters I checked presence only.
- **Ledger actuals.** I did not compare the ledger's actual figures against sacct; the ledger was taken as recorded.
- **Moving state.** The follow-up studies' branches, tags and ledger were changing while I reviewed (the last change I saw was at 04:54). Anything in finding 4 may have moved again since.
- **Owner approvals.** I could not check whether the owner has approved anything outside the ledger notes, for example SI2c's commit message, which says "owner-approved option C" while the options note is marked "NOT APPROVED".
