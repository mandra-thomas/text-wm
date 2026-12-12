## (a) What I checked

I ran `git fetch origin` and read the working-tree diff of both documents. I checked every number, interval, label, verdict word, commit hash, tag, job ID and GPU-hour figure in the new and changed text against these sources:

- **Results notes on origin:** `W8b_results.md` plus `W8b_analysis/W8b_report.md`; `W8LM_results.md`, `W8LMb_results.md`, `W8LM_runs.md`; `DR_results.md`; `SI2c_results.md`; `DK_results.md`; `W6b_results.md`, `W6b_report.md`, `W6b_runs.md`.
- **Design notes, for their labels:** W8b, W8LM, W8LMb, DR, SI2c, DK plan, W6b, FAM, and W6c at c1dd8cf.
- **Run records:** B7Bt, FAM and W2s.
- **README at 02ad4e4** (the 08:10 section) and `program_reconciliation_2026-12-11.md` §2 and §8.
- **GPU ledger:** `ledger.py status` and `ledger.tsv`. The tsv was last modified at 07:07 and nothing was added after 08:09, so the current state is the 08:09 state.
- **Archive:** the folder listing of `research_2026-12/`, and the manifests for W8, W8LM and W6.

**Commits and tags.** Every cited results-note commit is the last commit touching that file on its origin branch: 89ee91c, a51fd4d, 50c33bb, 0fa8294, 1fe47e5, 1e8e78e, da7dd9d. Every cited tag resolves to the cited commit: 67946a8, 62a8381, af03940, 3958202, 9287e18, b8077eb, f0271ba, 9210f9a, 15f0a37, b270e21, 2d12fbe. The FAM tag resolves to 86d6144 (no hash is cited for it).

**Numbers that matched the sources exactly** (not repeated in the findings):

- **PC-85 to PC-91:** every number and interval.
- **K-9, K-10, K-13 and K-14 texts:** all match, except the items in findings 4 to 6.
- **Status table rows:** all seven.
- **GPU sums and totals:**
  - The ledger's `actual` rows sum to 35.03.
  - Adding the 107.9 used before the ledger gives 142.9.
  - The ledger status line gives 63.5 allocated, 171.4 if every cap is spent, and 23.6 unallocated.
  - Split totals check out: SI2 0.80 + 1.78 = 2.58; W8 0.21 + 0.27 = 0.48; W8LM 0.34 + 0.03 = 0.37.
  - Ledger figures: DR 1.19, W8b 0.27.
  - Caps and reservations: B7Bt 12.0 / 11.92, FAM 7.0 / 6.95, W2 11.4 / 11.12 / 6.37.
- **Counts:** 133 = 42 + 91. The Part 2 column sums to 91 and the Part 1 column to 42.
- **Job IDs:** 7702432, 7702376/507/508, 7702828/829/830, 7702518 and 7702573.
- **Contradiction 22's quotes:** both verified in `W6b_report.md` and `W6b_results.md` at da7dd9d.

## (b) Findings

**1. Status note §3 — the "reserved for running jobs" figure is wrong. Severity: error.**

- Text: "Reserved for running jobs: about 30.0 (B7Bt 11.92, FAM 6.95, W2s 4.75 within W2's 11.12)."
- The listed parts add up to 11.92 + 6.95 + 4.75 = 23.62. The 30.0 is what you get by adding W2's whole reservation (11.92 + 6.95 + 11.12 = 29.99) instead of the 4.75 for W2s.
- The ledger agrees with 23.6: B7Bt has 11.92 reserved and 0 actual, FAM 6.95 and 0, and W2 has 11.12 reserved against 6.37 actual, leaving 4.75. Total reserved minus total actual across all studies is 24.05, which includes SYN's open 0.43.
- The correct figure is about 23.6.

**2. Status note §3 and claims register contradiction 23 — "finished jobs only" and "total of finished work" are inaccurate. Severity: misleading.**

- Status text: "Used since, by the ledger's `actual` rows (finished jobs only): **35.03**. Post-course total of finished work: **about 142.9 GPU-h**."
- Contradiction 23: "Not a disagreement: the ledger records `actual` only for finished jobs."
- The ledger actually records `actual` when a whole study or chain completes, not when each job finishes:
  - B7Bt's calibration job 7702376 must have finished and passed, because the main job 7702507 depends on it (`afterok`) and the README at 02ad4e4 says "B7Bt main" is running. Yet `ledger.tsv` has no `actual` row for B7Bt (status line: B7Bt actual 0.00).
  - The same applies to FAM's calibration job 7702828 (FAM actual 0.00).
- So 142.9 leaves out finished calibration jobs (up to 1.25 h reserved for B7Bt and up to about 0.67 h for FAM), and the 9.3 GPU-h gap to the README's 152.2 is not only time on jobs still running.
- Suggested wording: "finished studies only".

**3. Status note §3 — the claim that finished studies' caps were set to actual use does not hold for W8. Severity: minor.**

- Text: "…23.6 unallocated … finished studies had their caps set to actual use."
- In the ledger, W8 (W8 and W8b both finished) still has cap 0.8 (0.81 in the tsv, row 84) against 0.48 actual, with headroom 0.33. No later cap row exists for W8.
- Related: §2's "Unused caps with no job: DK's 2.0 …, X34's 1.0" leaves out W8's 0.33 and SYN's 0.75 of headroom.

**4. Claims register K-9 (second-update text) and PC-86 — the line's shift is said to cross no decision point, but the note counts 35 live-probe decisions that move. Severity: misleading.**

- K-9 text: "The line moves its probe log-odds (1.73 nats on live takes), mostly by what the stated rules justify, and crosses none of the planner's decision points."
- PC-86 text: "because the line's shift is mostly what the stated rules justify and crosses no decision point."
- `W8LM_results.md` §5 (W8LM, a51fd4d) says: "No settled probe's decision crosses 0.5 in either direction. On live probes, 34 decisions move toward "Yes" and 1 toward "No"." The note's statement that nothing crosses is about the *excess* only: "The small excess on live and settled takes crosses none of this planner's decision points."
- The register applies it to the whole shift. The phrase "mostly by what the stated rules justify" is also a planner-scale reading (0.46 of 0.60 log-odds after calibration, slope 0.35). In K-9 it sits next to the raw 1.73 nats, which mixes the two scales.

**5. "None in the comparators" — PRm produced one dissociated item. Severity: minor.**

- The phrase appears in three places:
  - Status §1, DK row: "0.237 of failed-retry probes dissociated, none in the comparators".
  - Register, status-change table, K-13 row: "none in the comparators".
  - PC-90 Claim: "none in the comparison arms".
- `DK_results.md` §3.1 (1e8e78e): "PRm, the arm matched for retry exposure, produces one in its 900 cells per world (one probe, one seed, LR9)", which gives a share of 0.001.
- PC-90's own Numbers ("PRm 0.001") and K-13's text ("PR, S and Q produce no such item; PRm one") are correct. The three summary lines should say "none in PR, S or Q; one in PRm", as the PC-75 note already does.

**6. PC-90 title — "the goal effect precedes registration" is stronger than the note's reading words. Severity: minor.**

- Title: "…the goal effect precedes registration (post hoc)".
- `DK_results.md` §4: the pre-specified reading is **"distortion further along at mid-training"**, +0.43 (0.12 to 0.74). At the level of training brackets, "In 16 of 24 runs both quantities pass their half point in the same half of training, and in 8 the goal effect passes first." B2 has one interior checkpoint.
- The body of PC-90 ("in place before registration is complete") is fine; the title should use the note's words.

**7. Register, "Labels and counts" — the confirmatory count in the bracketed note was not updated. Severity: minor.**

- Unchanged text: "*[Update 2026-12-12: no longer true. Nine post-course studies now have confirmatory readings by their own design notes: …W6 four "difference" readings…]*"
- The second update raised the confirmatory count to 11, adding PC-88 (DR) and PC-91 (W6b) in both counts tables. The bracketed note still says nine and does not list DR or W6b.

**8. Register, intro to the second update — W6b's design never uses the words "post hoc". Severity: minor.**

- Text: "Every one of the seven was designed after earlier results were read, and is labelled post hoc in its design, even where … (DR, W6b)."
- `W6b_design.md` (W6-scratch) says only "**Designed after W6's results were read**, and because of them. The tests in section 5 are confirmatory for this new question."
- `W6b_results.md` uses "post hoc" only for its section 4 and section 5 comparison.
- DR's design does say "post hoc in that sense". The first half of the sentence is true for all seven; the "labelled post hoc in its design" part is not true for W6b.

**9. PC-91 Status — section 5 is also post hoc. Severity: minor.**

- Text: "primary tests confirmatory for this new question; section 4 post hoc."
- `W6b_results.md` §6: "Section 4 and the comparison in section 5 are post hoc."

**10. Register, Corrections log 14 — the W6b share comes from one condition only. Severity: minor.**

- Correction 14: "W6b … shows a similar share in from-scratch models once recognition is rehearsed." The status-change table's K-13 row has the same issue: "0.158 and 0.226 once recognition is rehearsed".
- The 0.158 and 0.226 come from the no-object-named rehearsal only (`W6b_results.md` §4, table "Privileged models, no object named added"). No dissociation share is reported for the balanced rehearsal.
- K-13's own text ("whose recognition is rehearsed with no object named") is correct.

**11. Register K-10 (second-update text) — the interval level is missing. Severity: minor.**

- Text: "0.171 (0.034 to 0.308) at thin support".
- `SI2c_results.md` (1fe47e5) gives these as 90% intervals: "seed means over 30, 31 and 32, with 90% intervals". PC-89 says "(90% intervals)"; K-10 does not.
- PC-85's "without it +1.0 (+0.5 to +1.5)" is likewise unlabelled; `W8b_analysis/W8b_report.md` line 17 gives it as a 90% interval. K-9 labels it correctly.

**12. Status §2, FAM row — "post hoc" leaves out the confirmatory primary family. Severity: minor.**

- Text: "(post hoc; backbone Qwen3-1.7B-Base per its run record)".
- `FAM_design.md` (FAM-family) says the study is "**post hoc in its motivation**. Its primary family is nevertheless **confirmatory (pre-specified primary)**".
- The register treats DR and W6b this way, so FAM should carry the same two-part label.
- The backbone is confirmed in `FAM_runs.md` (job 7702377: `Qwen/Qwen3-1.7B-Base`).

**13. Status §5 — the README's "all copied off" claim is false for W8LMb. Severity: minor (the note does say these were not checked, but I checked them read-only).**

- Text: "The README at 02ad4e4 says all finished studies are copied off ICE with SHA-256 verification. Not checked here: whether W8b's analysis … whether W8LMb's (07:07) is in the W8LM copy of 06:33, and whether W6b's outputs are in the W6 copy of 07:37."
- What the archive shows:
  - **W8b:** in the copy. `MANIFEST_W8_2026-12-12_0519.sha256` lists `./run_w8b/analysis/metrics.json`, `W8b_report.md` and `SHA256SUMS`.
  - **W6b:** in the copy. `MANIFEST_W6_2026-12-12_0737.sha256` lists 7,200 files under `b/out/runs`, plus `b/out/analysis` and `b/posthoc/W6b_posthoc.json`.
  - **W8LMb:** *not* in the copy. `MANIFEST_W8LM_2026-12-12_0633.sha256` has no `run_b` entry, and the `W8LM/` folder holds only `W8LM.bundle`, `diag_D1`, `logs` and `run1`.
- So the README's "All finished studies are copied off ICE" does not hold for W8LMb as of the archive listing. Separately, the W7 folder still has no manifest and is no longer mentioned in §5.

**14. Status §3 table — the row order is broken. Severity: minor.**

- "W8 … 0.48" and "W8LM … 0.37" sit above "W5 0.56"; the rest of the table is sorted largest first.
- B7Bt and FAM (0 actual each) are missing from the zero row "W6, W6b, W7, W9, DK (CPU); X34 | 0". The sum is unaffected.

**15. Status §2, W6c row — the commit range and "Jobs: None" may be out of date at 08:10. Severity: minor.**

- Text: "design "for review; not frozen" (a81a22e to c1dd8cf)" and "None".
- W6c work started before a81a22e: fe2ac43 at 07:42 ("runner, analysis, tests, job script (not frozen)") and c48e317 at 07:44.
- Commit 23f3830 (08:12, just after the re-read) is titled "W6c (pre-freeze, after a skill-only pilot)". A CPU pilot may therefore have run before 08:10.
- The words "for review; not frozen" come from a81a22e's commit message, not from the design note. At c1dd8cf the note's status reads "**Post hoc: designed after W6b's results were read**".
- "A W6 follow-up" undersells it: W6c is a W6b follow-up testing override against partial transfer.

**16. PC-86 — a plain-text symbol where LaTeX is expected. Severity: minor (style).**

- Text: "(d_z 0.71)" and "(d_z 0.28)".
- The source note writes $d_z$, and the project rule is to put mathematical symbols in LaTeX in paragraphs.

## (c) What I could not verify, and why

- **The README's `sacct` total of 152.2 GPU-h,** and whether about 9.3 GPU-h on running jobs and finished calibration jobs is plausible. That needs the cluster's accounting (`sacct`), which I did not query.
- **Whether B7Bt main, FAM main and W2s were running at 08:10.** I only have the README's "running or queued"; the cluster was not queried. Whether a W6c pilot job ran before 08:10 is likewise unknown.
- **The automatic reports and metrics.** Only `W8b_report.md` was read, for the 90% interval label; DR, SI2c, DK and the W6b post hoc output were not opened.
- **Archive integrity.** No hash was re-verified. For finding 13 I checked only whether files are listed in the manifests.
- **`review_register_2026-12-12b.md`,** named in the status header, does not exist yet; presumably it is to hold this review.
- **The 13 job IDs in PC-85 and elsewhere** were checked against the run records only, not against the cluster.
