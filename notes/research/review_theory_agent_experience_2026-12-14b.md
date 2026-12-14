# Independent adversarial review, 2026-12-14b (verbatim), with responses

The reviewer was one fresh subagent, given only file paths, the archive and source-branch locations, and a checklist
(derivations; prediction before data; quantitative claims; code; literature; writing rules). It was not given the
author's conclusions. It reviewed commits 4c91bb2..abf747d read-only. Its report follows unchanged, except that the
harness's indentation was removed. Responses are in the table at the end.

---

I found no BLOCKING issues, two MAJOR and nine MINOR. Every committed output reproduces exactly when re-run from the archive, the committed rules were applied as written, and the push order puts every prediction record ahead of its comparison. What needs fixing is one interpretation (the second-channel result is stated too strongly), one undisclosed change to a committed record, and a set of smaller wording and protocol points.

**MAJOR**

1. **The second-channel summary overstates the result** (theory_agent_experience.md lines 126-129 and 829-841, intro line 13 "held on short histories", HANDOFF). By the committed rule R-a the reading is correct: weight 2.08 (1.91 to 2.24), intercept fraction 0.952. But "react to the non-goal actions' evidence about twice as strongly" does not survive a simple check. I re-ran the per-seed fits from the DR3 archive (22 seeds, lengths 1 and 2):
   - The pooling between lengths is not the driver. With length fixed effects the weight is still 2.39 (2.11 to 2.67), and a length-only model gives 0.80. So the note's own qualification holds.
   - The base success probability is the problem. At length 1 the second-channel component correlates 0.56 with the logit of the interventional success probability; at length 2 the correlation is 0.07. Adding that logit to the fixed-effects fit drops the weight to 1.11 (0.93 to 1.29), which contains 1.
   - Where the base-rate confound is absent (length 2 alone), the weight is 1.31 (1.13 to 1.49), not about 2. The intercept fraction there is 0.83, outside the rule's 0.9 to 1.1 window. At length 1 it is 1.25, also outside.
   - "The anti-informed side shows the same over-weighting" (line 831) rests on a component with standard deviation 0.055 nats over lengths 1 and 2, and 0.023 at length 1. That is below the 0.05 guard that would have made rp1 "not testable".
   - Fix: keep the R-a reading as the rule's reading. Add that the size of the over-weighting is not separated from a dependence of the learned shift on the base success probability (post hoc check: 1.11, 0.93 to 1.29). Replace "about twice" with the length-2 value 1.3, and drop or qualify the intro's "held on short histories".

2. **The planning record was changed without disclosure** (theory_ae_prediction_record_2026-12-14_planning.md lines 18-19 and the addendum at 37-39; scripts/research/theory_planning_transplant.py lines 18-19 and 101-109).
   - The committed record promises exact-learner references (a perfect learner and the 0.896 partial learner), and the addendum says a post hoc "planted_E" diagnostic "was added to the run".
   - Commit 7f4c729, made after the predictions file f9cbe9c, adds `--refs` with default `none`. The committed predictions JSON has no exact, partial or planted_E keys, so none of these was run in the reported output.
   - The predictions JSON was therefore produced by a script version committed 11 s after it. That version is still deterministic: I re-ran seed 1407 and it matches the JSON exactly, so the predictions are unaffected.
   - Neither the note nor the HANDOFF mentions the dropped references. Either run them with `--refs all` (about 11 s a seed without references), or disclose the change in section 4.7 and in the record.

**MINOR**

3. **Section 4.7's derivation** (lines 732-743) asserts that equal shifts "largely offset" without deriving it. The take branch's sensitivity is the best root take's p(1 − p); the look branch's is an outcome-weighted average of p(1 − p) over the children. These are not equal in general. A numeric check on seed 1401's 50 L episodes with exact predictions supports the claim: per nat, a level shift moves the take-minus-gather margin by −0.009 (it over-offsets) against +0.079 for a root-only shift. State the condition, or cite this check, before "So the first-order quantity is the profile, not the level". The quoted diagnostics are correct (I reproduced them): a planted shift on unsettled takes of 0 to 3 nats, or on all goal takes of 5 to 8 nats, gives 0 take-first; the level hybrid gives 0.68 and the takes hybrid 0.50. They exist only as uncommitted one-seed runs, though.

4. **Proposition F wording** (lines 545-553, leak.py docstring).
   - The derivation is right and c does cancel. But the target is the c → 0 limit with O(c) corrections, not "to first order in c".
   - "The first term is the probability-ratio offset" holds only when an object's take counts are equal under the two lines. In DR they are (log take ratio −0.001); in general it is not, and leak.py's docstring repeats the claim for B2.
   - DR3's observed intervals use 1.96 × SE on 23 seeds, not a t interval. Predictions are relative to r0 while the observed values are absolute (r0 is −0.02, so this is negligible).

5. **Section 7, lines 923-925** says each CPU test ran "after its prediction record had been committed and pushed … results are in sections 4.4, 4.7 and 4.8". Section 4.4 (Proposition F) has no record; the table says so, but this sentence contradicts it.

6. **Status block line 24** cites `review_theory_agent_experience_2026-12-14b.md`, which does not exist in the tree.

7. **Timestamps in the records are unreliable.**
   - The planning record says it was written at 20:16, yet the branch was created at 20:19:37 from a fetch at 20:17:30.
   - Two record times (20:40 and 20:50) were impossible given the commit times and were corrected in bd32c13. The correction is disclosed.
   - The claimed SHA of the first version is consistent: the first 31 lines of 4c91bb2's version hash to 8eb4726…. Only the push order is evidence.
   - The profile record does not say whether DR3p_results section 6 was read; that section publishes the arm-mean distortions, including rp1's +0.17 profile. The prediction has no free parameter, so the risk is low, but the record should say.

8. **Low-dose record** (8862f96) was edited in abf747d after it was committed and pushed. This is formatting only, the values are unchanged and no data exist, but the HANDOFF cites 8862f96 as the record. The rule wording in the analysis ("source-posterior shape (Proposition D) supported") differs from the record's ("Proposition D supported").

9. **Low-dose protocol gaps.**
   - There is no minimum seed count and no rule for a partial run: the analysis reads any n ≥ 3 seeds with both worlds.
   - The M arms have no competence gate.
   - The new runs are compared with B2's P and S runs trained on different hardware and possibly a different environment, with no reproduction check (for example, re-running one B2 S seed, or comparing the recorded `pip_freeze`).
   - The 4 h limit fits about 3 min a run on H100/H200 (B2's stage 2 took 2 h 25 min for 48 runs), but the constraint allows L40S and A100, which may need a resubmit. The job does resume.

10. **Writing rules.** The second-channel record has math inside bullets (lines 19-23, 31, 34, 39-42).

11. **Proposition F against B2** uses counts from seeds 3 to 8, while B2's observed P − PR and P − S are 12-seed values; only the PRm rows are labelled "seeds 3 to 8".

**Checks that passed**
- **Push order** (origin reflog): the planning and second-channel records were pushed at 20:27:42 and the profile record at 20:31:47. Transplant predictions were pushed at 20:37:28; the comparisons, profile law, second channel and low-dose files at 20:45:05; the note at 20:47:47.
- **Re-runs, identical JSON:** transplant seed 1407, profile law (all 16 seeds), second channel, leak comparison, and both mixture curves (B's and B2's probe files).
- **Observed values and statistics:** the planning and profile comparisons use DR3p's own fields (`voi.d.L`, `d.T*`, `line_cost.natural`), T* is defined by the VOI oracle, the stratum weight is 0.05518, seeds are the unit, and intervals are t over 16 seeds. They reproduce DR3p's H1 0.379 (0.344 to 0.413), H2 −0.027 and H3 2.50 (2.21 to 2.79).
- **Planning code:** episode roots have history length 3, 2 steps and 1 take, so `<= 3` equals "root". FromCache and the raw cache are equivalent.
- **Numbers recomputed in sections 0, 4.4, 4.7, 4.8 and 5:**
  - Transplant: 0.026/0.025, 0.54/0.74, rm1 −0.29 and +0.83/+0.93, threshold planner −0.75/+0.85.
  - Profile law: 0.206 (54%), 1.58 (63%), level control 0.039, Pearson −0.18, profile 0.17.
  - Proposition F: −1.78/−0.88/0/+0.89/+1.72, exposure term −0.09 to +0.45, B2 contrasts 4.19/1.60/2.05/2.14/2.59, and B2's observed values against B2_results.md.
  - Second-channel table and the guard's 0.13 SD on 268 probes.
  - Curve fractions 0.13/0.09 at 1%, 0.35–0.48 at 10%, low-dose predictions 0.308/0.428.
  - B's stored references 1.344/1.672/1.866/1.973 and 0.969/1.296/1.543/1.813.
- **Proposition D identification:** M25 and M75 are predicted from M50 to about 1e−15. I also checked 80 B2 cues at shares 0.01 and 0.05 against `W.take_success_prob_mix` (max error 7.8e−16), and the note describes this check accurately (it tests the identification, not the world).
- **Low-dose job:** with B2's frozen code (research-B2-design-frozen-2026-12-11, torch stubbed), the launcher registers M05 and M10, argparse accepts `--arm M05`, and `build_sequences` gives 400 sequences, about 10% from P for M10, with picks nested in M25. The B2 probe hash matches the tag's `B2_probes.sha256` and the archive file (39bb76e…). Run paths match the archive layout.
- **Low-dose analysis** dry run on B2's runs reproduces E_P of 1.661 (LR1) and 1.584 (LR9), matching B2's +1.66 and +1.58, with seed-as-unit pooling over both worlds.
- **Inputs:** both are blob-identical to their source branches (4ed8a44, 8c6e981).
- **Tests:** pytest gives 21 passed.
- **References:** 23 entries, consistent with the counts claimed. I spot-checked de Haan et al. 2019, pages 11666-11677 (UvA repository). No claim goes beyond the abstracts.
- **Content rules:** no venue or paper narrative and no personal details beyond pre-existing ICE paths.

Scratch scripts are in /private/tmp/claude-501/s/713173697456/scratchpad/rv/ (sc.py, sc2.py, deriv.py, diag.py, ldtest.py, mixchk.py).

Sources: [NeurIPS proceedings page](https://papers.nips.cc/paper/9343-causal-confusion-in-imitation-learning), [UvA repository record](https://dare.uva.nl/id/eb9e0f52-8c6f-4e53-98ce-9e219efc3eba)

---

## Responses

All findings were accepted. The two major findings were fixed; every minor finding was either fixed or answered below.
The fixes have not been re-reviewed.

| Finding | Severity | Response |
|---|---|---|
| 1. Second-channel size overstated | major | Fixed. The post hoc checks were reproduced in `scripts/research/theory_second_channel_posthoc.py` (`theory_ae_second_channel_posthoc.json`): weight 2.39 with per-length intercepts, 1.11 (0.93 to 1.29) with the base-rate logit added; length 2 alone 1.31. Section 4.8, section 0, the "in short" paragraph and the handoff now say that the rule's reading holds but only the direction is supported, that the size is confounded with the base rate, and that rm1's estimate is not interpretable (component spread below the guard). A probe set that varies the component at a fixed base rate is named as the separating test. |
| 2. Planning references dropped without disclosure | major | Fixed by disclosure (section 4.7, a deviation paragraph, and a dated note appended to the planning record). The references were not run: about 5 minutes a seed each, and the perfect- and partial-learner references already exist on DR3p's design set (section 4.5). |
| 3. "Largely offset" not derived | minor | Fixed: section 4.7 now states the condition (the look branch's sensitivity, an outcome-weighted average of the children's p(1 − p), close to the root's) and cites the reviewer's numerical check (−0.009 against +0.079 per nat), and says the claim is checked, not derived. |
| 4. Proposition F wording | minor | Fixed in the note and in `leak.py`: a small-c limit, not first order; the first term equals the rate-ratio offset only with equal take counts (true in DR, not B2); the interval type and the absolute-versus-relative scale are stated. |
| 5. Section 7 sentence lists 4.4 among recorded tests | minor | Fixed: Proposition F is stated to have no record. |
| 6. Status block cites a missing review file | minor | This file is that review; it now exists. |
| 7. Timestamps; profile record silent on DR3p section 6 | minor | Answered and noted in the records (dated notes appended, not edits). The planning record was written in a scratch file at 20:16, before the branch checkout at 20:19, and committed at 20:27; only the push order is external evidence, as the reviewer says. The profile record now states that DR3p's section 6 had not been read. |
| 8. Low-dose record edited after push; wording mismatch | minor | Answered: the edit only moved a formula out of a bullet list; the handoff now says so. The analysis wording now matches the record ("Proposition D supported"). |
| 9. Low-dose protocol gaps | minor | Fixed before any data, as a dated amendment to the record: at least 8 seeds with both worlds or "not computed"; a reproduction run of B2's S seed 3 at LR1 inside the job, reported against B2's stored run; GPUs restricted to H100 and H200. No competence gate is added, with the reason given in the amendment. |
| 10. Math inside bullets in the second-channel record | minor | Not changed: that record is frozen as committed before its data, and rewriting it after the comparison would weaken its value as a record. The theory note itself has no math in bullets or tables. |
| 11. Proposition F's B2 counts are seeds 3 to 8 against 12-seed observed contrasts | minor | Fixed: the note now says so (training-set counts vary little between seeds). |
