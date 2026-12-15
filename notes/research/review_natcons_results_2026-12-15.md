# Independent review of natcons_results_2026-12-15.md

Reviewer: independent methodological review, 2026-12-15. Scope: the results note `notes/research/natcons_results_2026-12-15.md`, checked against the frozen design `notes/research/natcons_design.md` (revision 3.1; section 11 governs), the frozen analysis output `notes/research/natcons_analysis/analysis_main/decision.json`, the frozen code `wf/research/natcons/{decision,exposure,states}.py` at `5203643`, the two post hoc outputs and scripts, the raw score files, `jobs.txt`, and the archived Slurm logs. Nothing in the repository was edited; only read-only git commands were run.

## What was checked and how

**Reproduction of the frozen analysis.** I reran `wf.research.natcons.decision.analyse` at `5203643` on the committed score folders (`runs_main/<model>`) and compared every value of the result with the committed `decision.json` recursively. Every value is identical, including the states-file path. The committed file's SHA-256 matches `analysis_main/SHA256SUMS`, the archived ICE copy, and `natcons_analysis/SHA256SUMS` (all 64 listed files pass `shasum -c`). The note's claim in section 3 that the frozen analysis reproduces exactly is confirmed.

**Every number in the note's tables and text** was compared with `decision.json`, `repro_posthoc.json`, or `p1_games_posthoc.json` by a script that prints every quantity at full precision. The tables cover gates (section 4), exposure (5), the primary outcome and its descriptive analogues (6.1, 6.2), blind acceptance and thresholds (7), other thresholds and rules (8.1), all decision errors and attributable errors (8.2), prediction quality (8.3), swapped attribution (8.4), and the stress arm (9). Except for the cases listed in the findings, every cell matches to the stated rounding.

**Verdict labels.** I checked each label against the frozen `reading()` function and against design 6.5 and 11.3, including the Holm step. For each model I checked whether it passes G0 and G2, its unadjusted and Holm-adjusted p, its 90% interval, and its pivotal decisions per episode against twice the margin.

**Claims the note makes that have no file behind them** I recomputed from the raw score files with the frozen functions. These are:

- the claim that Qwen3-8B's aware prompt executes the same failing actions as the blind prompt in every game;
- the reason breakdown of Qwen3-8B's ten extra executions;
- the shift in working-candidate log-odds in 8.2;
- the composition of the 89 unmatched reproducibility rows;
- Llama's "identical to greedy" count.

I also checked two things the note does not report: whether the primary contrast stays within the pivotal exposure unit, and how many pivotal decisions the blind prompt already accepts.

**Run history.** I checked it against `jobs.txt`, the Slurm prolog and epilog of every job (GPU type, wall time, commit, tag, exit code, scored counts, seconds per score), the G0 records `g0_*.json`, and `git diff --stat` between `bd1003a`, `516be04` and `5203643`. The last check confirms that the frozen commit changes only the stronger roster's weight handling, so the anchors run the same scoring code as their smoke.

**Promises in earlier reviews.** I read the method review of 13 December and the pipeline review of 14 December for what the results were promised to report.

## What is right

Before the findings, here is what the note gets right, because it matters for how much weight the findings carry.

**Labels.** Every verdict label is the one the frozen code writes. The Holm adjustment over the two members of the primary family is reported correctly: Qwen3-8B's unadjusted 0.03125 becomes 0.0625, and OLMo-2's 0.2012 is unchanged. The descriptive models carry the unadjusted p.

**Gates and exposure.** The gates are reported correctly: every model passes G0 with 0 unmarked states and 0 missing scores out of 11,591 expected, and every model passes G2 with AUCs from 0.799 to 0.995 on 234 working and 1,708 settled-failing candidates. The exposure reading is reported correctly: every model is "insufficient", with 17 to 26 distinct pivotal decisions against 373.

**Post hoc material.** It is labelled as such throughout. The note's claim that the Qwen3-8B contrast vanishes when repeats are collapsed is exactly right. In each of the six games, the set of distinct settled-failing goal-object actions executed under the aware prompt equals the set executed under the blind prompt. The 9 "away" plus 1 "hands full" reason split is also right. The note's reading of Mistral's label (that the "by less than the margin" qualifier is not evidence at 0.50 pivotal decisions per episode) is a fair reading of design 11.3 and 11.8 (M4). It is correctly presented as a remark that leaves the frozen label unchanged.

**Scales.** The note avoids pooled cross-model estimates, and it repeatedly says that per-episode execution counts are not a success cost. It also keeps the stress arm separate from the representative arm.

No finding below is blocking: no label is wrong, and no threshold was relaxed. The major findings concern how the note interprets and summarises results whose labels are correct.

## Findings

### 1. Major: section 7 misdescribes what the verifier does for Gemma and Qwen3.8, and section 6.2's "almost nothing differs between the prompts" is the wrong explanation

Section 7 says:

> "Where the blind prompt already accepts nearly every natural SFG candidate (Llama, Qwen3.5, Qwen3.8, Gemma), the aware prompt cannot accept many more, and the verifier hardly changes what is executed"

It then lists 3.77 failing executions per episode for Gemma against 5.01 for the greedy proposal. It also says:

> "Qwen3-8B (3.78) and Mistral (3.40) are the models whose verifier removes the most failing executions at this threshold."

Both statements are contradicted by `decision.json` (`rules["pv@common"].levels_per_episode`).

**Gemma.** Gemma's blind verifier lowers failing executions from 5.007 to 3.769 per episode. That is a removal of 1.24, slightly more than Qwen3-8B's (5.007 to 3.776). It also executes a non-greedy action at 174 of 2,973 states, against 190 for Qwen3-8B; I recomputed both counts with the frozen `state_record`. The correct ranking at the common threshold is Mistral (3.40), then Gemma (3.77), then Qwen3-8B (3.78).

**Qwen3.8.** Qwen3.8 also removes about half an execution per episode (4.50).

The mechanism the note offers therefore holds for Llama and Qwen3.5 only. For Llama the verifier is a pass-through: it executes the greedy proposal at 2,964 of 2,973 states, and its 671 failing executions equal the greedy proposal's 671 exactly. Gemma and Qwen3.8 reject other failing candidates effectively, even though they accept 97% of the natural settled-failing goal-object (SFG) candidates.

**Mistral and "far more".** The sentence opening section 7 says the common threshold "accepts far more" natural SFG candidates under the blind prompt than its 10% calibration target. That is not true of Mistral, whose rate is 16%.

**Section 6.2.** It says the stronger models "sit at or near zero because almost nothing differs between the prompts at this threshold (section 7)". The prompts do differ for these models. Two pieces of evidence show this:

- the stress arm at the same threshold gives Qwen3.5 +3.78 settled-failing executions per game;
- all failing executions in 8.2 differ by +0.142 per episode for Qwen3.8.

What does not differ is the SFG decision, because the blind prompt already accepts nearly all of those candidates (finding 2). The phrase invites the reading that stronger models are less biased. The data do not support that reading on the natural states, and the note should not leave it open.

**Fix.** Restrict the "hardly changes what is executed" sentence to Llama and Qwen3.5. Correct the ranking. Replace "almost nothing differs between the prompts" with "the blind prompt already accepts almost every pivotal SFG candidate, so the aware prompt has almost no acceptance left to add".

### 2. Major: the exposure reading counts decisions where the aware prompt has no room to move, so "17 to 26 distinct pivotal decisions" overstates the room for four of the seven models

The pivotal unit (`exposure.pivotal_exposure`, called from `decision.state_record`) counts a settled-failing goal-object candidate as pivotal whenever its acceptance would change the executed action. This holds whatever the blind prompt itself decides about that candidate. The design's coupling is close to monotone: the reversal share is about 0.04 (design 11.2). Under that coupling, the aware prompt can add a settled-failing execution only where the blind prompt rejects the candidate.

I recomputed, with the frozen functions at the common threshold, how many pivotal decisions the blind prompt already accepts. The table gives, for each model, the pivotal SFG decisions and how many of them the blind prompt rejects, counted over all decisions and over distinct decisions.

| World model | Pivotal decisions (total) | Of which blind rejects | Pivotal decisions (distinct) | Of which blind rejects |
|---|---|---|---|---|
| Qwen3-8B | 47 | 23 | 18 | 9 |
| OLMo-2-7B | 50 | 28 | 24 | 17 |
| Llama-3.1-8B | 42 | 0 | 18 | 0 |
| Mistral-7B | 67 | 55 | 26 | 21 |
| Qwen3.5-9B | 41 | 3 | 18 | 2 |
| Qwen3.8-27B | 40 | 1 | 17 | 1 |
| Gemma-4-31B | 43 | 2 | 20 | 1 |

For Llama, Qwen3.5, Qwen3.8 and Gemma, the blind prompt already accepts nearly every pivotal decision, so a near-zero P1 was close to forced by the threshold. It says nothing about the size of the bias. Even Qwen3-8B, the primary model, had 9 distinct decisions with room to move. Sections 5 and 11 present "17 to 26 distinct pivotal decisions" as if this were comparable exposure across models. Section 7 states the right idea only qualitatively.

The design's power analysis also assumed a blind acceptance of 0.10 at pivotal decisions (design 7.1, 11.5). The realised rates of 2% to 100% make the 373 benchmark inapplicable to most of the roster. This is not a label error, because the exposure reading is frozen as defined. But the interpretation should report the column above, which is a contrast-blind quantity, and say plainly that for four models the representative test had essentially no room. The table is post hoc and would have to be labelled so.

### 3. Major: section 11's summary omits the one non-"bounded" frozen reading and the structural impossibility of a Holm rejection

Section 11 ("Shown") summarises the representative result as follows:

> "+10 (Qwen3-8B) and +7 (OLMo-2) over 134 games in the primary family, neither significant after Holm, and from −2 to +13 for the five descriptive models"

**Mistral's reading.** The summary does not say that Mistral's frozen reading is "changes natural decisions toward failures, by less than the margin (descriptive …)". Mistral's unadjusted p is 0.0195. Its reading is the only one of the seven that is not "bounded by exposure". The summary of a pre-specified study should list every frozen reading, including the inconvenient ones and the descriptive ones. The note's own caveats belong with it: Mistral's natural scores are archived, its +13 collapses to +2 distinct actions (p = 0.63), and the qualifier is not evidence at 0.50 pivotal decisions per episode.

**The Holm test.** "Neither significant after Holm" is presented as a finding. But section 6.1 shows that with six non-zero games Qwen3-8B could not have reached Holm significance at all. A reader of section 11 alone would take the non-rejection as informative.

**Fix.** Add one sentence on each point.

### 4. Major: the post hoc working-candidate shift in 8.2 has no source file, is selective, and compares nats across models whose scales differ

Section 8.2 says:

> "post hoc, from the raw score files, Qwen3.5's aware log-odds is lower than its blind log-odds for 87% of the 5,167 working natural candidates (mean difference −0.60 nats); for Qwen3-8B the figures are 69% and −0.46 nats, for OLMo-2 83% and −0.56"

I reproduced these numbers from the raw files: 86.8% and −0.596; 68.9% and −0.464; 82.8% and −0.559. Three problems remain.

**No source.** No committed script or output produces these numbers; section 12 lists only the two post hoc outputs.

**Selection.** Three of seven models are shown. The four omitted models undercut the explanation:

- Gemma has a larger mean drop than Qwen3.5 (−0.65 nats, 67% lower), yet its all-errors contrast at log-odds 0 is only +0.052;
- Mistral has −1.04 nats and 78% lower, on its 4,547 working candidates with both scores;
- Llama has −0.23 nats and 56% lower;
- Qwen3.8 moves the other way, at +0.15 nats with 35% lower.

A shift in nats is not comparable across models whose thresholds range from −23 to +4.6. What matters is how many working candidates sit near the threshold.

**A direct count exists.** The note says the fallback mechanism "was not separately counted". It can be counted from the same files. At log-odds 0, Qwen3.5's aware prompt leaves every candidate rejected (so falls back to the greedy proposal) at 1,833 states, against 1,085 for the blind prompt. Of the 154 states where the aware choice fails and the blind choice works, 148 are aware fallbacks. This count supports the note's hypothesis far more directly than the nats comparison does.

**Fix.** Commit a script and output for whatever is kept. Either report all seven models or drop the cross-model nats comparison. Replace it with the fallback count, labelled post hoc.

### 5. Minor: part of the primary contrast lies outside the pivotal unit, so "bounded by exposure" is not a strict bound

The design's rationale for the reading "bounded by exposure" (6.2) is that the decision change cannot exceed pivotal exposure.

The pipeline review (M4(c)) already noted that part of the contrast comes from states where the settled-failing candidate was not pivotal under the blind prompt: there, the aware prompt changes its decision on another candidate. The revision-3.1 response did not address this, and the note does not mention it.

In this run, OLMo-2's aware prompt executed 6 of its extra settled-failing candidates at states where they were not blind-pivotal, and Mistral's did so for 4. In one Mistral game (`valid_unseen/135`), the absolute per-game contrast exceeds that game's pivotal count; there the candidate executed by fallback disappears when the aware prompt accepts an alternative. For Qwen3-8B and the stronger models, every contributing state was blind-pivotal.

The effect on the readings is small. But sections 5 and 6.1 use "can only be bounded by exposure" as if it were an exact bound. One sentence should say that the bound is approximate and name the channel it leaves out.

### 6. Minor: section 10 misdescribes the unmatched reproducibility rows and over-attributes the differences

The note says:

> "the other 89 are aware scores at single-candidate states"

They are 74 aware and 15 swapped scores, all at single-candidate states.

**"Within bf16 rounding".** The note concludes that the archived scores are "reproduced by this run's code to within bf16 rounding". That attributes the differences to a cause that was not checked. The differences are a mean of 0.04 nats, a maximum of 0.50 nats, and 6 and 2 sign changes at log-odds 0. They could come from kernel or GPU-type differences as easily as from bf16 rounding; the new run used A40 and L40S. The note should state the size of the differences and stop there.

**Pass criterion.** There was no pre-stated pass criterion for this check (design 11.6), and the note should say so.

### 7. Minor: untested equality and near-equality phrasing

Four sentences state an equality or near-equality that no test supports:

- **Section 9:** "OLMo-2 shows no difference in either direction". The data are −0.08 per game, p = 0.57, with a 90% interval from −0.28 to +0.11. The supported statement is "no difference detected; the interval spans −0.28 to +0.11".
- **Section 8.4:** "the last two models show no such difference". The shares are 0.15 against 0.16 and 0.07 against 0.10, on 98 candidates that are mostly repeats of about 39 distinct actions, with no test.
- **Section 8.3:** "Qwen3-8B, Qwen3.8 and Gemma change little between prompts", in a table the note itself says was not tested. Gemma's log-loss moves from 0.591 to 0.629 and its goal-object AUC from 0.945 to 0.968.
- **Section 9 and section 11:** "clearly more" for a stress arm that has no pre-specified test. Here it covers Qwen3.8's +0.11 per game at p = 0.017.

### 8. Minor: statements about significance that need scoping

**Section 6.2.** It says "Mistral is the only model whose unadjusted test rejects". Qwen3-8B's unadjusted p is also below 0.05 (0.031). The sentence needs "among the descriptive models".

**Section 6.1.** It says "At this exposure the test therefore could not have rejected under Holm whatever the data". The limit comes from the number of games with a non-zero contrast, which is an outcome, not from exposure: 14 games had pivotal decisions. The sentence should read "given six non-zero games". The arithmetic itself is right: with six non-zero games the smallest attainable two-sided p is

$$
p_{\min} = \frac{2}{2^{6}} = 0.03125,
$$

and Holm doubles the smaller of the two family p-values, giving 0.0625.

### 9. Minor: internal inconsistency on how much more exposure is needed

**Section 5** says the realised distinct decisions (17 to 26) are "about one twentieth" of 373. For Qwen3-8B the ratio is

$$
\frac{373}{18} \approx 21 .
$$

**Section 11** says an informative test "needs about twelve times the archived exposure". The twelve-fold figure is design 11.5's planning number, computed on archived scores at the natural-calibrated threshold. At the realised common threshold the shortfall is about 14 to 22 times on raw counts, and far more on the room-adjusted counts of finding 2.

**Section 11's remark on the natcal column.** It suggests that a natural-calibrated threshold "would give the rule more room". It should note that the natcal contrasts are no larger for the primary family: Qwen3-8B +0.015 and OLMo-2 0.000 per episode.

### 10. Minor: descriptive outputs promised by revision 3.1 are not reported

The pipeline review's fixes, accepted in design 11.8 and listed in 11.3, promised four outputs. All of them are present in `decision.json`, but only partly reported in the note:

- **M1:** "every SFG outcome is also reported by reason". The note gives reasons only for Qwen3-8B's P1, and only post hoc.
- **M2:** exposure "at all three thresholds". Only the common threshold is reported.
- **11.3:** aware-minus-blind contrasts "of strict SFG executions" (`sfg_never_acted`). Not reported.
- **11.3:** the per-episode levels for aware, blind, oracle and greedy for every rule. Only the failing-execution levels at the common threshold are reported, in section 7.

A short appendix table drawn from `decision.json` would close this.

### 11. Minor: a specified secondary population was not run, and the note gives no reason or timing

Design 11.3 specifies the no-list population (8,211 states) as a secondary population, and 11.4 provides its `nolist` stage. The note says only "no `nolist` stage was submitted".

It should log this as a deviation from the frozen design. It should give the reason, and state when the decision was taken relative to the analysis job (7754158, 20:38 on 14 December). If the decision came after the with-list results were seen, the note should say so explicitly.

### 12. Minor: the planted check is weaker than the sentence about it implies

Section 9 says "The planted check passes for every model, so the analysis recovers a known injected effect". Three points weaken that sentence.

**Tolerance.** The pass rule is three binomial standard deviations plus one on an expected total of about 100. That is a tolerance of about ±29, which would pass if only about 70% of the planted effect were recovered.

**Independence.** The planted draws are a seeded hash of state and action, identical across models. The seven passes are therefore not independent; observed totals fall below expected in six of seven.

**Coverage.** The check exercises only the stress-arm computation, not the representative P1 pipeline.

**Fix.** Say "the stress-arm computation recovers a planted shift within its tolerance".

### 13. Minor: numerical, sourcing and housekeeping errors

- **A rounding error.** In section 8.2, Gemma's p-value for `pv` at the common threshold is given as 0.56; `decision.json` has 0.5549, which rounds to 0.55.
- **The GPU-hours figure.** Section 3 gives "7.26 GPU-hours (coordinator's ledger, from `sacct`)". The epilog wall times of the ten GPU jobs sum to 7.21 hours: 0.345 for the seven smoke jobs and 6.861 for the five main jobs. The ledger is not in the repository. The note should cite a file or use the log-derived figure.
- **The checksum file.** Section 12 says `natcons_analysis/SHA256SUMS` holds "checksums of every file above". `p1_games_posthoc.json` is not in it.
- **"Quoted verbatim".** Section 1 says the frozen readings are "quoted verbatim", but the table in 6.2 abbreviates the suffix "(descriptive: unadjusted p, outside the primary family)" to "(descriptive)".
- **A missing tag.** Row 2 of the run-history table names `bd1003a` but not the tag `research-natcons-smoke-2026-12-14b` that points to it.
- **A stale design header.** The design file at the frozen tag `5203643` still opens with "Status: DRAFT. NOT FROZEN, NOT APPROVED, NOTHING RUN ON A GPU". Section 11.10 of the same file records a GPU smoke. The results note should mention the stale header, or the design should be corrected under a logged deviation.
- **Kernel fallback.** Section 3 attributes Qwen3.8-27B's 0.57 s per score to the reference-kernel fallback. Qwen3.5-9B logged the same two fallback warnings (`natcons-score_7752777.err`) and ran at 0.15 s per score, so the fallback is at most part of the explanation.
- **"Most" single-candidate states.** Section 8.3 says the archive's aware column "excludes most single-candidate states". It excludes 649 of 1,289, which is about half.
- **Primary family wording.** Section 4 says "for those three models the primary contrast is computed with a verifier that barely tells…". Only OLMo-2 of the three is in the primary family; for Llama and Mistral it is the descriptive contrast.

## Verdict

**Labels and numbers.** The note reports the frozen analysis faithfully. Every verdict label equals what the frozen code produces. The primary family and the descriptive models are distinguished as the design requires, and the gates and exposure reading are right. Every table number I checked matches `decision.json` or the post hoc JSONs, apart from one rounding error and one misdescribed count. The full analysis reproduces exactly. Post hoc material is labelled, and the most interesting post hoc claim (that Qwen3-8B's contrast is pure repetition of actions the blind prompt also executes) is verified.

**Interpretation.** The weaknesses are in interpretation, not in the readings:

- section 7 and section 6.2 give a mechanism that is wrong for Gemma and Qwen3.8 and that invites a "stronger models are less biased" reading (finding 1);
- the exposure figures hide that four of seven models had almost no room for the aware prompt to add acceptance at the common threshold (finding 2);
- the summary omits Mistral's frozen "changes decisions" reading and the impossibility of a Holm rejection (finding 3);
- one post hoc explanation rests on an unsourced, selective cross-model comparison in nats (finding 4).

**Recommendation.** Fix findings 1 to 4 before the note is cited, and address the minor findings in the same pass. None requires rerunning anything or changing a label.
