# Independent adversarial review: Paper A CPU pre-work (branch research/paperA-gap-audit, commit cfda6a9)

*Saved verbatim. One fresh reviewer, given file paths and inputs only, not the author's reasoning. Responses are in
section 7 of `paperA_cpu_prework_results.md`.*

## What I checked and how

I read the plan (67ac43a), the results note, the claim-to-test map, the script, the tests and both metrics files. I compared them with the gap audit, the claims register, `a1prime_check.md`, `wf/data/transitions.py` (`history_facts`, `_failure_determined`, `determination_reason`, `generate_alternatives`) and the natcons loaders at ebc6dab.

I re-ran both subcommands into the scratchpad. `abc` took 34 s and `d` took 9 s, and both outputs are byte-identical to the committed files: SHA-256 `00e88bdb…` for abc and `aaa7f5bb…` for d. The 8 tests pass. The A1′ totals the note quotes (mean −0.2111, median +0.0642) match `notes/a1prime_metrics.json`. I checked every number in the results tables against the metrics JSON; all match. The gate reproduces all 40 step-0 cells and both RQ2 means.

I also hand-checked the lag parser on 12 real items sampled across kinds. It implements the plan's definitions correctly, with one small exception (finding 11).

So the arithmetic is sound. The problems are what the quantities measure and what the note concludes from them. My check scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/rev_pa/`; nothing was written to the worktree.

## Findings

**1. Blocking. A2's "does not follow / unrelated to the generator's information" is a leverage artifact of the index's negative tail.**

Location: the results note §1, "its size across items is unrelated to the generator's information"; §6, "the effect exceeds the generator's information in every model and does not track it"; the commit message, "does not track it".

What is wrong: A1′'s total index is heavy-tailed. Its 5th percentile is −3.77 and its 10th is −1.67, and 10% of the 2,449 take items lie below −1. These are mostly actions that take the object from its own task appliance, where the generator never places it. The size of this tail is set by A1′'s arbitrary 0.005 smoothing constant. The ordinary least-squares slope (A2) is dominated by these high-leverage items. The models do not lower their effect there: for example, Gemma R1 has a mean effect of 1.92 on the tail against 1.16 on the rest. That pulls the overall slope to about zero.

Evidence: I recomputed A2 on the 2,203 items with index above −1, using the script's own game-clustered bootstrap and reading rule.

- Llama-3.1-8B R1: slope 0.64 (95% 0.24 to 1.03), "follows the index".
- Gemma-2-9B R1: 0.96 (0.29 to 1.62), "follows".
- Mistral-7B R1: 0.64 (0.22 to 1.07), "follows".
- Qwen3-8B R1: 0.80 (−0.32 to 1.92), not determined.
- The R2 cells range from 0.12 to 0.56, not determined.
- Llama-3.2-3B gives 0.06 (R1) and −0.02 (R2), the second reading "does not follow".

Spearman rank correlations over all items are small but mostly positive (−0.03 to 0.15). On the bulk of items, then, several models move with the generator's placement information at slopes near the generator-aware value of 1. What they fail to do is lower the effect where the generator rules the placement out.

Fix: drop "unrelated" and "does not track". Report A2 as leverage-sensitive, and print a robust version: a trimmed or rank-based slope, plus a separate tail-versus-bulk contrast with intervals. If a reading is kept, the post hoc trimmed result has to be labelled as found in review. Restate the substantive finding as "on all items the slope is far below 1 in every cell; on the 90% of items outside the appliance tail, three R1 cells follow the index". State that the tail's size depends on the smoothing constant.

**2. Blocking. The "holding" kind is not rule-only, and its lag is not the distance to the settling observation. B1-holding and B2 hands-full therefore do not test what the note says.**

Location: the results note §2, "177 by the holding rule (the agent holds another object)"; "On holding items (no step-0 confound) the per-bin means fall steeply…"; "the effect is largest when the settling observation is the most recent one"; and the B2 reading "Llama-3.1-8B, Gemma and Mistral show the visible kind larger than hands-full items". Also the map §4 row for B1.

What is wrong: `determination_reason` picks a single fact by priority. The order is away from the receptacle, then hands full, then visible state. It is the highest-priority settling fact, not the only one.

Evidence: using the collector's `history_facts`, 173 of the 177 hands_full take items also have the action receptacle's contents seen without the object, or the receptacle seen closed. So the visible state settles them too. The plan's own visible-state lag rule puts that observation close to the end. Cross-tabulating holding lag against visible lag:

- At holding lag 3–4, 34 of 39 items have visible lag 1.
- At holding lag 5–8, 39 of 57 have visible lag 1 or 2.
- At holding lag 1, all 32 have visible lag 2.

So for long-holding-lag items the nearest settling observation is recent. The holding lag measures time since the pick-up, which tracks history length (mean 4.5 steps at lag 1 against 10.8 at lag 9+) and trajectory phase. It does not measure how far back the deciding evidence lies.

In the same way, B2 "hands-full minus visible" compares items settled by both a visible fact and a rule with items settled by the visible fact alone. Reading 2 does not predict "rule larger" for that comparison, so "visible larger" cannot count against it.

The holding items also come from only 21 games, with the lag 5–8 bin from 7 games and the 9+ bin from 8. A percentile cluster bootstrap with that few clusters is likely to give intervals that are too narrow.

Fix: define each item's settling facts as the set of all facts that settle it, and its lag as the distance to the nearest one. Restrict the holding analyses to items settled only by the holding rule; there are 4, so the holding analysis is not feasible. Report B1 and B2 for holding as not interpretable. Remove "the effect is largest when the settling observation is the most recent one", or confine it to the location kind with its caveats (finding 5).

**3. Blocking. B3's negative slopes are a mechanical regression artifact, yet they are used as evidence.**

Location: the results note §2, B3 paragraph, "none is positive"; "What (b) means", "and not larger where the model is less sure of failure under the neutral line".

What is wrong: the response is the aligned score minus the swapped score, and the predictor is the neutral score. Neither the swapped nor the neutral prompt names the action's object, so the two share item-level variance. Regressing the difference on the neutral score subtracts that shared variance on the left-hand side. The slope becomes negative even if the true relation is zero.

Evidence: the slope equals the aligned score's slope on the neutral score minus the swapped score's slope on it.

- Llama-3.1-8B: 0.586 − 0.852 = −0.266. The correlation of the swapped score with the neutral one is 0.81, against 0.56 for the aligned score.
- Llama-3.2-3B: 0.250 − 0.824 = −0.574, with correlations of 0.85 against 0.46.

These are exactly the two "negative" models. Qwen's neutral log-odds average −26.5, so it sits deep in saturation, which further limits what the slope can mean.

Fix: drop B3 from every interpretive sentence. If it is kept as exploratory, use a predictor that does not share error with either arm. Options are a baseline from a separate readout (for example a two-candidate neutral score, if one is stored) or a split, errors-in-variables or instrumented estimate. State the artifact explicitly.

**4. Blocking (because it changes the plan for experiment A). "Objection 1c is answered" and "needs neither a history nor a task that the history pursued" overstate C1 and C2.**

Location: the results note §3, "What (c) means"; §6, first bullet, "now with a lower prior that it matters".

What is wrong:

- C1 shows the effect exists with no history. That contradicts the necessity form of the coherence account. It says nothing on whether coherence contributes at later steps, where most items are. The step-0 effect differs from the later effect by up to 5.6 nats, so whatever drives step 0 is not the whole story later.
- C2 replaces only the destination. RQ2 histories are goal-object-agnostic (`history_goal_agnostic`), so their coherence with the aligned task runs through search behaviour aimed at the object. The counterfactual task names the same object, so that coherence is preserved. C2 therefore tests destination coherence only.
- At every step the constructed action ("take ‹goal› from ‹home or away›", from `generate_alternatives`) is coherent with the aligned line only. The note does acknowledge this for objection 3b.

Fix: write "the necessity form of the coherence account is contradicted (C1); the destination part of history–task coherence does not enlarge the effect (C2); a contributory role of search-behaviour coherence at later steps is untested". Remove "answered" and the lowered prior for experiment A, or justify that prior separately.

**5. Non-blocking (important). B1-location "shrinks" is confounded beyond step 0, and the summary sentence of (b) overreaches.**

Location: §2, "What (b) means", "it removes the simplest version of it from the ALFWorld record"; map §4, "the effect does not grow with the distance … in any model".

What is wrong:

- Location lag 1 contains all 242 step-0 items. For never-moved items with a history, the lag equals the history length plus one.
- The visible kind has almost no lag range: 90% of items are at lag 1, and 7 are at lag 5–8. Its slope cells are "not determined", with upper 95% limits up to 2.03 (Qwen R1).
- "Does not grow in any model" turns 12 non-"grows" cells that are "not determined" or "flat" into a claim of absence.

After the history-bin control, location "shrinks" survives in 5 of 10 cells. I re-ran the fixed-effects bootstrap with the bin demeaning repeated in each resample, and the readings were unchanged, so the code's shortcut there is harmless.

Fix: "no cell reads 'grows'; location slopes shrink in 5 of 10 cells after history-length control; visible-state distance is not identifiable in this sample". Replace "removes the simplest version" with "gives no support to it".

**6. Non-blocking (important). The D2 "relevance penalty" attribution is asserted, not computed, and "bounded by about 0.2" misstates the interval.**

Location: §4, "That excess is the aware prompt rejecting working actions that do not serve the task, the relevance penalty"; "What (d) means", "at a rate bounded by about 0.2 per episode".

What is wrong: D2 minus D1 is not a decomposition. A state where the aware prompt executes an SFG candidate and the blind prompt executes a non-SFG failing action counts in D1 but not in D2.

I computed the decomposition with the natcons loaders. In harm states at calibrated thresholds, most are cases where the blind prompt executes a working non-goal action that the aware prompt rejects, so the aware prompt executes a failing non-goal action:

- Qwen at the common threshold: 85 of 90.
- Mistral at the common threshold: 55 of 68.
- Llama at the common threshold: 59 of 103, plus 17 where the aware prompt accepts an earlier failing non-goal candidate.

SFG executions are about 1/3 of Llama's net harm at the common threshold (18 of 54), 3 of 80 for Qwen and 6 of 40 for Mistral. The qualitative claim holds, but the note offers no evidence for it.

Separately, the D1 95% upper limits reach 0.34 (Llama, common threshold), so "bounded by about 0.2" is wrong. And since exposure is 0.48 to 0.67 per episode at calibrated thresholds, the 0.4 margin is close to the ceiling, so "within the margin" carries little information.

Fix: add the harm-state decomposition with intervals. Say "point estimates at most 0.19, 95% upper limits at most 0.34". Note how close the margin is to the exposure ceiling.

**7. Non-blocking. Pooled and selective statements hide per-model differences.**

- §4 "What (d) means" ("giving the verifier the task costs failing executions mainly through penalizing actions unrelated to the task") omits that at log-odds 0, Llama (+0.04, −0.22 to 0.28) and Mistral (+0.04) show no net harm. Llama shows 48 harm and 43 benefit states, so there is large churn in both directions.
- The B2 reading omits Gemma R2 location "rule larger" (+0.71).
- It quotes only Qwen's reweighted shrinkage on R2 (+1.18 to +0.05). It leaves out that Qwen R1 hands-full grows when reweighted (+1.29 to +1.58), and that location minus visible turns visible-larger after reweighting for Mistral R2 (−0.06 to −0.91) and Llama R2 (−0.11 to −0.48).
- "Much of Qwen's 'rule larger' is its step-0 concentration" holds only for location; hands-full items cannot be at step 0.

Also say that the reweighting simply drops all step-0 items, because visible items have no history-length-0 bin.

Fix: state the per-model and per-threshold exceptions next to each pooled sentence, and print every reweighted contrast.

**8. Non-blocking. A1's reference is the environment generator's placement information, not "the legitimate effect of a predictor that does not track the state".**

Location: §1 question and "What it means", "anything ALFWorld's generator justifies even for a predictor that ignores the history"; map §2 row, "the legitimate effect of a generator-aware predictor that does not track the state".

What is wrong: a predictor that ignores the history could also legitimately use where the actions come from. RQ2's actions are built by `generate_alternatives` around the aligned goal object, and a natural agent would propose "take o from r" when it expects success (objection 3b). Neither channel is in the index. The index is also type-level, and its mean (−0.21) is driven by the smoothing-dependent tail of finding 1.

The A1 "exceeds" reading in all ten cells stands, but its scope is "exceeds the generator's placement and existence information". The "What it does not show" paragraph mentions models' own priors but not 3b.

Fix: rename the reference everywhere, in the note and the map, to "the generator's placement and existence information". Add 3b to "What it does not show". Report the excess over the index's median as well as its mean.

**9. Non-blocking. An undisclosed omission from the plan.**

Location: plan (a), "Printed, not read: … A1 and A2 on the items whose receptacle type the history never names and on step-0 items".

The code prints only the step-0 subset (`step0_printed`). The receptacle-never-named subset (905 items in A1′, index mean +0.15) is absent from the metrics and not mentioned in the results.

Fix: add it, or record it as a deviation.

**10. Non-blocking. The claim-to-test map has a mislabel, a pooled row, and an incomplete multiplicity sensitivity.**

- W8LM is labelled "frozen exploratory, one model". The register (PC-86) says "Exploratory: a post hoc pilot with pre-specified readings".
- The CE-22 row omits the register's "confirmatory-not-supported" status.
- The CE-39 row "At the agent's own candidates no reliable difference" pools across models. The register gives Qwen's contrast as +2.29 points (1.36 to 3.33), so the statement applies to Llama and Mistral only.
- §6's Benjamini-Hochberg list claims to cover "the cited tests whose committed outputs give a p-value", but it omits several:
  - DR3p (cited, PC-109): H1 Holm p 1.3e-12, H3 2.7e-11, H2 0.26.
  - W8LM: p 0.77.
  - TextCraft round 1, Llama-3.1-8B: Holm p 0.002, a determined negative effect.
  - F1's other four labels: all adjusted p below 0.001.
- So "keeps exactly the four results their own studies read as positive" is not established on a complete list.
- X2N U(a)'s 0.043 is a Holm-adjusted one-sided test against a 0.025 criterion. Pooling it into a two-sided BH at 0.05 mixes scales.
- The new post hoc rows carry about 130 interval readings (A1, A2, B1 both versions, B2, C1, C2, D1, D2) with no multiplicity statement. Mistral R1 "follows" is 1 of 10 and could easily be chance.

Fix: correct the labels, scope the CE-39 row, complete the p-value list or restrict its stated scope, and add a sentence on the number of post hoc interval readings.

**11. Non-blocking (nit). The location lag departs from "the collector's own parser rules" for never-moved items.**

`history_facts` treats every "You are in the middle of a room" line, including the result of "look", as position information. `lag_of` uses only the opening observation. All 5 never-moved take items that have a history ("look", "look") get lag 3 instead of 1. The effect on the results is negligible.

Fix: match the collector's rule, or disclose the difference.

**12. Non-blocking (nits).**

- The D1 qualifier "(within the margin)" comes from the natcons design, not this plan's reading list; say so in the note.
- The plan says the natcons states file is "used for the state list", but the code only hashes it. The states come from `load_stage1b`.
- The per-prompt calibration picks the smallest grid threshold with acceptance at most the blind share. For Mistral this lands on the common threshold (0.266 against 0.281), so "per-prompt" and "common" are the same cell there; say so.
- C1's Qwen step-0 values include the think block's enlargement (CE-3), and the audit's §5 item 3 asked for models without a block. Add the caveat.
- "Decision harm" counts a failing action against a working but possibly useless one (look, examine), so call it a decision difference, not a cost, unless progress is coded.
- B2's location and visible kinds also differ in whether the object is truly at the receptacle (about 50% against 1%) and in how recently the receptacle was named in the history. That is worth one sentence as a composition caveat.

## Overall verdict

The computation is reproducible and faithful to the plan in almost every mechanical respect. Both outputs re-ran byte-identically, every tabled number matches the metrics, the gate passed honestly, and the lag parser does what the plan says on real histories. Two readings are robust and can be used as worded with small scope fixes:

- **A1:** the observed effect exceeds the generator's placement and existence information in all ten cells.
- **C1:** the effect is present at step 0, with no history, in all ten cells.

The C2 result is also sound as a measurement (counterfactual minus real is small and positive), but it tests only destination coherence.

Several headline interpretations do not survive scrutiny:

- **(a):** the claim that the effect "does not track" the generator's information is an artifact of a smoothing-dependent tail. Outside it, three R1 cells follow the index at slopes near 1.
- **(b):** the holding-kind analyses rest on a mislabelled population: 173 of 177 items are also settled visibly, at short lag. B3's "none positive" is a mechanical regression artifact. Together these remove most of the support for "the effect is largest when the settling observation is the most recent one" and for "removes the simplest version" of reading 2.
- **(c):** C1 and C2 together contradict only the necessity form of the coherence account, not the objection as a whole.
- **(d):** the relevance-penalty attribution happens to be right by my decomposition, but the note does not show it, and the 0.2-per-episode bound misstates the interval.

The note, §6 of the results and the map should be revised for findings 1 to 4 before any of these statements enters the gap audit or Paper A. The remaining findings are wording, scope and bookkeeping fixes.
