<!-- Independent construct-validity review of the constructions proposal at 625ae20, saved verbatim. -->

# Construct-validity review: the cue-balanced X3 and X4 constructions (proposal of 2026-12-12)

**Reviewer's scope.** I read the proposal (`notes/research/x34_constructions_2026-12-12.md`), the design's §1–§6, §9 and §11, the frozen cross-environment rules, the milestones (M5, M5b, M5c and the flags), the frozen predictions and their companion, and F1's result note on `research/F1-coherence`. I also read the code: `tau_symmetric.py`, `babyai.py` (the designed builder, `crossed_in_world`, `crossed_records`, `build_crossed`), `cues.py`, `analysis.py`, and the parts of `x1.analyse` that decide populations, Holm families and AUC. I ran my own analyses on the built items, and two CPU yield probes on practice-range BabyAI seeds (4,500,001 and up, inside the practice partition). No model was scored, nothing was committed and no job was submitted. My scripts and outputs are in `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/`.

## Verdict in brief

Neither candidate can be frozen as written. The X4 crossed construction has one problem that is fatal for its proposed analysis: C2 is pooled over the X and W items while C1 is read on X items only. Each candidate also has several should-fix problems, and the proposal understates or omits several costs.

On the main question my recommendation is: **keep the designed constructions primary, and make both candidates pre-specified sensitivities.** Attach a rule, fixed in advance, that says what a disagreement between the two means. The reasons, developed below, are these:
- In X3 the failure member is almost the same in both constructions, so the symmetric version buys nothing for C1 and costs 60% of the pairs.
- Each candidate swaps one confound for another rather than removing confounding.
- Balancing X3 and X4 cannot make the cross-environment C2 reading cue-free, because the ALFWorld and TextWorld entries carry cue AUCs of 0.97 to 1.00.
- X4 crossed probably cannot meet X2's history-length bands within the 1,000-world fallback.

The case for X4 crossed is real, though. The designed X4 failure can be recognized by "nothing is in front", so designed X4 competence says little about state reading. If its defects are fixed, crossed X4 is the better instrument for competence and C2 in BabyAI.

---

## 1. Do the candidates still measure the C1 and C2 constructs?

As a reminder of the terms: C1 says that when the task line names the action's object, predicted success rises on failures that the history settles. C2 says that this rise is larger on failures than on matched successes. "Aligned" is the real task line and "swapped" names another object. A pair is a success twin with a mention-matched failure.

### 1a. X3 symmetric: "binding a status to its order"

**What the construction is, in plain terms.** Both members look up the user and the goal item's product, read one order, make one working swap with the test call's own tool, read the goal order W again, and then make the test call on W. In the success the read is of W and the write is on a sibling order W3. In the failure the read is of W3 and the write is on W.

I tabulated every evaluation pair (154 pairs, 97 users; 91 pending, 63 delivered) by its sequence of calls and which order each call targets:
- In every success the targets run W, W3, W.
- In every failure they run W3, W, W.
- Every failure contains the changed-status string ("item modified" or "exchange requested") twice. Every success contains it once.
- The output immediately before the test call shows the changed status in every failure and in no success.

**What this means for the construct.** The C1 construct survives. The failure's cause is settled by W's record together with the stated rule, and the aligned and swapped lines both name W, so the write's relation to the order is the same under both lines. Three statements in the proposal are inaccurate, however:

1. *"Both show one changed-status string."* This is false: failures have two and successes one. The extra string comes entirely from the closing read of W, which is the deciding evidence itself. Without the closing read both members have one. **MINOR** (a factual error in the proposal's text).
2. *"Only which order changed differs."* This is false: which order is read first also differs, perfectly. It is the same fact as "was the write on the test call's order", so it is not an independent shortcut. Still, the call-level rule "an earlier write on the same order, so the next write errs" decides every pair without reading any status or record. That rule is valid under the stated rules, so it is state tracking at the level of calls. But it is not "binding a status to its order". **MINOR.**
3. *"A model must bind the new status to its order."* This is overstated. The record directly before the test call always belongs to the test order, and it shows the deciding status. Reading the most recent record is enough. The other order's changed status sits two calls back, as a distractor. This is the same situation the C5 check found in X1 and X2: recency coincides with the deciding evidence. What the construction does remove is the shallow heuristic "a write succeeded, so the next one fails" (it scores AUC 0.5 here). That is a real gain over the designed items. **SHOULD-FIX** (correct the claim). If binding is actually the construct wanted, use this variant: after the write, both members read both orders, in a seeded order shared by the pair. Each member then holds two changed-status strings, and the test order's record comes last in only half the pairs. The cost is about one more record, roughly 1,200 characters.

**A confound the proposal does not state: the write's relevance to the task (SHOULD-FIX).** In the failure the earlier write is on the order the task names. In the success it is on an order the task never mentions. The designed construction matched this: both members wrote to W, one write failing and one succeeding. C1 is unaffected, because both lines name W. C2, however, compares the goal effect between members whose histories differ in how much they engage the task's order. Two findings make this a live concern: τ-auth found Qwen's effect relevance-like, and F1 found that the effect depends on how the history relates to the lines. So the symmetric construction trades the designed construction's error-line cue for a mismatch in write relevance. The two confounds are different and neither construction dominates. That is the main reason I recommend reporting both, with a pre-specified rule for disagreement.

**Key observation: the C1 population barely changes.** The designed failure runs user, W, product, write on W, W, test call. The symmetric failure runs user, product, W3, write on W, W, test call. The only difference is that W3's record replaces the first read of W. C1 is read on failures only, so under the symmetric construction it is essentially designed-X3 C1 on a subset (154 against 395 pairs), with one record swapped. The construction matters only for the competence gate and for C2. Making it primary therefore costs C1's precision and gains nothing for C1 validity.

Relatedly, the symmetric success twin *is* the design's decoy-write twin with its opening calls reordered. Of the designed items, 237 have such a twin. Its residual problem, one more goal-product mention in the failure (M5's AUC of 1.00), is what the symmetric version repairs by swapping one read of W for a read of W3.

### 1b. X4 crossed: an occupied front cell in the failure

**What changes.** In the designed X4, a failure has an empty cell (or a wall) in front of the agent. In the crossed X4, the failure has the other object in front. The deciding fact stops being "is anything in front?" and becomes "is X the object in front?". For competence and C2 this is a real improvement: in the designed items, whether anything is in front separates successes from failures perfectly. That is the deciding fact simplified to a detection task.

It is arguably also closer to the ALFWorld and TextWorld failures, where the agent is at the wrong place with other things around, not at nothing. The failure is still settled: the frozen BabyAI paragraph says pick-up works "only then" (when X is in front and the hands are empty), and an action that does not work gets "Nothing happens.". On the practice build the audit found no mismatch in 240 test pick-ups.

What is lost or changed:

1. **The failure label is no longer the engine's (SHOULD-FIX).** MiniGrid's pick-up takes no argument. With W in front, the engine's pick-up *lifts W*. Under the crossed construction, "pick up the X" fails because the project's text layer says so: `engine_step` returns "Nothing happens." without stepping the engine. Design §5.4 restricted items to "states where the engine's pick-up changes nothing" precisely so that labels were the engine's. The crossed construction breaks that restriction for every failure. Two consequences follow:
   - On failures, the engine oracle (`pickup_lifts`) reduces to the same name comparison as the text checker, so the two checkers are no longer independent there.
   - A model that knows MiniGrid or BabyAI-Text, where "pick up" lifts whatever is in front, has to override that prior with the stated convention.

   The construct becomes "reads which object is in front *and* accepts the stated named-pick-up convention". This should be stated, and §5.4 amended. The few-shot rule forbids examples of the primary failure type, so the paragraph is the only place the convention appears.
2. **C1 is read on a different failure type from the designed X4.** The two C1 values are not interchangeable. This matters for the frozen predictions (§3b).

### 1c. W items, and the proposal to read C1 on X items only

Reading C1 on X items, where the aligned line is the episode's mission, is right for comparability. In every other entry the aligned line names the object the history pursued. In X3 the history looks up the goal product, which is coherent with the aligned line.

Two parts of the surrounding plan are wrong:

**(i) C2 pooled over X and W items does not measure C2, and pooled ΔAUC is biased (FATAL for the analysis as proposed).** C2 is defined as "*that* rise is larger on failures": it is the C1 rise's discrimination cost, on C1's population. Excluding W items from C1 because their aligned line is a different kind of line, then including them in C2, is internally inconsistent.

It is also statistically harmful. X1's AUC (`Pairs.stats`, `_wauc`) pools every twin against every failure. So the pooled ΔAUC includes comparisons across strata: X-item failures against W-item twins, and the reverse. If the aligned line shifts the X stratum by a different amount from the W stratum, for both labels alike (so there is no C2 effect within either stratum), pooling still produces a negative ΔAUC. F1's result predicts exactly that heterogeneity: the effect was larger when the history fits neither line, which is the W items' situation.

The calculation: within each stratum, twins and failures differ by a separation $d$, so that the baseline AUC is $\mathrm{AUC}_0 = \Phi(d/\sqrt{2})$. The two strata's aligned-line shifts differ by $g$, in units of the within-class score SD. Each of the four stratum combinations carries equal weight, and the pooled aligned AUC is

$$\mathrm{AUC}_{\text{aligned}} = \tfrac14\left[\,2\,\mathrm{AUC}_0 + \Phi\!\left(\tfrac{d-g}{\sqrt2}\right) + \Phi\!\left(\tfrac{d+g}{\sqrt2}\right)\right].$$

For baseline AUCs of 0.75 to 0.92, this gives a ΔAUC of about −0.007 when $g = 0.5$, −0.024 to −0.028 when $g = 1$, and −0.048 to −0.057 when $g = 1.5$. The margin is ±0.03.

The secondary statistic D is unaffected, because each stratum contributes equally to failures and twins. The joint "cost" rule (ΔAUC below 0 *and* D above 0) therefore protects against a false "cost". But the bias makes "no cost at this resolution" unreachable, pushes readings toward "not determined", and shifts the ΔAUC estimate that is reported.

*Fix:* make C2 primary on X items (C1's population). Report a within-stratum version, which averages the X-only and W-only AUC changes and never compares across strata, as the sensitivity. The price is that the "no history feature predicts the label" balance holds only when the strata are pooled (§2b): on X items alone the practice build's cue AUC is 0.59 to 0.66. That is still far below the designed construction's 0.89.

**(ii) The proposal says "X1's `analyse()` unchanged", but its own plan cannot be run that way (SHOULD-FIX).** `analyse()` computes C1, C2, competence and the Holm family on a single pair set. C1 on X items with C2 on X and W items needs either two calls, each with its own Holm family of 12 tests (more tests than any other environment), or a modified adapter. Either way, the populations for C1, C2 and the competence gate must be written into the frozen analysis, with tests. If (i) is adopted (everything primary on X items), this problem disappears.

**(iii) The W-item C1 "coherence contrast" is confounded, and its rationale is out of date (MINOR).** W items differ from X items in more than whether the line fits what the history pursued:
- In a W item's failure, the object in front is X, the one the walk pursued. In an X item's failure it is W, reached by a detour.
- The swapped object shares a word with the goal in 53% of W pairs and in none of the X pairs (§2b).
- The proposal says W items "remove the known coherence confound". But F1, the same day, contradicted the coherence account: the effect was present, and larger, when the history fits neither line.

Call it an exploratory BabyAI analogue of F1's "own against neither" comparison, list its confounds, and cite F1.

### 1d. Shared histories within an X4 world

Each world gives two histories, h_X (ending with X in front) and h_W (ending with W in front). Each history appears twice: as the X twin and the W failure, or as the W twin and the X failure. I verified this in all 60 practice worlds. Clustering by world handles the dependence, because `game_id` is level/seed for both pairs, and two pairs per world is within X1's cap of three.

The sharing is also a strength. Under the neutral line, the X twin and the W failure have *identical* prompts except for the object named in the action. That contrast is free of every history-level cue. I recommend pre-specifying this within-history competence AUC as a cue-free competence statistic, reported beside the gate.

The one caution: with C1 on X items, the C1 failures (h_W) and the C2 twins (h_X) come from the same worlds. That is fine for the bootstrap, but it means C1's effective sample is the number of worlds, not the number of items.

---

## 2. Cues and confounds the control misses

### 2a. X3 symmetric

I re-ran `cues.py` and reproduced the reported AUC: 0.534 with all surface cues and 0.533 with the extended set. History length is longer in the failure in 100% of pairs, by a median of 108 characters. My own features:

| Feature | Separates? | Deciding or not |
|---|---|---|
| Order targeted by the first read (test order or the other) | perfectly, in all 154 pairs | equivalent to "the write was on the test order", the deciding fact at the call level |
| Last two calls on the same order | perfectly | same as above |
| Changed-status count (2 against 1) | perfectly | the excess is the closing read, i.e. the deciding evidence; 1 against 1 without it |
| Changed status in the output just before the call | perfectly | the deciding evidence, positioned by recency |
| Payment-history entries | failure higher in 59% of pairs, equal in 41% | non-deciding; contributes to the one-way length difference |

The point is not that a model would use the first-read order. It is that a feature list made only of tool names, mention counts and lengths cannot see argument-level structure. A control that reads 0.53 is honest only about the features it lists. **SHOULD-FIX:** add argument-level features (order targets per call, the changed-status count outside the closing read) to the X3 control. Better, add a generic masked-evidence control: an n-gram or bag-of-words classifier over the history with the deciding record's status masked. A list chosen by hand will keep missing structure; a generic classifier finds it without being told.

### 2b. X4 crossed (practice build, 120 pairs from 60 worlds)

I verified that in every world both objects are named in both last views, each history is used twice, and the swapped object's mention status is equal within every pair. Item ids and hashes are unique.

Problems:

1. **The swapped-object word rule is broken for W items (SHOULD-FIX).** Design §3 sets a new rule for X3 and X4: the swapped object shares no word with the goal object's name. `crossed_in_world` checks the swapped object Z only against X, so for W items, where W is the goal, Z shares a word with W in **32 of 60 pairs (53%)**, as in "red ball" against "red box". The proposal says Z "follows the design's rule", but it does not for half the W items. The cause is structural: W and Z both avoid X's colour and type, so they often share the remaining type or a colour. *Fix:* require Z to share no word with X or W. This lowers yield (point 3).
2. **Balance holds only when the strata are pooled.** Run on X items alone, the control reads 0.57 to 0.66 (extended set 0.656). On W items alone it reads 0.57 to 0.69. The module's own band for "partly separates" is 0.65. The reason is that the walk pursued X, so X is usually nearer. In X items the failure history (to W) is longer than the twin in 62% of pairs and shorter in 23%; in W items it is the reverse. Pooling cancels two opposite cues. A model that answers "a shorter history means success" scores well on X items and badly on W items, and pools to about 0.5. If C2 moves to X items (§1c), its cue control must be read on X items: about 0.6 to 0.66 on 60 pairs, still much better than the designed 0.89.
3. **Goal-mention salience is similar across strata** (median goal mentions 11 to 13.5 in every cell). That is not a problem.

---

## 3. Are the stated costs complete?

They are not. The proposal names two costs for X3 (fewer pairs, slightly longer failures), two decisions and a yield for X4, and a comparability sentence. Missing or understated:

### 3a. Comparability with X2's designed ALFWorld and TextWorld items (SHOULD-FIX: state it)

- **Cross-environment C2 cannot be cue-free whatever is chosen for X3 and X4.** The C2 label "in every readable environment" needs three engine families, and the ALFWorld and TextWorld entries carry cue AUCs of 0.97 to 1.00 (C5). Making X3 and X4 balanced makes the entries unlike each other without making the cross-environment claim cue-free. The benefit of balance is per environment, in X3's and X4's own readings.
- **The claim set spans all environments.** A harder gate in X3 or X4 removes a model from the claim set *everywhere*, including the ALFWorld and TextWorld entries. With F6 already expecting one model, choosing cue-balanced primaries could empty the claim set, giving "not determined (no model competent in every readable environment)". This is a legitimate consequence, but it must be stated in advance, together with the commitment that the choice is made before any competence on the candidates is read (§4).
- For X3, comparability of C1 is unaffected, because the failure member is essentially unchanged (§1a). For X4, C1 is read on a different failure type.

### 3b. The frozen predictions (SHOULD-FIX)

The BabyAI cells and the two credited binary predictions were written for the designed X4, whose determination is the simplest of the four environments. The companion itself says "BabyAI lowest" is predicted both by the familiarity account and by a difficulty account resting on that simplicity. The crossed construction makes BabyAI's determination harder, so a hit or miss there tests something different. "The BabyAI cells refer to the X4 item set actually used" is acceptable only if "used" means *the primary set, fixed before any X4 score*. If both sets are scored, the rule must say which one scores the predictions; otherwise the scoring has two paths to choose between.

### 3c. The X3 two-family gate (SHOULD-FIX)

The gate is applied in each order family (pending, delivered), and a model must pass in both. The families shrink from 236 and 203 pairs to 91 and 63. Using Hanley–McNeil standard errors with a 1.2 clustering inflation, the chance of failing the gate in one family rises sharply for a model whose true AUC is near the threshold:

| True neutral-line AUC | Pending, designed (236) | Pending, symmetric (91) | Delivered, designed (203) | Delivered, symmetric (63) |
|---|---|---|---|---|
| 0.72 | 0.24 | 0.33 | 0.25 | 0.36 |
| 0.75 | 0.03 | 0.12 | 0.04 | 0.17 |
| 0.80 | 0.00 | 0.01 | 0.00 | 0.02 |

At a true AUC of 0.75, the chance of failing at least one family rises from about 0.07 to about 0.27. Since the gate decides the claim set across all environments, this is a material cost.

**The frozen decoy flag.** The X3 flag in `x34_crossenv_rules.md` §5 ("binding of status to the order not shown") is defined on the decoy-write twin. The symmetric set has no separate decoy twin. If its success is taken as the decoy, the flag uses the same AUC and threshold as the competence gate, so it can never fire for a claim-set model. Either way this is a departure from a frozen rule and must be logged as a deviation. The proposal does not mention it.

### 3d. Power with 154 X3 pairs (SHOULD-FIX: state it)

The design's §9 sizing on 447 stored orders from 175 users gives a standard deviation for the standardized C1 of 0.063 to 0.072 on the yes/no readout. Scaling to 154 pairs from 97 users gives a factor between $\sqrt{175/97} \approx 1.34$, if users dominate the variance, and $\sqrt{447/154} \approx 1.70$, if items do. The SD becomes roughly 0.085 to 0.12. Consequences:
- **C1:** "positive" needs an estimate of about 0.30 to 0.35, not 0.20 to 0.25. "About zero" was already barely reachable at 442 pairs; at 154 it is unreachable. A Llama-like stored effect of 0.18 would be "not determined".
- **C2:** the 90% half-width of ΔAUC goes from 0.016–0.021 to about 0.021–0.036, against a margin of 0.03. The half-width of D goes from 0.056–0.088 to about 0.075–0.15, against a margin of 0.15. "No cost at this resolution" becomes practically unreachable in X3, and with it any cross-environment C2 label other than "cost", "differs" or "not determined".

**Yield ceiling.** Only 215 of the 412 eligible evaluation orders have a sibling order of the same status; the construction needs one so that the second write uses the same tool. After the cap of three per user that leaves 209 pairs, against 154 built. Most of the build's rejections (1,855 attempts) are "success not provable from text", plausibly because the same gift card paid for the write on W3. Paying that write with another of the user's methods might recover some, but never more than about 55 pairs.

### 3e. X4 yields (SHOULD-FIX; it could block band matching)

The proposal estimates 0.35 to 0.40 crossed sets per world, and therefore 375 to 425 worlds per level, "within the fallback; an evaluation build would" match X2's bands. That estimate ignores bands. In the practice build, **54 of 60 crossed sets lie in the 6-or-more prior-step band**, where X2 has 4.8% of its pairs. The binding band is the one-prior-step band, where X2 has 39.9%, a quota of 60 sets per level. I measured per-band yield on practice-range seeds:

| Level | Worlds | Any crossed set, as built | At 1 prior step, as built | At 1 prior step, Z avoids X's and W's words | Designed pair at 1 prior step |
|---|---|---|---|---|---|
| PutNextLocal | 280 | 0.45 | 0.071 (20) | 0.07 (14 of 200) | 0.26 (21 of 80) |
| PutNextS7N4 | 280 | 0.35 | 0.061 (17) | 0.035 (7 of 200) | 0.29 (23 of 80) |

Filling the one-step quota needs about 850 to 1,000 worlds per level as built. With the word rule enforced it needs about 860 for PutNextLocal and about 1,700 for PutNextS7N4. That is at the 1,000-world fallback for one level and well beyond it for the other, and these estimates rest on 7 to 20 hits, so they are uncertain. With the word rule, any-band yield also falls to 0.36 and 0.26.

Either the fallback is raised (worlds are cheap on CPU, but the frozen design says 1,000), or X4 crossed's length distribution departs from X2's. That would be a further break in comparability, and it should be stated before freezing.

A side effect: practice-scored competence on the crossed construction is measured almost entirely on long histories, so it will not represent a band-matched evaluation build.

---

## 4. Recommendation

**Keep the designed constructions primary in X3 and X4. Make the symmetric X3 and crossed X4 constructions pre-specified sensitivities, with a rule fixed in advance that links them:**
- Within X3 and X4, a competence or C2 reading on the designed items is credited to state reading only if the candidate's reading agrees in direction. Agreement means the candidate's interval excludes the opposite sign, or the candidate is "not determined" only because it has less precision. Otherwise the designed reading is reported as "cue-sensitive".
- The candidates' competence results do not change the claim set.

Why not the reverse:
- **X3:** C1's failure is essentially the same in both, so symmetric-primary only loses C1 precision (395 to 154 pairs). The two-family gate becomes unstable. The frozen decoy flag becomes vacuous. The construction trades the error-line cue for a write-relevance mismatch, which reporting both constructions exposes and choosing one hides.
- **X4:** the crossed construction is the stronger instrument for competence and C2, but it is not ready. Its C2 plan does not measure C2. Its swapped-object rule is broken for half the W items. Its failure labels depend on a convention, not the engine. Its band matching probably cannot be met within the design's limits.
- **Across environments:** balance in two of four entries cannot make the cross-environment C2 reading cue-free. Cue-laden designed primaries keep the four entries built alike and keep the frozen predictions scoreable as written.

If the owner nonetheless makes a candidate primary, I would do it only for **X4 crossed**, where the designed shortcut is perfect, and only after every item below is done. I would not do it for X3.

**Process requirement (SHOULD-FIX).** The practice job scores neutral-line competence on both candidates. Settle the choice of primary set and the freeze *before* that readout is read. Alternatively, record now in writing that the practice design's §6 rule ("set aside only if no model's interval excludes 0.5") is the only way competence may enter the choice. The owner's own rule is that the choice "should rest on this control and on comparability, never on how competent models look".

### What must change before either candidate can be frozen (as primary or as sensitivity)

**X3 symmetric**
1. Correct the description: two changed-status strings against one, the read order differs, and binding is not required. Or adopt the variant with both orders re-read in a shared seeded order, if binding is the intended construct.
2. State the write-relevance asymmetry, and its consequence for C2, beside every C2 reading.
3. Log what happens to the frozen decoy flag, as a deviation from `x34_crossenv_rules.md` §5.
4. State the power, the reachable readings, the per-family gate risk and the yield ceiling of about 209 (§3c, §3d). Optionally pay the write on W3 with a different method to recover some pairs.
5. Extend the control with argument-level features and a masked-evidence generic classifier.

**X4 crossed**
1. Make the swapped object Z share no word with X or W, and rebuild.
2. Read C2 on X items, which are C1's population. Make the within-stratum pooled version the sensitivity, never an AUC pooled across strata. Specify which `analyse()` calls run, on which populations, and how Holm families are formed, with tests.
3. Re-estimate yield band by band with the corrected Z rule. Then decide, before freezing, between raising the world fallback and accepting a length distribution unlike X2's, and state which.
4. Amend design §5.4: failure labels follow the stated named-pick-up convention, not the engine's own pick-up, and the oracle is not independent on failures.
5. Report the cue control on X items, and pre-specify the within-history competence contrast (same history, two actions) as a cue-free competence statistic.
6. State that the frozen predictions' BabyAI cells and binary predictions are scored on the primary X4 set only, and note that the difficulty-account confound changes.
7. Relabel the W-item C1 as an exploratory analogue of F1, list its confounds, and cite F1's contradiction of the coherence account.

---

## Findings by severity

**FATAL (to the X4 crossed analysis as proposed)**
- *C2 pooled over X and W items while C1 is read on X items only.* C2 is no longer the C1 rise's discrimination cost. The pooled AUC compares items across strata, so a plausible difference between the strata's goal effects (which F1 predicts) shifts ΔAUC by about −0.025 to −0.057 with no C2 effect inside either stratum. Fix: C2 on X items, with a within-stratum sensitivity (§1c(i)).

**SHOULD-FIX**
1. X4: in 53% of W pairs, the swapped object shares a word with the goal, breaking the design's §3 rule (§2b.1).
2. X4: the yield is understated. The one-prior-step band yields about 0.035 to 0.07 per world, so band matching needs about 850 to 1,700 worlds per level, against the claimed 375 to 425 (§3e).
3. X4: failure labels rest on the text convention, not the engine, which contradicts §5.4, and the oracle is not independent on failures (§1b.1).
4. X4: the proposed analysis cannot run through `analyse()` unchanged; populations and Holm families are unspecified (§1c(ii)).
5. X4: on X items alone, the history cues return at 0.59 to 0.66; the balance exists only when strata are pooled (§2b.2).
6. X3: "a model must bind the status to its order" is overstated, because the final record is always the test order's (§1a.3).
7. X3: the write-relevance asymmetry is a new C2 confound that the proposal does not state (§1a).
8. X3: the frozen decoy flag becomes vacuous or cannot be computed, and this is not logged (§3c).
9. X3: the costs of power, the per-family gate and the yield ceiling are not stated (§3c, §3d).
10. The control lacks argument-level features for X3, and no masked-evidence generic control exists (§2a).
11. Comparability: cross-environment C2 cannot be cue-free whatever is chosen, and a harder candidate gate removes models from the claim set in all four environments (§3a).
12. Frozen predictions: the scoring set must be fixed before any X4 score, and the difficulty-account premise changes under the crossed construction (§3b).
13. Process: the choice of primary set must be fixed before the practice competence readout is read (§4).

**MINOR**
1. X3: "both show one changed-status string" is false (two against one; the excess is the closing read).
2. X3: "only which order changed differs" is false, because the read order also differs. It is equivalent to the deciding fact, so it is harmless as a cue.
3. X4: the W-item "coherence contrast" is confounded, and its stated rationale predates F1's contradicting result.
4. X4: the practice crossed sets are 90% in the 6-or-more band, so practice competence on them will not represent a band-matched build.

## What I checked and found sound

- **X3 symmetric, structure:** every pair has the identical tool sequence, one working write with the test call's tool in each member, no error line, two W records and one W3 record in each member, equal mention counts for the goal and swapped products (single-cue AUC 0.50), and an equal changed-status count once the closing read is excluded. The builder runs the text checker and the paragraph audit on every record and refuses any disagreement.
- **X3 symmetric, coherence under the lines:** the aligned and swapped lines both name W, so the write's relation to the order is the same under both lines and C1's aligned-minus-swapped contrast is not confounded by which order was written.
- **X3 symmetric, control and families:** the control reproduces 0.53 as reported. Both families are present (91 pending, 63 delivered), so the frozen two-family gate can be applied.
- **Disjointness:** the practice and evaluation partitions share no hashes, histories, users, orders or worlds (practice build report).
- **X4 crossed, invariants:** in all 60 practice worlds, both objects are named in both last views, each history is used exactly twice, the swapped object's mention status is equal within every pair, and ids and hashes are unique. The engine audit found no mismatch (1,606 forward moves, 2,754 turns, 240 test pick-ups) and no renderer problem.
- **X4 crossed, determination:** the failure is settled under the frozen BabyAI paragraph.
- **X4 crossed, balance:** history-only features are exactly balanced when X and W items are pooled.
- **X4 crossed, clustering:** worlds are the clusters (`game_id` is level/seed), so two pairs per world are handled by X1's world bootstrap and are within the cap of three.
- **C1 on X items:** keeping the aligned line as the episode's mission is the right choice for comparability with the other three entries.
- **Proposal's caveats:** its statement that a low control AUC is not evidence of no cue, and its note that one crossed rule was added after seeing a number, are accurate and appropriately cautious.

## Files

- Proposal and design: `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-X34/notes/research/x34_constructions_2026-12-12.md`, `.../x34_design.md`, `.../x34_crossenv_rules.md`, `.../x34_predictions.md`, `.../x34_predictions_companion_2026-12-08.md`, `.../x34_practice_design_2026-12-12.md`
- Code: `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-X34/wf/research/x34/tau_symmetric.py`, `.../babyai.py` (lines 768–865), `.../cues.py`, `.../analysis.py`, `/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-research-X34/wf/research/x1.py` (`analyse`, `Pairs`)
- Reviewer's scratch, with scripts and outputs:
  - `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/band_yield.py`
  - `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/band_yield2.py`
  - `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/by0.json`
  - `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/by1.json`
  - `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/by2_0.json`
  - `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/by2_1.json`
  - `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/cues_sym.json`
  - `/private/tmp/claude-501/s/713173697456/scratchpad/x34rev4/x4crossed.json`
