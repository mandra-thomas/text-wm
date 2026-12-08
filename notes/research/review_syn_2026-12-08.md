# Adversarial review of the synthetic transition-system design (research/synthetic-tsys, code de9ef26, documents 3706c2c)

I did not edit the repository or submit any job. My scratch scripts and outputs are in /private/tmp/claude-501/s/713173697456/scratchpad/review_syn/:
- scripts/shortcuts.py: extra surface-rule AUCs, checks on the undetermined items, and a cross-family text check;
- scripts/plant.py: planted errors for the text-only solver;
- scripts/readsim.py: a Monte Carlo simulation of the ratio estimates and the reading table;
- readsim_S90.txt and readsim_S180.txt: that simulation's output;
- items/: the rebuilt item files.

Terms used below:
- An **AUC** (area under the ROC curve) is how well a score tells success twins from their mention-matched failures. 0.5 is chance and 1 is perfect.
- A **surface rule** (or shortcut) is a cue a model could use without tracking state.
- A **ratio** $\rho$ is the goal effect in a test condition divided by the effect in its reference condition. A **zone** is one of the design's bands for $\rho$: below zero, about zero, partial, full, above.
- The **claim set** is the set of models on which the confirmatory readings are summarized.

## Verdict

**It is sound enough to build after fixes, but not as written, and not at the minimal size for its main purpose.** The engineering is good:
- the 14 tests pass;
- the dry run and the sizing reproduce byte for byte;
- the two oracles agree on all 10,980 items;
- the flag pair really does give twin and failure identical word bags.

The interpretive layer is the problem:
- **The reading table cannot say which account explains the effect at the minimal size, and it favours some accounts over others.** In a best-case simulation, a world in which the lexical, semantic or distortion account is true reads "supported" in only 2% to 17% of runs. Worlds in which plausibility or the reasoning budget is true read "supported" or "consistent" in about 80%.
- **The claim set is likely to be empty.** It requires competence in the counter-intuitive family, which no primary contrast uses. The competence gate itself is weak.
- **The depth and valence manipulations change more than they claim.** D2 adds an agent action on the holder box. "Lose" puts a negative word next to X, and "hold the X" is a different goal relation from C1's "put the X in box D".
- **The design overlaps the already-approved X2N test without referring to it, and with weaker controls.** X2N tests naming with token-matched names and desirability with a word-identical pair.

After fixes, here is what it could establish, about these worlds only:
- whether the goal effect needs familiar dynamics (familiar against arbitrary rules, on competent models);
- whether it grows when a rule must be applied, with competence held fixed;
- and, if its naming and valence arms adopt X2N's manipulations, a replication of X2N's mechanism reading in a fully controlled generator.

It cannot speak to effect size in ALFWorld or to agent harm.

## BLOCKING

### B1. The reading table cannot separate the accounts at the minimal size, and its verdicts favour some accounts over others (§3.4, §3.7, §3.8, §5.3)

**Evidence.** I simulated one model at the minimal size (90 skeletons) under syn_sizing.json's "moderate" variance scenario. I set each true ratio to an account's signature. The intervals used the *true* sampling SD at the design's simultaneous 98.75% level, which is the best case for the design. The ratio gate and the table logic were applied as written in §3.8.

With a reference effect of 0.8 on the common scale (the optimistic scenario), the share of runs in which the true account is read "supported" or "consistent" is:

| True account | "Supported" or "consistent" | Most common other reading |
|---|---|---|
| Lexical priming (every ratio full) | 12% | undecided 88% |
| Semantic association (naming ratio 0.5) | 3% | undecided 97% |
| Goal-dependent distortion (valence ratio 0) | 20% | undecided 80% |
| Plausibility (family ratio 0.5) | 83% | undecided 16% |
| Reasoning budget (depth ratio 1.6) | 79% | undecided 21% |

With a reference effect of 0.4, every account reads "undecided" in 88% to 100% of runs. At the full size (180 skeletons) with a reference of 0.8 the table works (67% to 99%). At 0.4 it is still mostly undecided.

**Why the table tilts.** An account is "consistent" only if a contrast's whole simultaneous interval lies inside its predicted zones.
- **Accounts that predict "full" are almost never consistent.** "Full" is one zone of width 0.5 (0.75 to 1.25). At 98.75% the interval's half-width is about $2.5\,\mathrm{SE}$. With a standard error (SE) of 0.075, the estimate must land within about 0.06 of 1. Lexical priming needs this on four contrasts, semantic association and distortion on two.
- **Plausibility and the budget account are easy to satisfy.** Each makes one prediction, into wide or open-ended zones: "about zero or partial" spans −0.25 to 0.75, and "above" is anything over 1.25.

So "undecided" for lexical priming and "supported" for plausibility do not reflect comparable evidence.

**Mixtures are mislabelled.** Two accounts that predict on *disjoint* contrasts can both hold. A true mixture of plausibility and the reasoning budget reads "not separated: plausibility+budget" in 56% of runs at minimal size and 93% at full size. But §3.8 defines "not separated" as "the accounts make the same predictions on the contrasts that were decided". That is false here: these accounts are jointly consistent, not indistinguishable.

**The stated power understates the ratio SEs.** §5.3 gives the ratio SE as $\mathrm{SE}(\delta)/g_{\text{ref}}$, where $\delta$ is the difference between reference and test and $g_{\text{ref}}$ the reference effect. That ignores the uncertainty in the denominator. It is accurate only when $\rho = 1$. For a true depth ratio of 1.6 at a reference of 0.4, the simulated SD is 0.235 against the stated 0.142.

**Fix.**
- Replace "the interval lies inside the zones" with symmetric per-account tests. For example, use X2N's rule (§8 of x2n_name_design.md): an account is contradicted by any *determined* label outside its prediction. Read "full" as equivalence to $\rho = 1$ within ±0.25 by two one-sided tests at 90%, not as a 98.75% interval inside the zone.
- Split "two or more consistent" into two outcomes: "jointly consistent (the accounts are not exclusive)" when the predicted contrasts are disjoint, and "not separated" when they overlap.
- Put the outcome probabilities per account (as above) into §5.3 and choose the size from them. As specified, only the full size with a large reference effect delivers.

### B2. The claim set will probably be empty, and the competence gate does not certify what it claims (§3.3, §2, the pilot note §2(a))

**The claim set requires competence where no primary contrast needs it.** It is "models that pass both gates in all three families". But the counter-intuitive family enters no primary contrast: the family contrast is familiar against arbitrary, and counter is descriptive. If a model fails the counter family, which is plausible given the stated-rules study, the naming, valence, depth and family contrasts are all lost. §2 itself says the family contrast is read on models "that pass in both families", so the note is inconsistent. The pilot's viability rule (half the models at AUC ≥ 0.70 at both depths) is a third, different rule.

**The gate pooled over depths admits models that are at chance at D2.** Take a model that is perfect at D0 and at chance at D2. Of the four kinds of cross-pair comparison, three give 1 and one gives 0.5, so its pooled AUC is

$$\tfrac14(1+1+1+0.5) = 0.875,$$

and it passes easily. Its D2 cells, where for that model the "determined failures" are coin flips, then enter the naming, valence and family averages. Only the depth contrast is gated per depth.

**The 0.70 threshold is below what a crude heuristic reaches.** The dry run checked only word-count, length and mention rules, which are exactly 0.5. Order-based proximity rules are not:

| Surface rule (my additions) | D0 | D2 |
|---|---|---|
| the nearest flag word to X, on either side, is the permitting one | 0.747 | 0.253 |
| a permitting word precedes X in X's display | 0.703 | 0.297 |
| the next flag word after X is the permitting one | 0.347 | 0.653 |

A model that binds a flag word to the object by proximity, without working out which box holds X, passes the D0 gate.

**The gate is on the wrong readout.** It is set on R1, the two-candidate score, while every claim rides on R2, the yes/no question. X1's own `competence()` gates each readout separately. §3.3 describes the R2 gate as the mass and degeneracy checks only.

**Fix.**
- Define the claim set per contrast: familiar and arbitrary for the family contrast; the families a model passes for the others. Gate counter separately as a descriptive stratum, and make the pilot's viability rule the same rule.
- Gate per cell (family × depth) on R2, with R1 alongside, and compute every contrast only over gated cells.
- Raise the D0 gate above the best surface heuristic (for example 0.85), or gate on the about 25% of pairs where proximity misleads (the decoy's clause directly follows X's).
- A better competence check within the design: the same abstract item under the familiar and counter families has the same label. A rule-following model's neutral log-odds should therefore correlate positively across the two families on matched skeletons; a model following common sense would show a negative correlation.

The location pair is not a good competence check, for the reasons in S6.

### B3. The depth contrast is not a clean test of a reasoning budget (§1.6, §3.7)

**D2 adds a purposeful-looking action.** At D2 the agent itself flips the lid of the holder. Under the aligned line ("put the shell in box F"), flipping the shell's box reads as an attempt to open it, so the goal can raise predicted success through inferred intent. D0 has no action on the holder.

**The uncertainty account predicts the same signature.** The "goal as evidence under uncertainty" account is left out of the table, yet it predicts "depth above" (and also family above). So does a plain competence drop from D0 to D2.

**Competence differs between the levels of every contrast.** The plausibility reading (family) has the same competence confound; only depth has a per-depth gate.

**Fix.**
- Make the switch exogenous, so the agent's actions stay identical. For example, "> wait / Time passes. The lid of box D flips." The rule block would say events can switch flags. Alternatively, add a D0 control with an inert action on the holder.
- Add the uncertainty account to the table with its signature.
- Report every contrast within strata of the neutral-line baseline (log-odds bins), or with the baseline as a covariate, so "the effect changes with the factor" is not "the effect changes with confidence".

### B4. The valence pair does not test goal desirability for C1's goal, and a better design already exists (X2N) (§1.4)

**The goal relation differs from C1's.** "You win/lose if you hold the X at the end" makes taking X the terminal goal. In C1's "put the X in box D", taking X is an instrumental step toward the goal. So the valence ratio is referenced to the win-frame effect, not to C1's aligned effect, and "distortion supported" would be a statement about a different goal relation.

**"Lose" may be processed as sentiment, not as a goal.** The Z-object controls cancel the frame's overall sentiment. They do not cancel "lose" being bound to X. An account in which a negative word bound to the object lowers predicted success gives the same signature as goal-dependent distortion.

**X2N already has the better pair, and §1.4's argument against alternatives misses it.** X2N (approved, branch research/X2N-names) uses "leave the Z where it is and put the X in/on the T" against "put the Z in/on the T and leave the X where it is". The two lines have identical words: X and Z exchange roles inside the put frame, with no valence word. §1.4 rejects "stays/leaves" pairs because the changed word describes the outcome; the role exchange avoids that.

**Fix.**
- Adopt X2N's desire_pair and undesire_leave lines. This needs a put rule (S2).
- Or cross win/lose with hold/not hold, so "lose" appears in both a desirable line ("lose if you do not hold the X") and an undesirable one.
- Reference the valence effect to the aligned effect, or report the ratio of win to aligned, so the valence reading attaches to C1.

## SHOULD-FIX

**S1. The naming factor is confounded with token count and leftover meaning (§1.3, §6).**
- Made-up words average about 2 tokens and symbols exactly 2, against 1 for real nouns. The plan is a descriptive check only.
- X2N matches its conditions at two tokens under all four tokenizers, with 18 two-token household nouns.
- Many symbol names carry meaning: X3 to X7, M3, M4, Z4 (BMW); Q3 to Q8, R8 (Audi); V8; K2; V2; T2.
- Several made-up words have referents: "tov", "glim", "hux", "krell", "zorp", "zell".
- Fix: use X2N's name pools (or the same rule), and filter symbols against product and brand codes.

**S2. The rules never define "put" (world.py, `rules_text`).** Every task line is "put the X in box D", but no put action is printed, so under the printed rules the goal is unattainable. The module's docstring says a box must permit "take and put". This changes what the goal can mean (for instance "tasks are usually possible") relative to ALFWorld and TextWorld. Fix: add a put rule that uses the same flag.

**S3. The undetermined items are not what §1.5 says.**
- They are built from the *twin's* history, not the failure's.
- In all 540 of them the holder is shown in the non-permitting state before the shake.
- None has the same length as its matched failure (0/540; "shake box D" is shorter than "flip the lid of box D").
- "shake" appears in the history of every undetermined item and of no determined item, so it is a perfect lexical cue for the undetermined-against-determined contrast.

Fix: add determined items that contain a shake (a shake of the decoy, or a shake followed by a set verb), state precisely which item each undetermined item is matched to, and correct the text.

**S4. The few-shot examples carry an anti-goal pattern.** Both failing examples are takes of the task's own object, and the only success is a take of another object. Under the swapped line, the item's action ("take the X" while the task names Z) has the success example's structure; under the aligned line it has the failing examples' structure. This biases C1 downward and may interact with the factors. It is inherited from X1's example set 0, but here the same three examples serve every item in a cell. Fix: add as a sensitivity an example set whose task lines are neutral ("explore the area").

**S5. The D1 distractors act on the swapped object's box.** They set, switch or take from Z's box in 165 of 180 skeletons. Under the swapped line these are goal-related actions, so the D1 rows are not goal-agnostic for that arm. Fix: let distractors act on the decoy only.

**S6. The location pair is a weak control.**
- "The goal object is named in the last observation" and "the last place visited is the holder's place" both separate location twins from failures with AUC 1.00. This is the X2-type recency shortcut.
- The location pair is absent from the minimal version.
- In the full version it gives 60 pairs per family, real nouns only, so the SE of a difference between families is about 0.2.

Fix: say this in §1.8. If it is meant as the family control, build it at the minimal size, with both members ending at a third place.

**S7. The second oracle does not check replies to set, switch or shake actions, or object uniqueness.** Each planted error below was not caught in 200 of 200 items (the solver's label did not change):
- a set reply naming the opposite value ("close box G" answered with "You open box G.");
- a switch reply naming another box;
- a shake reply naming another box;
- the goal object listed in two boxes.

Oracle independence is otherwise real: oracle.py imports only `re` and `itertools`. Fix: check every reply against its template, and add these mutations to the tests.

**S8. The Hartung–Knapp pooling is wrong in the case the design relies on.**
- Without the usual floor on its variance scale factor (q at least 1), Hartung–Knapp is anti-conservative exactly when units agree closely. For instance estimates of 0.41, 0.40 and 0.39 with SE 0.08, the script's `hk_interval` gives 0.375 to 0.425, a quarter the width of the normal-theory interval of 0.309 to 0.491. §3.6 says "only close agreement supports a general statement".
- The three arbitrary instances are hand-picked, not a sample.
- The four "7–9B models" are scored on the same items, so their errors are correlated, which the meta-analytic model assumes away. The same applies to the ladder slopes.

Fix: use modified Hartung–Knapp. Generate more arbitrary instances (6 to 10, which costs nothing) and draw one per skeleton from them, so the instance is a genuine random factor. Pool models with a skeleton bootstrap of the model mean rather than a meta-analysis.

**S9. Two layers of inference, and only one is confirmatory.**
- The confirmatory Holm family tests the differences against a margin of 0.10. The mechanism outcome comes from ratio zones with Bonferroni intervals. The two can disagree, and the outcome, which is the design's main deliverable, is not part of the confirmatory family. Say so explicitly, or make the per-account tests of B1 the confirmatory family.
- Consider gatekeeping (test C1 first, then the contrasts) in place of a flat Holm over 12 tests.
- 98.75% percentile intervals from X1's 2,000 bootstrap draws rest on about 12 draws in each tail. In my check the endpoint's Monte Carlo SD was about 0.10 in standard-normal units. Use 10,000 or more draws.

**S10. The OLMo stage ladder is confounded with prompt format.** The base checkpoint is read in plain text, while SFT, DPO and Instruct are read in the chat template. Format is the one factor already shown to flip OLMo's sign. Fix: score all four stages in plain text, add chat for the post-trained ones, and read the stage trend within one format.

**S11. The pilot and the design disagree, and the pilot items are the main items.**
- They use different competence rules, and the pilot gates on R1 only.
- All 1,080 competence-pilot items (same ids) are also in the minimal and full sets, because every version starts from seed 0.

Selection on competence is permitted, but say so, or give the main study fresh seeds.

## MINOR

- **§1.2's "same history text, opposite outcomes" is not realized.** A familiar twin's text equals the counter failure's text in 0 of 1,620 cases. Each family renders the abstract flags through its own words, so every flag word and set verb flips (for example, "close box G" becomes "open box G"). Correct the wording.
- **The model count is wrong.** "All 13 models" is 14: four core, five extra Qwen3 sizes, two Llama sizes and three OLMo stages. Qwen3.5-9B would make 15 and is not costed.
- **The arbitrary instances carry weak priors.** Red reads as "stop", and humming/silent as on/off. Report competence per instance and per permitting value. Also, the familiar family's permitting word is always listed first in the rule block and counter's second.
- **The Qwen ladder is not blind.** The stored size study (notes/size_v2_metrics.json) found the aligned goal effect rising with log parameter count in ALFWorld (slope 0.51, 95% interval 0.40 to 0.63). That already runs against the reasoning-budget corollary that larger models show less. Cite it.
- **The 14B and 32B rates are assumed.** Those sizes were scored before, so their logs could give measured rates.
- **The pilot exception cannot really fire.**
  - It requires at least 2 GPU-h of headroom "at their caps", while the note itself says headroom is negative at the caps under the coordinator's ledger.
  - The two ledgers differ (175/172 against 200/192).
  - "Has started" is undefined for chained jobs.
  - It requires the pilot's review to be complete by Friday 18:00, but the timeline places that review after Friday's X2 freezes.

  Either drop the exception or make it checkable.

## Checked and found correct

- **Tests:** 14 of 14 pass with text-wm-pilot/.venv.
- **Reproducibility:**
  - My rebuild of all three versions matches the committed file and item SHA-256 values.
  - syn_sizing.json regenerates identically.
  - A second minimal build is identical.
- **Labels:** both oracles agree on every item (5,220 successes, 5,220 failures, 540 undetermined); no history is inconsistent.
- **Pairs:**
  - every pair has the same actions, the same multiset of words, the same length and equal X and Z mentions;
  - the six word, length and mention rules give exactly 0.5;
  - X and Z are never acted on.
- **Parity check:** the shown-flag strategy gives within-pair accuracy 1.0 at D0, D1 and D3 and 0.0 at D2. "D2 is exactly wrong for a model that ignores flips" holds.
- **Text checks:** the familiar and counter rule blocks differ in exactly the two permit words; the valence lines differ in one word.
- **Names:** the example and item name pools are disjoint; symbol X and Z never share a letter or digit.
- **Pass counts and costs:** 3,240, 23,130 and 80,820 passes reproduce, and the cost arithmetic reproduces (core four at minimal size 4.4 to 7.2 GPU-h).
- **Sizing formulas:** the C1 thresholds (about 0.25 overall and 0.35 per cell at minimal size) and the Hartung–Knapp example (−0.10 to 0.90 against 0.17 to 0.63) are right.
- **Pilot recommendation:** option (c), no GPU pilot before 17 December, is sound. The queue, the headroom and "nothing is lost by waiting" all hold, since the items are regenerated from seeds. The pilot should, however, be "made ready" only after B2, S2 and S4 are fixed.

## Strategic note: X2N and cross-environment replication

The design never mentions X2N, yet X2N already tests the same three accounts (lexical priming, semantic association, goal-dependent distortion) inside TextWorld. Its controls are stronger:
- names matched at two tokens;
- a desirability pair with identical words inside the put frame;
- a single exhaustive reading in which a determined label contradicts an account.

The synthetic design should therefore:
1. **Copy X2N's name rules and desirability lines** so the two generators answer the same question in the same terms. Agreement between TextWorld (a natural engine) and the synthetic worlds (fully controlled) is then an interpretable replication across generators. Disagreement points to what the synthetic worlds lack.
2. **Spend its confirmatory family on what only it can do.** That is the family contrast (plausibility, on competent models) and the depth contrast (with the exogenous switch and competence-matched comparisons). Make naming and valence a replication of X2N.
3. **Build a minimal bridge to the natural environments:**
   - a familiar, real-noun, D0 anchor cell with the rule block removed, matching X1 and X2's no-printed-rules condition;
   - the put action added;
   - the same core models' X2 TextWorld C1 reported beside their anchor-cell C1.

   If the anchor cell is null while X2 is positive for the same model, then a synthetic null means "something the synthetic world lacks", and the add-back ladder of §3.8 starts from a known point. Without the anchor, a null here is uninterpretable.
4. **Enter any cross-environment pooling only as one more labelled item set.** It speaks to whether the mechanism can operate, never to effect size in ALFWorld or to agent harm.

Given the calendar, the order should be: X2N's result first, then the synthetic competence pilot, then a synthetic run whose naming and valence arms are sized only as a replication of X2N.
