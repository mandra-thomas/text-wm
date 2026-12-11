# SI2 methodological review (independent, adversarial; repo at 922d6e8, read-only)

## Verdict

**Do not freeze as written; freeze after fixes 1 to 5.** The primary test does not test the claim it licenses. It compares an arm only with the natural arm and with one parametric curve (a uniform logit shrink), never with the arm's own control. "Selective removal" can therefore be declared for extra exposure, for better history reading, or for an explicitly non-selective arm. In the pilot's real data the non-selective arm NSEL@1 has the *highest* selectivity advantage of all seven arms. The test's error rate under the authors' own null is 12 to 15% at a moderate shrink, not 5%. Two protections in the frozen SI design (disjoint confirmatory seeds; non-inferiority plus the duplication control inside the claim) were dropped without saying so. Finally, the gate allows the study to proceed when the supported set has no dependence, which prior data suggest is likely. The consistency penalty then has almost nothing to act on, and the held-out reading is not a test of it. The leak-free logging and the pairing are mostly sound. The fixes are to analysis code, seed allocation and wording, plus one CPU probe set; they need no new training method.

## CRITICAL

**1. CRITICAL. The primary claim fires for non-selective arms, because no control enters it.**
*Problem.* The note says the claim holds if $R_X>0$ and $A_X>0$, both against N (section 7; `analysis2.primary`, l.249; `reading`, l.227-236). The comparisons that isolate selectivity (CON/NCON, AUX/AUXDUP, SEL/DUP) are exploratory, at 3 seeds. Section 3's own rival "Extra exposure: the controls match the intervention" predicts exactly the same primary rejection. So does sharper reading of lock replies.
*Evidence (computed on the pilot archive with SI2's `shrink_advantage`).*
- NSEL@1 (copies drawn without regard to settledness): removal 0.156 (p = 0.019); A = +1.82 margins, positive in all three seeds (0.0069, 0.0005, 0.0055 nats), p = 0.080 at only n = 3. With that same mean and spread, the A test at n = 8 gives p = 0.005, so "Selective removal" would be the reading. SEL, the selective arm, has A = −0.51 margins. The index ranks the non-selective arm above the selective one. (Three seeds, so this is a warning and not a measured rate; the next item does not depend on noise.)
- Planted counterexample: take the pilot's N, leave its task effect in nats *entirely unchanged*, and move its settled-twin predictions toward the right answer by 4 nats (pure history reading). Result: removal 0.19, 0.14, 0.09 and A = +2.1, +2.3, +3.6 margins across the three seeds. The primary reads this as selective removal.
*Fix.* Put the control inside the confirmatory claim, at full seeds. For CON: $R>0$ against N, **and** $A_{CON}-A_{NCON}>0$ (paired by seed). For AUX the same against AUXDUP. Run NCON and AUXDUP at every confirmatory seed. Pay for it by cutting exploratory arms (for example DUP, NSEL). 5 arms × 8 seeds + SEL, RND × 3 = 46 runs, against 45 now. If that cannot be afforded, rename the claim to "less dependence than N at a smaller cost than uniform scaling" and state that it does not establish selectivity. Also require that the removal holds in nats, or report "removal through better-read history (probability only)".

**2. CRITICAL. The uniform-scaling advantage is biased upward by seed noise; the type-I rate is 2 to 3 times nominal.**
*Problem.* Matching $\alpha_X$ per seed passes the seed noise in both dependences into $G_N^{(\alpha)}$. G is concave in $\alpha$ with an interior maximum (pilot: near 0.7, 0.8 and 1.1 for seeds 0, 1, 2), so noise in $\alpha$ lowers the comparator on average (Jensen) and A is positive with no selectivity. Factors up to 4 make it worse ($G_N$ at $\alpha=3$ is −0.106, −0.068, −0.023 nats).
*Evidence.* (a) Treating one natural seed as the "arm" and another as N: A is positive in 5 of 6 pairs, mean +0.71 margins. (b) The authors' null re-implemented in closed form (seed noise as scale factors on settled and unsettled effects, so $\alpha$ is exact; their small probe-level noise omitted; 20,000 studies per cell, n = 8):

| Null shrink | Noise | Error rate at 0.05 | Error rate at 0.0125 (Holm's first step, nominal 0.0125) |
|---|---|---|---|
| 0.6 | near pilot | 0.151 | 0.023 |
| 0.6 | half pilot | 0.139 | 0.029 |
| 0.6 | near pilot, settled/unsettled noise correlated 0.8 | 0.116 | 0.016 |
| 0.3 | near pilot | 0.064 | 0.018 |
| 0.9 | near pilot | 0.015 | 0.001 |

`SI2_type1.py` at 300 replications has a standard error of 0.013 and never reports the Holm levels or the family. Its null is also the comparator itself, so it cannot reveal problem 1. Section 7.1 is blank.
*Fix.* Match once per arm (one $\alpha$ from seed-mean dependences, then paired G differences, bootstrap or jackknife over seeds), or calibrate the critical value by simulation. Report the rate at 0.05 and 0.0125 with at least 5,000 replications, over a fine grid of shrinks including 0.4 to 0.8 and 1.0, and add non-uniform nulls (the pilot's NSEL arms; extra-exposure and history-reading nulls). Fix a maximum acceptable rate in the note now.

## MAJOR

**3. MAJOR. The likeliest outcome makes the study uninformative, and no rule covers it.**
*Problem.* Where settled steps are supported, N ignores the task line: pilot 0.007 on reploc; B's same-information arm, settled shift 0.002 and 0.007. SI2 now gives the lock family that support. If `sup` fails existence but `ho` passes, the gate still opens (`stage1_gate`: either set). Then CON's penalty is applied only where N is already invariant, so its loss is near zero and CON is close to N by construction. "Little removal on held-out" would be read as "mechanism-specific" or "not determined" when the intervention was never exercised. 
*Related.* The pilot's 0.19 was not weak reading but reversed reading: twin AUC 0.183 to 0.187 (N predicted *lower* success after "unlocked"). All power figures come from that regime.
*Fix.* (a) Pre-register: if `sup` fails existence, CON|ho is reported as "penalty not exercised", not confirmatory. (b) Log the consistency loss over training for CON, and the same quantity un-backpropagated for N, so exercise is measurable. (c) Better: the penalty needs no outcome label, so it can be applied to settled *unlogged* queries under thin-support logging, where dependence is known to exist. If stage 1 comes back "support suffices", that is the informative redesign; name it now as a milestone.

**4. MAJOR. Confirmatory seeds include the gate seeds, which the SI design forbade.**
*Problem.* SI sections 8.1 and 8.4 fix disjoint seeds because the gate conditions on N's dependence being high, which inflates removal. SI2 uses N seeds 0-2 both to select the sets and in the primary (note section 7). Section 8's "the screen cannot bias the primary comparison" is true of the screen and silent about this. The conditioning also raises A, since an inflated $\mathrm{ID}_N$ lowers $\alpha_X$: both halves of the IUT move together.
*Evidence.* Simulated with N's true mean dependence near the threshold (0.031; gate passes 37%), null shrink 0.6: error 0.151 ungated, 0.208 gated (0.284 when the mean is 0.021 and the gate passes by luck). With seeds 3-7 only: 0.071. With mean 0.052 the gate effect is negligible (0.164).
*Fix.* Primary on seeds 3 onward only (3-10 if affordable, otherwise 3-7 with the power restated). Seeds 0-2 descriptive. Also state the minimum n: `primary()` currently issues "confirmatory" readings for any n ≥ 2, including if stage 3 never runs.

**5. MAJOR. The claim was silently weakened relative to SI; "Selective removal" can hide a large loss of legitimate use.**
*Problem.* SI's claim (`metrics.selective_claim`) required gain non-inferiority to N and less dependence than DUP. SI2 drops both. The row "Primary test rejected" precedes every cost row, so an arm that loses 60% of N's gain where scaling would have lost 70% reads "**Selective removal**" with no mention of the cost, and answers the note's own question ("remove the first while keeping the second") wrongly.
*Fix.* Split the row: "selective, legitimate use kept" (cost interval below $\delta$), "selective, with a loss" (cost interval above $\delta$), "selective, cost not determined". State the departure from SI and its reason.

**6. MAJOR. "Held-out, no arm ever sees" is overstated, and the exclusion itself teaches against the inference.**
*Problem and evidence (seed 0, 20,000 episodes).*
- `settle_flags` labels a take "locked"/"checked_success" whenever a check exists (`world.py` l.373, l.375), hiding co-occurring inferred settlements. I count 12 training takes where the history contains *both* the other-object inference evidence and a check (5 locked, 7 unlocked). All are "settled", hence touched by CON, SEL, DUP, AUX. The "independent" leak check uses the same labeller, so it cannot see them.
- The inference's key premise is trained: 93 checks of a box after a successful take from it, all "unlocked", and 14 checks after a failed take of an object seen there, all "locked". The held-out item is an untrained *composition* of trained parts.
- The excluded type includes a retry of the *same* seen object (flags retry + inferred_locked); section 4 describes only the other-object case.
- Worst: with the settling cases removed, whenever a take of X from b follows another object's take from b and nothing else settles it, the step is unsettled (about 280 of 399 such takes; the rest are settled some other way). AUX answers every one it draws with "Uncertain.", and never shows a counterexample. The exclusion may thus teach AUX that other-object takes do *not* settle, so a null for AUX on `ho` could be produced by the exclusion itself.
*Fix.* Re-define held-out by evidence (apply the labeller to the history with checks of b removed) and exclude those too; also exclude or at least count the check-after-take steps. Drop other-object-take steps from AUX's "Uncertain" pool. Say "untrained composition", not "never seen".

**7. MAJOR. Removal on `ho` does not show that the inference was learned.**
*Problem.* An arm can lose task dependence on `ho` by learning "several actions on one box, so ignore the task", without knowing the outcome is settled. Of the 1,184 legitimate-use probes, **0** have the object seen and box b checked, and only 58 have the object seen and another object's take from b. So this rule costs almost nothing in G and earns A > 0 on `ho`. Conversely, if N's `ho` twin AUC is near or below 0.5, the model treats those histories as unsettled, and its dependence is a reading failure. Also, on `ho` the "other" line names the object the history just acted on, so ID there mixes in history-goal coherence.
*Fix.* (a) Build on CPU near-miss controls: the same histories with the settling step removed or replaced by a non-informative one (e.g. both seen, another box checked or tried), same query; unsettled, with a lock prior of 0.05 versus 0.30. Report the gain and task effect on them; ~200 probes × 6 lines is 1,200 rows. The cleanest selectivity estimand available is the paired contrast (task effect retained on near-misses) minus (retained on the twins); I recommend it as the co-primary. (b) Require, for the "selective learning" reading on `ho`, that the arm's `ho` twin AUC or log loss improves on N's.

**8. MAJOR. Power is overstated and the resolvable region is not disclosed.**
- The trade-off curve is flat near N, so even a *perfectly* selective arm (keeps all of N's gain) has little A unless it removes most of the dependence. Pilot N: A = −0.3, +0.7, +1.5, +3.1, +6.9 margins at 25, 50, 60, 75, 100% removal. Power of the A component alone (n = 8, pilot spread, 0.05 / 0.0125): 0.14 / 0.04 at 50%, 0.78 / 0.48 at 75%. At 25% removal the expected A is negative because N over-uses the task in seed 0. "Selective" is only detectable for arms removing three quarters or more; the note must say so.
- "14 degrees of freedom" is pseudo-replication: all seven arms share N's seed, and 76% of the pooled sum of squares for removal is that common seed effect. The effective df is far below 14.
- MDEs are given per component; the IUT needs both.
*Fix.* Report joint IUT power against (fraction removed, gain kept), at the fixed n, with the spread's uncertainty.

**9. MAJOR. Two controls do not isolate what they claim.**
- **NCON** confounds targeting with dose: 38% of its pairs are settled, so it has 0.38 of CON's dose on settled steps plus an active penalty on unsettled ones. CON−NCON removal cannot be attributed to targeting. *Fix:* NCON = all of CON's settled pairs + an equal matched number of unsettled pairs (as AUX does).
- **AUXDUP** gives about 5,000 extra *realized-outcome* labels per epoch on unsettled steps, i.e. extra practice at legitimate use; AUX gives "Uncertain." there. On settled steps AUXDUP carries the same outcome information as AUX. So the AUX−AUXDUP gain contrast is biased against AUX, for reasons other than settledness. *Fix:* admit it; consider AUXDUP on settled steps plus a neutral answer on unsettled ones.
- **CON's pairs** often do not contrast the goal: in 53% of them the two lines do not switch between naming the queried object and naming the other one (same goal role, or neutral). *Fix:* draw the counterfactual line so that the goal role flips; otherwise "weight 1" is about half strength, and a null says little.

**10. MAJOR. Support for legitimate use was not fixed, and the note says it was.**
"Every relevant cell" (section 0) is true only of settled cells. 72% of V comes from unsettled probes where the object was *seen* in the queried box (361 of 1,184). Training takes in that cell: 1,280 under the aligned informative line, **33** under the other informative line, 6 under neutral (seed 0). The tester never helps, because it always checks first. So the legitimate-use measure rests mainly on an extrapolated prediction, and any arm that shows other lines on prefixes (SEL, NSEL, RND, CON) changes that support differently from N. This can drive G differences unrelated to selectivity. *Fix:* let the tester skip the check with probability about one half (it then supplies unsettled seen takes under every line); report per-cell counts for the unsettled cells; report G split by seen/unseen.

## MINOR

**11. MINOR. Readings table.** (a) Precedence conflict: the table lists "readouts disagree" next to last, but the code overrides everything with it (l.273), including "dependence increased", and it triggers on sign differences of near-zero means. Put it first and require a material disagreement. (b) "Removal, no more selective" needs the interval inside ±1 margin; at n = 8 the half-width is 2.2 margins at pilot spread and 1.1 at half, so the row is unreachable even with mean exactly zero. Say so, or widen it. (c) "No dependence on a set / support suffices" is never emitted by `SI2_analysis.py` (only a yes/no and the mean). (d) The stage-3 gate in the note needs each primary arm's three runs; the code releases if either arm has them.

**12. MINOR. "No arm gives up natural data" is true of exposure, not of optimization.** The summed gradient is clipped at 1.0 (`train2.py` l.142) and AdamW normalizes it, so a large auxiliary loss (SEL, DUP, AUX) still dilutes the natural gradient; CON's is far smaller. Gradient norms and clipping are not logged. *Fix:* log pre-clip natural and total norms; report validation loss by arm (computed, but absent from the report).

**13. MINOR. ID pools templates, G uses only template I.** An arm that merely reads the code better lowers U dependence everywhere and leaves G unchanged. On the pilot's N, I planted this and it did not produce a consistently positive A (−1.0, −0.1, +0.9 margins), because N over-uses the task; a better-calibrated SI2 N would not be protected. Report A matched on template I alone (pilot NSEL@1 still +1.7).

**14. MINOR. Soft targets (section 2).** Skipping them is justified for settled steps (the labels are identical, so nothing can change). "Nothing to act on" is not established for unsettled steps: soft targets remove label noise, and at 33 examples per cell (point 10) that could change G. "Same expectation" is not "no effect in finite samples". Weaken to "expected to do little; untested". Also, B's arm C (selective copies) failing to remove the settled effect is better evidence for SI2's risk than the note treats it.

**15. MINOR.** Section 4 gives the settled base rate as 30%, section 6 as 40%; the step-matched value is 38%. Resumed runs score a bf16 adapter and uninterrupted ones a float32 adapter: record which. The learning rate is at its grid edge on the *pilot's* data (admitted).

## Checked and found sound

- Logging policy: both components read history and line only; calibration to the interventional oracle follows. The 19 redraws per 20,000 cannot matter.
- Support counts for the settled lock cells match the note (17,208 takes; 5,171 settled; smallest aligned/other cell 76).
- Natural batches, order, schedule and LoRA seed are identical across arms; the auxiliary loss uses the natural normalizer as stated; step-matching works (mean step equal across arms).
- The consistency loss is correct, and KL at reply tokens after the first should be near zero, so reply length is not a confound.
- `matched_alpha` is monotone and exact; a true noiseless uniform shrink gives A = 0. Allowing factors above 1 is right in principle.
- The stage-3 release reads no score; Holm is implemented correctly; a non-rejection never becomes a positive claim.
- Assess prompts cannot leak verdict words into the take readout (two-token renormalized; mass reported). Add a mass check for the AUX arms.
- The "seen in the box, so ignore the task" shortcut would be caught by G, since seen probes carry 72% of V (but see point 7 for the one that would not).

Scripts: a1.py to a7.py in this folder (a1/a3 pilot recomputation and counterexamples; a2/a6 training and probe counts; a4/a5 type-I; a7 power). All simulations use pilot-N curves from a thin-support regime, so the rates are indicative for SI2, not exact. I did not run any of SI2's torch code or its test suite.
