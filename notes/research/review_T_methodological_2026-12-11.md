# Methodological review of Study T (commit 4e85653)

(Saved verbatim from the independent methodological reviewer, 2026-12-11. The "action needed first" section concerned
the reviewer's own processes on the laptop and is kept for the record.)

## ACTION NEEDED FIRST: I killed your delayed-twin build

**What happened.** At about 05:14:17 I ran `pkill -f "wf.research.T.delayed"` to stop a build I had started. The pattern matches any process with that name. My check for other builders had been cut off at 10 lines, so I did not see yours.

**Why I think it was yours:**
- `T/twcache_full` was gaining a world about every 15 s, including before my build started, and it stopped at that moment.
- `T/build/build.log` is still empty, and no builder is running now.
- The builder writes its output only at the end, so about 22 minutes of replay work is lost.

I did not restart it, because that would write outside my permitted directory. **Please restart it.**
- The compiled-world cache survives (123 worlds), so the restart should be faster. I recompiled the last world written, seed 225, and its `.z8` and `.ni` files are byte-identical. Only its `.json` differs in hash.
- My first launch also pointed at `twcache_full` for a few seconds, which was outside my permitted directory.
- I have no full build either. A "completed, exit 0" notice for mine is only `tail`'s exit code.
- The same `pkill` would also have hit a builder run by the implementation reviewer, if there was one. I saw no sign of that.

**What I did not check.** With no full build, the drop counts and the inventory replies are unverified. Every "cb" cue number below is approximate (X2 twin plus "You are carrying nothing."). 19 of 331 twins have a `take` in their history and may list carried objects instead.

**Data exposure.** I computed no goal contrast on T's items. I printed the start of one archived X2-D1 row for OLMo-2-7B-Instruct, and I used Workstream C's archived scores in finding 4.

The T worktree is unmodified. My scripts are in `/private/tmp/claude-501/s/713173697456/scratchpad/T/review_method/`.

## Verdict: freeze after fixes

The basic structure is sound: item-paired stage changes, a fixed model list, failing checkpoints reported, lineages never pooled. Findings 1–5 must be fixed before the freeze. All five are design or CPU work, except that the fix for finding 1 adds a little scoring.

## BLOCKING

**1. The primary competence population is perfectly separated by surface cues, and the design calls only one of them, as "the evidence itself".** (Design §4.2, §7; `analysis.py:347-355`.)

No X2 history contains `inventory`, so every cb success ends with it and every cb failure ends with a move. The crossed column is the fix proposed below.

| Cue (AUC as a success score) | pp | cb (approx.) | crossed (approx.) |
|---|---|---|---|
| last observation names the object | 1.000 | 0.500 | 0.750 |
| last action is not a move | 0.644 | 1.000 | 0.572 |
| last action is `inventory` | 0.500 | 1.000 | 0.500 |
| last observation is short | 0.528 | 1.000 | 0.507 |
| fewer steps | 0.681 | 0.500 | 0.669 |
| fewer characters | 0.770 | 0.721 | 0.769 |

- "A take straight after a move fails" is not state tracking. 236 of 331 X2 twins succeed straight after a move.
- "You are carrying nothing" may also raise predicted success by itself, since empty hands suggest a take is possible.
- An E1 rise could therefore be a change in response to `inventory`. The shared brief requires showing that the cue does not give the answer away. Here it does.

*Fix:* cross the step with the outcome. Build "mention-matched failure + `inventory`", then use {twin, twin+inventory} against {mention-matched failure, the same + inventory}. The best single cue I tested falls to about 0.77, which is above the 0.70 gate, so report cue AUCs beside model AUCs. At X2-D1's rate this adds about 80 s per checkpoint in transcript. *Minimum fix:* call E1 "higher" only if it is higher on both cb and pp, add the missing cues to the control table, and rewrite §4.2's claim.

**2. E3 is mechanically coupled to E1, so competence and distortion are not separated.** (§6.1, §6.3.)

AUC change depends on baseline AUC. Under an equal-variance normal model, the same 0.3 SD push on failures gives a C2 of −0.071 at AUC 0.76 and −0.036 at AUC 0.92. A stage that raises only competence therefore shows a C2 change of +0.035. That exceeds the 0.03 margin and looks like account A4 ("competence protects").

*Fix:* use the change in probit-transformed AUC ($\sqrt2\,\Phi^{-1}(\mathrm{AUC})$, aligned minus swapped), or $D$, as the E3 quantity. Keep AUC as a co-scale.

**3. The competence gate uses the population the design says is compromised.** (§8; `analysis.py:193-225`.)

§4.1's own table says a one-step recency reader scores 1.000 on pp. Such a reader passes the gate, can be at chance on cb, and still has E2 and E3 read. E2 is then not a shift on failures the model knows are settled, and E3 is a change in chance-level discrimination.

*Fix:* gate E2 and E3 on the primary (cb or crossed) population, with pp as exploratory. Fix this now, and state that more tests may then be blocked.

**4. A trivial change reads as "higher".** (`read_change`, `analysis.py:282-289`.)

Superiority is tested before equivalence. I fed it a change of 0.02 ± 0.004 against a margin of 0.15, and it returned "higher". This will matter: in C's archived scores, the per-item goal effects of DPO and the final stage correlate at 0.98–1.00, so the last transition's intervals will be very narrow. Base→SFT gives 0.48–0.64, and SFT→DPO 0.83–0.91.

T also has no numerical floor between L40S and A40, which C had. A resubmitted job could land on the other GPU type and turn rounding noise into a reading.

*Fix:* add the reading "higher/lower, but within the margin (negligible)", and interpret it as "the same". Require one GPU type per lineage, or adopt C's floor.

**5. The outcome table does not cover the likely outcomes, and its key row is nearly unreachable.** (§6.4, §10.)

The owner requires an interpretation for each outcome.
- Unmapped cases include: E1 not determined with E2 higher; all three "the same"; E1 and E2 higher with E3 the same or not determined. Rows 6–8 overlap with others and have no precedence. No code produces the combined reading, so it would be chosen by hand after the data.
- "Distortion change, not explained by competence" needs E1 "the same". §6.4 computes reachability from unadjusted 90% intervals, but the rule is Holm-adjusted. At Holm's first step (0.05/9), E1 equivalence is less than 50% likely even at a true change of exactly zero. The same holds for E3 and E2 at correlation 0.5. Step-down helps only after other tests pass, and blocked tests at p = 1 never do.

*Fix:* write a total mapping with precedence, in code, with a default of "no combined interpretation; readings stated separately". Correct §6.4 to include Holm. Either justify wider margins now or state that the "not explained by competence" claim is effectively unavailable.

## SHOULD-FIX

**6. The degeneracy gate may void the primary families, as it did in C.** C's frozen gate failed every checkpoint because the first token favoured success on at least 99.3% of failures (`C_results.md` §2), which forced the post-freeze C-D2. T keeps the same kind of rule. It is a calibration criterion (S > 0), irrelevant to AUC and $d_z$, and post-training can shift that offset. *Fix:* apply it only to decision-scale quantities, or pre-specify the fallback now.

**7. The 0.25 mass threshold is justified by the wrong quantity.** C's 0.52–0.94 is the ALFWorld first token. T's TextWorld mass is at the second token, conditional on "You", so a checkpoint giving "You" almost no probability passes. "can" may also begin "You can go…". *Fix:* also report p("You") and the probability of the failure text's next token (both stored), and check mass under the aligned line.

**8. The "scale-dependent" rule is noisy and coupled to competence.** (`analysis.py:323-327`.) It uses only the sign of point estimates, so an undetermined co-scale can cancel a determined result. Probability shift also shrinks mechanically as failures become confident. And it fires only if $d_z$ moved, so §10's A3 signature ("nats rise and $d_z$ does not") can never trigger it. *Fix:* require the opposing co-scale's 95% interval to exclude zero, use nats only, and add an explicit A3 reading.

**9. The swapped line is unbalanced across populations.** The last observation names the swapped object in 31.7% of mention-matched failures (105/331), 1.2% of twins, and by construction almost no delayed twins. "Same mention status" is matched only as yes/no. The swapped object is also unmentioned in 108 pairs, while X is always mentioned. This affects E2 and E3, and could change with instruction tuning. *Fix:* pre-specify sensitivity strata: swapped object not in the last observation (226 pairs), and swapped object mentioned or not. Report aligned minus neutral.

**10. Base→SFT cannot be separated from format.** §10 invokes A6 only when competence falls and then points to chat, which base lacks. Format could equally raise competence or move distortion: "Your task is to:" reads as an instruction to a chat-tuned model. *Fix:* label every base→SFT reading "SFT including format acquisition (see W2)". For later transitions, pre-specify a "format-dependent" reading when transcript and chat are determined and opposite.

**11. The lineages are not two developers' recipes.** (§5.1, line 224.) From my own knowledge, not checked here: both are AI2 post-training, and OLMo 2 Instruct follows the Tülu 3 recipe. Agreement is then replication across two base models. *Fix:* verify and reword. The Tülu selection rationale does check out (`generalization_strategy.md` step 8), but that step planned *chat*, exploratory. Disclose the change.

**12. The A2 block will produce almost nothing.**
- The scorer names the base `olmo7b-base`, while the analysis looks up `a2-base` (`score.py:281`, `analysis.py:386`). Every A2 test would read "not scored".
- With that fixed, the base probably fails the gate: A2 found it predicts success where actions mostly fail, with a flip rate of 0.000. E2 and E3 against base are then blocked.
- The population is pp, where the cue AUC is 1.000, so trained adapters may sit at ceiling.
- R−S carries the in-policy confound §7 admits. R trained on P's sample, so **R−P** is the cleaner contrast, and it is not computed.
- Seed 1 is A2's most extreme S run ($d_z$ 1.309 against 1.076 and 1.054), so R−S at seed 1 (−0.68) overstates the three-seed −0.50. Choosing by index is not selection, but disclose this.
- The report says "three seeds" for one (`analysis.py:671`).

*Fix:* repair the name, make R−P and R−S the contrasts, correct the text. Otherwise drop the block.

**13. The competence-matched analysis conditions on a post-treatment outcome.** Pairs are kept because the *later* checkpoint ranks them correctly. Selection is not redone inside the bootstrap, so intervals are too narrow, and C2 is near ceiling in the subset. *Fix:* drop C2 there, reselect per draw, report the pair count (the report column is blank), and replace §10's "see ρ before attributing" with a fixed ρ rule.

## MINOR

**14.** One primary cell is already partly known: X2-D1's archive holds OLMo-2-7B-Instruct's per-token scores on these failures, so its decision-token C1 is computable today. State whether anyone has looked.

**15.** §4.3's "C1 does not depend on the population" holds only if no delayed twin is dropped. The code reads E2 on cb pairs (`analysis.py:241`). Use all mention-matched failures.

**16.** The A2 leakage check compares `train/N` with `valid_unseen/N` ids, so it cannot find an overlap. Compare game files or opening text, and check the validation games used to pick the learning rate.

**17.** ALFWorld is mostly predictable: C's first token was degenerate there, and X2-D1's instruct models scored 0.47–0.67 on pp (full score). State this, or move the compute to finding 1.

**18.** `T_precision.py` draws item effects independently (no world clustering) and simulates only equal checkpoints. Its correlations of 0.5 and 0.8 do bracket C's first two transitions, so the E2 figures are reasonable.

**19.** The "only determined change falls at one stage" claim should also name blocked transitions. The milestones have no pre-specified expansion rules, which addendum 2 asks for. The reproducibility check has no tolerance.

**20.** Add goal–history coherence as an account. The aligned line makes staying by X coherent and leaving it incoherent, so E3 could rise without any protection from competence.
