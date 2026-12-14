# Paper A, ALFWorld: what is already established about replication and generated-prediction validity (2026-12-14)

Read before designing Studies 6 and 7 (`paperA_alfworld_validity_design.md`). Sources: the claims register
(`claims_register_2026-12.md`), the status and coverage audit (`status_2026-12-13.md`, `coverage_audit_2026-12-14.md`),
RQ2's results (`notes/rq2_results.md`, `notes/rq1_results.md`, `notes/exploratory_results.md`, `notes/GUIDE.md`,
`notes/deviations.md`), the ALFWorld walkthrough (`notes/walkthroughs/01_alfworld.md`), X1 (branch
`research/X-items`, `x1_design.md`, `x1_results.md`, `c5_cue_baseline.md`), Option C (`notes/optionc_design.md`,
`notes/optionc_results.md`), the 11-model summary (`notes/cross_model_summary.md`, `notes/families_waveb_results.md`),
the thinking-mode and dissociation results, `notes/realwm_50_results.md`, and the agent-harm design and readout (branch
`research/agent-harm`). Register labels (CE-, PC-, K-) are as in the register.

## 1. Which games every ALFWorld study used

RQ2 used AgentGym's `valid_unseen` split, its 134 solvable games. Each game was played once from reset by a Qwen3-8B
ReAct agent (greedy, thinking off, shown the real task and the admissible actions), capped at 12 steps; alternatives
were generated per state with seeds `20260924|<game>|<state>`. After exclusions, 4,666 primary failures from 1,033 states
in 125 games remain; the nine games without a feasible swap object are excluded. The run folders are on ICE
(`text-wm-fix9`, `text-wm-fix11`); the transitions and scores are public in `repro/rq2-headline-inputs.tar.gz`.

Every later ALFWorld measurement re-used those games, and almost all re-used those items: RQ1 (the same collection),
X1 (289 failure-twin pairs from 108 of the 125 RQ2 games, a high-effect subset of RQ2's later-step take failures, K-1,
PC-40, PC-48), the families waves A and B (the 4,666 items), lexsem, post-training, the mechanism battery, thinking mode
(1,000 RQ2 items), the dissociation run (4,382 RQ2 items), the bridge (1,500 RQ2 items), the interpretability pilot
and decision simulation Stage 1a. Stage 1b, RQ3, Option C and `realwm_50` used new agent histories but the same 134
`valid_unseen` games. X2's ALFWorld stratum and F3 used new histories from Workstream A's exploration policy, again on
`valid_unseen` (143 pairs in 51 games). Pilot A and Tier 0 used 50 `train` games; the prompt examples come from 11
`train` games. A read-only scan of every `.json` and `.jsonl` file under the project's ICE folder on 2026-12-14 found
exactly those 50 `train` ids and the 134 `valid_unseen` ids; it found no `valid_train` id.

## 2. Verdict (i): replication on independent games

**Not established.** The only ALFWorld measurement on games disjoint from RQ2's is agent harm's Stage 2 on
`valid_seen` (72 games, 503 working and 921 failing goal-object takes): with the task named rather than withheld, the
share of failing takes accepted at log-odds 0 rose by 10.0 points for Qwen3-8B (4.3 to 16.9), 9.3 for Llama-3.1-8B (4.8
to 15.1) and 1.5 for Gemma-2-9B (−1.3 to 4.1), similar to its `valid_unseen` values. That reading is descriptive and
frozen exploratory, contrasts a task-aware against a task-blind prompt (not RQ2's aligned against swapped task), covers
`take` only, uses planner-offered actions rather than RQ2's generators, and comes from the RQ3 agent's histories. Its
swapped-task scores exist only in the off-cluster archive and were never analysed.

**What is established** on RQ2's own population: the preregistered effect, 6.12 nats for Qwen3-8B (5.48 to 6.75) and 1.65
for Llama-3.1-8B (1.51 to 1.78), Holm p 0.002, "supported (strong)"; standardized 1.02 and 0.85; 3.31 nats for Qwen
without its empty think block. The effect is concentrated at step 0 for Qwen (11.0 nats and 42 points of score on 514
step-0 items against about 3.5 nats later, with the think block; CE-3). Object-free goals keep 61% of Qwen's effect and
92% of Llama's (CE-14). Across the 11-model ALFWorld panel the yes/no effect is positive in every competent model.

**What the existing evidence cannot rule out.** (a) Population specificity: one split, four floorplans, 125 games.
(b) History coherence: RQ2's histories come from an agent pursuing the aligned task, so the aligned line is coherent
with the history and the swapped line is not; the counterfactual-destination arm (6.52 against 6.33 nats for Qwen) has
no interval on the difference, and the register says it "does not rule out" an incoherence response (CE-16).
(c) Goal assignment: the aligned line is always the game's real task. (d) Composition: Qwen's pooled effect depends
on the share of step-0 items, so a replication must match RQ2's composition by step, verb and determination reason
(gap audit, objection 1c).

## 3. Verdict (ii): validity of generated predictions

**Partly established, at the aggregate level only.** RQ2 itself generated a greedy prediction (64 tokens) for every
primary item under both lines and parsed it into classes. The written share of failures predicted to succeed rose by
8.8 points for Qwen and 27.4 for Llama under the aligned line. But RQ2's parser never passed its pre-set audit (95-97%
agreement on hard cases; the no-reversal rule was never met; about 0.9% of predictions estimated misread; GUIDE §4.5,
`deviations.md`). Pilot A's check of agreement between the sign of the score and the written prediction (1,138 `train`
failures) gave 91% for Qwen and 65% for Llama against a 90% bar.

**Suggestive only, not in any note.** A scratch re-analysis of the public RQ2 inputs (2026-12-14, unclustered, not
committed) found that items whose written prediction flips toward success have larger log-odds effects (Qwen 13.97
against 5.35 nats; Llama 3.08 against 1.11), with an AUC for flips of 0.85 (Qwen) and 0.78 (Llama), and that the
written step-0 shift is large for Qwen (69.6% against 19.9%). This is consistent with the log-odds effect predicting
generated changes item by item, but it is post hoc, on RQ2's population and parser.

**Other generations.** Thinking mode sampled reasoning on 1,000 RQ2 items (written shift 4.7 points, 1.5 to 7.8; 14% of
answers off target, so not used; overall "not determined", CE-27). `realwm_50` had Qwen3-8B generate the next
observation inside the agent loop (84.3% of true failures written as success with predictions discarded, 68.0% retained;
no blind or swapped arm, so no goal effect can be separated; CE-42; the 84% is far above RQ2's 12.6% and no note
reconciles them). Agent harm designed a generative readout (balanced accuracy at least 0.70; passed for Gemma only)
whose aware and blind generations were never analysed.

**Option C does not generate text.** Its "observation readout" is one forward pass at "Next observation:", reading the
probability that the reply does not begin "Nothing". At step 0 it accepted all of the agent's working first moves under
every prompt, while the yes/no verifier accepted 7.5% with the task shown against 89.6% blind. In the loop, the aware
verifier accepted failing goal-object proposals 27.5 points more than the blind one (11.5 to 43.8); success did not
differ reliably (−1.2 points, −3.0 to 0.0).

**Decisions and calibration.** Decision simulation Stage 1a: a verifier shown the task picked a failing action at 23.9%
of states against 4.4% blind (+19.5 points, CE-38); Stage 1b found no reliable difference (CE-39). The families'
practical size depends on calibration (Qwen moves 0.2% of failures from No to Yes, Mistral 37.5%; the "yes-share" is a
mean probability, not a share of items answered Yes). The only probability-calibration measurement is agent harm's: the
Brier score is worse with the task named (Qwen 0.098 against 0.061 on `valid_unseen`, difference 0.037, 0.013 to
0.061; Llama worse by 0.048 and 0.036).

## 4. Controls RQ2 and X1 already had, and what was missing

| Control | RQ2 / X1 | Missing |
|---|---|---|
| Task-history coherence | Weak: histories pursue the aligned task; goal-agnostic filter only bars acting on the line objects | Histories no goal produced |
| Randomized goal assignment | Swap object drawn at random; the aligned line is always the real task | Aligned line not tied to the game's task |
| Balanced action types and outcomes | Failures only (2,449 takes, 2,217 others); 37 matched successes found post hoc | Settled successes by design |
| Matched success twins | X1: 289 twins, but the last observation carries the success cue (cue-only AUC 0.977, C5, PC-61) | Cue-balanced twins |
| Mention-matched controls | RQ2's 2×2 (1,076 items) and plus lines; X1's mention-matched failures | Same on fresh items |
| Practice partition and competence gate | RQ2 none ("ALFWorld RQ2 had no competence gate", GUIDE); X1 neutral-line gate on its own items | Practice partition separate from evaluation |

Failure-specificity is established in no environment (K-6): RQ2's 37 matched successes moved as much as failures
(10.3 nats Qwen, 1.5 Llama, CE-10), and X1's discrimination summary is "not determined", with Llama's twin-minus-failure
margin narrowing (PC-49).

## 5. What is missing, and what Studies 6 and 7 add

1. An RQ2-style aligned-against-swapped test on games no earlier study used (`valid_train`), with new histories from a
   goal-blind policy, the aligned line randomized against the game's real task, and the composition matched to RQ2.
2. Settled successes and cue-balanced twins on the same items, so failure-specificity can be read (or declared not
   assessable).
3. Generated predictions under each line on failures and successes, classified by a rule that first passes a blind
   audit, with item-level linkage to the log-odds effect, accuracy, calibration and an accept/reject decision, on items
   independent of RQ2.
4. The same on the newer and larger models (extension tiers).
