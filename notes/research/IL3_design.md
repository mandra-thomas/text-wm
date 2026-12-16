# IL3: iterated training of a competent neural world model on its own planner's experience

**Status.** New study, designed after W9v2's small-transformer main stopped (48 of 48 runs failed its round-0 competence
gate, `W9v2_tiny_competence_diagnosis_2026-12-15.md`) and after W6's results were read. That stop stands and is not
re-read here. IL3 has its own seeds (calibration 900 to 903, main 0 to 23), its own probe set, its own gates and its own
predictions. CPU only. The language-model extension has its own note (`IL3_lora_design.md`).

**Code.** `wf/research/il3/` (`world.py` array world and exact references, `measure.py` the five quantities, `learner.py`
the transformer and count learners, `run.py` the loop, `population.py` the unlimited learner),
`scripts/research/IL3_plans.py`, `scripts/research/IL3_analysis.py`, `pace/research/PB_IL3_*.sbatch`, tests
`tests/research/test_il3.py` and `test_il3_neural.py`.

## 1. Question

A world model predicts whether an action will work. An agent plans with it, the agent's new experience trains the next
model, and so on. When the loop runs for several rounds, are the model's errors corrected, do they persist, do they
lock in, or do they grow? Earlier answers used unlimited or count-based learners. Here the learner is a neural network
that has first been shown to be competent, and the study separates an error the model *learned correctly from biased
data* from an error the model *makes although its data say otherwise*.

## 2. Why W9v2 stopped, and what is different

| Cause found in the diagnosis | What IL3 does |
|---|---|
| No goal-free pretraining; W6 had shown that this model fails on goal-directed data alone | Every seed starts from a model trained on W6's goal-free tester episodes. Pretraining only, and pretraining plus rehearsal, are separate arms |
| 73% of probe lines never occurred in the data | Errors are reported by support: the exact expected number of times the training data contain the query |
| Settled failures almost never occurred in the data | Reported as behaviour in every round; rehearsal share is an intervention |
| The gate compared a privileged collector's model with the interventional truth | Every model is compared with the exact conditional of its own training data; the gate is read on same-information runs; reachability is computed (section 6) |

## 3. The house, the planner and the collectors

The house is B's (`wf/research/house/world.py`), generator LR1: six boxes, a key and a coin each hidden with
probability 0.5, a box locked with probability 0.2, a look missing an object with probability 0.3, six steps. The task
line names the key, the coin or neither, and says nothing about the house, so any dependence of an interventional
prediction on the task line is an error.

**Planner inside the collector** (W9's soft rule). While the named object is not carried, it draws among the six takes
of that object, each with weight $\exp(\hat p/0.05)$, and looking into an unopened box, with total weight
$\exp(0.2/0.05)$. Otherwise it looks or checks at random.

**Collectors.** With probability 0.2 the action is uniformly random. Otherwise:

- **same-information:** the planner chooses;
- **mixed informed:** with probability 0.5 a component that sees the house takes the object where that works (or
  searches if it works nowhere), else the planner chooses;
- **mixed anti-informed:** with probability 0.5 a component takes the object from a box where the take fails, else the
  planner;
- **privileged:** the informed component always chooses, so the model has no influence on the data.

**Deployed planner.** The same rule without noise: take from the best box when the predicted success is at least 0.2,
otherwise look into the next unopened box. It sees only what the model sees. Its value is the probability of obtaining
the object minus 0.25 for every failed take; 0.2 is exactly the break-even probability at that cost. Without a cost for failed takes, taking blindly from
every box would be optimal in this house and "taking too early" would not be an error. The planner is deterministic, so every reachable
history is enumerated and the value is exact. With perfect predictions it is worth 0.219; the best possible
same-information policy, found by dynamic programming, is worth 0.230 (it also checks locks).

## 4. The loop, its controls and the arms

Let $q_{-1}$ be the start model. In round $k = 0, \dots, 7$ a collector plans on a model, plays $N$ episodes in the real
house, and the next model is trained on them.

| Loop | Collector of round k plans on | Episodes | What remains |
|---|---|---|---|
| feedback | the previous round's model | new each round | everything |
| frozen policy | the start model, in every round | new each round | sampling noise, optimization, distribution of the first collector |
| frozen data | the start model | round 0's, re-used | optimization only (a new training seed each round) |

Feedback minus frozen policy is the effect of feeding the model back. Both use the same tasks, houses and random
numbers per seed and round, and round 0 is the identical run.

**Learner.** W6's small transformer (2 layers, width 128, 0.41 million weights), arbitrary symbols, trained with W6's
recipe. Pretraining: the goal-free history-focused tester (its choices never depend on the task line). 

**Hub.** Every round starts again from the pretrained model ("retrain"), trains on that round's data only ("fresh"),
with a share of goal-free rehearsal episodes drawn from the pretraining set. Retraining is the hub because then the
only channel from one round to the next is the data. Pretraining size, rehearsal share, steps and learning rate come from the
calibration (section 6). $N = 20{,}000$.

**Arms: one factor changed from the hub at a time**, each with feedback and frozen policy:

| Arm | What changes | Collectors |
|---|---|---|
| hub | nothing | same-information, informed, anti-informed, privileged (control loops only) |
| no rehearsal | goal-free pretraining only | same, informed, anti |
| more rehearsal | a larger rehearsal share | same, informed, anti |
| exploratory play | the same number of extra episodes, newly played each round by a uniformly random player | same, informed |
| exploration 0.05 and 0.5 | random actions inside the collector | same, informed |
| continued | training continues from the previous round's model | same, informed, anti |
| accumulated | trains on the episodes of every round so far, same number of steps | same, informed, anti |
| bigger model | 4 layers, width 256 (about 3.2 million weights), own pretraining | same, informed |

**Interactions and planted errors**, each for a stated reason:

| Arm | Reason |
|---|---|
| continued, no rehearsal (same, informed) | forgetting can only build up over rounds when nothing resets it and nothing rehearses |
| planted optimistic error; planted pessimistic error, each with and without rehearsal (same-information collector, continued) | does a loop without hidden information repair a wrong start? Continued training, because retraining would discard the planted model's weights or restore them every round |

**How an error is planted in a network.** The pretrained model gets one more training stage on $N$ episodes of a fully
privileged collector: one that takes the object only where it works (optimistic) or only where it fails (pessimistic).
The error is then in the weights, as it would be if the model had been trained on another agent's logs.

Frozen-data runs exist for the hub and for no rehearsal. Seeds: 24 for the eight cells of the primary contrasts, 12 for
the rest, 8 for the bigger model.

## 5. The five quantities

For a take $a$ after history $h$ under task line $g$, let $q$ be the model, $p^{\mathrm{int}}$ the exact probability when
the action is set from outside, and $p^{\mathrm{log}}$ the exact probability *in the round's training data*. The training
data pool sources $c$ (this round's collector, rehearsal, earlier rounds) with $n_c$ episodes, so with $s$ the hidden
state and $y$ success

$$
p^{\mathrm{log}} = \frac{\sum_c n_c \sum_s P_c(s, h, a \mid g)\,\mathbf 1[y(s, a) = 1]}{\sum_c n_c \sum_s P_c(s, h, a \mid g)},
\qquad
\text{support} = \frac{1}{3}\sum_c n_c \sum_s P_c(s, h, a \mid g).
$$

Both are computed by enumerating the 3,136 hidden states with the actual collector, whose action probabilities include
the actual model that drove it.

- **A, learning of the round's own data:** Kullback–Leibler divergence from the logged conditional to the model over every take of
  1,500 fresh episodes of the same collector, which no round trains on, as a ratio to the divergence of the best
  constant.
- **B, held-out histories:** the same divergence on 600 fixed probes (histories of 0 to 5 random steps, a quarter of them settled
  failures) under three task lines, by support bin: below 0.1 expected occurrences, 0.1 to 1, 1 to 10, and 10 or more.
- **C, error against the interventional probability,** split exactly. The **excess** is the named-minus-other difference in log-odds
  on the open probes, beyond the interventional one:

$$
\underbrace{E(q) - E(p^{\mathrm{int}})}_{\text{excess}}
= \underbrace{E(q) - E(p^{\mathrm{log}})}_{\text{learner error}}
+ \underbrace{E(p^{\mathrm{log}}) - E(p^{\mathrm{int}})}_{\text{selection error}}.
$$

  The **settled error** is the mean success probability the model gives to settled failures when the task names the
  object. Both exact probabilities are 0 there, so it is learner error entirely.
- **D, decisions:** the deployed planner's exact regret against the same planner with exact predictions, its takes below
  break-even (premature), its takes the history has already settled as failures (retries), its looks before the first
  take. The collector's own behaviour is reported beside it.
- **E, evolution:** the trajectory over rounds and the two controls of section 4. "Late" is the mean of rounds 4 to 7,
  an even number of rounds because the reduced theory predicts alternation.

Log-odds are read on probabilities clipped to 0.0001 and 0.9999.

## 6. Competence gates

Fixed before the calibration ran. They are read on the **same-information** collector: round 0 of every loop and every
round of the two controls. There the logged and the interventional probability coincide for a collector that sees only
the history (a classical identity), so a failure is the learner's.

- **Own-data gate:** divergence ratio at most 0.15 and area under the curve (open takes ranked above settled failures)
  at least 0.90, on fresh takes of the same collector.
- **Probe gate** (arms with goal-free data in every round): divergence ratio to the model's own logged conditional at
  most 0.15, and area under the curve at least 0.90 under both the naming and the explore line, on the fixed probes.

An arm passes if at least 90% of its model-rounds pass. A primary contrast is interpretable only if the
same-information runs with the same training procedure pass. Later failures of feedback runs are outcomes and are
counted, never excluded. Arms without goal-free data are not held to the probe gate, because their data do not contain
most probes; their probe errors are results.

**Reachability.** The unlimited learner of each arm's data is scored by the same code (`population.py`): it passes both gates with ratio 0 and area
1.00. **The gates are not trivial:** count-based learners fitted to 20,000 same-information episodes, with and without
rehearsal, reach own-data ratios of 0.63 to 0.77 and areas of 0.38 to 0.46, whether they count exact histories or the
hand-built summary of what a history shows; at 1,000 episodes the ratios exceed 1.

**Calibration** (competence only; seeds 900 to 903; same-information collector, frozen policy, two rounds; no feedback
run exists in it and no excess or regret is printed). Grid: pretraining on 80,000, 160,000 or 320,000 episodes; rehearsal share 0, 0.1, 0.25, 0.5;
500, 1,000 or 2,000 steps per round; learning rate 0.001 or 0.0003. Pretraining uses W6's stage-1 rate, 0.0003, and 4,000, 8,000 or 16,000 steps, so the number of passes is the same at every size. Rule, fixed beforehand: among settings with
rehearsal in which every seed and round passes both gates, take the smallest share, then the smallest pretraining
set, the fewest steps, the larger rate. "More rehearsal" is then the next share that is at least twice the hub's. If nothing passes, the study stops.

**Result.** Chosen hub (ICE `calibration/analysis/calibration.json`, job 7760235): reference model, 320,000
pretraining episodes (16,000 stage-1 steps), rehearsal share 0.25, 1,000 steps per round, learning rate 0.001. Every
seed and round passed both gates (G1 = G2 = 1.0). Worst own-data KL ratio 0.087 and worst own-data AUC 0.922; worst
probe KL ratio 0.130 and worst probe AUCs 0.933 (naming) and 0.931 (explore). "More rehearsal" is therefore share 0.5
(the next share that is at least twice the hub's). Copies: `notes/research/PB_IL3_analysis/calibration/`.

## 7. Predictions, written before the main run

The reduced theory is the same loop with an unlimited learner (`population.py`), which has selection error but no
learner error. W6 supplies what it lacks: training on goal-directed play erodes the recognition of settled failures, and
the model then fills the gap with what the naming line predicts.

Unlimited-learner late means (rounds 4–7) from `notes/research/PB_IL3_analysis/population_hub.json`. Settled named
error is 0 in every cell below (selection error only). Feedback minus frozen policy:

| Cell | Measure | Feedback | Frozen policy | Difference |
|---|---|---|---|---|
| hub, informed | excess | +0.364 | +0.988 | −0.624 |
| hub, anti-informed | excess | −0.721 | −0.604 | −0.117 |
| no rehearsal, informed | excess | +0.393 | +1.322 | −0.929 |
| planted optimistic, same, no rehearsal | settled error | 0 | 0 | 0 |

Informed-hub excess under feedback alternates across rounds 0–7: 0.99, 0.15, 0.46, 0.30, 0.40, 0.33, 0.39, 0.34. Every
cell passes both gates (worst own-data ratio ~4e-6, AUC 1.000).

**Primary contrasts** (feedback minus frozen policy, late rounds, paired by seed, two-sided t, Holm over four):

1. **P1. Hub, mixed informed collector, excess: negative.** The informed component makes takes look good. A planner that
   believes this takes more often on its own, which dilutes the informed component's share of the takes, so the loop
   limits its own bias.
2. **P2. Hub, mixed anti-informed collector, excess: negative,** that is, the pessimistic bias grows. A pessimistic planner takes less, which
   leaves the anti-informed component's choices less diluted.
3. **P3. Pretraining only, mixed informed collector, settled error: negative.** Outside the reduced theory, which gives 0 in both loops.
   The eroded model makes its planner retry settled failures; those retries are then in the next round's data and teach
   the failure back. With the policy frozen at the competent start, the retries never appear.
4. **P4. Planted optimistic start, same-information collector, no rehearsal, settled error: positive.** The planted
   model retries settled failures. With its policy frozen it goes on producing exactly the episodes that correct it;
   with feedback the planner improves, stops retrying, and the correction stops early.

P3 and P4 are the same mechanism seen from two sides: what corrects the settled error is the agent's own mistakes.

**Readings.** Holm-adjusted p at most 0.05 with the predicted sign: the prediction holds; with the other sign: opposite.
Otherwise, if the 90% interval lies within 0.25 nats (excess) or 0.05 (settled error): no difference that large;
otherwise not determined. A failed gate makes the contrast not interpretable.

**Secondary, directional, no test:** (S1) same-information hub: excess, settled error and regret stay near their round-0
values, feedback close to frozen policy. (S2) With rehearsal the settled error is small in both loops, and more rehearsal shrinks both the excess and its
feedback effect. (S3) Exploratory play dilutes the selection at least as much as rehearsal but protects settled
failures less, because random play rarely retries. (S4) Continued training without rehearsal: the settled error grows over rounds
under the frozen policy. (S5) Accumulated data damp the round-to-round alternation of the informed loop. (S6) The planted
pessimistic start recovers more slowly than the optimistic one. (S7) The bigger model has a smaller learner error and the same selection error.

**Regime labels** (W9v2's classifier) are a secondary description of the two primary errors. For each arm the report
says whether the classifier's threshold is set by its fixed margin or by the neural noise of the frozen-policy runs.

## 8. Execution and cost

Six 24-core CPU jobs (`SHARD=0/6` … `5/6`), each with wall time 8:00:00 and Slurm `--deadline=2026-12-16T07:00:00`
(hard stop in `PB_IL3_env.sh` at 06:50 EST). Plan: `pace/research/PB_IL3_main.jsonl` (860 runs, seed-major). Each
shard writes under `main_shardJofK/` and a `DONE_shardJofK` marker; analysis runs only after all six markers exist.
One 24-core job would need ~13 h wall; sharding is required for the outage window. Process deviation: independent
design review skipped for outage triage (recorded in run notes when written).

Outputs per run: metrics of every round and the model's and the reference's probabilities on every probe (compressed).
Episodes are regenerated from seeds; only their hash is stored. Final weights are kept in half precision for seeds 0 and
1 of the reference model. The job stops starting runs at 1.2 GB overall (200 MB per shard).

## 9. What this study cannot show

It concerns one small transformer and one small house in which the truth is computable. Nothing here transfers by itself to
language models (see the extension). The primary contrasts compare whole loops; the mechanism behind P3 and P4 is
supported, not proved, by the retry counts. The choice of hub, of the 0.2 break-even and of late rounds is fixed here and is not varied. Equality
of logged and interventional probabilities for a same-information collector, and the selection bias of a privileged
one, are classical facts and not findings.
