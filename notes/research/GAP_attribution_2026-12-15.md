# Gap audit: what causes downstream cost, and which goal dependence is legitimate (2026-12-15)

**Status.** Audit plus CPU re-analysis of archived scores that had already been analysed and read. Every number marked *new* is exploratory and post hoc, with no correction for multiple looks. No sealed, running or unread outcome score was
opened (HCX, MX, BG, CL2 and the expanded or repeat runs of other sessions). Models are never pooled, and prompted and fine-tuned models are kept apart. Scripts are `scripts/research/gap_{house_controls,ls_decisions,alf_decisions,w8}.py`;
outputs are in `GAP_attribution/`.

## A. Ordinary error against the cost of the goal line

### A1. The decomposition

A world model predicts whether an action will succeed, and a fixed planner acts on the predictions. Regret $R$ is the value lost against the best plan. With the same planner on the same states,

$$R_{goal}-R_{oracle} = (R_{neutral}-R_{oracle}) + (R_{goal}-R_{neutral}).$$

The first bracket is *ordinary error*: what the model loses without any goal line. The second is the *line cost*: what changes when the line is shown. The identity always holds, but it needs care in three ways. The line cost contains any
legitimate use of the goal, so it equals the cost of *inappropriate* dependence only where the goal carries no information about the outcome. It depends on the size and sign of the ordinary error, because planners are nonlinear. And it can
be negative: a wrong shift can offset a wrong baseline.

"Removing" the dependence has meant four different things. **Deletion** replaces the goal prompt by the neutral one, which removes legitimate use as well. **Settled-only** uses the neutral prediction only where the transcript already fixes
the outcome. **Class-mean subtraction** subtracts the average shift of a class of questions. **Selective removal** takes out the part that the rules do not justify and keeps the rest. Only the last answers the causal question where the goal
is informative; before this note no study had it at decision level.

### A2. Which arms exist

"Yes" means the same states and the same planner. "Sham" is a perturbation of the same size without the right pattern.

| Study | Oracle | Neutral | Goal | Dependence removed | Dependence injected | Sham |
|---|---|---|---|---|---|---|
| **Prompted models** | | | | | | |
| W8LM, house with stated rules (Qwen3-8B; others failed competence) | yes | yes | yes | deletion | no | no |
| HC, natural ALFWorld states (Qwen3-8B, Llama, Mistral) | feasibility only | yes | yes | goal-object settled cells; others neutral | yes, on neutral and on oracle | *new* |
| natcons, same states (7 models) | no, *new* for 5 | yes | yes | deletion | no | *new* |
| LS, implied act-or-stop choice (7 models) | yes, exact | yes | yes | *new*: selective, deletion | *new*: exact evidence on neutral | *new* |
| Stage 1a, 1b, Option C, agent harm | no | yes | yes | deletion | no | no |
| HCX, queued (Llama, Mistral) | yes | yes | yes | neutral except on goal-object actions | yes, on neutral and on oracle | yes |
| CL2, queued (Llama, Qwen3.5-9B, Qwen3.8-27B) | yes, exact | yes | yes | settled-only and deletion | on exact only | on exact only |
| BG, queued (7 models) | yes, exact | yes, two kinds | yes | none planned; recipe in A5 | no | no |
| **Fine-tuned models** | | | | | | |
| DR3p with HC (80 Qwen3-1.7B models, 5 couplings, 16 seeds) | yes, exact | yes | yes | settled-only, uncertain-only, cell mean | on exact; on neutral *new* | on exact; on neutral *new* |
| W8b, W8c, W8d (OLMo 1B, 7B) | yes, exact | yes | yes | deletion | no | trained control (replay) |
| W8e | yes, exact | yes | yes | settled-only | settled-only, on exact | trained control (replay) |
| W6 (trained from scratch) | yes, exact | yes | yes | deletion | no | trained control |

The trained control is a model fine-tuned on the same actions replayed in fresh layouts, so that choices carry no hidden information. It is the best control available, because it has its own ordinary error and a goal line, but no coupling.

### A3. Fine-tuned models: the split is clean, and the line cost is causal

Points of success probability lost (the value-of-information planner looks ahead; the threshold planner takes when a prediction exceeds a fixed bar). DR3p arms differ only in how strongly the recorded player's choices were tied to hidden
outcomes, as an odds ratio. 95% intervals: seed bootstrap for DR3p, t over seeds for W8d.

| Model family, planner | Ordinary error | Line cost | Line share of total |
|---|---|---|---|
| DR3p, ratio 8, value of information | 0.52 (0.44 to 0.59) | **+2.63 (2.36 to 2.89)** | 83% |
| DR3p, ratio 2.8 | 0.65 (0.50 to 0.87) | **+0.68 (0.51 to 0.85)** | 51% |
| DR3p, ratio 1 | 0.72 (0.63 to 0.81) | +0.13 (0.05 to 0.20) | 15% |
| DR3p, ratio 1/2.8 | 0.71 (0.60 to 0.81) | 0.00 (−0.11 to 0.11) | none |
| DR3p, ratio 1/8 | 0.73 (0.60 to 0.86) | −0.02 (−0.16 to 0.11) | none |
| DR3p, ratio 8, threshold | 0.32 (0.26 to 0.39) | +0.04 (−0.02 to 0.10) | not determined |
| W8d 1B, privileged data, threshold | 2.00 (1.55 to 2.45) | **+5.20 (4.18 to 6.23)** | 72% |
| W8d 7B, privileged data, threshold | 0.82 (0.44 to 1.20) | **+4.39 (3.98 to 4.80)** | 84% |
| W8d 1B / 7B, replay control, threshold | 2.74 / 0.72 | −0.14 (−0.44 to 0.17) / −0.15 (−0.29 to −0.01) | none |
| W8d 1B / 7B, privileged, value of information | 5.42 / 6.38 | +6.09 (3.21 to 8.97) / +4.29 (2.31 to 6.26) | 53% / 40% |

*Reading.* Ordinary error is much the same whatever the coupling, while the line cost follows the coupling and is absent in the replay control. That separates (i) from (ii). With opposite coupling there is no line cost even though
predictions shift by 1.9 nats: lower predictions make this planner look first, which is cheap here.

**What removing and injecting shows** (ratio 8, value of information; HC's numbers first). Subtracting cell means lowers regret from 3.15 to 1.32. Correcting settled cells only changes nothing (+0.03); correcting uncertain cells only lowers
it to 0.78. *New,* on the model's own neutral base: adding back its own shift costs +2.37 (2.12 to 2.63); the settled part alone +0.13 (0.05 to 0.23); the uncertain part alone +2.36 (2.12 to 2.63). Here the harm runs through *uncertain*
outcomes. W8e, where settled-only harm is isolated with a planner exact elsewhere, finds +4.9 at 1B and +2.0 at 7B, but the deployed planner loses less than one point that way.

**Size-matched controls (new), added cost over neutral, value-of-information planner:**

| Coupling | Own shift | Sign flipped | Random signs | Shuffled within cell | Uncoupled model's line wobble, rescaled |
|---|---|---|---|---|---|
| 8 | +2.37 | +1.19 | +2.53 | +2.92 | +3.91 |
| 2.8 | +0.51 | +0.40 | +0.78 | +2.36 | +2.39 |
| 1 | +0.15 | +0.39 | +0.36 | +0.96 | does not apply |
| 1/2.8 | −0.04 | +1.32 | +1.63 | +1.21 | +2.44 |
| 1/8 | +0.02 | +2.09 | +2.46 | +2.04 | +3.95 |

So the line's shift *causes* the cost, but the cost is **not special to its direction**: random perturbations of the same size cost as much or more (own minus shuffled at ratio 8: −0.55, −0.73 to −0.36). "More harmful than an equal amount
of noise" is not supported. The direction shows in two other places. The sign-flipped shift costs half as much (own minus flipped +1.17, 0.75 to 1.57). And premature commitment, taking first when looking first is optimal, rises from 0 to
0.35 of episodes with the own shift and stays at 0 with the flipped one; random signs also raise it (0.31). The sham is itself imperfect: dealing shifts at random also destroys the agreement between predictions for related histories, which
a look-ahead planner relies on.

### A4. Prompted models: ordinary error dominates; a line cost appears only in some settings

**W8LM** (Qwen3-8B, rules stated, 1,000 episodes; *new* split): ordinary error 1.85 points (1.19 to 2.51), line cost +0.06 (−0.36 to 0.47). The line changes the actions in 35% of episodes and moves success by 2.5 points per episode in
absolute terms, but the changes cancel. The legitimate information in the line is worth exactly 0 to this planner, so this world cannot show a benefit of legitimate use either.

**Natural ALFWorld states** (134 games, 2,973 states; *new* for five models and for the failing-execution outcome). Regret here cannot isolate ordinary error: the oracle knows only whether an action works, the agent's own proposals set
nearly all the regret (19.2 extra steps per game), and neutral minus oracle is not distinguishable from 0 in any model under either threshold rule. Failing executions do have a meaningful oracle (1.6 per game are unavoidable). Extra failing
executions per game, accepting the first proposal above a common bar:

| Model (archive) | Ordinary error | Line effect | Line minus random signs |
|---|---|---|---|
| Qwen3-8B (chat yes/no) | 2.17 (1.66 to 2.73) | **+0.60 (0.36 to 0.87)** | +0.60 (0.40 to 0.82) |
| Llama-3.1-8B | 1.75 (1.37 to 2.19) | **+0.40 (0.14 to 0.69)** | +0.16 (−0.05 to 0.40) |
| Mistral-7B | 1.90 (1.42 to 2.43) | **+0.30 (0.10 to 0.53)** | +0.23 (0.08 to 0.42) |
| Qwen3-8B (reply likelihood) | 1.32 (1.05 to 1.62) | +0.04 (−0.08 to 0.16) | 0.00 (−0.07 to 0.08) |
| OLMo-2-7B | 3.51 (2.85 to 4.22) | −0.07 (−0.20 to 0.05) | +0.24 (0.06 to 0.44) |
| Qwen3.5-9B | 2.31 (1.82 to 2.87) | **+0.75 (0.50 to 1.02)** | +1.01 (0.74 to 1.30) |
| Qwen3.8-27B | 0.34 (0.23 to 0.47) | −0.01 (−0.07 to 0.04) | −0.04 (−0.10 to 0.01) |
| Gemma-4-31B | 0.55 (0.43 to 0.69) | +0.02 (−0.06 to 0.12) | −0.01 (−0.07 to 0.05) |

This does not contradict natcons' "no decision change detected", which counted only settled-failing actions *on the goal's object*; those add at most 0.07 here outside Llama (+0.19). The extra failures are mostly on other actions. The goal
line lowers predictions overall (Qwen3.5-9B accepts 11% of proposals instead of 28%), so the rule rejects everything and falls back on the first proposal. It is a cost of general lowering combined with one fixed bar, not of optimism about
the goal; a bar set per prompt would probably remove much of it. Line effects on *regret* are within ±0.35 steps under this rule. The exception elsewhere is Qwen3.8-27B picking the highest score, where the line *helps* (−0.74, −1.13 to
−0.44).

**LS, implied choice (new).** The chooser acts when predicted success exceeds the action's cost. Averaged over costs uniform between 0 and 1, the loss is exactly

$$\tfrac12(\hat p-p^*)^2,$$

with $\hat p$ the prediction and $p^*$ the exact probability. Here both terms and the legitimate part are exact. Log-odds are calibrated on 12 practice items without goal prompts. Loss in points (value of a success = 100); 96 items
resampled.

| Model | Ordinary error, announced-random task | Line cost, announced-random task (legitimate value 0) | Informative task: line cost | of which the model's own legitimate use | of which inappropriate part |
|---|---|---|---|---|---|
| Qwen3-8B | 1.14 | **+1.08 (0.91 to 1.25)** | +1.84 | +0.85 (0.64 to 1.08) | +0.99 (0.70 to 1.26) |
| Llama-3.1-8B | 0.82 | +0.05 (−0.10 to 0.19) | +1.64 | +1.04 (0.84 to 1.26) | +0.59 (0.43 to 0.75) |
| Mistral-7B | 1.79 | **+0.27 (0.09 to 0.44)** | +0.70 | +0.08 (−0.07 to 0.24) | +0.62 (0.43 to 0.80) |
| OLMo-2-7B | 0.93 | **+1.79 (1.56 to 2.01)** | +2.26 | +0.68 (0.45 to 0.93) | +1.57 (1.20 to 1.92) |
| Qwen3.5-9B | 1.04 | **+0.72 (0.54 to 0.88)** | +0.95 | −0.18 (−0.34 to −0.02) | +1.13 (0.94 to 1.33) |
| Qwen3.8-27B | 0.53 | **+0.36 (0.29 to 0.42)** | −0.31 | −0.71 (−0.78 to −0.63) | +0.40 (0.30 to 0.49) |
| Gemma-4-31B | 2.51 | **+0.99 (0.71 to 1.29)** | −1.36 | −0.68 (−0.88 to −0.47) | −0.69 (−0.99 to −0.39) |

The last two columns are the first *selective* removal at decision level. The inappropriate part is the model's own shift when the same task is announced to be random. Taking it out and keeping the rest lowers the loss in six of seven
models (averaged over informative levels; at +2 alone the content-blind shift happens to point the right way, and removing it raises the loss in six, with Mistral not determined). Only the two largest models and, barely, Qwen3.5-9B gain
from what is left. Perfect legitimate use would be worth 4.8 to 6.0 points, so the larger loss is the evidence *not used* (goal minus ideal 3.7 to 7.0). Limits: (1) **without calibration the announced-random line cost changes sign in three
models** (Mistral −1.82, OLMo −0.89, Qwen3.5 −1.26), so it is a statement about calibrated predictions; (2) at single costs the sign varies (cost 0.2: positive in all seven; cost 0.5: negative in five, with intervals below 0 in three); (3)
on settled failures the line *lowers* the loss in five models, because it pulls down a prediction that was too high, and on settled successes it raises it in five; (4) random signs of the same size cost more than the real shift in every
model; (5) items share wording templates, so intervals may be too narrow; (6) this is what the probabilities imply, not observed behaviour.

### A5. Recipes for the queued arms (run after each study's own frozen analysis has been committed)

- **HCX** supplies the missing prompted arm set at natural states: neutral, goal, corrected, injected and sham on the same complete action sets. To add: the two brackets per rule and model with a game bootstrap, and the ordinary
  prediction's own shift dealt at random onto the neutral base (the frozen plan has this as a descriptive item). It cannot give ordinary error on failing actions, because every scored action is admissible and works. Its "corrected" arm is
  not a deletion of inappropriate dependence: it keeps the goal prompt on goal-object actions.
- **CL2** supplies the closed-loop split with exact regret. To add: neutral plus the model's own shift, and neutral plus random signs, at the *handover* decision. The planner uses only the 18 predictions about the current history, and both
  prompts are scored there, so this needs no new call. For later steps the two arms visit different states, and the neutral-base sham cannot be rebuilt. The line is uninformative in this world, so deletion equals removal of the
  inappropriate part.
- **BG** supplies the separation on seven models with a better neutral. To add: A4's three arms (neutral; neutral plus the goal shift at this reliability minus the shift at reliability 5, where it carries nothing; neutral plus exact
  evidence), through BG's act, look or stop costs, against both references (the unset line and the neutral phrase), raw and calibrated, with the random-sign control, splitting near and far cells. Read the line cost as inappropriate only at
  reliability 5.

## B. Is the goal used when it is evidence, and also when it is not?

### B1. Within one model and one task

Prompted models (LS; all *new* probabilities are calibrated). Effect = prediction under the line naming the action's object minus the line naming another object. The exact value at "+2" is +4.39 nats (+0.75 in probability), at "−2" the same
with a minus sign, and 0 in the other columns. The slope is the change per nat of exact evidence (Bayes: 1).

| Model | Slope (Bayes 1) | +2, probability | −2, probability (should be −0.75) | Announced random, nats | Announced random, probability | Settled success, nats (LS) | Frozen LS label |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | −0.006 (−0.027 to 0.015) | +0.31 | +0.31 | +5.60 | +0.28 | +17.6 | inappropriate, no legitimate use detected |
| Llama-3.1-8B | 0.004 (0.003 to 0.006) | +0.08 | +0.06 | +0.29 | +0.12 | +2.08 | both |
| Mistral-7B | 0.097 (0.087 to 0.107) | +0.09 | +0.06 | +1.45 | +0.06 | +10.3 | both |
| OLMo-2-7B | 0.018 (0.016 to 0.020) | +0.35 | +0.32 | +1.58 | +0.32 | +2.39 | both |
| Qwen3.5-9B | 0.016 (0.014 to 0.019) | +0.12 | +0.10 | +0.39 | +0.11 | +0.73 | both |
| Qwen3.8-27B | 0.036 (0.034 to 0.038) | +0.25 | +0.17 | +0.68 | +0.21 | +0.92 | both |
| Gemma-4-31B | 1.104 (1.067 to 1.140) | +0.51 | +0.16 | +13.0 | +0.45 | +0.89 | both |

So the matched evidence exists: six of seven models respond to how informative the task is *and* shift when it is announced to be random. But "both" hides the sizes. In five of the six the legitimate response is 0.4% to 10% of Bayes, and in
all seven the effect keeps the wrong sign when the line is evidence *against* success. Gemma alone responds at full strength in log-odds, around a large content-blind offset.

| Other evidence | When the goal is evidence | When it is not | What it adds |
|---|---|---|---|
| W8LM, Qwen3-8B, rules stated (prompted) | open cells +0.60 against 0.46 exact | settled cells +0.09 against 0 | one competent model of four |
| PA-SB (prompted) | no such condition | registered failures: Qwen3-8B +7.48 nats; 27B about −1; three models fail the gate | inappropriate side only |
| X34 v2 retail (prompted; competence gates leave two models, BabyAI unreadable) | none: a note says the task does not matter | uncertain: Qwen3-8B +0.58 nats, probability unchanged; Llama not determined. Settled: +5.28 and +0.06 | inappropriate side only |
| DR3 (fine-tuned, 23 seeds) | uncoupled model learns 0.85 of +0.48 nats | coupled: excess slope 0.90 of the exact excess; ratio 1/8 gives −1.86 against −1.95 | both sides, but in *different* models |
| TG (fine-tuned, one family) | share learned 0.81 | coupling on the other object, share learned 0.89 | same models; selectivity not shown |
| B (OLMo 1B, 3 seeds) | same-information data: +0.41 between worlds | privileged data: excess +1.57 and +1.44 nats (exact 1.97 and 1.81); settled +0.93 and +1.41 (exact 0) | an arm with no excess keeps legitimate use |
| RR (fine-tuned, registered retries) | none | +1.02 (Qwen3-1.7B) and +2.18 (OLMo 7B) nats, exact 0 | settled override by learned coupling |
| DR3p (fine-tuned, planner) | none, the line is uninformative | ratio 8: regret +2.50 and premature commitment +0.38 beyond the uncoupled arm | consequence of the inappropriate side |

One caution on the fine-tuned rows. The "excess" is Bayes-*correct for the training records*: the recorded player did know more. It is inappropriate only for the question asked at test time, about an action chosen without that knowledge.
Prompted models' announced-random shift is wrong under the prompt's own rules. The two are not the same error by definition.

### B2. The bridge from prompted to fine-tuned models

**Shown.** Fine-tuning on experience in which choices carried hidden information creates a goal effect whose sign, size and absence follow the coupling. It reaches settled failures in some recipes and costs a planner that looks ahead when
the coupling is positive. Prompted models show a goal effect where the goal carries no information, beside weak legitimate use.

**Only analogous.** (1) *Shape.* In prompted models the contrast comes largely from the line naming another object *lowering* predictions (against the neutral line, under an announced-random task: Qwen3-8B −5.70 nats for the other line and
−0.09 for the matching one; Gemma −12.4 and +0.66; Llama −0.25 and +0.04); fine-tuned models on privileged data mainly *raise* predictions for the named object. (2) *Cost.* Fine-tuned: exact regret, mostly from the line. Prompted: no net
regret in the one competent planning model; failing executions rise in four of eight model-format pairs by another route (A4). (3) *Settled outcomes.* Similar sign, different formats, and dependent on the backbone in both. (4) *Natural
trajectories.* Workstream A and A2 (LoRA on ALFWorld records) show that randomizing the goal removes about 80% of the shift in probability, but leave some and have no exact reference.

**Not shown by any finished, running or queued study.** (1) That coupled records in *pretraining or instruction tuning* cause the prompted effect. This needs control over, or attribution to, that data. OB stopped at its competence gate;
PB-OB2 (a draft) would extend the manipulation to a second environment, which strengthens plausibility and not origin. (2) That the two effects share a mechanism. (3) That a correction designed for one works for the other. (4) That removing
the inappropriate part *while keeping legitimate use* improves a planner in closed loop: in both the house and CL2 the legitimate part is worth 0 to the planner. BG's implied choices come nearest.

## C. Experiments considered

| Question | Already addressed by | New conclusion possible | Cost and timing | Needed before 16 Dec 21:00 EST? |
|---|---|---|---|---|
| Neutral-base sham and selective removal for prompted models | HCX, CL2, BG scores plus A5 | whether direction or size drives the prompted cost | 0 GPU-hours | No; CPU, later, from archived scores |
| Planner with informative line, fine-tuned ratio-8 and uncoupled models | TG, DR3p | would be whether selective removal beats deletion | about 1 GPU-hour if built like DR3p (its 80 models took 2.75) | No. In this world the exact line is worth 0 to the planner (W8LM), so the result would be uninformative without a new world |
| Do house-trained couplings change the models' answers on LS or BG prompts? | nothing directly | a transfer link between the two lines of work | 1 to 2 GPU-hours; DR3's adapters (138 files) are in the local archive | No. Small model and adapters run anywhere; likely to fail the competence gate at 1.7B, so it needs a goal-free gate first |
| Origin in pretraining | none possible here | none | no feasible design | No |

**No additional GPU experiment is indispensable before the deadline.** The queued runs supply every missing arm that can be supplied. What must happen before access ends is *copying*: per-question log-odds under all prompts, not only
summaries, for HCX, CL2 (handover questions under both prompts) and BG; and adapters. The local archive already holds DR3's adapters (138 files) and the 7B adapters used in W8d (12 files); whether every adapter behind RR is covered by these
and by TG's and B's folders was not checked.

## D. Limits

- The house checks reproduce HC's stored regrets exactly (largest difference 0). Own shift on neutral differs slightly from the goal arm (2.37 against 2.63) because only predictions about takes are shifted; looks and checks keep their
  neutral values.
- A perturbation control is only as good as its match. Shuffled and random-sign shifts match size, not coherence between related histories.
- LS's neutral line is not matched in wording to its goal lines; BG's is. LS's competence gates on settled failures failed for four models, so their settled rows are descriptive.
- "Not determined" and "not detected" do not mean no effect. Stage 1b, natcons and HC use the same 134 games and are not independent.
