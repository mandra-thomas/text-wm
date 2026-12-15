# W9v2 tiny backend: why every main_tiny run failed the competence gate (diagnosis, 2026-12-15)

**Status.** Diagnosis and proposal only, written while the owner is away; nothing here decides anything. CPU only,
no job submitted, no frozen artifact changed (code at `research-W9v2-deviation-2026-12-14-D1`, 4b1942d; ICE outputs
under `/storage/ice1/2/1/gmat3/research/W9v2/` read, never modified). Local checks ran on copies of two round-0
directories (`F1_s0_frozen`, `F3_s0_frozen`), the fixed sets `tiny/fixed_LR1.pkl` and every run's
`round_00/metrics.json`.

**Answer in one paragraph.** No implementation fault was found. The frozen evaluator reproduces the stored gate
numbers exactly from the saved models; the history-blind baseline, recomputed independently from freshly computed
exact probabilities, is the stored value; the models fit their own training data where the data are plentiful
(including, for the privileged families, the logged success rates that differ from the interventional ones). The
failure is a property of the design: the gate is measured on W9's fixed probes (random-tester histories, any take,
three task lines), most of which the goal-directed collectors never visit, and W6 had already recorded, before W9v2
was designed, that this tiny model trained from random weights on goal-directed data fails exactly these criteria even
with up to 32 times the data (320,000 trajectories) or more than 5 times the steps (16,000). W6 passed its gate only after goal-free pretraining, a stage the W9v2
tiny backend does not have. For the fully privileged family (F5) the gate is in addition unreachable in principle: a perfect learner of its
data scores 0.68 of the history-blind divergence, because the gate's reference is the interventional probability,
which privileged data do not follow (section 4). Under
the frozen rules the tiny main therefore stops at the competence gate: 48 of 48 runs excluded, no family classified,
and W9's step 2 counts as "no", so the LoRA main is not released.

## 1. What was run and what the gate asks

`main_tiny` (48 runs: families F1 to F7, three seeds, each with a frozen control) trains W6's TinyGPT (configuration
"ref": 2 layers, width 128, 4 heads) from random weights in every round on that round's N = 10,000 real house episodes
(generator LR1), 3,000 steps, batch 128, learning rate 1e-3, symbolic rendering. Each round's model is scored by W9's
competence gate (W9 specification section 4.3; W9v2 design section 7.1, step 4) on the 120 fixed probes of
`house_dynamics.Fixed` (built by `evaluate.build_probe_set(gen, n=120, seed=1)`). Each probe is a history of 0 to 5
steps from the uniform random tester with one queried take; a quarter are settled failures (retry, carried, locked,
other); each is scored under the three task lines (find object 0, find object 1, explore). The gate passes when both
conditions hold:

$$
\overline{\mathrm{KL}}\big(p^{\mathrm{int}} \,\|\, \hat p\big) \;\le\; 0.5 \times \overline{\mathrm{KL}}\big(p^{\mathrm{int}} \,\|\, c\big),
\qquad
\mathrm{AUC}_{\text{unsettled vs settled, explore line}} \;\ge\; 0.9,
$$

where $p^{\mathrm{int}}$ is the exact interventional success probability of a probe line, $\hat p$ the model's, the bar
is the mean over the 360 probe lines of the Bernoulli divergence, and $c$ is one history-blind constant, the mean of
$p^{\mathrm{int}}$ over all probe lines. A round-0 failure (or a frozen control's) writes `INCOMPETENT.json` and stops
the run; the analysis excludes such runs.

## 2. The stopped result (all 48 runs, round 0)

Every run stopped at round 0. The history-blind divergence is 0.294 nats in every run (one fixed probe set). Runs that
share a seed and a collector at round 0 (a frozen control and its exact-start line; F6 with F2; F7 with F4) trained on
identical data with an identical seed, and their numbers are identical, so there are 24 distinct fits.

| Family (collector) | KL / history-blind KL, by seed (exact start) | AUC, by seed | KL ratio, start −3 |
|---|---|---|---|
| F1 (same-information, soft) | 1.18, 1.42, 1.26 | 0.61, 0.52, 0.57 | 1.08, 1.08, 0.89 |
| F2 = F6 (same-information, threshold, exploration 0.05) | 1.55, 1.80, 1.81 | 0.48, 0.59, 0.46 | 2.10, 3.03, 2.94 |
| F3 (mixed informed 0.5) | 1.47, 1.18, 1.56 | 0.58, 0.56, 0.60 | none |
| F4 = F7 (mixed anti-informed 0.5) | 1.16, 0.73, 0.95 | 0.65, 0.74, 0.54 | none |
| F5 (privileged) | 2.44, 1.85, 2.16 | 0.56, 0.55, 0.40 | none |

The KL condition needs a ratio of at most 0.5; the best fit reached 0.73 (F4 seed 1). The AUC condition needs 0.9; the
best fit reached 0.74 (the same one). In most fits the model is worse than the history-blind constant (ratio above 1).

## 3. Checks for an implementation fault (question 1)

**3.1 The stored numbers are reproduced from the saved models.** `F1_s0_frozen` and `F3_s0_frozen` round-0
`model.pt` were loaded locally with `TinyBackend.load` and scored with the frozen `TinyBackend.scorer` and
`evaluate.probe_metrics`. Reproduced: F1 KL 0.34651 (stored 0.34651), AUC 0.6051 (stored 0.6051); F3 KL 0.43137
(stored 0.43137), AUC 0.5760 (stored 0.5760). The model is the one evaluated and is loaded correctly.

**3.2 The history-blind baseline is right and on the same distribution.** The exact interventional probabilities of all
360 probe lines were recomputed from scratch with `exact.interventional` (largest difference from the stored `exact`
field: 0). Their mean is $c = 0.2261$ and the mean divergence to it is 0.29415, the stored value. A stronger baseline,
one constant per task line, gives the same 0.29415 (under LR1 the interventional probability does not depend on the
task line). The baseline uses the same probes, the same task lines and the same exact references as the model's KL.

**3.3 Rendering, readout and labels are consistent.** Training (`TinyBackend.train` → `sym_encode`, loss on
observation tokens) and scoring (`sym_encode(task, history) + [action token]`, log-probability of `TAKE_OK` minus
`TAKE_FAIL` at the action position) use one encoder and the position that, in training, predicts the observation of
that action; this is W6's `probe_inputs` construction. W6's `nll` (position j predicts token j + 1) is used unchanged.

**3.4 The models learn their own data where the data are plentiful.** For every (task line, history, take) key that
occurs at least 30 times in the round's episodes (24 keys per run, mostly empty histories), the model's probability
was compared with the empirical success rate in the training data:

| Run | Mean absolute model − empirical | Correlation model, empirical | Mean absolute exact interventional − empirical |
|---|---|---|---|
| F1_s0 (same-information) | 0.024 | 0.43 (all values near 0.07, little spread) | 0.028 |
| F3_s0 (mixed informed) | 0.014 | 0.996 | 0.259 |

F3's model reproduces the inflated logged success rates of its privileged data (about 0.54 against an interventional
0.067 for a take from an unlooked box under the naming task): the label target is correct, and the model is fitting
what it is given. The final training loss (0.37 for F1, 0.33 for F3) equals the loss on the round's own last 1,000
episodes (0.37, 0.35): no sign of a train/evaluation mismatch.

**3.5 The probes are mostly outside the training distribution.** Probe lines whose exact (task line, history, take)
key occurs in the round's 10,000 episodes: 27% (F1 and F3); at least 10 times: 19%. Settled probe lines that occur at
all: 4 of 96 (F1), 7 of 96 (F3). On F1:

| Probe lines | Model KL | History-blind KL on the same lines |
|---|---|---|
| key seen at least 10 times in training | 0.005 | 0.111 |
| key never seen in training (73%) | 0.469 | 0.354 |

Where F1's model has data it is almost exact (KL about 2% of the constant's on those lines); it fails on the histories
the same-information collector does not produce: random-tester histories, takes of the object the task does not name,
and above all the explore task line, on which the collector almost never takes (F1's mean prediction on unsettled
probes under the explore line is 0.075 against an exact 0.308; the AUC uses that line). The tiny model does not
generalise the rule "a failed or locked take fails" to histories it has not seen: the settled probes it never saw get
0.04 to 0.09 under the explore line, about the same as unsettled ones (0.055 to 0.116).

**3.6 The loss decreases and then plateaus.** F3_s0's stored curve: 3.75 at step 1, 0.59 at 51, 0.36 at 151, then
between 0.29 and 0.42 to step 3,000 (final 0.33); F1_s0: 3.75, 0.56, 0.34 at 151, final 0.37. The fit is done by step
about 200; more steps on the same data do not change the out-of-support probes. A local retrain of F1_s0 round 0 from its saved
episodes was started and stopped unfinished after 14 minutes (this laptop runs the tiny model several times slower
than an ICE core); as instructed for that case, the saved round-0 models were evaluated instead of retrained.

**3.7 W9 and W6 data generation agree.** The W9v2 episodes are real house episodes (`world.step`) with the same
encoder W6 used; the difference from W6 is the data source and the missing pretraining stage (section 5), not the
generation code.

## 4. What a perfect learner of each collector's data would score

The gate compares the model with the exact interventional probability. A perfect learner of a privileged or
anti-informed collector's data learns that collector's logged conditional, which differs from the interventional one
by design (that difference is what W9 studies). The exact logged conditional of each round-0 collector (exact start
predictor, `exact.observational`), scored as a predictor on the same probes:

| Collector (round 0, exact start) | Families | KL / history-blind KL | AUC |
|---|---|---|---|
| same-information, soft, exploration 0.2 | F1 | 0.00 | 1.00 |
| same-information, threshold, exploration 0.05 | F2, F6 | 0.00 | 1.00 |
| mixed anti-informed 0.5 | F4, F7 | 0.02 | 1.00 |
| mixed informed 0.5 | F3 | 0.27 | 1.00 |
| privileged | F5 | 0.68 | 1.00 |

So the gate is reachable in principle for F1 to F4, F6 and F7 (a learner that reproduced its data's conditional
everywhere would pass), and unreachable for F5: a perfect learner of the privileged collector's data fails the KL
condition (0.68 > 0.5). F5 and its control could never have entered the analysis under this gate. This is a separate
design defect from the competence shortfall, and any redesign has to address it (for example by gating a privileged
family's model against its data's own logged conditional, or by gating only the same-information controls).

## 5. Was competence predicted? (question 2)

**W6's design recorded, before W9v2 existed, that this model trained from random weights on goal-directed data fails
these criteria.** `research/W6-scratch:notes/research/W6_design.md` (version 3, frozen 2026-12-11, commit cb230cd),
section 10, "Sizing (competence only)":

> From random weights on goal-directed or random-tester data: S at 20,000 trajectories and 4,000 steps with the
> symbolic rendering at reference size (learning rates 0.001, 0.003), the s, xs and l configurations, and the word
> rendering; S at 80,000 and 320,000 trajectories, and at 16,000 steps; S in the factored rendering at 320,000; the
> random tester at 20,000 and 80,000. All failed B's criteria: settled AUC 0.62 to 0.79, and every final KL above half
> the history-blind baseline. B's pretrained model reached 0.95 on S data at 20,000.
>
> On the goal-free tester's data (LR1): symbolic reference at 80,000 trajectories and 4,000 steps met every criterion
> (settled AUC 0.96, KL 0.06 against 0.29).

S is B's same-information goal-directed player with 20% random actions, the closest W6 arm to W9v2's F1 collector.
W9v2 trains the same configuration on 10,000 episodes for 3,000 steps, below every W6 budget that failed. The observed
AUC range (0.39 to 0.74) is at or below W6's (0.62 to 0.79).

**W6's results add that even a competent start loses competence on goal-directed data.**
`research/W6-scratch:notes/research/W6_results.md`: "All 60 starting models met the competence criteria. After stage 2
no privileged, replayed or same-information model does. The gate file already showed this for one same-information
model before the screen ran (settled AUC 0.71)"; the settled AUC after stage 1 was 0.98, after stage 2 on
same-information data 0.74, on the random tester 0.91.

**W9's own specification recorded the gate failing for its first learner.** `W9_iterated_spec.md` section 7.1: "No run
passes the competence gate in any round. With 600 episodes a lookup table is too poor a predictor."

**W9v2 contains no competence precheck.** Its design takes "W6's TinyGPT, configuration 'ref' … W6's schedule"
(section 7.2) but not W6's stage-1 goal-free pretraining, and does not cite W6's sizing. Its smoke is contrast-blind and
its gate checks only engineering (scoring agreement, finite values, resume, completion; section 8 and 12), as designed.
W9's specification (section 8, step 2) requires "W6's competence gate passed", which W6's goal-free starting models did;
that gate concerned a pretrained start, not a model trained from scratch on agent data.

## 6. Classification and what the frozen rules say next (question 3)

**Genuine shortfall, not a fault.** More precisely: a design mismatch that was predictable from W6's record. The tiny
model trained from random weights on goal-directed agent data cannot read histories it has not seen, and W9's probes
are mostly such histories. For F5 the gate's reference is also one its data do not follow, so even a perfect learner
fails it.

**Frozen rules.** W9v2 design section 7.1: a round-0 (or frozen-control) failure makes the run uninterpretable (W9
specification section 4.3) and it is listed as excluded. The analysis job 7756072 did this: 48 of 48 excluded, no
configuration classified. W9 specification section 8: "'Not determined', 'not computed', a failed gate or a study not run
all count as *no*"; step 2 (the from-scratch model reading amplification or correction in some setting) is therefore
"no", and the LoRA main (step 3) is not released by it (W9v2 design section 8.2, "Gating under W9's specification").
The result to report is the stopped result of section 2: **main_tiny stopped at the competence gate; 48 of 48 runs
incompetent at round 0 (KL ratio 0.73 to 3.03 against a pass bound of 0.5; settled AUC 0.39 to 0.74 against 0.9); no
regime reading.** The CPU grid (design section 6.4) and follow-up F1 are unaffected: they do not use this gate.

## 7. Proposal (for the owner; none of it is approved or run)

There is no code fix that makes these runs pass without changing the design: the saved models do what the frozen code
trains them to do. Any continuation of the tiny main is a **post-data deviation** (48 gate-failed runs exist and their
gate numbers have been read), needs the owner's approval, and should be reported beside the stopped result above, never
in place of it. Options, cheapest first:

1. **Accept the stop (the frozen rule; no cost).** Report section 2 as the tiny main's result and record two lessons
   for later designs: a competence precheck of the learner on the collector's own data must precede a main, and a gate
   must be reachable by a perfect learner of every family's data (F5's is not).
2. **Rehearsal with goal-free data (most likely to pass, changes the question).** Each round trains on its episodes
   plus a fixed set of W6's goal-free history-focused tester episodes. Evidence it would restore competence: W6's
   tester-trained model passed (settled AUC 0.96, KL 0.06 against 0.29 at 80,000 trajectories and 4,000 steps), and in
   W6 continued training on random-tester data kept settled AUC at 0.91 while same-information data dropped it to 0.74.
   Cost to the science: the model no longer learns only from agent-generated experience; the tester data are
   interventional and task-independent, so they dilute and probably damp the feedback the study measures. The mix
   share would be a new free setting, to be fixed before any run.
3. **Warm start from a goal-free pretrained model (W6's two stages).** Pretrain once per seed (W6 stage 1), then
   train each round from it. W6's results predict failure: after 2,000 steps on same-information data no W6 model met
   the criteria. Not recommended without option 2's rehearsal.
4. **Gate on the model's own support (not recommended).** For example, on panel cells or on-policy takes, where F1's
   model is nearly exact (KL 0.005 against 0.111 on probe lines seen at least 10 times). This would change a frozen
   gate after reading which version passes; it is outcome-informed.

Whatever is chosen, it is a design change, not a bug fix: no test can "fail before and pass after" because no code
behaves differently from its specification. No candidate-fix branch was created. Before any rerun, the redesign
needs a written competence precheck: one ICE CPU job (a few minutes on 24 cores) training round 0 for F1 and F5,
three seeds, reading only the gate, with the pass rule fixed in advance.

**Cost of a rerun.** The four D1 packs took 2 min 27 s to 2 min 55 s each on 24 cores for round 0 only (about 1 CPU-hour
of process time each). A full 8-round main is about 8 times that: about 20 to 25 min per pack, about 8 CPU-hours per
pack, about 32 CPU-hours in all (4 × 24 cores × about 0.4 h reserved, about 40 core-hours), no GPU. A goal-free
pretraining stage (option B) adds one 4,000-step model per seed (3 seeds), a few CPU-minutes each on ICE.

## 8. Reproduction

Scripts and their outputs are in `notes/research/W9v2_tiny_competence_diagnosis/`: `repro_eval.py` (sections 3.1
to 3.5; outputs `repro_F1_s0_frozen.json`, `repro_F3_s0_frozen.json`) and `perfect_learner.py` (section 4; output
`perfect_learner.txt`). Run from the frozen tree (4b1942d) with `PYTHONPATH=.`, torch 2.2.2 on CPU, about 15 s each;
`python repro_eval.py DATA RUN` where DATA holds `fixed_LR1.pkl` and `runs/RUN/{manifest.json,round_00/}` copied from
`/storage/ice1/2/1/gmat3/research/W9v2/tiny/`.
