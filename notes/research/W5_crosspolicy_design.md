# W5: training policy by deployment policy in the house world (design, version 2)

**Status.** Exploratory. Written 2026-12-11 before any W5 score exists. Version 1 (commit 7cadbf8) had four
confirmatory tests; the independent methodological review (`review_W5_method_2026-12-11.md`) showed they would mislead,
so this version has none. The estimands, scales, reading rules and report layout below are fixed in advance. Changes
after the freeze tag go to `W5_deviations.md` before the affected results are read. Point-by-point answers to both
reviews are in `W5_review_response.md`.

**Code.** Branch `research/W5-crosspolicy`, from `research/B-house`; no B file changed. `wf/research/w5/`,
`scripts/research/W5_*.py`, `pace/research/W5_*`, `tests/research/test_w5.py`.

## 1. Question

A world model is trained on experience from one policy and then used under another. Three things can go wrong, and an
error measured on the deployed agent's logs mixes them:

1. the training policy's choices carried information about the hidden state, and the model learned that as if it
   were dynamics (**selection**);
2. the deployed policy reaches different histories (**history-distribution shift**), on which the training data may
   have been thin (**training coverage**);
3. the deployed policy's own choices select the outcomes the model is scored against (**evaluation selection**).

W5 measures each against one common reference that no policy affects, the interventional success probability, which
the house world makes exact. It then asks the study's main question: **at a fixed share of privileged experience, does
making the rest of the experience more diverse bring the model closer to the policy-invariant dynamics, and by as
much as a perfect learner of the same data would gain?**

## 2. Existing evidence and boundaries

- **B** (`research/B-house`, `B_results.md`). W5 reuses its world, recipe, scorer and 27 trained models. B already
  showed that privileged experience teaches excess dependence on the task line (P − PR), and scored every arm on random-tester,
  held-out privileged and held-out same-information queries. That three-column matrix is reported here from B's
  stored scores. What B lacks: histories from other policies under a common query rule, an exploratory
  same-information arm, and a diverse mixture. B's mixtures (M25, M50, M75) vary the privileged *share*; W5 holds the
  share fixed and varies diversity.
- **Theory note** (`research/theory-invariance`, Proposition 3). The selection identity is standard (Ortega et al. 2021);
  it supplies the perfect-learner predictions and is not claimed as new. Pooled maximum likelihood over several
  policies converges to the pooled observational conditional, not to an invariant one; nothing here tests invariance-seeking objectives (that is SI and SI2).
- **F1** manipulates a history's apparent policy at inference. **SI** changes the objective. **A** and **A2** are the ALFWorld
  analogues. W5 touches none of their data.

**What was read before this design.** B's published results, and the across-seed standard deviations (not the means)
of the KL error on B's on-policy sets and of some differences between arms, computed from B's stored scores to size version 1.

## 3. Policies and arms

Generator LR9 (the object the task names is present with probability 0.9, the other with 0.5). Each policy mixes uniformly random
actions with an informed component.

| Name | Kind | Informed component | Random share | Training arm | Histories |
|---|---|---|---|---|---|
| rand | random | none | 100% | B | yes |
| S5 | exploratory | same-information player | 50% | **new** | yes |
| S | same-information competent | looks, then takes the goal object where it saw it | 20% | B | yes |
| P5 | privileged, exploratory | as P | 50% | B | yes |
| P | privileged | knows the hidden layout | 20% | B | yes |
| M25, M50, M75 | mixture, low diversity | S episodes with 25, 50 or 75% P episodes | 20% | B | no |
| **H4** | mixture, high diversity | rand, S5, S and P episodes, a quarter each | mixed | **new** | no |
| K | same-information, held out | as S, but checks a box's lock before taking | 20% | none | yes |
| PR, Q | B's controls | P's actions replayed on fresh layouts; P's histories with interventional targets for takes | 20% | B | no |

All arms have 20,000 episodes; three seeds (0, 1, 2); OLMo 2 1B base; B's recipe and learning rate. Trajectory *i* of a
seed has the same task and layout in every arm. H4 and M25 both take 25% of their episodes from P.

For rand, S5, S, K and Q-style or replayed data, a perfect learner of the arm's take outcomes would predict the
interventional probability exactly (**selection-free** arms; tested). For P, P5 and every mixture containing P it would not.

## 4. Query sets

Two kinds, for each history policy μ in rand, S5, S, P, P5, K. 3,300 queries in all, seed 2027, frozen SHA-256 in
`pace/research/W5_probes.expected.json`. Every query is scored on the task line its episode had.

- **Matched sets** (`hist_μ`, 300 each): 1 to 5 steps of μ's behaviour, then a take chosen by **one rule, the same for every μ** (B's
  tester-set rule, blind to the layout), in four equal strata of the exact interventional probability, with no repeated context.
  Between two matched sets only the history distribution differs; difficulty is held by the strata.
- **Own-take sets** (`dep_μ`, 250 each): one of μ's own takes after its own history, as in B's on-policy sets. They add μ's choice
  of action. About half of `dep_P` is empty-history queries, so it has 138 distinct contexts; results on it are split by empty and non-empty history.

## 5. Estimands

Let $f$ be a model's success probability on a query, $\pi^{\mathrm{int}}$ the interventional probability, $\pi^{\beta}$ the exact probability
under training arm $\beta$'s own data, and $\pi^{\mu}$ the exact probability under the deployed policy. For every query,

$$f - \pi^{\mathrm{int}} = \underbrace{\left(\pi^{\beta} - \pi^{\mathrm{int}}\right)}_{\text{training selection, exact}} + \underbrace{\left(f - \pi^{\beta}\right)}_{\text{learning residual, measured}} .$$

The error of arm $\beta$, seed $s$, on query set $D$ against a reference $r$ is

$$e_{r}(\beta, s; D) = \frac{1}{|D|}\sum_{x \in D}\left(f_{\beta,s}(x) - \pi^{r}(x)\right)^2 .$$

Squared error is the main scale because it is bounded; KL (clipped at $10^{-6}$ and at $10^{-3}$), signed error, wrong-decision shares by
direction, absolute log-odds error and the share of KL from the top 1% of queries are reported beside it.

**Competence.** $e_{\beta}(\beta, s; D)$, the error against a perfect learner of the arm's *own* data, says how well the arm was
learned on $D$, whatever its data taught. It is reported beside every contrast.

**E1. History shift, predictor fixed.** For each arm,

$$e_{\mathrm{int}}(\beta, s; \mathrm{hist}_{\mu}) - e_{\mathrm{int}}(\beta, s; \mathrm{hist}_{\mathrm{rand}}).$$

Identified: same model, same reference, same query rule and strata. For selection-free arms it is a change in learning residual; for
the others it also reflects how much learned selection those histories expose, which the exact term predicts.

**E2. Evaluation selection.** On `dep_μ`, the P model's error minus the S model's, under three references: interventional, *take-over* (μ
chose the history, someone else sets the queried take) and μ's own outcomes. Interventional to take-over is selection through the history, take-over to own outcomes is
selection through the queried take. Exactly, on `dep_P`, the second raises the success probability by 0.459 on average and the first lowers it by 0.009. "Reversal" is reported only if the comparison has
opposite signs under the interventional and own-outcome references, each clear of zero. For P's own takes this is close to a foregone conclusion given B, and is reported as a size, not a discovery.

**E3. Training coverage.** Two selection-free arms have the same exact target, so a difference between them on the same queries is not selection; it is
everything else that differs between the training sets (which histories, how many take outcomes, token statistics). Pairs: rand and S, S5 and S, rand and S5, Q and S, on each other's
training histories. "Crossover" is reported only if each is better at home. A one-sided advantage is reported as that.

**E4. Heterogeneity (main question).** For each query set,

$$\Delta_{\mathrm{real}} = e_{\mathrm{int}}(\mathrm{H4}) - e_{\mathrm{int}}(\mathrm{M25}), \qquad \Delta_{\mathrm{exact}} = \text{the same for perfect learners of the two pooled data sets.}$$

The exact value says how much diversity *could* help through the data alone, and is negative on all twelve sets (for example 0.0024 against 0.0392 on `hist_rand`, and
0.1155 against 0.2294 on `dep_P`): random and exploratory takes supply unselected examples of takes that S makes only rarely. The question is whether the trained model gets that benefit. Also reported, for H4 and each mixture: the share of its own exact selection
the model shows (slope of $f - \pi^{\mathrm{int}}$ on $\pi^{\beta} - \pi^{\mathrm{int}}$; 1 is all, 0 is none), and H4 against each single-policy arm.

**How E4 is read when H4 and M25 differ in competence.** H4's data could simply be easier or harder to learn, which would move its interventional error without
diversity having removed any selection. The label for each set is therefore fixed by this rule, applied by code (`diversity_reading`):

| Realised difference | Competence difference (own-reference error, H4 minus M25) | Reading |
|---|---|---|
| not clear of zero | any | not separated |
| clear of zero | clear of zero, same direction | confounded with competence |
| clear of zero | every interval end within half the realised difference | diverse better (or worse), competence matched |
| clear of zero | anything else | competence not shown to match |

"Clear of zero" means that both the 95% interval over seeds and the 95% bootstrap interval over queries exclude it. Only the third row supports a statement about diversity. Even then it does not say the learner found something invariant: agreement with
the exact value means pooling did it, and only a realised benefit clearly larger than the exact one would need another explanation.

## 6. Inference

No hypothesis test. Seed means with 95% t intervals on 2 degrees of freedom, the three seed values, a query bootstrap and log ratios. The seed is the unit of replication; three is few and intervals
will be wide. Absence of a clear difference is written as "not separated", never as "no difference". About 55 history contrasts, 18 evaluation contrasts, 8 coverage contrasts and 84 heterogeneity contrasts are printed or stored, so isolated intervals that exclude zero are expected by chance.

### What results would mean

| Finding | Reading |
|---|---|
| E1 large for P-type arms, small for selection-free arms | history shift matters here mainly because it exposes learned selection |
| E1 large for selection-free arms | accuracy itself does not carry across policies' histories |
| E2 reversal | scoring on the deployed agent's logs prefers the model that is worse for choosing actions |
| E4 realised near exact, competence matched | diverse experience helps at a fixed privileged share, as pooling predicts |
| E4 realised smaller than exact | models do not extract the benefit that the pooled data contain |
| E4 not separated or confounded | no statement about diversity |

### Controls and a known limit

- **Cue-only control.** A lookup on the task-line role and three surface cues (a look reported the object in this box; the history contains a failed take, a lock report or the object being carried; the box was reported unlocked), cross-fitted within each set. **Known before the freeze:** it is within a squared error of 0.0004 to 0.0021 of the truth on
  the matched sets and 0.0007 to 0.013 on the own-take sets, so in this world the interventional answer is close to a function of surface cues. E1 and E3 for selection-free arms can therefore
  only show whether models read those cues, not whether they learned deeper dynamics. E2 and E4 concern errors caused by selection, whose exact sizes for the arms involved range from 0.001 to 0.36. Sets where the cue-only error is at most 1.5 times the median selection-free model's are flagged.
- **Scoring check.** Each rescored model first scores 32 of B's probes and is compared with B's stored scores. The adapter's SHA-256 proves which model it is; the check catches a broken pipeline, and its limits
  (median 0.25 nats, 95th percentile 1.0, mean KL 0.005) allow for bf16 rounding across GPU types. A failing run is excluded and listed.
- **Batch effect.** H4 is trained now and M25 was trained in B. W5 retrains M25 seed 0 on identical data; the offset on every set is reported as a bound on this nuisance.
- **Leakage.** Prompts carry no layout and no provenance tag (tested).

## 7. Runs, gate, cost

1. `W5-smoke` (10 min): rescore S and P seed 0 and train S5 on 500 episodes, 30 queries each; write `gate.json`. Pass requires the frozen probe hash, all 27 adapters with archived hashes, both scoring checks, complete rows, no token
   straddling a span, and the right training policy.
2. `W5-rescore` (38 min): 27 B models. `W5-trainA` (38 min): H4 seeds 0 to 2, then M25 seed 0. `W5-trainB` (30 min): S5 seeds 0 to 2. Each needs the smoke to succeed and checks `gate.json` itself; a failed unit does not stop the others.
3. `W5-analysis` (CPU), after all three end, on whatever finished; exclusions are listed.

GPU limits total 1.94 GPU-h (cap 2.0), reserved in the shared ledger. There is therefore **no automatic resubmission**; a run lost to the time limit or the infrastructure is reported as missing. GPU types L40S, A100, H100, H200. B measured 53 s (H100) to 104 s (L40S) per run for loading and scoring 12,600 rows, and 124 s to 313 s for training.
Scratch under 1 GB. No expansion chains automatically. **Costed milestone:** seeds 3 to 5 for H4 and M25 (6 runs, at most 0.9 GPU-h), analysed on the new seeds alone, if the coordinator releases compute.

## 8. Limits

One 1B model, one synthetic world, one generator, single takes, three seeds. The interventional reference is for an agent that set *all* the actions in the history. Nothing here speaks to ALFWorld, pretrained models, planning performance or internal computation.
