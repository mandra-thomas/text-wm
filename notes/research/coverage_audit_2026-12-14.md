# Coverage audit of the next-phase brief, 2026-12-14 20:30 CET (14:30 EST)

Maps every deliverable of the owner's next-phase brief (2026-12-13) to its implementation, review, test and execution
state. "Cloud, unpushed" means the work exists in a cloud session whose push to GitHub was refused (HTTP 403, no GitHub
app access at the time); those commits are not yet on any branch. Status words: done, partial, designed (no code for the
GPU path), in progress (an agent is working on it now), not started.

## Compute facts checked today

- **ICE cutoff:** PACE's announcement says fall-course ICE access ends at the end of the semester on December 17, 2026
  (https://pace.gatech.edu/2026/12/02/ice-access-fall-2026/); the hour is not stated. Job deadline therefore
  2026-12-16 21:00 EST, final copy-off that night. The earlier self-imposed "submit by Dec 15 noon" rule is withdrawn.
- **Ledger reconciled against Slurm:** GPU-hours by `sacct` since 2026-12-11: 79.83; ledger committed (actuals, every
  finished study's cap set to its actual): 79.7. No conservative cap above an actual remains. Program ceiling 200;
  used before the ledger 107.9. **Unallocated 7.3 GPU-h; contingency reserve 5.0 (untouched).** Anything beyond needs an
  owner decision on a higher ceiling or on releasing the reserve.
- **Archive:** all 44 study folders on ICE verified in the laptop archive (2026-12-13); every finished study's analysis
  outputs on GitHub. ICE cannot push to GitHub; preservation is by verified copy-off from the laptop.

## Workstream 1: reconcile and consolidate

| Deliverable | State |
|---|---|
| Integrate DR3, DR3p, W8d, W8e, W2s2, cross-family replications, acquired-vs-pretrained studies | done in the claims register (fifth and sixth updates, 8239ef4), independently reviewed (21 findings fixed) |
| Established vs environment/architecture-dependent conclusions; supported vs plausible mechanisms; contradictions; failed gates; open questions | partial: register sections exist (contradictions 30-40, could-not-verify); no single consolidated "conclusions by dependence" table yet |
| Keep log-odds, probability, decision change and regret distinct | done in each results note and the register; no cross-study table |
| Independent review of consequential interpretations | done for the register updates; the integrated synthesis (local only) not started |

## Workstream 2: appropriate vs inappropriate goal dependence

| Deliverable | State |
|---|---|
| Review ES, ESp failure, reviews; what must change | done (ES-v2 diagnosis: the look ladder is not read because repeated looks are absent from training) |
| ES-v2 design: sensors of known reliability, object-specific sensor, four arms (goal informative x choices reveal), settled vs open, evidence strength | designed + CPU code + exact references (checked against the generator) + power + one method review "not ready", revised; **cloud, unpushed (d3e2376)** |
| Factor: evaluation policy differs from logging policy | not in ES-v2; covered only by DR3p/W8 planners |
| Factor: causal relevance vs statistical association of action/goal | not started |
| Interventions preserving legitimate goal information while removing inappropriate dependence | not started in this phase (SI2/SIcal earlier stopped at gates) |
| Training + scoring pipeline on PACE, timing and competence smoke | not started |

## Workstream 3: cross-environment generality

| Deliverable | State |
|---|---|
| Review ALFWorld, TextWorld, TextCraft, tau, BabyAI investigations; mechanism-based predictions per environment written before data | done in X34-v2 design §2 (hashed), pushed 7fe9f49 |
| BabyAI v2 (uncertain U vs settled N0, gates, T2/T3, both readouts, 600 per class) | design + CPU code + method and implementation reviews pushed; **GPU scorer and job pipeline in progress (agent)** |
| BabyAI v1 settled-failure comparisons (T1, both constructions) | in progress (same agent); owner decided both constructions |
| T3 power improvement; prompt robustness arm | in progress (agent, branch research/X34-v2-power) |
| tau-bench uncertain-outcome class (X3 v2) | in progress (agent, branch research/X3-v2-tau) |
| v1 X3/X4 evaluation readings (C1/C2) | not run; items exist on ICE; to be added to the pipeline |
| Explain environment differences (information structure, settled share, logging policy, semantics, format, shortcuts, competence) | predictions only; tested by the runs above |

## Workstream 4: natural-environment consequences

| Deliverable | State |
|---|---|
| Why ALFWorld exposure was insufficient | done from committed aggregates (4.3% of states; deployed rules change the action at 0-1.3% of states) |
| Design: representative arm and stress-test arm, matched episodes, goal-aware vs goal-blind, success and regret | designed, revision 2 + one review (4 blocking, partly fixed); **cloud, unpushed (80eb553)** |
| Per-state archived data (laptop archive `research_2026-12/AH`) | not yet analysed |
| Implementation on PACE (agent loops, world-model scoring, planners) | not started |

## Workstream 5: theory

| Deliverable | State |
|---|---|
| Formal model, observational vs interventional, legitimate vs inappropriate dependence, selection, capacity, prior | done; two reviews (1 + 3 blocking fixed); **cloud, unpushed (8c51b4a)** |
| Classical vs new; literature | done, citations partly verified |
| Quantitative predictions vs data | partial: dose slope and reversal compared (parameter-free predictions miss); arm-specific leakage, B2 mixture curve, planning regret from DR3p caches outstanding |
| Unresolved questions turned into executable tests | not started |

## Workstream 6: iterated learning

| Deliverable | State |
|---|---|
| Reduced exact dynamics (correction, lock-in, bistability, preservation, oscillation, amplification under a mixed collector) | done, reviewed; **cloud, unpushed** |
| Multistep house world with policy-dependent visitation, endogenous collection, finite samples | partial (a house-loop port exists in the cloud commits); not validated |
| Neural world-model feedback loop on PACE | not started |

## Workstream 7: targeted experiments

| Deliverable | State |
|---|---|
| DR3p fragility perturbation check (CPU) | not started |
| W2s2 follow-up on fresh pairs (separate study) | not designed |
| Separating shortcuts, pretrained semantics, goal role, retrieval failure, application failure, coupling generalization | not designed in this phase |

## Workstream 8: papers A and B

| Deliverable | State |
|---|---|
| Outlines, contributions, figures, literature, qualified claims, essential experiments, venue fit | not started; kept local (never pushed) |

## Autonomous execution requirements

| Requirement | State |
|---|---|
| Machine-readable gates, safe failure, dependencies, resumable scoring, atomic markers | being built into the X34-v2 pipeline; earlier studies have them |
| Weights and data cached; no downloads in jobs | v1's four-model panel cached on ICE; new needs checked per pipeline |
| Atomic ledger reservations, no duplicate submissions, bounded retries | ledger + submit helpers (pattern of W2s2) |
| Automatic archive off ICE | not possible from ICE (no credentials); copy-off from the laptop after each study |
| Durable status file | `status_2026-12-13.md` (+ this audit) |

## Work started today (2026-12-14, owner's instructions)

Agents in parallel: X34-v2 GPU pipeline (scorer, Slurm chain, T1 both constructions, cost helper, implementation
review); T3 power and robustness arm; tau uncertain class; and, as their cloud commits are retrieved, ES-v2 to PACE,
natural consequences with the archived per-state data, theory completion, iterated learning in the house world, and a
targeted-experiments pass (workstream 7 and brief item 6). GPU submissions follow each pipeline's review and smoke.
