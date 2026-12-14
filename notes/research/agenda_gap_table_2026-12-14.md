# Next-phase agenda: owner of every deliverable and what is still uncovered (2026-12-14, after the targeted pass)

**Status.** Planning record, no result. Built from the coverage audit (`coverage_audit_2026-12-14.md`, 48643b5), the
coordinator's assignment of 2026-12-14 (Paper A agents) and the remote branches as fetched at about 21:00 CET. "Owner"
names the agent's branch; where an agent's branch was not yet on GitHub, the branch the coordinator announced is given.
"Uncovered" means no agent or branch is assigned to it after this pass. Paper narrative is not discussed here.

| Workstream | Deliverable | Owner (branch) | State after this pass | Uncovered remainder |
|---|---|---|---|---|
| 1 Reconcile | Integrate DR3, DR3p, W8d, W8e, W2s2 and the replications into the register | coordinator (`research/post-course-2026-12`) | done (sixth update, reviewed) | DR3p perturbation check (this branch) to be entered |
| 1 | Conclusions by dependence (established vs environment-dependent; supported vs plausible mechanisms) in one table | coordinator; Paper A gap audit (`research/paperA-gap-audit`) for Paper A's claims | partial | a register-wide "conclusions by dependence" table is not assigned |
| 1 | Log-odds, probability, decision and regret kept distinct | every results note | done per study | a cross-study table is not assigned |
| 1 | Independent review of consequential interpretations | coordinator | done for the register | review of an integrated synthesis not assigned |
| 2 Appropriate vs inappropriate dependence | ES-v2 (graded sensors, registration against suppression) to PACE | ES-v2 agent (`research/ES-v2-design`, c9e6eb8) | designed, reviewed, code; pipeline in progress | none |
| 2 | Legitimate vs inappropriate dependence on a common off-the-shelf platform, semantic and goal-role controls | Paper A (`research/paperA-legit-semantic`) | assigned 2026-12-14 | none |
| 2 | Factor: evaluation policy differs from logging policy | **this branch**: TG (`TG_design.md`): the naive and weighted models scored against an on-policy and an off-policy reference (crossover descriptive, near-certain); primary Q3, the weighted against the uncoupled model off-policy | implemented, smoke-ready, not approved (revision 2 after review) | a decision-level version (a planner whose actor is the logging player) is not designed |
| 2 | Factor: action and goal causally relevant or merely associated | **this branch**: TG Q1 (goal-irrelevant coupling xp1 in Qwen; goal role and word repetition not separated; from-scratch symmetry check) | implemented, smoke-ready, not approved (revision 2 after review) | none in the house world; off-the-shelf version not assigned |
| 2 | Interventions preserving legitimate goal information while removing inappropriate dependence | **this branch**: TG Q2 (exact inverse-propensity weighting under LR9; reads the net average task dependence against an uncoupled model, does not separate legitimate from inappropriate probe by probe) | implemented, smoke-ready, not approved (revision 2 after review) | interventions with *estimated* propensities (natural agent data) not designed |
| 2 | Training and scoring pipeline on PACE with timing and competence smoke | ES-v2 agent; this branch for TG | TG: contrast-blind smoke and gates written | none |
| 3 Cross-environment | BabyAI v2, uncertain against settled, T2/T3 | X34 agent (`research/X34-v2-design`) | pipeline in progress | none |
| 3 | BabyAI v1 settled-failure comparisons (both constructions) | X34 agent | in progress | none |
| 3 | T3 power and prompt robustness | X34 agent (`research/X34-v2-power`) | in progress | none |
| 3 | tau-bench uncertain class | tau agent (`research/X3-v2-tau`) | in progress | none |
| 3 | v1 X3/X4 evaluation readings | X34 agent | to be added to the pipeline | none |
| 3 | Fresh ALFWorld replication and predictive validity | Paper A (`research/paperA-alfworld-validity`) | assigned 2026-12-14 | none |
| 3 | Explain environment differences | X34 design §2 (predictions before data) | predictions only | testing waits for the runs |
| 4 Natural consequences | Why ALFWorld exposure was insufficient; representative and stress-test arms | natural-consequence agent (`research/natural-consequence-design`) | design revision 2, reviewed | none |
| 4 | Analysis of the archived per-state AH data | natural-consequence agent | not yet analysed | none (assigned) |
| 4 | Implementation on PACE | natural-consequence agent | not started | none (assigned) |
| 5 Theory | Formal model, literature, predictions | theory agent (`research/theory-agent-experience`) | done, reviewed; planning-transplant predictions being written | none |
| 5 | Unresolved questions turned into executable tests | theory agent; this branch's triage for workstream 7's six | partial | none |
| 6 Iterated learning | Reduced dynamics; house-world loop; neural loop on PACE | iterated-learning agent (`research/theory-agent-experience`, `wf/research/iterated/`) | dynamics done; house loop partial | neural feedback loop on PACE not started and not costed |
| 7 Targeted | DR3p fragility perturbation check | **this branch** (`DR3p_perturbation.md`) | done (post hoc, CPU) | none |
| 7 | Separations: shortcut, pretrained semantics, goal role, retrieval, application, settled generalization | **this branch** (triage) for the trained-model ones; Paper A for retrieval/application and off-the-shelf goal role | triage written; TG implemented | settled generalization: the DR3 per-item retry re-analysis (zero GPU) is recommended but not assigned |
| 7 | W2s2 follow-up on fresh pairs | none | not designed (triage rank 4: about 3.5 GPU-h, low gain per GPU-hour) | **uncovered by decision**, owner to confirm |
| 8 Papers | Paper A outline, contributions, figures, essential experiments | Paper A gap audit (`research/paperA-gap-audit`) | assigned 2026-12-14 (kept local) | none |
| 8 | Paper B (house-world training and agent-generated experience) outline and essential experiments | none | not started | **uncovered** |
| Autonomous execution | Machine-readable gates, safe failure, dependencies, resumable scoring, atomic markers | each pipeline (TG: prepare record, smoke gate, platform gate, DONE markers, time guard, one retry per run) | built per pipeline | none |
| Autonomous execution | Weights and data cached; no downloads in jobs | each pipeline | TG fetches Qwen3-1.7B-Base per job with FAM's SHA-256-checked fetch, as DR3 and DR3p did; it is not in the shared cache | caching Qwen3-1.7B-Base in the shared cache is not assigned |
| Autonomous execution | Atomic ledger reservations, no duplicate submissions, bounded retries | ledger + submit helpers | TG's helper refuses a second chain and allows one resubmission | none |
| Autonomous execution | Automatic archive off ICE | laptop copy-off (`ledger/copyoff.sh`) | not possible from ICE | structural (no credentials on ICE) |
| Autonomous execution | Durable status file | coordinator | `status_2026-12-13.md`, coverage audit | none |
| Item 6 | Further interventions on the information structure of agent-generated experience | **this branch**: TG Q2 (inverse-propensity weighting) | implemented | estimated-propensity weighting, provenance-conditioned training with the evaluation policy given at test time, and data-mixing schedules are not designed |

## Uncovered after this pass

1. Paper B outline and its essential experiments.
2. A register-wide table of conclusions by dependence, and a cross-study table of log-odds, probability, decision and
   regret.
3. The W2s2 follow-up on fresh pairs (by decision; owner to confirm).
4. The zero-GPU DR3 per-item retry re-analysis (settled generalization).
5. Information-structure interventions beyond exact inverse-propensity weighting (estimated propensities, provenance
   conditioning with the evaluation policy stated, mixing schedules), and a decision-level evaluation-versus-logging test.
6. The neural iterated-learning loop on PACE.
7. Caching Qwen3-1.7B-Base in the shared Hugging Face cache, so that TG (and any DR3-platform study) needs no download.
