# Handoff: Workstreams 5 and 6 (theory of learning from agent experience; iterated learning)

**Status: INCOMPLETE.** Written 2026-12-13 about 21:30 EST, before a hard stop at 22:00 (the machine went offline at
22:15). A continuation session should start from the tip of `research/theory-agent-experience`. Only this branch was
created or pushed. It was cut from `origin/research/theory-invariance` (8d2bb8e). CPU and writing only: no GPU, no
cluster, no downloads.

## What is done

- **Formal model note**, `notes/research/theory_agent_experience.md`. It contains:
  - the setup: hidden state, goal, privileged and same-information logging, and replay as same-information;
  - the observational and interventional conditionals;
  - the selection identity, and when goal dependence is legitimate (a remark, Proposition A);
  - tilted logging (Proposition B, corrected after review);
  - settled outcomes (Proposition C, taken from the earlier note);
  - selection effects of data generation, and a finite-capacity (coarsening) and pretrained-prior (log-linear pool)
    learner;
  - the classical-versus-open section with citations;
  - parameter-free predictions, compared with DR3 and DR;
  - a post hoc shrinkage fit with one held-out check;
  - the theory's failures (side asymmetry, settled retries);
  - a qualitative comparison with DR3p's planning results.
- **Iterated-learning note** (W9, exploratory), `notes/research/iterated_learning_dynamics.md`. It derives and
  simulates exactly, in a reduced world:
  - correction, including the pessimistic slow-down when old data are retained;
  - lock-in without exploration;
  - bistability caused by a prior, with both conditions;
  - preservation of the bias under a privileged collector;
  - period-2 and period-3 cycles for a coarse learner;
  - a proof of no amplification when logged successes are fixed.
- **Code:**
  - `wf/research/theory_ae/model.py` holds the selection identity, tilted logging, learner excess, dose slope and the
    threshold-planner regret.
  - `wf/research/theory_ae/iterated.py` holds the exact loop, targets, regret and Jacobian.
  - `wf/research/theory_ae/scenarios.py` produces `notes/research/theory_ae_scenarios.json` in about 1 s.
- **Tests:** `tests/research/test_theory_ae.py`, 9 tests in under 1 s. Run them with the repository venv's pytest; the
  system Python here has no pytest.
- **One independent adversarial review**, saved verbatim in `notes/research/review_theory_agent_experience_2026-12-13.md`.
  It raised 1 blocking and 14 non-blocking findings, all accepted. The fixes are in commit 86c7c16, and a response table
  is at the end of the review file. The review was run on commit bf69f0b. The fixes have not been re-reviewed.

## What is half-done (file names)

- **`theory_agent_experience.md` section 4.5, the planning comparison.** It is qualitative only. P-plan's
  premature-commitment share and regret, computed by `model.threshold_regret` and `model.premature_share`, have not
  been evaluated on DR3p's planner decision values. Those values are in DR3p's archived caches (ICE), which are not
  on this branch. Without them the comparison stays qualitative.
- **`theory_agent_experience.md` section 5, privileged against replay (B, B2, W2s).** It is stated but not computed.
  The exact B2 mixture curve can be computed with `take_success_prob_mix` in `wf/research/house/world.py`. That module
  is on `origin/research/DR3` and `origin/research/W9-iterated`, not on this branch. Copy it unchanged, or import it
  from a checkout, to compare with B2's committed metrics.
- **`theory_agent_experience.md` section 4.4, P-leak.** It uses one leak weight for all arms (stated as an
  assumption). The parameter-free version would compute arm-specific weights. Name a coarse statistic of the history
  (for example, one that drops the retry or lock information), then compute the logged-frequency share of each settled
  probe's class under each DR arm exactly, with `wf/research/dr/family.py` on `origin/research/DR3`. That would turn
  review finding 3 into a real prediction. It should be written **before** looking again at DR3's per-arm settled
  values. Those values are already known to this author, so a continuation should say so honestly.
- **`iterated_learning_dynamics.md`.** It runs on a reduced cell world, not on W9's house loop
  (`wf/research/iterated/` on `origin/research/W9-iterated`).

## What remains

1. Make the three half-done computations above, in the order planning, then B2 mixture, then arm-specific leak.
2. **Iterated learning, remaining cases.**
   - Port onto W9's exact multi-step house loop, so that visited states change with the policy. That is the missing
     one of the four quantities the task asks to separate.
   - Add a collector whose coupling depends on the predictor, the only route to amplification under the proof in
     section 2.
   - Add finite-sample noise.
   - Compare the contraction rates with W9's toy run (`W9_toy_infrastructure_test.json` on the W9 branch).
3. **Blind tests (section 7 of the theory note).** Freeze the prediction of the side asymmetry on empty-history probes,
   and the held-out arm on a platform that has not been run. Do this before any such data exist, and only with the
   owner's approval for any compute (none is proposed here).
4. Re-review the fixed notes once the computations above are added. Use one fresh reviewer, given file paths only.
5. **Literature.** Verify the four privileged-expert works the reviewer suggested (Weihs et al. 2021; Warrington et al.
   2021; Paster et al. 2022; Yang et al. 2023), and Rothschild (1974) and McLennan (1984) for incomplete learning.
   Then either cite them properly or drop them. They are currently named as "suggested by the reviewer, not verified".

## Decisions taken, and why

- **The new notes build on `theory_task_invariance.md` rather than replacing it.** Its Propositions 1 to 3 already cover
  invariance, settled outcomes and the selection identity. Repeating them would duplicate content.
- **The predictions are labelled "not blind".** This author read DR3, DR and DR3p results before writing (they were in
  the task brief). The task asks for predictions written before comparison. The honest substitute was to state
  parameter-free predictions, label every fit post hoc, and list blind tests for later. No qualitative story is offered
  for the failures. Where an account is suggested (the history-length account of the asymmetry), it is marked
  untested.
- **The theory code does not import the house world.** The house world is not on the base branch. To keep this branch
  self-contained, the house-world reference values are quoted constants, with their source files named in
  `model.py`'s comments.
- **The iterated simulation uses a reduced cell world with exact expectations.** This made the fixed points and
  stability tractable in closed form within the time available.
- **The review was run before the deadline (it finished in about 4 minutes) and every finding was fixed.** The fixes
  were not re-reviewed.
