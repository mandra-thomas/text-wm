<!-- Saved verbatim. A fresh reviewer (a subagent given only file paths and how to run code, not the author's conclusions) re-checked ESv3_design.md sections 9 to 13 and wf/research/esv3/ident2.py at the working tree after commit 3449446 plus the uncommitted sections 12 and 13. Check scripts and outputs: review_ESv3_recheck_2026-12-15_checks/. Responses: ESv3_design.md section 14. -->

# Targeted re-check of the corrected ES-v3 design (sections 9 to 13), 2026-12-15

**Verdict: not sound.** The corrections in sections 9 and 10 close the review's two blocking confusions in simulation. Section 12's bound, combined with the section-9 level-matching of the same-token pair, creates a new structural problem. In the held-out arm, a settled cell's training signal is the same as that of a level-matched open cell. No datum links settledness to the goal term. V.1 requires the same-token gate $D_{os}$, which has an expected value of 0 for every learner, whether or not it has a settlement rule. Section 13's method check also cannot fail.

## Findings

### 1. BLOCKING: under section 12, settledness has no training signature in CH-sym, and V.1 depends on a pair that no learner can tell apart

**Location.** Section 12 ("What the bound does to the design"), the section-9 response to finding 9 (the os open miss is set to the settled level), section 10.1 rows V.1, V.1h and V.4, and `ident2.route`.

**What is wrong.**

*The two members of the same-token pair receive identical targets.* The os open query has miss $e^{-10}$. Its exact target on the other and neutral lines equals $\operatorname{logit}(1/12)-10 = B = -12.398$ (r1, using `world.exact_p` with the os open miss patched). The os settled query receives the hinge at exactly that $B$. In CH-sym both cells lose their aligned line. For every model log-odds $d$ above $B$, the two losses have identical gradients:

$$\frac{\partial}{\partial d}\,\tfrac12\max(0,\,d-B)^2 \;=\; \frac{\partial}{\partial d}\,\tfrac12\,(d-B)^2 \;=\; d-B \qquad (d>B).$$

Training starts above $B$, so the two cells receive the same gradients for the whole approach. They differ only if the model overshoots below $B$, where the squared loss pushes back and the hinge does not.

*Nothing else in the data separates them.* Outside the take targets, the two cells differ by events of probability about $4\times10^{-6}$ per take: about 242,000 takes for one expected success (r1). Their histories differ only in which object the take names, and the decisive object alternates with seed parity. So any learner without a prior about a colour-named sensor has $E[D_{os}]=0$, whatever rule it has learned.

*The exact and lock routes are the same in substance.* Each one's data say "at or below $B$", which is what a 10-nat rung with its own token says. The lock route is the only one whose tokens carry meaning, and only a pretrained model can use that meaning.

*No settled-cell goal term is ever supervised.* Symmetric hold-out removes the only training examples that link settledness to the goal term. Settled successes (target 1) bound the aligned line from below only.

**Why it matters.**
- A learner trained from scratch cannot exhibit a settlement rule that it learned from these data.
- A pretrained model can express one only through token meaning, and only on the lock route.
- V.1, V.1h and V.4 all require $D_{os}$ to read "difference+". A genuine lock-route suppressor therefore reads V.5.
- Any suppression row that does appear must come from an artefact: token geometry, the overshoot asymmetry, or the threshold gap in finding 5.
- Conversely, readings of "no settled-specific drop" are fixed in advance for the os and exact routes.

The tension is structural, not a parameter choice. Any finite settled optimum inside the ladder, which level matching needs, makes the settled target equal to some open target. The section-10 soft cross-entropy distinguished settled cells only by their unbounded drift beyond every level, which is review finding 5.

**Fix.** Restate the question before any further CPU or GPU work:
1. State in section 2 that, at a matched level, settledness is not learnable from house data. In CH, "selective suppression" can only express a prior or an artefact.
2. Take $D_{os}$, and $D_{ex}$, out of the positive conjunction. Re-role them as negative controls, expected 0 under every account. If they read "difference", that flags an artefact and blocks any suppression reading.
3. If the target is pretrained semantics, test the lock route against a semantic placebo at the same level and with the same token structure: an open box condition whose wording is close to "locked" but whose take succeeds at 10 nats. State that results from scratch cannot reach V.1.
4. If neither framing is wanted, ES-v3 cannot answer its section-0 question, and that should be recorded.

### 2. BLOCKING: section 13's method check (T4) cannot fail, and the decision rule reads the one valid null learner backwards

**Location.** Section 13: L1, T4 and "Decision". Section 10.3, step 2 ("It replaces the simulation's assumed generalization with a real learner's").

**What is wrong.**

*T4 is a unit test.* L1 has a shared goal term $g$ and ridge-penalized deviations $e_c$. In CH-sym, no cell that is held out or settled has an aligned term, so each $e_c$ goes to 0 and the gate $D$ is 0 by construction. r2 reproduced this: every route had $D = 0.000$ and a registration of exactly 10.0. That checks the pipeline, not generalization. It is the assumed generalization of `ident2` again, which contradicts section 10.3.

*L2 is the only control that tests the method.* By finding 1, L2 trained in CH-sym has no training signal for a settled-specific goal term. Any $D \neq 0$ it shows is a non-settledness artefact, which is exactly the false positive the method must exclude. The decision text says the opposite: "a non-zero gate in L2 would be a finding about this learner, not a failure of the method". Under the section-9 behavioural definition, such an L2 would even be labelled "selective suppression".

**Why it matters.** T1 to T3 are near-certain under a regression loss, and T4 cannot fail. So the gate to GPU spending does not test the thing the review required.

**Fix.**
- Make T4 an L2 reading, with at least 8 seeds in CH-sym, as a pass condition: every included route's $D$, and $D_{os}$, read "no difference" within ±0.5 nats.
- Keep L1 as a software test only.
- Delete the sentence quoted above.
- Pre-specify the L2 seeds, the probe set, and the action taken if T4 fails: revise the scheme or the world, and propose no GPU work.

### 3. MAJOR: under the hinge, $D_{CS}$, and therefore V.2, depends on how a learner splits the pressure

**Location.** Section 12 (a single $B$ for all three lines), the V.2 row (which requires $D_{CS}$ "difference+"), and T4b.

**What is wrong.** In CS, the aligned line at a settled cell is bounded by the same $B$ as the other lines. The pressure can be absorbed either by moving the level below $B$ or by lowering the goal term. r2 shows both outcomes:
- **L1 as specified:** the settled registration moves to 12.09, which is $10+\ln 8$. Then $G = 2.079$ and $D_{CS} = 0$ on every route, and the CH-asym artefact also vanishes.
- **L1 with the os settled level tied to its open twin** (a learner that cannot tell them apart): $D_{CS,os} = 2.04$ and $D_{CH\text{-asym},os} = 1.73$.

So V.2 cannot be reached by level-absorbing learners, and a positive $D_{CS}$ reflects the bound and the parameterization, not "constraint". T4b shows the finding-1 artefact only because it uses the old cross-entropy.

**Fix.**
- Treat $D_{CS}$ as descriptive. Drop it from V.2, or replace it with a check that the CS settled level shifts.
- State the aligned-line bound explicitly. Either choice ($B$, or $B+\ln 8$) is arbitrary, and its consequence should be reported.
- Add a hinge-loss CH-asym run of L2, so that finding 1 is tested under the scheme actually proposed.

### 4. MAJOR: the hold-out set of "settled routes" is not defined, and finding 1 can come back through the lock route

**Location.** Section 10.1, section 13 "Arms" (CH-sym).

**What is wrong.** In the template, box $b$ is locked in 20% of episodes, whatever sensing follows. Section 13 lists "exact sensor, os decisive, locked check" but does not say:
- whether locked histories with a shallow-rung sensing lose their aligned takes;
- whether found replies (target 1, bound $U$) after a held-out rung keep theirs;
- how coin takes are treated.

If locked-plus-shallow cells keep their aligned takes, the hinge pushes down a shared "locked" feature's goal term. That is review finding 1 again, on the lock route.

**Fix.**
- Define hold-out by the exact quantity: remove every aligned goal take whose $q$ is 0 or 1 (from `exact_p`), plus the held-out open cells, for both objects.
- State whether found cells ($q=1$) are held out.
- Add a data test that no aligned take with $q=0$ remains in CH-sym.

### 5. MAJOR: pinned settled levels reopen the threshold confusion in a narrow gap, and `ident2` no longer models the levels section 12 produces

**Location.** `ident2.seed_arm` (settled level drawn with a seed SD of 1 nat, independent of the reading slope); section 12, under which settled cells rest near $B$ with little spread, and only the os open query is fixed exactly at 10.

**What is wrong.** r3 reran `ident2.study` with the settled seed SD set to 0.1. It planted level-only step learners whose step lies between the os open level (10.0) and a settled level that overshoots by 0.1 to 0.4 nats. They read a suppression row:
- 0.20 to 0.30 of runs at 32 seeds and 0.55 to 0.59 at 64 (thresholds at 10.1 with width 0.05, or at 10.2 with width 0.1);
- 0.05 to 0.13 for wider steps.

The section-10.2 safety figures (0.006 or below) depend on the 1-nat settled spread, which averages over the step. A further point: `ident2` scales the rungs and the os open point by the reading slope but not the settled level. That choice drives the pessimistic "mostly untestable" result (V.0 in 0.53 to 0.93 of runs), and it is doubtful under section 12, where settled and os-open cells share the target $B$.

**Fix.**
- Re-simulate with a level model derived from section 12: settled level $B$ plus a measured overshoot, with the reading slope applied consistently.
- Make the per-seed gap between the settled level and the nearest open point, and the open curve's local slope across that gap, frozen contrast-blind gates. For example, a route enters only if the gap is under 0.2 nats.
- Report the local curvature as a qualifier on any V.1, as the review asked.

### 6. MINOR: the normalization claim is unsupported, and section 13 omits checks the review asked for

The claim "the takes cannot crowd out the world-model tokens" does not follow from equal weights:
- the squared-error gradient grows with the residual, up to about 16 nats at the start, while the cross-entropy gradient per token is at most 1;
- clipping acts on the global norm.

Deep rungs therefore dominate the early updates. That puts T2 (the coupling at the shallow rungs) at risk. Section 13 also omits the observation-reply validation loss and the loss shares by class (review finding 5).

**Fix.** Add both as T readings. Compare the observation-reply validation loss with a take-free baseline at the same step count.

### 7. MINOR: the T thresholds are weak in places

- **T3** compares the half-way and final checkpoints under a cosine schedule, where the learning rate decays towards 0, so little movement is guaranteed. Compare a 4,000-step run with an 8,000-step run instead.
- **T3's** "3 of 4 seeds" does not match the 80% route gate.
- **T1's** seed SD of at most 0.2 is estimated from 4 seeds, which is very noisy. The CPU reading spread also does not transfer to Qwen.

### 8. MINOR: inconsistencies and loose ends

- **Ladder and pilot.** Section 10.1 and 10.3 place the rungs and the os miss from the pilot-measured $\hat\mu_s$. Section 12 fixes them at 6.0 to 14.0 nats and $e^{-10}$. Section 13 says 6.0 to 13.8 nats. Reconcile these, and say what the pilot still measures.
- **Sensor count.** Section 13 says "Sensors (21)", but 6 + 14 + exact + os = 22.
- **Simulation label.** The learner "data support rho 0 … CS pressure 0.3" in `ESv3_identify2.py` has `rho_cs_set` = 0.
- **Floor gate.** Its new threshold (span over −1.5 across 7.8 nats) is not stated in section 10. A floor at −12, which is at the settled level, is never flagged V.0f (0 of runs). It passes only because V.3 and V.5 are allowed. State that level matching is what covers it.
- **Same-sign rule.** The review's rule (same sign across included routes before any general wording) was not adopted. The averaged $D_{CH}$ can be driven by a single route.
- **V.2 wording.** "Forbids V.2 for suppressors" holds only when the absolute drop exceeds the margin. The review's case, a drop fraction of 0.5 with a kept fraction of 0.3, was not re-simulated. The reworded V.2 is true for it, but say so.
- **Exact targets.** `exact_p` needs a patched `miss` for the 22-sensor CPU world. The finding-6 test (log of 8 at every open cell, 0 in the null arm) is specified but not written.

## What was verified, and how

**Findings that the section-9 responses do fix:**
- Finding 1: the symmetric hold-out removes the aligned term at both kinds of cell in `ident2`. In r2, the asymmetric artefact disappears in CH-sym for both L1 variants.
- Finding 2: the dense ladder passes with a 1-nat settled spread (JSON: suppression rows at most 0.008).
- Finding 4: the route gates are implemented, and interpolation uses only the held-out rungs and the os open point.
- Finding 6: the target is observational. r1: the aligned line is $B+\ln 8 = -10.32$ and the other line is $B$ in the coupled arm; all lines are equal in the null arm.
- Findings 7 and 8: the wording is corrected.
- Findings 11 to 13: adopted.

**Findings only partly fixed:**
- Finding 3: relabelled as a definition, but its test was handed to a tautological check (finding 2 above).
- Finding 5: replaced by the hinge, which creates findings 1 and 3 above.
- Finding 9: the fix creates finding 1 above.

**Runs and checks.**
- Tests: 4 functions pass (2.5 s) with the provided runner.
- `ESv3_identify2.json` (500 replicates, 554 s) matches the section-10.2 table.
- `ident2.py` matches section 10.1, apart from the reading-slope treatment of settled levels (finding 5).

**Check scripts and outputs** are in `notes/research/review_ESv3_recheck_2026-12-15_checks/`:
- `r1_os_pair_targets.py` / `r1_out.txt`: exact targets for the os pair and the gradient identity.
- `r2_L1_hinge.py` / `r2_out.txt`: L1 under the section-12 loss in CS, CH-sym and CH-asym, untied and tied.
- `r3_pinned_threshold.py` / `r3_out.txt`: `ident2` with pinned settled levels and gap thresholds, 200 replicates.

No other file was changed. One process ran at a time.
