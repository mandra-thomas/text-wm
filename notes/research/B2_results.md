# B2 results: targeted replication of Workstream B's settled-outcome contrasts (2026-12-12)

**Status.** Run of the design frozen at `research-B2-design-frozen-2026-12-11` (611b4ea; [B2_design.md](B2_design.md)), with no deviation. The seven tests of section 3 are confirmatory (pre-specified primary family, Holm-corrected). The "spread" conditions, the joint reading and the exposure-matched key control were also fixed before data, and are applied here exactly as the analysis code computed them. Everything else is exploratory.

**Runs.** All on ICE, all COMPLETED on 2026-12-11:

| Job | What | Time |
|---|---|---|
| 7689232 | smoke (gate passed; B2's trainer and B's frozen one agree on validation loss to 5 decimals) | 7 min |
| 7689233, 7689234 | stage 1: seeds 3 to 8, plus the PRm control | 1 h 33 min, 1 h 30 min |
| 7689235 | screening gate (competence only): **pass** | under 1 min |
| 7689236 | stage 2: seeds 9 to 14 | 2 h 25 min |
| 7689237 | analysis | 14:21, did not refuse |

- 108 runs finished: four arms × two worlds × 12 seeds, plus 12 PRm runs. None was unusable; no run was retried; no `B2-final` job was needed.
- GPUs were H100 and H200, about **5.6 GPU-hours** in all, against a reservation of 15.42.
- The automatic report and metrics are in `/storage/ice1/2/1/gmat3/research/B2/analysis/`. The report and its checksums are copied to [B2_analysis/](B2_analysis/); the 4 MB metrics file stays with the run outputs for the archive copy.

**Gate details.** The gate counts runs that "learned the dynamics" (section 5). In stage 1 these were P 12 of 12, S 12 of 12, PR 7 of 12 and Q 9 of 12, so PR just met the rule of at least half. Over all 12 seeds PR passed in 6 of 12 at LR1 and 11 of 12 at LR9, and in both worlds for only 6 seeds.

## 1. What was asked

Workstream B trained OLMo 2 1B on episodes of a small simulated house and found that a player who could see the hidden layout makes the trained model lean on the task line where an outcome is uncertain. B could not determine whether the same happens where the history has already **settled** the outcome, for example by an earlier failed attempt at the same take. There the task line carries no information in any training set, so the exact effect is zero. B2 asks that question with 12 new seeds, new probes, and one estimate per kind of settlement. B's pooled estimate mixed kinds with opposite signs.

## 2. Conditions, in plain words

- **P:** episodes of a player that sees the hidden layout.
- **PR:** P's action sequences replayed on freshly drawn layouts, so the actions carry no information about the layout.
- **S:** a player that sees only what the model sees.
- **Q:** P's episodes with every take reply supervised by the exact success probability.
- **PRm (control, seeds 3 to 8):** PR with 1 to 2% of episodes replaced so that failed retries of the goal object are as rare as in P.
- **Two worlds:** in LR1 the task line says nothing about the layout; in LR9 a named object is more likely to be present.
- **The goal effect:** how much the model's log-odds of success rise when the task line names the queried object rather than the other one. Settled probes come in a balanced set: 150 per world for each of **retry** (the same take already failed), **locked** (a check reported the box locked), **carried** (the object is already held), and **elsewhere** (a look showed it in another box).
- **Twins:** each settled probe has a twin with only the settling step changed, so its outcome is uncertain again.
- **The unit** is the seed. Each test uses per-seed differences averaged over the two worlds.

## 3. Pre-specified readings (primary family)

| Test | Estimate (nats) | 95% interval | Holm p | Reading |
|---|---|---|---|---|
| 1. P − PR, retry | +2.31 | +1.76 to +2.86 | below 0.0001 | **difference** |
| 2. P − PR, locked | +2.80 | +2.62 to +2.98 | below 0.0001 | **difference** |
| 3. P − PR, carried | −4.42 | −5.24 to −3.60 | below 0.0001 | **difference** |
| 4. P − S, retry | +2.26 | +1.67 to +2.85 | below 0.0001 | **difference** |
| 5. P − S, locked | +2.67 | +2.47 to +2.88 | below 0.0001 | **difference** |
| 6. P − S, carried | −4.52 | −5.33 to −3.70 | below 0.0001 | **difference** |
| 7. Q − PR, legitimate use | −0.05 | −0.20 to +0.10 | 0.52 | **not determined** |

- Every settled test has the same sign in both worlds, and no test is generator-dependent. P − PR on retries is +1.88 at LR1 and +2.75 at LR9.
- Every one of the 12 seeds has the same sign in tests 1 to 6. The smallest per-seed values are +0.92 (test 1) and +2.41 (test 2).
- **Test 7.** Its 90% interval, −0.17 to +0.08, misses the margin of ±0.159 by 0.009 at its lower end. So it reads *not determined*, not "no difference". Q's own legitimate use is +0.45 nats (+0.33 to +0.57), PR's +0.50 and the exact value 0.476.

### What the settled differences may be called (pre-specified conditions)

A positive difference is called **spread of the shortcut to settled outcomes** only if four conditions all hold:

1. it is larger than the margin;
2. P's own settled effect is above zero;
3. it holds in seeds whose runs learned the dynamics;
4. both arms **register** the settling evidence. Under the neutral task line, the settling observation must at least halve the odds of success against the twin, which is a log-odds gap of 0.69.

| Test | Registration, first arm / second arm (nats; 95% interval, mean of the worlds) | Conditions | Frozen wording |
|---|---|---|---|
| 1. P − PR, retry | P +1.40 (1.14 to 1.65) / PR +1.40 (1.01 to 1.78) | all four hold | spread (this test alone) |
| 4. P − S, retry | P +1.40 / S +2.25 (1.90 to 2.60) | all four hold | spread (this test alone) |
| 2. P − PR, locked | P +0.28 (0.18 to 0.37) / PR +0.12 (0.05 to 0.19) | no arm registers | a difference that cannot be called spread |
| 5. P − S, locked | P +0.28 / S +0.42 (0.36 to 0.48) | no arm registers | a difference that cannot be called spread |
| 3, 6. carried | — | negative | no claim of spread |

The joint readings, which are the ones to quote:

- **Retry: spread to settled outcomes, against both comparators.** The effect is larger on histories of 1 to 2 steps (+3.58) than on 3 to 5 (+1.46), with the same sign.
- **Locked: no claim of spread.** None of the arms registers a lock report: a reported lock lowers the odds by about a quarter at most. The large locked differences therefore come from models for which the outcome is still uncertain.

### Key control: retry exposure (PRm)

The frozen rule attributes test 1 to the information structure only if P − PRm has a 95% interval above zero and keeps at least half of P − PR on the same six seeds.

| Settlement type | P − PRm | P − PR, same seeds | Share kept | PRm − PR (descriptive) | Frozen wording |
|---|---|---|---|---|---|
| retry | +1.67 (+1.03 to +2.31) | +1.89 (+1.21 to +2.58) | 0.88 | +0.23 (−0.05 to +0.50) | **attributed** in the design's limited sense: not explained by retry exposure |
| locked | +2.77 | +2.80 | 0.99 | +0.03 | not attributed (control uninformative) |
| carried | −4.20 | −4.40 | — | −0.20 | not attributed (control uninformative) |

"Attributed" means only that the number of failed retries the arms saw does not explain the difference. P and PR still differ in how often takes succeed, and that difference is itself what linking actions to layouts produces. **P − S (tests 4 to 6) is never attributed**: P's own retries are unbalanced (about 28 failed retries of the named object against 77 of the other at LR9), and no control removes this from P − S.

## 4. Competent-seed sensitivity

The rule for "learned the dynamics": after a look shows the object in the queried box, the predicted success under the neutral task line is at least half the exact 0.80. No run was removed for failing it. The sensitivity estimates use only seeds in which every run of the test passed in both worlds.

| Test | All 12 seeds | Competent seeds only | Number of such seeds |
|---|---|---|---|
| 1. P − PR, retry | +2.31 (+1.76 to +2.86) | +2.48 (+1.54 to +3.43) | 6 |
| 2. P − PR, locked | +2.80 | +2.88 (+2.59 to +3.18) | 6 |
| 3. P − PR, carried | −4.42 | −4.51 (−5.17 to −3.84) | 6 |
| 4. P − S, retry | +2.26 | +2.18 (+1.56 to +2.81) | 11 |
| 5. P − S, locked | +2.67 | +2.65 (+2.43 to +2.87) | 11 |
| 6. P − S, carried | −4.52 | −4.47 (−5.37 to −3.57) | 11 |
| 7. Q − PR | −0.05 | +0.05 (−0.35 to +0.46) | 3 |

The P − PR tests rest on 6 seeds because PR failed the check at LR1 in half its runs. Their estimates do not move. Test 7 has only 3 competent seeds (Q passed in 7 of 12 seeds at LR1), so its sensitivity estimate says little.

## 5. Exploratory (descriptive, no readings)

- **Size on the probability scale.** On retry probes the P model's success probability is 0.26 (LR1) and 0.35 (LR9) higher under the naming task line. Its decision changes toward success on 29% and 37% of them, and never toward failure. On locked probes the shift is 0.45 and 0.55, with 57% and 63% of decisions changing. Every other arm shifts by under 0.06 with no decision changes.
- **Registered but not acted on.** The P model registers a failed retry (neutral-line success 0.02 against 0.07 to 0.08 on the twin), yet its goal effect on retries is about three quarters of its effect on the twins (LR1 +1.86 against +2.52; LR9 +2.83 against +3.71). The settling evidence is read, but removes only about a quarter of the task-line dependence.
- **Exposure in the control.** With P's exposure but no information, PRm shows a small positive retry effect at LR9, +0.43 (+0.05 to +0.81), against PR's +0.08. Exposure may therefore contribute a little, consistent with the 0.88 share kept. PRm also registers retries less well than PR (LR1 +0.60, interval 0.03 to 1.16).
- **Carried.** P registers carried objects strongly (+2.96 and +4.16 nats) and is *more* certain of failure under the naming task line, which is what exposure predicts. P sees 1,300 to 2,300 such retakes under that line against about 35 under the other.
- **Elsewhere (secondary family).** P − PR +0.95 and P − S +1.14 are differences. S − PR is −0.19, not determined.
- **S − PR (secondary).** Retry: no difference (+0.05, interval −0.12 to +0.22). Locked: a difference within the margin, so negligible (+0.13). Carried: no difference.
- **Theory accounts** (theory note, section 8). None fits.
  - The *coarse reader* predicts S − PR clearly positive at LR1; the observed retry value is −0.08 (−0.20 to +0.04).
  - The *additive reader* predicts near-zero probability shifts; P's are 0.26 to 0.55.
  - The *exact reader* predicts zero everywhere.
- **Uncertain outcomes.** P's excess is +1.66 (LR1) and +1.58 (LR9) nats, replicating B's tests 1 and 2 descriptively. PR, S, Q and PRm stay within ±0.12.
- **Half-way through training.** P's retry effect is already present at the midpoint (+2.03 and +3.13) and slightly smaller at the end, while its registration of retries roughly doubles. The carried effect grows from −1.7 to −3.9 (LR1). Longer training sharpens what the model reads, not the retry effect.

## 6. What this changes in Workstream B

Read together with the post hoc [B_addendum_2026-12-11.md](B_addendum_2026-12-11.md). `B_results.md` is not changed.

- **B's tests 3 and 4** (P − PR on settled probes, not determined) are resolved by type.
  - **Retries:** training on the better-informed player's episodes makes the model depend on the task line where the history has already settled the take, against both comparators, and retry exposure does not explain it.
  - **Locked boxes:** the large difference is not about settled outcomes, because no arm reads lock reports.
  - **Carried objects:** the difference is negative, as exposure predicts. It is not spread.
- **B's test 5** (P − S, LR9, difference) replicates for each type. It stays unattributed, because of P's own retry imbalance.
- **B's test 8** (held-out lock transfer for C) is confirmed to rest on a type the models do not read. B2 finds lock registration of 0.07 to 0.45 nats in every arm, with 150 locked probes per world.
- **B's soft-target result (Q).** Q's lack of a settled effect goes with weak reading of retries: its settled and twin neutral-line success are 0.038 against 0.056 (LR1) and 0.055 against 0.072 (LR9). Whether Q keeps legitimate use as well as PR is **not determined** (test 7).
- **B's competence flags:** B's own rule would have flagged 23 of 24 P runs again, while 23 of 24 P runs learned the dynamics. The flag mostly measures the intended departure.

## 7. Interpretation and what it implies

Within this world, model and recipe (OLMo 2 1B, LoRA, one learning rate), the clearest new result concerns failed attempts. A model trained on a better-informed player's episodes still leans toward success when the task names the object, even though it has learned that a failed attempt makes success unlikely. This is large on both the log-odds and decision scales. It holds against both comparators and in the competent seeds, and the exposure-matched control leaves 88% of it.

The narrow attribution matters. What remains after matching exposure is the link between P's choices and their success, which is the information structure. B2 does not show *how* the model carries it over: it reads the failure, yet keeps about three quarters of the task-line dependence it shows on the uncertain twins.

**Limits.** One backbone size, one learning rate, and random-player probes, which lie off each arm's own path. Locked and carried probes say nothing about spread here. Test 7 remains open. B's 7B runs could not inform scale: 10 of 12 trained unstably at the 1B learning rate (`B_runs.md` on `research/B-house`).

**Next steps, costed in design section 13.** The obvious ones are a learning-rate and training-length check (about 6 GPU-hours) and an arm in which lock reports are common enough to be learned, which would make the locked question answerable.
