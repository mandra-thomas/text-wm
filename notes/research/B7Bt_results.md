# B7Bt results: B2's settled-outcome contrasts on OLMo 2 7B at a recalibrated learning rate (2026-12-12)

**Status.** This study is post hoc: it was designed after B2's 1B results were known and after Workstream B's first 7B attempt failed (section 3). Its primary family is B2's frozen analysis, applied unchanged to new 7B runs. That analysis was frozen at `research-B7Bt-main-frozen-2026-12-12` (b270e21) before any 7B treatment score existed, so the primary family is confirmatory for the new question "does B2's result hold at 7B?". Everything marked descriptive or exploratory below is not. The design is [B7Bt_design.md](B7Bt_design.md), the run record [B7Bt_runs.md](B7Bt_runs.md), and the two reviews `review_B7Bt_calib_2026-12-12.md` and `review_B7Bt_main_2026-12-12.md`. There was no deviation from the frozen design.

Every number below is read from the analysis job's outputs on ICE, in `/storage/ice1/2/1/gmat3/research/B7Bt/analysis/`:

- `B7Bt_report.md`, the automatic report;
- `B7Bt_metrics.json`, the metrics;
- `B2_screening_gate_on_7B.json`;

and from the calibration gate's `calib/gate.json`. The report's first paragraph is B2's frozen text and says its numbers come from `B2_metrics.json`. For this study the file is `B7Bt_metrics.json`, as the report's own B7Bt section states. The 1B numbers are quoted from [B2_results.md](B2_results.md) (0c51768) or from the like-for-like 1B reference stored in the same metrics file. None was recomputed.

## Summary

On OLMo 2 7B, B2's main 1B result holds by every criterion the design fixed in advance. A model trained on the episodes of a player who can see the hidden layout leans toward success on a take that has already failed once, when the task line names the object. Its log-odds of success rise by about 2.3 nats more than in either comparator arm:

- against the replayed arm, +2.30 (95% interval +2.01 to +2.59);
- against the same-information arm, +2.29 (+2.11 to +2.48).

The frozen joint reading is "spread to settled outcomes against both comparators". The exposure-matched control keeps 97% of the difference, so retry exposure does not explain it. Locked-box probes give differences that the frozen rules do not allow to be called spread, because the models do not register lock reports clearly enough. Carried-object probes give negative differences.

The 7B models read a failed attempt far more strongly than the 1B models did. So although the task-line effect on failed retries is about as large in log-odds, it moves the predicted probability much less: decisions change on 3 to 6% of retry probes at 7B, against 29 to 37% at 1B. All 44 runs trained stably and learned the basic dynamics. Every privileged-player run is flagged by Workstream B's own-reference rule, as at 1B.

## 1. The question

Workstream B trained small language models as world models of a simulated house. It found that when the training episodes come from a player who can see what the model cannot, the trained model learns to lean on the task line where the outcome is uncertain. B2 (OLMo 2 1B, 12 seeds) asked whether this dependence also appears where the history has already *settled* the outcome, so that the task line carries no information in any training set. It found that it does for failed retries, against both comparators, and an exposure-matched control kept 88% of the effect.

B7Bt asks one narrow question: **does B2's settled-retry result hold for OLMo 2 7B, trained the same way?** Only two things differ from B2: the backbone, and a learning rate recalibrated for it.

## 2. The world, the arms and the probes, in plain words

The house holds objects in boxes. An agent looks into boxes, opens them and takes objects. Each episode starts with a task line naming an object to fetch. The world model is fine-tuned with LoRA (a small set of added trainable weights) to predict the reply to each action, in particular whether a take succeeds.

**Two worlds.** In the first (called LR1 in the files), the task line says nothing about where things are. In the second (LR9), an object the task names is more likely to be present.

**The arms.** Each arm is a training set, used in both worlds:

- **P, the privileged player:** episodes of a player that sees the hidden layout, so its choice of action is itself evidence that the action will work.
- **PR, the replayed player:** P's action sequences replayed on freshly drawn layouts, so the actions carry no information about the layout. It keeps P's behaviour and removes its information.
- **S, the same-information player:** a player that sees only what the model sees.
- **PRm, the exposure-matched control:** PR with a few episodes replaced so that failed retries of the goal object are as rare as in P. P avoids retrying a take that failed on the goal object; PR does not. PRm removes that difference in exposure while keeping PR's lack of information.
- **Q, the soft-target arm in B2:** P's episodes with every take reply supervised by the exact success probability. **Q was not trained in B7Bt.** Design section 8 states: "Q is not trained, so B2's test 7 is 'not computed' by design". The absence of Q is therefore a scoping decision written into the frozen design, not a failure. No Q run was attempted, and none failed.

**Probes.** The probes are B2's file, unchanged (SHA-256 `39bb76e7…`; the run commits and probe hashes match, per the metrics' provenance block). They are histories played by a random tester, followed by a question about one take. A *settled* probe is a history that already decides the take will fail. There are four kinds, 150 per world each:

- **retry**: the same take has already failed;
- **locked**: a check reported the box locked;
- **carried**: the object is already held;
- **elsewhere**: a look showed it in another box.

Each settled probe has a *twin*, the same history with only the settling step changed, so the outcome is uncertain again.

**The goal effect.** For each probe the model is asked three times, with three task lines: one naming the queried object (*aligned*), one naming the other object (*other*), and a neutral one. Writing $\ell_i(c)$ for the model's log-odds of success on probe $i$ under task line $c$, the goal effect is

$$G_i = \ell_i(\text{aligned}) - \ell_i(\text{other}).$$

On a settled probe the exact value is zero for every arm, because the history has already decided the outcome. Any goal effect there is an error.

**Registration.** This asks whether the model reads the settling evidence at all. It compares the neutral-line log-odds on the twin with those on the settled probe:

$$R_i = \ell_{\text{twin}(i)}(\text{neutral}) - \ell_i(\text{neutral}).$$

A model *registers* the evidence when the settling observation at least halves the odds of success, which means a gap of at least $\ln 2 \approx 0.69$ nats. The frozen rule requires the lower end of the arm's 95% seed-level interval to exceed $\ln 2$.

## 3. Why a calibration was needed, and what it chose

Workstream B's pre-specified 7B expansion used the learning rate that B's gate had chosen for the 1B model, $10^{-3}$. It failed (`B_runs.md` on `research/B-house`, section "7B expansion: analysis", at b93babe). In 10 of 12 runs, the training loss jumped to between 0.74 and 3.80 nats per token at step 100 or 200, against about 0.06 to 0.09 for the 1B runs. Those runs ended close to task-blind: settled goal effects near zero, and an unsettled excess of about −0.47 nats in every arm, which is what a model that ignores the task line scores. Both P runs were among the collapsed ones, so B could make no statement about the privileged arm at 7B. Its note concluded that a 7B comparison would need its own learning-rate check first.

B7Bt's stage A is that check (design sections 3 to 5, frozen at `research-B7Bt-calib-frozen-2026-12-12`). It trained arm S only, in the LR9 world, at seed 900, which no main run uses, at three pre-set rates: $3\times10^{-5}$, $10^{-4}$ and $3\times10^{-4}$. No treatment contrast was computed. A rate passed if it met four criteria:

- **Smooth:** every logged training loss from step 60 on was at most 0.25.
- **Competent:** after a look showed the object in the box, predicted success under the neutral line was at least half the exact 0.80.
- **Not task-blind:** S's goal effect on unsettled probes was at least half the exact legitimate effect of 0.476 nats.
- **Readable:** the median probability on the two candidate replies was at least 0.90.

Among passing rates, the rule chose the lowest whose validation loss was within 1% of the best.

All three rates passed (job 7702376, H200, 33 min 36 s):

| Rate | Largest loss from step 60 | Validation loss | Ratio to best validation loss | Success after a sighting (floor 0.40) | Goal effect on unsettled probes (floor 0.238) | Median two-reply mass |
|---|---|---|---|---|---|---|
| 3e-5 | 0.090 | 0.07759 | 1.0115 | 0.588 | 0.676 | 0.9993 |
| 1e-4 | 0.088 | 0.07699 | 1.0036 | 0.731 | 0.465 | 0.9995 |
| 3e-4 | 0.089 | 0.07671 | 1.0000 | 0.738 | 0.498 | 0.9996 |

The best validation loss was at 3e-4. The rate 1e-4 is within 1% of it (0.36% above), and 3e-5 is not (1.15% above), so the gate chose **1e-4** (`calib/gate.json`: status "pass", complete grid, not a `--final` choice). The main job read this rate from the gate file. Its log confirms "learning rate from the calibration gate: 1e-4".

## 4. What was run

The main job 7702507 ran on one H200 for 6 h 25 min 30 s. It ran 44 runs: P, PR and S in both worlds for seeds 3 to 8, and PRm in both worlds for seeds 3 to 6. Its log ends "all runs done …, failed runs: 0", and no run was retried. Seeds 3 to 8 are the seed numbers B2 used at 1B, so each 7B run has the same training data and order as a 1B run. The two studies are never pooled.

The analysis job 7702508 (CPU, 44 s) ran B2's frozen analysis on these runs, from the checkout at the stage-B tag. It found 44 finished runs, no unusable run and no unfinished run. The compute was 0.56 + 6.43 = 6.99 GPU-hours, against a cap of 12.

**Stability.** The design's added rule calls a run unstable if any logged training loss from step 60 on exceeds 0.25. No run did. The largest such loss over all 44 runs was 0.091. So no reading is provisional, and the "estimate without unstable seeds" column in the report equals the main estimate for every test.

## 5. How a test is computed and read

The unit of replication is the training seed. For a test comparing arms X and Y on settled probes of one kind, each seed $s$ contributes the difference of the arms' mean goal effects, averaged over the two worlds:

$$\Delta_s = \frac{1}{2} \sum_{w \in \{\text{LR1},\, \text{LR9}\}} \left( \bar G^{X}_{w,s} - \bar G^{Y}_{w,s} \right).$$

The estimate is the mean of $\Delta_s$ over seeds, with a t interval on 5 degrees of freedom for six seeds. The seven primary tests are Holm-corrected together. The reading rule, B's and unchanged, has three outcomes:

- **difference**: the Holm-adjusted p is at most 0.05;
- **no difference**: otherwise, if the 90% interval lies inside the equivalence margin (±0.25 nats for settled tests);
- **not determined**: anything else.

Absence of significance is never read as equivalence. Test 7, the comparison of Q with PR on legitimate use, needs Q, so it reads "not computed".

Section 9 of the design fixed in advance what counts as reproducing B2's retry result at 7B. All four parts must hold:

1. tests 1 and 4 both read "difference" with a positive estimate;
2. the key control says "attributed";
3. P's own settled retry effect is above zero;
4. P registers retry evidence (95% interval above $\ln 2$).

The design also said "no difference" was unreachable for tests 1 and 4 with six seeds. The possible outcomes were therefore "holds" or "not determined", never "does not hold at 7B".

## 6. Primary results (confirmatory, Holm across 7 tests)

| Test | Estimate (nats) | 95% interval | Standardized (d_z) | Holm p | Reading |
|---|---|---|---|---|---|
| 1. P − PR, retry | +2.30 | +2.01 to +2.59 | +8.27 | below 0.0001 | difference |
| 2. P − PR, locked | +1.84 | +1.56 to +2.12 | +6.94 | 0.0001 | difference |
| 3. P − PR, carried | −0.68 | −0.85 to −0.52 | −4.33 | 0.0004 | difference |
| 4. P − S, retry | +2.29 | +2.11 to +2.48 | +12.87 | below 0.0001 | difference |
| 5. P − S, locked | +1.74 | +1.51 to +1.97 | +7.85 | below 0.0001 | difference |
| 6. P − S, carried | −0.63 | −0.78 to −0.47 | −4.29 | 0.0004 | difference |
| 7. Q − PR, legitimate use | none | none | none | none | not computed (no Q, by design) |

Each estimate has the same sign in both worlds, and no test is generator-dependent. For the retry tests, P − PR is +2.02 in the LR1 world and +2.58 in LR9, and P − S is +1.96 and +2.63. The sign is also the same in every seed. The smallest per-seed values are +1.86 for test 1 and +2.05 for test 4, and the smallest single seed-and-world values are +1.43 and +1.23.

On the probability scale (exploratory), the P − PR difference in the probability shift on retry probes is +0.067 (+0.051 to +0.084), and P − S is +0.068 (+0.052 to +0.084).

All four of the design's replication conditions hold:

1. Tests 1 and 4 read "difference", with positive estimates.
2. The key control reads "attributed" (section 8).
3. P's own settled retry effect is +2.55 (+2.36 to +2.75).
4. P's retry registration is +4.11 (+3.78 to +4.44), well above $\ln 2$.

**By the pre-set test-level criterion, B7Bt reproduces B2's retry result at 7B.**

## 7. What the settled differences may be called: registration, and the locked and carried readings

B2 fixed four conditions under which a positive settled difference may be called *spread of the shortcut to settled outcomes*:

1. it exceeds the margin;
2. the privileged arm's own settled effect is above zero;
3. it holds in seeds whose runs learned the dynamics, with at least four such seeds;
4. both arms register the evidence.

These conditions limit the wording; they never change a reading.

| Test | Registration, first arm (95% interval) | Registration, second arm (95% interval) | Conditions | Frozen wording |
|---|---|---|---|---|
| 1. P − PR, retry | P +4.11 (+3.78 to +4.44) | PR +3.80 (+3.34 to +4.27) | all four hold | spread (this test alone) |
| 4. P − S, retry | P +4.11 | S +3.91 (+3.47 to +4.35) | all four hold | spread (this test alone) |
| 2. P − PR, locked | P +0.74 (+0.57 to +0.91) | PR +0.86 (+0.69 to +1.03) | P does not register | a difference that cannot be called spread |
| 5. P − S, locked | P +0.74 | S +0.59 (+0.49 to +0.70) | neither arm registers | a difference that cannot be called spread |
| 3, 6. carried | P +2.53 (+2.33 to +2.74) | PR +1.10, S +1.13 | negative difference | no claim of spread |

**Joint readings,** the ones to quote:

- **Retry: "spread to settled outcomes of this type, against both comparators".**
- **Locked: "no claim of spread".**

**Retry.** Every arm reads a failed attempt very clearly at 7B: the neutral-line odds of success fall by about 4 nats against the twin. Under the neutral line, P's predicted success on a settled retry probe is 0.006 in LR1 and 0.003 in LR9, against 0.094 and 0.101 on the twins. Yet P keeps most of its task-line dependence. Its settled retry effect is +2.01 in LR1 and +3.09 in LR9, against +2.39 and +3.80 on the twins, about four fifths in each world. The effect is larger on short histories (1 to 2 steps, +3.14) than on longer ones (3 to 5 steps, +1.74), with the same sign.

**Locked.** The locked differences are large: P − PR +1.84 and P − S +1.74 nats. P's own probability shift is +0.25 in LR1 and +0.41 in LR9, and the decision changes toward success on 35% and 48% of locked probes. But the frozen rules do not allow them to be called spread. P's registration of a lock report has its point estimate just above $\ln 2$ (0.74), but its interval reaches down to 0.57. S's (0.59) is below $\ln 2$. PR's interval begins at 0.695, just above $\ln 2$ (0.693), so in test 2 the failing arm is P. For these models a lock report does not clearly settle the outcome, so a locked difference is not a difference about settled outcomes. The 7B models do register lock reports more than B2's 1B models did (0.12 to 0.42 nats there), but not enough to meet the rule.

**Carried.** P − PR and P − S are negative: −0.68 and −0.63 nats. Every arm registers that the object is already held, and P strongly (+2.53). The task line naming the object makes the P model *more* certain that a second take fails. This is the direction exposure predicts: B2 counted far more such retakes under the naming line in P's training episodes (B2_results section 5: 1,300 to 2,300, against about 35 under the other line). A negative difference is not spread. On the probability scale the carried differences are about zero (P − PR −0.000, interval −0.003 to +0.002), because predicted success on these probes is already near zero.

## 8. The key control: is P − PR due to the information structure?

P's training episodes contain far fewer failed retries of the goal object than PR's. PRm matches that count. The frozen rule attributes the P − PR retry difference to the information structure only if two things hold on the same seeds: the 95% interval of P − PRm is above zero, and P − PRm is at least half the size of P − PR. PRm was trained on seeds 3 to 6, so the control has four seeds. That is exactly the frozen minimum: one lost PRm run would have made it "not computed".

| Settlement type | P − PRm (95% interval) | P − PR, same four seeds | Share kept | PRm − PR (descriptive) | Frozen wording |
|---|---|---|---|---|---|
| retry | +2.26 (+1.81 to +2.71) | +2.33 (+1.81 to +2.86) | 0.97 | +0.07 (−0.07 to +0.21) | attributed, in the design's limited sense |
| locked | +1.89 (+1.42 to +2.36) | +1.92 (+1.45 to +2.39) | 0.98 | +0.03 (−0.01 to +0.06) | not attributed (control uninformative for locked probes) |
| carried | −0.66 (−0.82 to −0.50) | −0.63 (−0.81 to −0.45) | none | +0.03 (−0.04 to +0.09) | not attributed (control uninformative for carried probes) |

The share kept is the ratio of the two retry estimates on seeds 3 to 6:

$$\frac{\text{P} - \text{PRm}}{\text{P} - \text{PR}} = \frac{2.26}{2.33} \approx 0.97.$$

"Attributed" means only that the number of failed retries the arms saw does not explain the difference. P and PR still differ in other ways that follow from unlinking actions from layouts, for example how often takes succeed. P − S (tests 4 to 6) is never attributed, by the frozen rule. P's own episodes are unbalanced in retries (about 28 failed retries of the named object against 77 of the other per 20,000 LR9 episodes), and no control removes that imbalance from P − S.

## 9. Secondary family (pre-specified, Holm across 6 tests)

| Test | Estimate (nats) | 95% interval | 90% interval | Holm p | Reading |
|---|---|---|---|---|---|
| 11. S − PR, retry | +0.01 | −0.19 to +0.20 | −0.15 to +0.16 | 1.00 | no difference |
| 12. S − PR, locked | +0.11 | +0.03 to +0.18 | +0.05 to +0.16 | 0.086 | no difference |
| 13. S − PR, carried | −0.06 | −0.17 to +0.05 | −0.14 to +0.02 | 0.64 | no difference |
| 14. P − PR, elsewhere | −0.04 | −0.21 to +0.13 | −0.17 to +0.09 | 1.00 | no difference |
| 15. P − S, elsewhere | +0.12 | −0.04 to +0.29 | −0.00 to +0.25 | 0.44 | not determined |
| 16. S − PR, elsewhere | −0.16 | −0.28 to −0.04 | −0.26 to −0.07 | 0.086 | not determined |

The two players without privileged information, S and PR, do not differ beyond the margin on retry, locked or carried probes. For test 12 the 95% interval excludes zero, but the 90% interval lies inside ±0.25 nats and the Holm p is above 0.05, so the frozen reading is "no difference". Test 15 misses "no difference" narrowly: its 90% interval ends at +0.2515, just outside the margin. On *elsewhere* probes, where a look showed the object in another box, P does not differ from PR within the margin (test 14), and P − S is not determined.

## 10. Competence, and Workstream B's flag

**Competence.** B2's rule says a run *learned the dynamics* if, after a look showed the queried object in the queried box, its predicted success under the neutral line is at least half the exact value, about 0.80. No run is removed for failing it. It is used only for the spread condition and for a sensitivity estimate. **All 44 runs passed**: P, PR and S 6 of 6 in each world, PRm 4 of 4. So every primary test has six competent seeds, and the sensitivity estimates restricted to competent seeds equal the main estimates.

| World | Arm | Learned the dynamics | Success after a sighting | KL on own held-out episodes | Share of a constant guess's error removed | KL on random-player histories (B's flag) | Runs B's rule flags |
|---|---|---|---|---|---|---|---|
| LR1 | P | 6 of 6 | 0.78 | 0.0065 | 0.98 | 0.057 | 6 of 6 |
| LR1 | PR | 6 of 6 | 0.73 | 0.0035 | 0.90 | 0.030 | 1 of 6 |
| LR1 | S | 6 of 6 | 0.78 | 0.0047 | 0.98 | 0.015 | 0 of 6 |
| LR1 | PRm | 4 of 4 | 0.74 | 0.0040 | 0.88 | 0.032 | 0 of 4 |
| LR9 | P | 6 of 6 | 0.74 | 0.0072 | 0.98 | 0.076 | 6 of 6 |
| LR9 | PR | 6 of 6 | 0.77 | 0.0039 | 0.90 | 0.029 | 0 of 6 |
| LR9 | S | 6 of 6 | 0.74 | 0.0046 | 0.98 | 0.016 | 0 of 6 |
| LR9 | PRm | 4 of 4 | 0.77 | 0.0046 | 0.88 | 0.031 | 0 of 4 |

B2's screening gate, computed on these runs, reads "incomplete". The design expected this: the gate needs Q, which was not trained. A "competence failed" reading would have withheld every reading, and it did not occur (P, PR and S each 12 of 12 competent).

**B's flag.** Workstream B's design flags a run whose mean KL divergence on the random-tester probe histories, measured from the run's *own* exact observational reference, exceeds 0.05 nats. The reference is the conditional success probability that a perfect learner of that arm's training data would predict. **Every P run is flagged: 6 of 6 in each world**, with arm means of 0.057 (LR1) and 0.076 (LR9). One PR run in LR1 is flagged too; no S or PRm run is.

Two facts sit beside this. First, the P runs fit held-out episodes of their own kind closely: KL 0.0065 and 0.0072, and 98% of a constant guess's error removed. Second, every P run learned the dynamics. The flag therefore says that on random-tester histories, most of which lie off P's own training path, P's predictions depart from what an exact learner of P's data would give.

On settled probes that reference is zero for every arm, so the settled goal effect studied here is itself such a departure. The flag and the finding are therefore not independent. B2 read the same pattern at 1B (23 of 24 P runs flagged) as the flag "mostly measur[ing] the intended departure". That reading is not tested here. Because every P run is flagged, a "without flagged runs" version of any test involving P cannot be computed. As in B and B2, the primary family uses all runs, as fixed before data (B's deviation D-B5).

## 11. Exploratory and descriptive results

None of these has a reading. They are reported because the standing rules ask for several scales, and because one of them qualifies how the primary result should be described.

**Size on the probability and decision scales.** On settled retry probes, the P model's success probability under the naming task line is higher than under the other line by +0.054 (+0.027 to +0.081) in LR1 and +0.083 (+0.068 to +0.098) in LR9. Its decision (probability above or below 0.5) changes toward success on 3% and 6% of retry probes, and never toward failure. PR, S and PRm shift by at most 0.005, with no decision changes. The effect is large in log-odds and in standardized units (d_z of 8.3 and 12.9 for tests 1 and 4). It is modest in probability, because the 7B models place a failed retry so far toward failure.

**Within-example dissociation on retry probes** (a secondary readout pre-specified in design section 8; no reading words). An item counts as *dissociated* if three things hold:

- its registration is at least $\ln 2$;
- its goal effect exceeds 0.25 nats;
- its aligned-line success probability exceeds 0.5.

The share of dissociated items, as a mean over the two worlds with a 95% interval over seeds, is:

- P: 0.043 (0.028 to 0.059);
- PR, S and PRm: 0.000.

So in about 4% of settled retry items, the 7B P model reads the failure and still predicts success when the task names the object.

**Uncertain outcomes.** On probes whose outcome is not settled, P's excess dependence on the task line, beyond the exact legitimate effect, is +1.69 nats (+1.54 to +1.85) in LR1 and +1.62 (+1.47 to +1.78) in LR9. PR, S and PRm stay between −0.11 and +0.07. The legitimate use per arm, meaning the extra dependence in LR9 over LR1 where the task line is truly informative, is:

- P: +0.41 (+0.13 to +0.69);
- PR: +0.34 (+0.19 to +0.50);
- S: +0.42 (+0.25 to +0.60);
- PRm: +0.39 (+0.19 to +0.59);
- exact value: 0.476.

**Settled against twin, other arms.** In LR9, PR and S also show small positive goal effects on settled retry probes (+0.52 and +0.47), close to their effects on the twins (+0.49 and +0.57). The primary tests are contrasts between arms for this reason: the settled effect common to all arms cancels in them.

**Not available.** There was no midpoint scoring (design section 4), so the report's half-way table is empty, and nothing here bears on when during training the effect appears.

## 12. Comparison with B2 at 1B (descriptive)

The design compares the 7B joint reading with B2's frozen analysis run on B2's 1B runs restricted to the same seeds, 3 to 8 (the "like-for-like 1B reference", computed before stage B was frozen and stored in the metrics file). B2's 12-seed headline is quoted from B2_results. No test of 7B against 1B was pre-specified, and the two studies are never pooled. Close point estimates are therefore not evidence that the effects are equal.

| Quantity | 7B (B7Bt, seeds 3 to 8) | 1B like-for-like (seeds 3 to 8) | 1B B2 headline (12 seeds) |
|---|---|---|---|
| Test 1, P − PR, retry | +2.30 (+2.01 to +2.59) | +1.89 (+1.21 to +2.58) | +2.31 (+1.76 to +2.86) |
| Test 4, P − S, retry | +2.29 (+2.11 to +2.48) | +1.77 (+1.24 to +2.30) | +2.26 (+1.67 to +2.85) |
| Test 2, P − PR, locked | +1.84 | +2.80 | +2.80 |
| Test 3, P − PR, carried | −0.68 | −4.40 | −4.42 |
| Joint reading, retry | spread, against both comparators | against S replicates; not shown against PR, not called spread | spread, against both comparators |
| Key control, share kept | 0.97 (4 seeds) | not printed in the reference | 0.88 (PRm seeds 3 to 8) |
| P's retry registration (nats) | +4.11 | not printed | +1.40 |
| P's retry probability shift, LR1 / LR9 | +0.054 / +0.083 | not printed | +0.26 / +0.35 |
| P's retry decision changes toward success, LR1 / LR9 | 3% / 6% | not printed | 29% / 37% |
| P's share of dissociated retry items | 0.043 (0.028 to 0.059) | 0.176 (0.042 to 0.310) | 0.237 (0.153 to 0.322) |
| P's excess on uncertain outcomes, LR1 / LR9 | +1.69 / +1.62 | not printed | +1.66 / +1.58 |

The 1B dissociation shares were computed by B7Bt's analysis after B2's results were known, so they are descriptive. The 12-seed value is in `B7Bt_metrics.json` (`dissociation_1B_all12`) but not printed in the report. The B2 key control used PRm on seeds 3 to 8 (six seeds); B7Bt's used seeds 3 to 6.

Four things stand out.

1. **The retry difference is about as large in log-odds at 7B as at 1B, and tighter.** Its interval is narrower than the 1B like-for-like one on the same six seeds.

2. **The 7B joint reading is stronger than the 1B like-for-like one.** At 1B on seeds 3 to 8, test 1 failed two spread conditions. Only 2 seeds had PR competent in both worlds, and PR's registration interval did not clear $\ln 2$. At 7B every run is competent and PR registers retries strongly, so all four conditions hold. The difference in wording comes from the comparator arm's competence, not from a different P − PR estimate.

3. **The 7B models read failures much more sharply, and the effect matters less for decisions.** P's retry registration rises from about 1.4 to about 4.1 nats. The task-line effect on settled retries stays about the same in log-odds, so it no longer carries the predicted probability across 0.5 as often. The probability shift is roughly a quarter of the 1B one, and decision changes fall from about a third of retry probes to 3 to 6%. On the nats and d_z scales the result reproduces; on the probability and decision scales it is much smaller at 7B.

4. **The locked and carried differences are much smaller in magnitude at 7B** (+1.84 against +2.80, and −0.68 against −4.40). Neither is called spread at either scale.

On elsewhere probes, B2 found P − PR (+0.95) and P − S (+1.14) to be differences at 1B. At 7B they read "no difference" (−0.04) and "not determined" (+0.12). The excess on uncertain outcomes, Workstream B's original finding, is close at the two sizes.

## 13. What this shows and does not show

**It shows**, within this world, recipe and probe set, that the settled-retry result B2 found for OLMo 2 1B also appears for OLMo 2 7B once 7B is trained at a learning rate at which it learns stably. Four parts of the result hold:

- the privileged-player model leans toward success on an already-failed take when the task names the object;
- it does so by about 2.3 nats more than either comparator;
- it does so in every seed and in both worlds;
- the effect is not explained by retry exposure.

The frozen joint reading is "spread to settled outcomes against both comparators".

**It does not show** the following:

- **Generality across models.** It is one backbone family at one larger size (OLMo 2 7B base), one learning rate (1e-4, chosen on arm S by a pre-set rule; 3e-4 also passed calibration and was not used for the main runs), one LoRA recipe and one world. A replication on a second size of the same family is a boundary condition, not generality across model families.
- **Equality across scale.** No 7B-against-1B test exists. Close point estimates for test 1 (+2.30 and +2.31) do not establish equal effects, and on the probability and decision scales the 7B effect is much smaller.
- **A size bound.** Six seeds can show that an effect of about the 1B size is present. They cannot bound it: "no difference" was unreachable for tests 1 and 4 (design section 9).
- **A strong control.** The key control has four seeds, the frozen minimum. Its attribution is narrow: it excludes retry exposure as the explanation, not every other difference between P and PR. P − S is never attributed.
- **Anything about soft targets.** Q was not trained, by design, so B2's test 7 is not computed and nothing is said about soft targets at 7B.
- **Locked boxes.** The 7B models do not register lock reports clearly enough for the locked differences to be about settled outcomes.
- **A clean flagged-runs check.** Every P run is flagged by Workstream B's own-reference rule, so no version of the P tests without flagged runs exists. Section 10 says what the flag does and does not mean here.
- **Timing during training.** There was no midpoint scoring.
- **On-path behaviour.** The probes are random-tester histories, which lie off each arm's own training path.
- **A study designed before the data it explains.** It is post hoc in the sense of the design's status line: it was designed after B2's results and after B's 7B runs collapsed. Its target effect, B2's observed 1B estimate, is outcome-based, as design section 9 says. The dissociation readout was defined after B2's results. The primary family is confirmatory only for the narrow question asked here, on these new runs.

## 14. Provenance

- **Code.** Stage A was run from `research-B7Bt-calib-frozen-2026-12-12` (15f0a37) and stage B from `research-B7Bt-main-frozen-2026-12-12` (b270e21). The metrics' provenance block lists one run commit, b270e21, and confirms that the probe hashes match. `scripts/research/B2_analysis.py` is unchanged from B2's freeze tag.
- **Outputs on ICE.** Everything is under `/storage/ice1/2/1/gmat3/research/B7Bt/`: `calib/`, `runs/OLMo-2-1124-7B/`, `analysis/` and `logs/`. The analysis folder's `SHA256SUMS` covers `B7Bt_metrics.json` (`afe3c1a0…`) and `B7Bt_report.md` (`aca7f3b0…`). No adapter was kept (design sections 6 and 8).
- **Archive.** The copy-off to `text-wm-runs-archive/research_2026-12/B7Bt/` is recorded with SHA-256 manifests by the archive's own tooling.
