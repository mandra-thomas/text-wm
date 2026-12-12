# FAM results: B2's central result on another pretrained family (2026-12-12)

**Status.** Run of the design frozen at `research-FAM-design-frozen-2026-12-12` (86d6144; [FAM_design.md](FAM_design.md)), with no deviation. The four tests F1 to F4 are confirmatory (pre-specified primary family, Holm-corrected). The verdict rules, the spread conditions, the key control and the cross-family family X1 to X3 were also fixed before data, and are applied exactly as the analysis code computed them. Everything else is exploratory. Every number below is from the automatic report, copied with its checksum to [FAM_analysis/](FAM_analysis/) (byte-identical to ICE). The 1.7 MB metrics file stays with the run outputs for the archive copy.

**Runs.** All on ICE, all COMPLETED on 2026-12-12, on H100s:

| Job | What | Time |
|---|---|---|
| 7702828 | calibration stage: backbone fetched and SHA-256 verified, B2's smoke gate passed, three calibration runs, calibration gate passed, untrained backbones scored | 20 min |
| 7702829 | main stage: 60 runs (P, PR and S on seeds 3 to 10, PRm on seeds 3 to 8, both worlds); ended "complete", no failed or retried run | 3 h 43 min |
| 7702830 | analysis (CPU), did not refuse | under 1 min |

**GPU use: 4.05 GPU-hours** (0.34 + 3.71, from sacct), plus 0.03 for the engineering probe, against 6.95 reserved and a cap of 7.0.

## 1. What was asked

B2 trained OLMo-2-0425-1B with LoRA on episodes of a small simulated house. A model trained on a better-informed (privileged) player's episodes kept leaning toward success when the task line named the object, even after the same take had already failed. It did so although it registered the failure, and an exposure-matched control kept 88% of the difference. FAM asks whether this holds for a pretrained model from another developer, Qwen3-1.7B-Base. Everything else is held fixed: B2's episodes (the same seeds 3 to 10, so each run is paired with the OLMo run trained on identical data), probes, training recipe, runner and analysis functions.

**Terms.**
- The *goal effect* on a probe is how much the model's log-odds of success rise when the task line names the queried object rather than the other object.
- A *settled* retry probe is one where the same take has already failed, so the exact goal effect is 0.
- *Registration* is how much the settling observation lowers the neutral-line log-odds, measured against the same history with only that observation changed (the *twin*).
- **P** (privileged) is the player that sees the hidden layout. **PR** (replayed) is P's action sequences replayed on fresh layouts. **S** (same-information) is the player that sees only what the model sees. **PRm** is PR with failed goal retries thinned to P's count.

## 2. The learning rate

The calibration gate trained S at three rates and kept those that trained stably and passed every competence criterion on the neutral task line. Only $3 \times 10^{-4}$ passed, so it was selected.

| Rate | Validation loss | Success after a sighting | Neutral-line AUC, open against settled (needs 0.80) | Outcome |
|---|---|---|---|---|
| $3 \times 10^{-4}$ | 0.0770 | 0.74 | 0.97 | passed: selected |
| $10^{-3}$ (OLMo's rate) | 0.0780 | 0.76 | 0.75 | failed the AUC criterion |
| $3 \times 10^{-3}$ | 0.1182 | 0.36 | 0.59 | failed several criteria |

Two consequences follow:
- No second rate passed, so the learning-rate robustness subset did not run.
- Qwen was trained at a lower rate than OLMo ($10^{-3}$). The cross-family comparison in section 4 therefore compares each backbone at its own selected rate, not at a matched rate.

## 3. Pre-specified readings

**Verdict (pre-specified): replicated.** On Qwen3-1.7B-Base too, training on the privileged player's episodes makes the model lean on the task line after a failed attempt that it registers. This holds against both comparators, and the exposure-matched control attributes the P − PR part to the information structure, in B2's limited sense: it is not explained by how many failed goal retries each arm saw. Applied under the same rules to OLMo-2-1B's B2 runs on the same seeds, the verdict is also "replicated".

**Competence.** Every run of every arm learned the dynamics (P, PR and S 16 of 16, PRm 12 of 12). OLMo's PR managed 10 of 16 on the same seeds. No run was unstable.

| Test | Estimate | 95% interval | Holm p | Reading |
|---|---|---|---|---|
| F1. P − PR, settled goal effect on retries (nats) | +0.92 | +0.66 to +1.19 | 0.0003 | difference |
| F2. P − S, same (nats) | +0.94 | +0.64 to +1.24 | 0.0003 | difference |
| F3. P − PR, excess on uncertain outcomes (nats) | +1.53 | +1.43 to +1.63 | below 0.0001 | difference |
| F4. P − PR, share of dissociated retry items | +0.035 | +0.018 to +0.052 | 0.0020 | difference |

All tests rest on 8 seeds, and every one has the same sign in both worlds.

**Spread conditions.** All five conditions hold for both F1 and F2, so the joint reading is *spread to settled outcomes against both comparators*. B2's original four conditions also hold on these runs. The conditions are:
- a positive difference beyond the margin;
- P's own retry effect above 0;
- the difference holds in competent runs;
- the failure is registered;
- the difference holds on the items each run itself registers.

The difference on registered items is +0.92, the same as the overall F1. Registration of retries is strong:

| Arm | Registration of retries (nats) | 95% interval |
|---|---|---|
| P | +3.42 | +3.14 to +3.70 |
| PR | +4.09 | +3.66 to +4.52 |
| S | +3.90 | +3.69 to +4.11 |

The effect is larger on short histories (+1.36 on 1 to 2 steps) than on long ones (+0.63 on 3 to 5 steps), with the same sign.

**Key control.** On seeds 3 to 8, P − PRm is +0.73 (+0.24 to +1.21), against P − PR of +0.88 on the same seeds. It keeps 0.83 of the difference (OLMo: 0.88), and PRm − PR is +0.15 (−0.02 to +0.32).

## 4. Against OLMo-2-1B (secondary family, and description)

| Test (this backbone minus OLMo, paired by seed, 8 seeds) | Qwen | OLMo | Difference (95% interval) | Ratio | Reading |
|---|---|---|---|---|---|
| X1. F1 | +0.92 | +2.08 | −1.16 (−1.69 to −0.63) | 0.44 | difference |
| X2. F2 | +0.94 | +2.02 | −1.08 (−1.58 to −0.59) | 0.46 | difference |
| X3. F3 | +1.53 | +1.62 | −0.09 (−0.25 to +0.08) | 0.95 | no difference (within ±0.5 nats) |

In nats, the settled retry effect in Qwen is a little under half of OLMo's, while the excess on uncertain outcomes is the same size within the margin. Qwen acquires the shortcut where it is justified as fully as OLMo does, but carries less of it over to failed retries.

The descriptive comparisons, fixed before data, point the same way.

**Registration.** Qwen registers a failed retry far more strongly than OLMo:

| Arm | Qwen | OLMo | Difference (95% interval) |
|---|---|---|---|
| P | +3.42 | +1.52 | +1.90 (+1.61 to +2.19) |
| PR | +4.09 | +1.37 | +2.72 (+2.50 to +2.93) |
| S | +3.90 | +2.32 | +1.58 (+0.99 to +2.17) |

**Retry-to-twin ratio.** This scale-free measure is P's goal effect on settled retries as a share of its goal effect on the open twins: 0.41 in Qwen against 0.68 in OLMo.

**Decision scale.** On the probability and decision scales the gap is much larger than in nats:
- P's retry probability shift is +0.03 (LR1) and +0.08 (LR9), against 0.26 and 0.35 in OLMo;
- P's decisions change toward success on 2% and 6% of retry probes, against 29% and 37% in OLMo, and never toward failure.

**Dissociation.** The dissociated share of P's retry items is 0.035. An item counts as dissociated when the failure is registered, yet the task line moves the prediction by more than 0.25 nats and above even odds. DK reports 0.237 for OLMo; that figure comes from DK's analysis, not FAM's. Qwen's items are mostly registered and moved by the task line, but stay below even odds. Of P's 2,400 retry items, 1,795 are registered with a goal effect above 0.25 nats but below even odds, against 84 dissociated.

Together these fit the "stronger reader" account of the design (section 3) better than a purely OLMo-specific spread. The spread is present but smaller where the failure is registered more strongly. FAM does not test this account directly.

## 5. Exploratory (no readings)

- **Locked boxes.** P − PR is +2.58 nats and P − S +2.45. Qwen, like OLMo, barely registers a lock report (0.23 to 0.66 nats), so these differences are not about settled outcomes.
- **Carried objects.** P − PR is −1.30 and P − S −1.28: negative, as exposure predicts, and smaller than OLMo's.
- **The untrained backbones** (low two-reply mass, so relative odds only). Before any training, Qwen3-1.7B-Base shows a retry goal effect of about +0.4 nats, and the same on the twins. OLMo-2-1B shows about 0. Qwen's pretraining therefore already carries some task-line dependence on this format, which training on P's data partly overrides or combines with. Every primary contrast is a difference between trained arms, so this offset cancels in F1 to F4.

## 6. Limits

- **One backbone.** "Family" here also bundles depth (28 layers against 16), size (2.03B against 1.48B parameters), vocabulary and pretraining mix. FAM cannot say which of these produces the smaller retry effect.
- **Different rates.** The two backbones ran at different learning rates ($3 \times 10^{-4}$ against $10^{-3}$), each chosen by a contrast-blind rule. OLMo's rate failed Qwen's calibration on a competence criterion, and no second Qwen rate passed. The halving in X1 and X2 may therefore partly reflect the rate. The robustness subset that would have checked this did not run.
- **Outcome-informed rules.** Two parts of the verdict were set knowing OLMo's results, though no Qwen result:
  - the revised spread conditions;
  - the not-replicated thresholds, set at half of OLMo's estimates.

  OLMo is the comparison model, so the comparison with it is calibrated on its own data by construction.
- **Scope.** Two families at 1 to 2B parameters, one recipe, random-player probes. This is a boundary condition, not generality.
