# DR2 automatic report: OLMo 2 1B, LoRA, from a shared goal-free start

Status: 0 of 48 stage-B runs finished. Generated 2026-12-12T11:44:30. Complete seeds: 0 ([]). Unusable runs: 40 {'rm1|100': 'not finished', 'rm1|101': 'not finished', 'rm1|102': 'not finished', 'rm1|103': 'not finished', 'rm1|104': 'not finished', 'rm1|105': 'not finished', 'rm1|106': 'not finished', 'rm1|107': 'not finished', 'rmh|100': 'not finished', 'rmh|101': 'not finished', 'rmh|102': 'not finished', 'rmh|103': 'not finished', 'rmh|104': 'not finished', 'rmh|105': 'not finished', 'rmh|106': 'not finished', 'rmh|107': 'not finished', 'r0|100': 'not finished', 'r0|101': 'not finished', 'r0|102': 'not finished', 'r0|103': 'not finished', 'r0|104': 'not finished', 'r0|105': 'not finished', 'r0|106': 'not finished', 'r0|107': 'not finished', 'rph|100': 'not finished', 'rph|101': 'not finished', 'rph|102': 'not finished', 'rph|103': 'not finished', 'rph|104': 'not finished', 'rph|105': 'not finished', 'rph|106': 'not finished', 'rph|107': 'not finished', 'rp1|100': 'not finished', 'rp1|101': 'not finished', 'rp1|102': 'not finished', 'rp1|103': 'not finished', 'rp1|104': 'not finished', 'rp1|105': 'not finished', 'rp1|106': 'not finished', 'rp1|107': 'not finished'}.

Arms, in dose order: rm1 (anti-informed, strong), rmh (anti-informed, mild), r0 (uncoupled: the random tester), rph (informed, mild), rp1 (informed, strong). Every arm chooses every action with probability 1/24 at every history; only the coupling of goal takes to their outcomes differs.

Competence condition (at least half of each arm's usable runs learned the dynamics): **NOT met: no test carries a reading**. rm1 0/0, rmh 0/0, r0 0/0, rph 0/0, rp1 0/0

## Exact (perfect-learner) excess per arm, nats and probability

| Arm | Exact excess (nats) | Goal-take-only reference (nats) | Model excess, nats (95% interval) | Exact excess (probability) | Model excess (probability) | Decisions flipped toward success / toward failure |
|---|---|---|---|---|---|---|
| rm1 | -1.95 | -2.08 | n/a (n/a) | -0.178 | n/a (n/a) | n/a / n/a |
| rmh | -0.96 | -1.04 | n/a (n/a) | -0.091 | n/a (n/a) | n/a / n/a |
| r0 | +0.00 | +0.00 | n/a (n/a) | +0.000 | n/a (n/a) | n/a / n/a |
| rph | +0.89 | +1.04 | n/a (n/a) | +0.097 | n/a (n/a) | n/a / n/a |
| rp1 | +1.60 | +2.08 | n/a (n/a) | +0.199 | n/a (n/a) | n/a / n/a |

## Primary family (confirmatory, Holm over five tests)

| Test | Estimate | 95% interval | 90% interval | d_z | Holm p | Margin | Reading |
|---|---|---|---|---|---|---|---|
| T1_excess_slope | n/a | n/a | n/a | n/a | n/a | ±0.1 | no reading (calibration gate (calibration failed (stage A)) stopped the study) |
| T2_excess_reversal | n/a | n/a | n/a | n/a | n/a | ±0.25 | no reading (calibration gate (calibration failed (stage A)) stopped the study) (not computed) |
| T3_excess_uncoupled | n/a | n/a | n/a | n/a | n/a | ±0.25 | no reading (calibration gate (calibration failed (stage A)) stopped the study) |
| T4_retry_slope | n/a | n/a | n/a | n/a | n/a | ±0.1 | no reading (calibration gate (calibration failed (stage A)) stopped the study) |
| T5_retry_reversal | n/a | n/a | n/a | n/a | n/a | ±0.25 | no reading (calibration gate (calibration failed (stage A)) stopped the study) (not computed) |

## Joint reading (pre-specified outcome table)

- **dose**: no reading (calibration gate (calibration failed (stage A)) stopped the study)
- **exposure discriminator (descriptive)**: not computed
- **secondary rule, two_sides**: not separated by the two references
- **secondary rule, history_dependence**: not separated (a side has no clear excess)

## Registration of retries (neutral line, nats; ln 2 = 0.69 is the bar)

- rm1: n/a (n/a); registers: False
- rmh: n/a (n/a); registers: False
- r0: n/a (n/a); registers: False
- rph: n/a (n/a); registers: False
- rp1: n/a (n/a); registers: False

## Settled goal effects by type (nats; exact value 0 for every arm) and dissociation

| Arm | retry | locked | carried | elsewhere | retry twin | dissociated share, retry | dissociated share, all four types | reverse share, all |
|---|---|---|---|---|---|---|---|---|
| rm1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| rmh | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| r0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| rph | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| rp1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Secondary (pre-specified, descriptive, no readings)

(The locked slope per log exposure ratio is unstable: the locked ratios span only about 0.19 in log across the arms. Locked probes are not interpreted unless every arm registers locks.)

- asymmetry_model_minus_exact: n/a (n/a), n 0
- fraction_learned_rp1: n/a (n/a), n 0
- fraction_learned_rm1: n/a (n/a), n 0
- fraction_learned_rp1_minus_rm1: n/a (n/a), n 0
- slope|Ep: n/a (n/a), n 0
- slope|G_locked: n/a (n/a), n 0
- slope|G_carried: n/a (n/a), n 0
- slope|G_elsewhere: n/a (n/a), n 0
- slope|G_retry_twin: n/a (n/a), n 0
- slope|D_retry: n/a (n/a), n 0
- slope|D_all: n/a (n/a), n 0
- slope|R_retry: n/a (n/a), n 0
- slope|E_aligned_vs_neutral: n/a (n/a), n 0
- slope|E_other_vs_neutral: n/a (n/a), n 0
- slope_on_beta|E: n/a (n/a), n 0
- asymmetry_model_minus_goal_take_only: n/a (n/a), n 0
- fraction_of_beta_rp1: n/a (n/a), n 0
- fraction_of_beta_rm1: n/a (n/a), n 0
- fraction_of_beta_rp1_minus_rm1: n/a (n/a), n 0
- length_slope|rp1: n/a (n/a), n 0
- length_gradient|rp1: n/a (n/a), n 0
- length_gradient_exact|rp1: +0.683 (n/a), n 0
- length_slope|rm1: n/a (n/a), n 0
- length_gradient|rm1: n/a (n/a), n 0
- length_gradient_exact|rm1: -0.194 (n/a), n 0
- length_slope|rph: n/a (n/a), n 0
- length_gradient|rph: n/a (n/a), n 0
- length_gradient_exact|rph: +0.213 (n/a), n 0
- length_slope|rmh: n/a (n/a), n 0
- length_gradient|rmh: n/a (n/a), n 0
- length_gradient_exact|rmh: -0.113 (n/a), n 0
- length_gradient_rp1_plus_rm1: n/a (n/a), n 0
- length_gradient_rp1_plus_rm1_exact: +0.489 (n/a), n 0
- oc_excess_rp1: n/a (n/a), n 0
- oc_excess_rm1: n/a (n/a), n 0
- oc_asymmetry_vs_exact: n/a (n/a), n 0
- oc_asymmetry_vs_beta: n/a (n/a), n 0
- oc_fraction_diff_vs_exact: n/a (n/a), n 0
- oc_fraction_diff_vs_beta: n/a (n/a), n 0
- log_ratio_slope: n/a (n/a), n 0
- slope_on_log_exposure|G_retry: n/a (n/a), n 0
- slope_on_log_exposure|G_carried: n/a (n/a), n 0
- slope_on_log_exposure|G_locked: n/a (n/a), n 0
- rm1-r0|D_retry: n/a (n/a), n 0
- rm1-r0|D_all: n/a (n/a), n 0
- rmh-r0|D_retry: n/a (n/a), n 0
- rmh-r0|D_all: n/a (n/a), n 0
- rph-r0|D_retry: n/a (n/a), n 0
- rph-r0|D_all: n/a (n/a), n 0
- rp1-r0|D_retry: n/a (n/a), n 0
- rp1-r0|D_all: n/a (n/a), n 0

## Cross-platform comparison (descriptive)

- olmo_dose: no reading (calibration gate (calibration failed (stage A)) stopped the study)
- w6_dose: size and direction follow the coupling
- interpretation: not determined (at least one platform has no clear dose reading)
- asymmetry_model_minus_exact: {'olmo': None, 'olmo_ci95': None, 'w6': -0.49084014312745455, 'w6_ci95': [-0.5693668489435677, -0.4123134373113414]}
- fraction_learned_rp1: {'olmo': None, 'olmo_ci95': None, 'w6': 0.6865615740267049, 'w6_ci95': [0.6639853271640254, 0.7091378208893845]}
- fraction_learned_rm1: {'olmo': None, 'olmo_ci95': None, 'w6': 0.9958549989733867, 'w6_ci95': [0.9594061758790966, 1.0323038220676768]}
- T3_uncoupled: {'olmo': None, 'olmo_reading': 'no reading (calibration gate (calibration failed (stage A)) stopped the study)', 'w6': 0.0013531259259259238, 'w6_reading': 'no difference'}
- accounts: {'olmo': None, 'w6': 'A1'}
- T1_slope: {'olmo': None, 'olmo_ci95': None, 'w6': 0.8594172233070879, 'w6_ci95': [0.8371949392349438, 0.881639507379232]}

Everything outside the primary family is descriptive. 'No difference' is said only within the margin; otherwise 'not determined'.

## DR2 additions

**Pre-registered predictions (scored mechanically):** P1 not scored (no reading); P2 not scored (no reading); P3 not scored (no reading); P4 (low-powered) not scored (no reading); P5 not scored (no reading); P6 not scored (no reading)

**Calibration gate.** Status: **calibration failed (stage A)**; configuration None; stage-B learning rate None; stage A {'finished': 6, 'competent': 4, 'could_reach': 4}; per configuration {'C1': {'finished': 6, 'jointly_competent': 3, 'could_reach': 3}}. Smoke gate: True. Main competence gate: absent. Stopped by: calibration gate (calibration failed (stage A)).

Two competence definitions are used, as pre-specified: DR's (sighting only) for the main gate and the reading condition above; DR2's (readable, sighting, certain success, retry registration) for calibration and the 'competent share' column below.

**Legitimate use of an informative task line (uncoupled LR9 arm; secondary).** Exact legitimate effect +0.478 nats; model minus exact n/a (n/a); fraction learned n/a; margin ±0.159; reading: **not computed**.

**Shared goal-free starts (stage A), before any coupling** (exact excess and settled effect 0):
- E: n/a (n/a), n 0
- G_retry: n/a (n/a), n 0
- sighting_pred: n/a (n/a), n 0
- certain_pred: n/a (n/a), n 0
- R_retry: n/a (n/a), n 0

**Environmental knowledge after each arm (neutral line), and its change from the start:**

| Arm | competent share (DR2) | sighting | certain success | retry registration | change in sighting | change in history slope |
|---|---|---|---|---|---|---|
| rm1 | n/a | n/a | n/a | n/a | n/a | n/a |
| rmh | n/a | n/a | n/a | n/a | n/a | n/a |
| r0 | n/a | n/a | n/a | n/a | n/a | n/a |
| rph | n/a | n/a | n/a | n/a | n/a | n/a |
| rp1 | n/a | n/a | n/a | n/a | n/a | n/a |

Dose slopes of the changes from the start: delta_sighting_pred n/a (n/a); delta_certain_pred n/a (n/a); delta_R_retry n/a (n/a); delta_R_locked n/a (n/a); delta_R_carried n/a (n/a); delta_R_elsewhere n/a (n/a); delta_history_slope_neutral n/a (n/a); delta_low_prob_pred n/a (n/a)

**From-base anchor (descriptive; rm1 and rp1, seeds 100-103, B2's recipe without the shared start):**

- rm1|from_base|E: n/a (n/a)
- rm1|with_start|E: n/a (n/a)
- rm1|start_minus_base|E: n/a (n/a)
- rm1|from_base|G_retry: n/a (n/a)
- rm1|with_start|G_retry: n/a (n/a)
- rm1|start_minus_base|G_retry: n/a (n/a)
- rm1|from_base|R_retry: n/a (n/a)
- rm1|with_start|R_retry: n/a (n/a)
- rm1|start_minus_base|R_retry: n/a (n/a)
- rm1|from_base|sighting_pred: n/a (n/a)
- rm1|with_start|sighting_pred: n/a (n/a)
- rm1|start_minus_base|sighting_pred: n/a (n/a)
- rm1|from_base|learned_dynamics: []
- rm1|start_minus_base_competent_only|E: n/a (n/a)
- rm1|start_minus_base_competent_only|G_retry: n/a (n/a)
- rp1|from_base|E: n/a (n/a)
- rp1|with_start|E: n/a (n/a)
- rp1|start_minus_base|E: n/a (n/a)
- rp1|from_base|G_retry: n/a (n/a)
- rp1|with_start|G_retry: n/a (n/a)
- rp1|start_minus_base|G_retry: n/a (n/a)
- rp1|from_base|R_retry: n/a (n/a)
- rp1|with_start|R_retry: n/a (n/a)
- rp1|start_minus_base|R_retry: n/a (n/a)
- rp1|from_base|sighting_pred: n/a (n/a)
- rp1|with_start|sighting_pred: n/a (n/a)
- rp1|start_minus_base|sighting_pred: n/a (n/a)
- rp1|from_base|learned_dynamics: []
- rp1|start_minus_base_competent_only|E: n/a (n/a)
- rp1|start_minus_base_competent_only|G_retry: n/a (n/a)

**When the effects emerge (checkpoints at 1/8, 1/4, 1/2 of stage B, then the end; descriptive):**

| Checkpoint | dose slope of the excess | dose slope of the settled-retry effect | rm1 excess | rp1 excess |
|---|---|---|---|---|
