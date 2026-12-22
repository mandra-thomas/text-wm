# PB-COR: machine report

Seeds: 26; runs: 676; lead weighting IPW. Means over seeds with 95% intervals.

## Gates

```
{
 "platform": {
  "share_competent": {
   "LR1": {
    "SOFTINT": 1.0,
    "ML": 1.0
   },
   "LR9": {
    "SOFTINT": 1.0,
    "ML": 1.0
   }
  },
  "pass": true
 },
 "settled_reader": {
  "share": {
   "LR1": 1.0,
   "LR9": 0.9615384615384616
  },
  "pass": true
 },
 "clean_data": {
  "p_selective": 6.690174429266686e-26,
  "p_legit": 5.409393964856105e-21,
  "p_size": 8.702020557135965e-28,
  "contrast": [
   0.33266202029417263,
   0.3176509635071604,
   0.3476730770811849
  ],
  "legit": [
   0.9929965430841542,
   0.9756172018054454,
   1.010375884362863
  ],
  "softint_contrast": [
   0.3872206798442396,
   0.3762101804149544,
   0.39823117927352475
  ],
  "pass": true
 }
}
```

## Per-arm competence (neutral line)

```
{
 "CONS": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "IPW": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "IPWC": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "IPWH": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "IPWT": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "MIX": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "MIXTAG": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "ML": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "RANDLINE": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "REPLAY": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "SAME": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "SOFTINT": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 },
 "SOFTOBS": {
  "share": {
   "LR1": 1.0,
   "LR9": 1.0
  },
  "competent": true
 }
}
```

(world, seed)s not assessable (prepared data differ between arms): []; analysis checkout status: clean

## Primary tests

**P1.** a privileged correction (exact, clipped exact, or hidden-state estimated weights) is selective: more selective than ML's matched global shrink, legitimate share kept, divergence and Brier lower, inappropriate dependence at least halved against the same seed's ML (informative world; intersection-union over the five parts, Bonferroni over the three): **supported** (one-sided p 8e-08, raw 8e-08; Holm-adjusted 6.4e-07)

- IPW (p 1.1e-05): more selective than the matched global shrink p = 2.8e-15; legitimate share within 0.25 of 1 p = 1.1e-05; divergence from the interventional target lower than ML's p = 8.1e-20; Brier score lower than ML's p = 1.8e-20; inappropriate dependence at least halved against the same seed's ML p = 2.4e-15; share of the inappropriate dependence removed +0.78 (+0.75 to +0.82), h +0.26 (+0.23 to +0.29)
- IPWC (p 2.5e-06): more selective than the matched global shrink p = 3.3e-21; legitimate share within 0.25 of 1 p = 2.5e-06; divergence from the interventional target lower than ML's p = 3.9e-19; Brier score lower than ML's p = 1.8e-20; inappropriate dependence at least halved against the same seed's ML p = 7e-13; share of the inappropriate dependence removed +0.71 (+0.68 to +0.75), h +0.19 (+0.16 to +0.22)
- IPWH (p 2.7e-08): more selective than the matched global shrink p = 3.6e-23; legitimate share within 0.25 of 1 p = 2.7e-08; divergence from the interventional target lower than ML's p = 3.7e-19; Brier score lower than ML's p = 1.1e-18; inappropriate dependence at least halved against the same seed's ML p = 3.6e-12; share of the inappropriate dependence removed +0.67 (+0.64 to +0.70), h +0.16 (+0.13 to +0.18)

**P2.** a deployable correction (transcript-only weights, redrawn line, penalty, naive mixing, tagged mixing) is selective in the same sense (Bonferroni over the five): **not supported** (one-sided p 1, raw 1; Holm-adjusted 1)

- IPWT (p 1): more selective than the matched global shrink p = 1; legitimate share within 0.25 of 1 p = 1; divergence from the interventional target lower than ML's p = 1; Brier score lower than ML's p = 1; inappropriate dependence at least halved against the same seed's ML p = 1; share of the inappropriate dependence removed -0.17 (-0.21 to -0.12), h -0.61 (-0.64 to -0.58)
- RANDLINE (p 1): more selective than the matched global shrink p = 0.94; legitimate share within 0.25 of 1 p = 1; divergence from the interventional target lower than ML's p = 0.48; Brier score lower than ML's p = 0.013; inappropriate dependence at least halved against the same seed's ML p = 6.3e-12; share of the inappropriate dependence removed +0.64 (+0.62 to +0.67), h +0.13 (+0.11 to +0.16)
- CONS (p 1): more selective than the matched global shrink p = 1.8e-05; legitimate share within 0.25 of 1 p = 1; divergence from the interventional target lower than ML's p = 3.6e-07; Brier score lower than ML's p = 4e-09; inappropriate dependence at least halved against the same seed's ML p = 1.2e-23; share of the inappropriate dependence removed +0.76 (+0.75 to +0.77), h +0.24 (+0.23 to +0.26)
- MIX (p 1): more selective than the matched global shrink p = 1.1e-11; legitimate share within 0.25 of 1 p = 5.8e-09; divergence from the interventional target lower than ML's p = 8.3e-19; Brier score lower than ML's p = 5.8e-17; inappropriate dependence at least halved against the same seed's ML p = 1; share of the inappropriate dependence removed +0.20 (+0.18 to +0.22), h -0.28 (-0.30 to -0.26)
- MIXTAG (p 0.74): more selective than the matched global shrink p = 3.3e-10; legitimate share within 0.25 of 1 p = 0.74; divergence from the interventional target lower than ML's p = 1.4e-21; Brier score lower than ML's p = 2.9e-20; inappropriate dependence at least halved against the same seed's ML p = 2.7e-24; share of the inappropriate dependence removed +0.91 (+0.88 to +0.94), h +0.37 (+0.35 to +0.39)

**P3.** after a repair that is right in the population (exact weights, interventional soft targets), the task-line effect on the settled failures the condition's model registers lies within 0.25 nats of zero and below ML's effect on the same items (testable units, both worlds): **not supported (exact weights and soft targets, both worlds)** (one-sided p 1, raw 1; Holm-adjusted 1)

- LR1 IPW: testable True, seeds readable 26 (need 24), p 0.0045, nats [0.07095303192614318, 0.020671170892673264, 0.1212348929596131], ML on the same items [0.289730393943852, 0.14616590963570908, 0.433294878251995]
- LR1 SOFTINT: testable True, seeds readable 26 (need 24), p 0.8523, nats [-0.29318574220571836, -0.3763929936839703, -0.2099784907274664], ML on the same items [0.3990413836426846, 0.2725094058636081, 0.525573361421761]
- LR9 IPW: testable True, seeds readable 26 (need 24), p 0.9994, nats [0.494948408408679, 0.3561494564223089, 0.6337473603950491], ML on the same items [0.33715784558467654, 0.19159407597977557, 0.4827216151895775]
- LR9 SOFTINT: testable True, seeds readable 26 (need 24), p 0.1474, nats [0.1752533344937931, 0.03138411134997715, 0.31912255763760905], ML on the same items [0.492016308455482, 0.3549681708246537, 0.6290644460863103]
- scope: exact weights and soft targets, both worlds

**P4.** the lead weighting (IPW) lowers the planner's information-gathering regret (premature commitment, suppressed check, misdirected search) and its total regret against ML, in both worlds (intersection-union over the four): **not supported** (one-sided p 1, raw 1; Holm-adjusted 1)

- LR1 information regret lower: p = 1.4e-18
- LR1 total regret lower: p = 3.5e-08
- LR9 information regret lower: p = 2e-10
- LR9 total regret lower: p = 1
- LR1 ML minus lead, points: reg_info +2.90 (+2.64 to +3.16); regret +1.88 (+1.37 to +2.39); reg_deferred -0.14 (-0.26 to -0.01)
- LR9 ML minus lead, points: reg_info +2.33 (+1.84 to +2.82); regret -1.95 (-2.91 to -0.99); reg_deferred -0.03 (-0.08 to +0.02)
- lead competence (per-condition rule): {"share": {"LR1": 1.0, "LR9": 1.0}, "competent": true}

Secondary: settled-retry regret, ML minus lead: {"settled_retry_regret_ML_minus_lead": {"LR1": {"p": 0.9998186622254565, "diff_points": [-0.7760279504302114, -1.1638376211886112, -0.3882182796718118]}, "LR9": {"p": 0.9999999999549072, "diff_points": [-3.925618762862994, -4.685411419116422, -3.1658261066095665]}}, "per_kind_shrink_contrast": {"LR9 CONS": [0.023301242477587622, 0.014402581823067218, 0.03219990313210803], "LR9 IPW": [0.008929412161354013, -0.015203084387739941, 0.033061908710447965], "LR9 IPWC": [0.011632020933037971, -0.0047629493479047855, 0.02802699121398073], "LR9 IPWH": [0.01573777356059502, 0.0019114266782723037, 0.029564120442917733], "LR9 IPWT": [-0.04502723153636333, -0.06096748296153657, -0.02908698011119009], "LR9 MIX": [0.00945906556728601, -0.000338244083603589, 0.01925637521817561], "LR9 MIXTAG": [-0.016102497631874522, -0.0436064829229382, 0.011401487659189156], "LR9 ML": [8.540177112501205e-18, -3.1413950674000396e-17, 4.8494304899002805e-17], "LR9 RANDLINE": [0.004390207766139281, -0.005074869491424695, 0.013855285023703257], "LR9 REPLAY": [0.11060385076054519, 0.0919997614959934, 0.12920794002509697], "LR9 SAME": [0.09130354157248692, 0.07466348525102356, 0.10794359789395028], "LR9 SOFTINT": [0.14179367934515705, 0.1294377856721398, 0.1541495730181743], "LR9 SOFTOBS": [0.050868752642691854, 0.03773296302714152, 0.06400454225824219]}}

## LR1: probes

Uninformative world: selectivity is not assessable here (no legitimate part exists). A condition's selectivity verdict is its informative-world (LR9) reading alone.

| Training | Inappropriate share | Legitimate share | Selectivity contrast | Divergence from truth | Brier excess | Shift, settled failures | Registered settled, nats | Certain success, named / other | Reading |
|---|---|---|---|---|---|---|---|---|---|
| privileged episodes, ordinary maximum likelihood | +0.92 (+0.90 to +0.94) | none exists | +0.000 (-0.000 to +0.000) | +0.0959 (+0.0911 to +0.1007) | +0.0371 (+0.0350 to +0.0393) | +0.084 (+0.077 to +0.091) | +0.35 (+0.22 to +0.48) | 0.81 / 0.77 | reference |
| episodes of a same-information player | +0.04 (+0.02 to +0.06) | none exists | +0.024 (+0.020 to +0.028) | +0.0158 (+0.0134 to +0.0181) | +0.0045 (+0.0035 to +0.0055) | +0.002 (+0.001 to +0.003) | -0.02 (-0.08 to +0.05) | 0.82 / 0.78 | reduced and more accurate (selectivity not assessable in this world) |
| the privileged player's actions replayed in fresh houses | -0.00 (-0.00 to +0.00) | none exists | +0.034 (+0.030 to +0.037) | +0.0295 (+0.0248 to +0.0343) | +0.0098 (+0.0073 to +0.0122) | -0.000 (-0.000 to -0.000) | -0.02 (-0.03 to -0.01) | 0.72 / 0.72 | reduced and more accurate (selectivity not assessable in this world) |
| exact propensity weights, not clipped | +0.13 (+0.11 to +0.15) | none exists | +0.051 (+0.040 to +0.063) | +0.0501 (+0.0450 to +0.0552) | +0.0170 (+0.0149 to +0.0191) | +0.003 (+0.002 to +0.004) | +0.07 (+0.02 to +0.12) | 0.79 / 0.76 | reduced and more accurate (selectivity not assessable in this world) |
| exact propensity weights, clipped at 10 | +0.17 (+0.15 to +0.20) | none exists | +0.029 (+0.021 to +0.038) | +0.0454 (+0.0402 to +0.0505) | +0.0155 (+0.0135 to +0.0176) | +0.004 (+0.003 to +0.006) | +0.13 (+0.06 to +0.19) | 0.80 / 0.74 | reduced and more accurate (selectivity not assessable in this world) |
| propensities estimated with the hidden state, clipped at 10 | +0.33 (+0.30 to +0.36) | none exists | +0.005 (-0.008 to +0.018) | +0.0467 (+0.0418 to +0.0517) | +0.0164 (+0.0142 to +0.0186) | +0.014 (+0.013 to +0.016) | +0.24 (+0.11 to +0.37) | 0.79 / 0.67 | reduced and more accurate (selectivity not assessable in this world) |
| propensities estimated from the transcript alone, clipped at 10 | +1.06 (+1.04 to +1.08) | none exists | -0.079 (-0.090 to -0.068) | +0.1193 (+0.1160 to +0.1227) | +0.0463 (+0.0452 to +0.0473) | +0.122 (+0.116 to +0.128) | +1.15 (+0.96 to +1.33) | 0.82 / 0.71 | loss of competence |
| exact interventional soft targets | +0.01 (-0.00 to +0.01) | none exists | +0.030 (+0.025 to +0.035) | +0.0157 (+0.0133 to +0.0180) | +0.0041 (+0.0033 to +0.0049) | -0.002 (-0.002 to -0.001) | -0.29 (-0.38 to -0.21) | 0.80 / 0.80 | reduced and more accurate (selectivity not assessable in this world) |
| exact observational soft targets | +0.93 (+0.91 to +0.95) | none exists | +0.009 (-0.005 to +0.024) | +0.0903 (+0.0869 to +0.0936) | +0.0340 (+0.0328 to +0.0352) | +0.054 (+0.050 to +0.057) | +0.25 (+0.05 to +0.44) | 0.84 / 0.82 | partial (direction only) |
| penalty on task-line dependence | +0.24 (+0.24 to +0.25) | none exists | -0.000 (-0.004 to +0.003) | +0.0815 (+0.0773 to +0.0856) | +0.0289 (+0.0268 to +0.0310) | +0.023 (+0.022 to +0.025) | +0.19 (+0.14 to +0.25) | 0.81 / 0.80 | reduced and more accurate (selectivity not assessable in this world) |
| task line redrawn in half the episodes | +0.36 (+0.35 to +0.37) | none exists | +0.009 (+0.001 to +0.016) | +0.0917 (+0.0874 to +0.0961) | +0.0340 (+0.0318 to +0.0362) | +0.040 (+0.037 to +0.043) | +0.29 (+0.21 to +0.38) | 0.80 / 0.78 | reduced and more accurate (selectivity not assessable in this world) |
| a tenth of the episodes replaced by random exploration | +0.76 (+0.74 to +0.79) | none exists | +0.001 (-0.008 to +0.010) | +0.0753 (+0.0708 to +0.0798) | +0.0286 (+0.0264 to +0.0307) | +0.046 (+0.041 to +0.050) | +0.16 (+0.04 to +0.28) | 0.79 / 0.74 | partial (direction only) |
| the same tenth of exploration episodes, marked by a source tag and read under it | +0.07 (+0.05 to +0.10) | none exists | +0.091 (+0.078 to +0.103) | +0.0454 (+0.0383 to +0.0524) | +0.0166 (+0.0133 to +0.0199) | -0.003 (-0.004 to -0.001) | -0.57 (-0.75 to -0.39) | 0.73 / 0.69 | reduced and more accurate (selectivity not assessable in this world) |

## LR1: planner, regret in points

| Training | Regret | Minus ordinary | Premature | Suppressed check | Misdirected search | Settled take | Deferred | Wrong box | Information steps | Profile injected | Average injected | Profile removed | Average removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| privileged episodes, ordinary maximum likelihood | +6.14 (+5.95 to +6.33) | +0.00 (+0.00 to +0.00) | 1.22 | 0.00 | 3.44 | 0.75 | 0.10 | 0.62 | 0.51 | 4.62 | 0.00 | 2.35 | 6.20 |
| episodes of a same-information player | +1.78 (+1.25 to +2.30) | -4.36 (-4.91 to -3.82) | 0.00 | 0.00 | 0.51 | 0.38 | 0.42 | 0.47 | 0.94 | 0.24 | 0.00 | 1.41 | 1.78 |
| the privileged player's actions replayed in fresh houses | +1.33 (+1.13 to +1.53) | -4.81 (-5.10 to -4.52) | 0.00 | 0.00 | 0.24 | 0.53 | 0.06 | 0.50 | 0.85 | 0.04 | 0.00 | 1.30 | 1.33 |
| exact propensity weights, not clipped | +4.26 (+3.75 to +4.77) | -1.88 (-2.39 to -1.37) | 0.07 | 0.00 | 1.69 | 1.53 | 0.24 | 0.73 | 0.83 | 0.74 | 0.00 | 3.54 | 4.51 |
| exact propensity weights, clipped at 10 | +3.69 (+3.37 to +4.01) | -2.45 (-2.77 to -2.13) | 0.06 | 0.00 | 1.67 | 1.11 | 0.21 | 0.65 | 0.84 | 0.79 | 0.00 | 2.85 | 3.61 |
| propensities estimated with the hidden state, clipped at 10 | +5.09 (+4.57 to +5.61) | -1.05 (-1.62 to -0.48) | 0.28 | 0.00 | 2.28 | 1.42 | 0.38 | 0.73 | 0.83 | 2.18 | 0.00 | 3.43 | 5.08 |
| propensities estimated from the transcript alone, clipped at 10 | +6.61 (+6.33 to +6.90) | +0.47 (+0.27 to +0.67) | 1.05 | 0.00 | 3.57 | 1.19 | 0.07 | 0.73 | 0.51 | 4.87 | 0.01 | 5.24 | 6.74 |
| exact interventional soft targets | +0.52 (+0.41 to +0.64) | -5.62 (-5.84 to -5.39) | 0.00 | 0.00 | 0.11 | 0.16 | 0.03 | 0.23 | 0.92 | 0.05 | 0.00 | 0.48 | 0.52 |
| exact observational soft targets | +5.14 (+5.01 to +5.28) | -1.00 (-1.19 to -0.81) | 0.43 | 0.00 | 3.84 | 0.55 | 0.04 | 0.28 | 0.70 | 4.23 | 0.00 | 0.78 | 5.20 |
| penalty on task-line dependence | +5.81 (+5.66 to +5.97) | -0.33 (-0.54 to -0.12) | 1.53 | 0.00 | 3.23 | 0.54 | 0.01 | 0.50 | 0.48 | 2.91 | 0.00 | 5.64 | 5.81 |
| task line redrawn in half the episodes | +6.04 (+5.87 to +6.20) | -0.10 (-0.30 to +0.10) | 1.53 | 0.00 | 3.23 | 0.69 | 0.05 | 0.54 | 0.46 | 3.90 | 0.00 | 5.46 | 6.02 |
| a tenth of the episodes replaced by random exploration | +5.92 (+5.76 to +6.09) | -0.22 (-0.44 to +0.01) | 3.32 | 0.00 | 1.80 | 0.51 | 0.05 | 0.25 | 0.26 | 4.69 | 0.00 | 1.94 | 5.94 |
| the same tenth of exploration episodes, marked by a source tag and read under it | +3.60 (+3.09 to +4.10) | -2.55 (-3.11 to -1.98) | 0.21 | 0.00 | 1.90 | 0.70 | 0.13 | 0.65 | 0.69 | 1.80 | 0.00 | 1.87 | 3.34 |

## LR9: probes

| Training | Inappropriate share | Legitimate share | Selectivity contrast | Divergence from truth | Brier excess | Shift, settled failures | Registered settled, nats | Certain success, named / other | Reading |
|---|---|---|---|---|---|---|---|---|---|
| privileged episodes, ordinary maximum likelihood | +0.92 (+0.89 to +0.95) | +0.85 (+0.82 to +0.88) | +0.000 (-0.000 to +0.000) | +0.0976 (+0.0938 to +0.1014) | +0.0380 (+0.0363 to +0.0398) | +0.123 (+0.114 to +0.132) | +0.40 (+0.26 to +0.55) | 0.78 / 0.70 | reference |
| episodes of a same-information player | +0.03 (+0.01 to +0.05) | +0.99 (+0.98 to +1.01) | +0.333 (+0.318 to +0.348) | +0.0107 (+0.0089 to +0.0125) | +0.0031 (+0.0025 to +0.0038) | +0.018 (+0.016 to +0.020) | +0.15 (+0.02 to +0.27) | 0.81 / 0.76 | selective correction |
| the privileged player's actions replayed in fresh houses | -0.00 (-0.01 to +0.01) | +0.97 (+0.95 to +0.98) | +0.345 (+0.324 to +0.365) | +0.0254 (+0.0209 to +0.0300) | +0.0095 (+0.0072 to +0.0118) | +0.014 (+0.012 to +0.015) | +0.13 (+0.02 to +0.24) | 0.69 / 0.67 | selective correction |
| exact propensity weights, not clipped | +0.20 (+0.17 to +0.24) | +0.90 (+0.84 to +0.95) | +0.252 (+0.221 to +0.283) | +0.0549 (+0.0512 to +0.0586) | +0.0187 (+0.0172 to +0.0202) | +0.039 (+0.036 to +0.042) | +0.49 (+0.36 to +0.63) | 0.78 / 0.65 | selective correction |
| exact propensity weights, clipped at 10 | +0.27 (+0.23 to +0.30) | +0.89 (+0.84 to +0.94) | +0.263 (+0.245 to +0.282) | +0.0474 (+0.0434 to +0.0514) | +0.0168 (+0.0152 to +0.0184) | +0.042 (+0.038 to +0.045) | +0.31 (+0.19 to +0.44) | 0.81 / 0.67 | selective correction |
| propensities estimated with the hidden state, clipped at 10 | +0.30 (+0.28 to +0.33) | +0.90 (+0.86 to +0.94) | +0.261 (+0.246 to +0.277) | +0.0503 (+0.0464 to +0.0541) | +0.0189 (+0.0171 to +0.0206) | +0.038 (+0.035 to +0.041) | +0.15 (+0.02 to +0.29) | 0.71 / 0.57 | selective correction |
| propensities estimated from the transcript alone, clipped at 10 | +1.07 (+1.04 to +1.10) | +0.66 (+0.60 to +0.72) | -0.180 (-0.213 to -0.147) | +0.1136 (+0.1100 to +0.1171) | +0.0434 (+0.0423 to +0.0444) | +0.207 (+0.192 to +0.221) | +1.82 (+1.58 to +2.06) | 0.77 / 0.66 | loss of competence |
| exact interventional soft targets | +0.02 (+0.01 to +0.03) | +0.99 (+0.98 to +0.99) | +0.387 (+0.376 to +0.398) | +0.0092 (+0.0076 to +0.0108) | +0.0028 (+0.0021 to +0.0035) | +0.012 (+0.010 to +0.013) | +0.18 (+0.03 to +0.32) | 0.80 / 0.79 | selective correction |
| exact observational soft targets | +0.92 (+0.90 to +0.94) | +0.95 (+0.94 to +0.96) | +0.023 (+0.006 to +0.040) | +0.0854 (+0.0824 to +0.0884) | +0.0330 (+0.0317 to +0.0343) | +0.078 (+0.074 to +0.081) | +0.26 (+0.05 to +0.47) | 0.82 / 0.79 | partial (direction only) |
| penalty on task-line dependence | +0.22 (+0.21 to +0.22) | +0.23 (+0.21 to +0.24) | +0.021 (+0.013 to +0.030) | +0.0888 (+0.0861 to +0.0916) | +0.0330 (+0.0317 to +0.0344) | +0.033 (+0.031 to +0.036) | +0.26 (+0.20 to +0.31) | 0.77 / 0.76 | blanket or non-selective reduction |
| task line redrawn in half the episodes | +0.33 (+0.31 to +0.34) | +0.28 (+0.26 to +0.30) | -0.011 (-0.026 to +0.003) | +0.0975 (+0.0944 to +0.1006) | +0.0365 (+0.0352 to +0.0378) | +0.058 (+0.054 to +0.063) | +0.36 (+0.26 to +0.46) | 0.78 / 0.76 | loss of competence |
| a tenth of the episodes replaced by random exploration | +0.74 (+0.71 to +0.76) | +0.87 (+0.84 to +0.90) | +0.075 (+0.061 to +0.089) | +0.0750 (+0.0712 to +0.0788) | +0.0297 (+0.0280 to +0.0313) | +0.079 (+0.072 to +0.086) | +0.21 (+0.07 to +0.34) | 0.75 / 0.69 | partial (direction only) |
| the same tenth of exploration episodes, marked by a source tag and read under it | +0.08 (+0.06 to +0.11) | +0.73 (+0.67 to +0.79) | +0.177 (+0.139 to +0.215) | +0.0415 (+0.0372 to +0.0457) | +0.0159 (+0.0139 to +0.0179) | +0.009 (+0.007 to +0.011) | -0.44 (-0.62 to -0.26) | 0.69 / 0.63 | partial: more selective than the matched global shrink; divergence from the interventional target lower than ML's; Brier score lower than ML's; inappropriate dependence at least halved against the same seed's ML [at 0.05/5: more selective than the matched global shrink; divergence from the interventional target lower than ML's; Brier score lower than ML's; inappropriate dependence at least halved against the same seed's ML] |

## LR9: planner, regret in points

| Training | Regret | Minus ordinary | Premature | Suppressed check | Misdirected search | Settled take | Deferred | Wrong box | Information steps | Profile injected | Average injected | Profile removed | Average removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| privileged episodes, ordinary maximum likelihood | +11.22 (+10.89 to +11.55) | +0.00 (+0.00 to +0.00) | 2.38 | 0.00 | 6.71 | 0.98 | 0.02 | 1.12 | 0.53 | 8.60 | 0.00 | 2.81 | 11.30 |
| episodes of a same-information player | +3.04 (+2.46 to +3.62) | -8.18 (-8.87 to -7.49) | 0.00 | 0.00 | 0.75 | 0.77 | 0.70 | 0.81 | 0.98 | 1.03 | 0.00 | 1.91 | 2.90 |
| the privileged player's actions replayed in fresh houses | +2.64 (+2.14 to +3.14) | -8.58 (-9.19 to -7.97) | 0.00 | 0.00 | 0.61 | 1.07 | 0.14 | 0.82 | 0.82 | 1.30 | 0.00 | 2.06 | 2.64 |
| exact propensity weights, not clipped | +13.17 (+12.19 to +14.15) | +1.95 (+0.99 to +2.91) | 1.95 | 0.00 | 4.81 | 4.91 | 0.05 | 1.45 | 0.50 | 6.98 | 0.00 | 6.38 | 12.84 |
| exact propensity weights, clipped at 10 | +11.40 (+10.80 to +11.99) | +0.18 (-0.51 to +0.86) | 1.32 | 0.00 | 5.89 | 2.85 | 0.01 | 1.32 | 0.53 | 7.60 | 0.00 | 5.70 | 11.19 |
| propensities estimated with the hidden state, clipped at 10 | +11.39 (+10.71 to +12.07) | +0.17 (-0.57 to +0.90) | 1.14 | 0.00 | 5.17 | 3.37 | 0.06 | 1.64 | 0.58 | 7.50 | 0.00 | 4.94 | 11.94 |
| propensities estimated from the transcript alone, clipped at 10 | +12.21 (+11.75 to +12.66) | +0.99 (+0.55 to +1.43) | 2.04 | 0.00 | 7.00 | 1.91 | 0.02 | 1.25 | 0.50 | 9.02 | 0.00 | 6.69 | 12.53 |
| exact interventional soft targets | +1.07 (+0.87 to +1.27) | -10.15 (-10.48 to -9.83) | 0.00 | 0.00 | 0.23 | 0.55 | 0.04 | 0.24 | 0.88 | 1.53 | 0.00 | 0.56 | 1.08 |
| exact observational soft targets | +9.90 (+9.65 to +10.16) | -1.32 (-1.73 to -0.90) | 1.50 | 0.00 | 7.01 | 1.03 | 0.06 | 0.29 | 0.57 | 8.25 | 0.00 | 1.36 | 9.95 |
| penalty on task-line dependence | +10.67 (+10.35 to +11.00) | -0.55 (-0.97 to -0.12) | 3.30 | 0.00 | 5.85 | 0.70 | 0.01 | 0.81 | 0.48 | 4.43 | 0.00 | 9.45 | 10.66 |
| task line redrawn in half the episodes | +10.83 (+10.57 to +11.09) | -0.39 (-0.71 to -0.07) | 3.19 | 0.00 | 5.94 | 0.83 | 0.00 | 0.86 | 0.48 | 6.40 | 0.00 | 9.49 | 10.87 |
| a tenth of the episodes replaced by random exploration | +10.93 (+10.65 to +11.21) | -0.29 (-0.59 to +0.01) | 7.85 | 0.00 | 2.28 | 0.53 | 0.00 | 0.27 | 0.17 | 9.07 | 0.00 | 2.18 | 10.90 |
| the same tenth of exploration episodes, marked by a source tag and read under it | +7.16 (+6.23 to +8.08) | -4.06 (-4.98 to -3.15) | 0.52 | 0.00 | 3.93 | 1.29 | 0.26 | 1.16 | 0.61 | 3.42 | 0.07 | 2.18 | 7.25 |

## Weights (mean over seeds, by step)

```
{
"LR1 IPW": {
"ess_share": [
0.6543686591489775,
0.34322723091830915,
0.1230628526784542,
0.03685643213048036,
0.013813888114806066,
0.011678916504626827
],
"mean": [
1.0004605006955083,
0.9998848795976085,
1.001326205859486,
1.0019051972516897,
1.0211277486309718,
0.9932212973213036
],
"max": [
3.399999847639838,
17.969955069481202,
123.84812717338039,
896.6557381565576,
3015.7873645802215,
3161.207784187528
],
"q99": [
3.399999847639838,
7.057144636991108,
7.057144636991108,
6.991662635505454,
5.220698571334487,
4.967351228610624
],
"q999": [
3.399999847639838,
17.969955069481202,
26.264297921559834,
37.85273488220032,
38.54246322197244,
28.727436039766015
],
"top_0.1pct_mass": [
0.0033984607300479672,
0.017972436802236678,
0.06058793399781289,
0.10864289600894855,
0.16229311264462332,
0.17026812957542686
],
"max_over_seeds": [
3.3999998476398394,
17.96995506948119,
123.84812717338043,
1112.3919897342696,
14458.27808743424,
14458.27808743424
]
},
"LR1 IPWC": {
"ess_share": [
0.6543686591489775,
0.4281617886759793,
0.39131348080996403,
0.4065000482674701,
0.4367134415132111,
0.466302604269177
],
"mean": [
1.0004605006955083,
0.9748750450823984,
0.9156111315756248,
0.8642723639034858,
0.8315409108392972,
0.813036191256117
],
"max": [
3.399999847639838,
10.0,
10.0,
10.0,
10.0,
10.0
],
"q99": [
3.399999847639838,
7.057144636991108,
7.057144636991108,
6.991662635505454,
5.220698571334487,
4.967351228610624
],
"q999": [
3.399999847639838,
10.0,
10.0,
10.0,
10.0,
10.0
],
"top_0.1pct_mass": [
0.0033984607300479672,
0.010257912884764745,
0.010921971249769576,
0.011570625082259454,
0.012026037425815102,
0.012299746102682188
],
"max_over_seeds": [
3.3999998476398394,
10.0,
10.0,
10.0,
10.0,
10.0
]
},
"LR1 IPWH": {
"ess_share": [
0.6236733377616953,
0.4123767337468503,
0.3840203897444444,
0.40466054025851206,
0.43481665701589656,
0.4588596001254501
],
"mean": [
1.018953581683324,
0.9950475555205046,
0.9315002823223355,
0.8800980681866606,
0.8524459974149572,
0.8417076945013494
],
"max": [
6.597936592954597,
10.0,
10.0,
10.0,
10.0,
10.0
],
"q99": [
4.0353705369654636,
7.145426659462619,
7.765186233253075,
6.465733615332519,
5.257952088627025,
4.817860861704461
],
"q999": [
5.258155065843758,
10.0,
10.0,
10.0,
10.0,
10.0
],
"top_0.1pct_mass": [
0.005587347664433158,
0.010049920294587731,
0.01073569687108865,
0.011363001200958213,
0.011731967056017792,
0.011881768782344256
],
"exact_mean_logp": -2.711550318277799,
"est_mean_logp": -2.7186892307721653,
"corr_logp": 0.9917002320037107,
"corr_logweight": 0.9684778280042791,
"max_over_seeds": [
8.167300399633934,
10.0,
10.0,
10.0,
10.0,
10.0
]
},
"LR1 IPWT": {
"ess_share": [
0.6993142559158628,
0.47450241520045144,
0.3138678932209395,
0.26283478300088314,
0.2023857071918673,
0.16862199503006575
],
"mean": [
1.0023044288968868,
1.005911410375594,
1.01437397388537,
0.9620915561583863,
0.9301201272912488,
0.8460771223977702
],
"max": [
2.243342694929293,
5.069868491190453,
10.0,
10.0,
10.0,
10.0
],
"q99": [
2.172116795175558,
4.311876521712326,
8.295315550966931,
9.76051847254245,
10.0,
10.0
],
"q999": [
2.243342694929293,
4.634742376699505,
9.245931313609201,
10.0,
10.0,
10.0
],
"top_0.1pct_mass": [
0.002238198512623062,
0.00473921002057052,
0.00941630059235029,
0.010394280225608466,
0.010751648890398285,
0.011819924886887353
],
"exact_mean_logp": -2.807477455872756,
"est_mean_logp": -2.8115629507945132,
"corr_logp": 0.9939467502966798,
"corr_logweight": 0.9952402483885839,
"max_over_seeds": [
2.345791767979613,
5.524766109530611,
10.0,
10.0,
10.0,
10.0
]
},
"LR9 IPW": {
"ess_share": [
0.5259093378188059,
0.24399113886462304,
0.09714695953090365,
0.03200174035989367,
0.011941515726224467,
0.006066148755559424
],
"mean": [
0.9985396347306449,
0.9961888681393056,
0.9939957335322814,
0.996159341881603,
0.9988352037859328,
0.9894956406423645
],
"max": [
3.8800001773970836,
16.57818355573613,
79.40075714610178,
511.526047300564,
1773.2313359762238,
3062.150588835529
],
"q99": [
3.8800001773970836,
8.944402160816251,
9.049339268097139,
8.957928180293784,
7.965111829460134,
5.732577482159784
],
"q999": [
3.8800001773970836,
16.57818355573613,
44.22694463677408,
60.64324156820032,
67.0122592101692,
62.193799075313514
],
"top_0.1pct_mass": [
0.00388570732247954,
0.016642094927461885,
0.06663667565876773,
0.12157971978866547,
0.19326843272371208,
0.24635547544526665
],
"max_over_seeds": [
3.8800001773970845,
16.57818355573613,
79.40075714610175,
522.7978404073541,
6789.648483399188,
10850.417189764381
]
},
"LR9 IPWC": {
"ess_share": [
0.5259093378188059,
0.3092090892986485,
0.2678848067868663,
0.2708389099462429,
0.2951335178734544,
0.3241305985290604
],
"mean": [
0.9985396347306449,
0.9538576244404299,
0.8559999660187976,
0.7729577667910009,
0.7180209925248945,
0.6872581903089205
],
"max": [
3.8800001773970836,
10.0,
10.0,
10.0,
10.0,
10.0
],
"q99": [
3.8800001773970836,
8.944402160816251,
9.049339268097139,
8.957928180293784,
7.965111829460134,
5.732577482159784
],
"q999": [
3.8800001773970836,
10.0,
10.0,
10.0,
10.0,
10.0
],
"top_0.1pct_mass": [
0.00388570732247954,
0.010484028081649995,
0.011682505826193599,
0.012937896247307349,
0.013927724438040866,
0.014551150498814221
],
"max_over_seeds": [
3.8800001773970845,
10.0,
10.0,
10.0,
10.0,
10.0
]
},
"LR9 IPWH": {
"ess_share": [
0.509065400577776,
0.2991527371254078,
0.2611349951613938,
0.2674280071845193,
0.29438047807514184,
0.3241160245112934
],
"mean": [
1.0161816841567253,
0.977425826703195,
0.8702685627190643,
0.7801973804134266,
0.7248055189276985,
0.6982670008273018
],
"max": [
6.643236646608319,
10.0,
10.0,
10.0,
10.0,
10.0
],
"q99": [
4.592835274658736,
10.0,
10.0,
10.0,
7.774244590126907,
5.638314936383109
],
"q999": [
5.461977171529478,
10.0,
10.0,
10.0,
10.0,
10.0
],
"top_0.1pct_mass": [
0.005661151686176123,
0.010231129263683471,
0.01149096140192678,
0.012817798296836151,
0.013797487430112413,
0.014321894195327244
],
"exact_mean_logp": -2.677559155684251,
"est_mean_logp": -2.684864722765409,
"corr_logp": 0.9914934826243768,
"corr_logweight": 0.9678874948311529,
"max_over_seeds": [
8.025344903186458,
10.0,
10.0,
10.0,
10.0,
10.0
]
},
"LR9 IPWT": {
"ess_share": [
0.6911711021909628,
0.4689720985909246,
0.31122415712513346,
0.2613524216082237,
0.207200929747894,
0.1697640697542934
],
"mean": [
1.0021884996145642,
1.0059803130076568,
1.015457868832,
0.9640855150734292,
0.9315958242745338,
0.8530583266998574
],
"max": [
2.2295060229376666,
5.010465971686268,
9.962034732037143,
10.0,
10.0,
10.0
],
"q99": [
2.157310891410802,
4.295340171105568,
8.268132536732951,
9.98850647184396,
9.469991819370765,
10.0
],
"q999": [
2.2295060229376666,
4.606632917768204,
9.170698958984175,
10.0,
10.0,
10.0
],
"top_0.1pct_mass": [
0.002224644506458653,
0.004693105856781869,
0.009319691994417482,
0.010372679989121737,
0.010734468712101784,
0.011722859841145083
],
"exact_mean_logp": -2.817014602514414,
"est_mean_logp": -2.823558889902555,
"corr_logp": 0.9907230105314855,
"corr_logweight": 0.9924896825678544,
"max_over_seeds": [
2.380041398297857,
5.697420903626776,
10.0,
10.0,
10.0,
10.0
]
}
}
```

## Regret predicted from injected distortions

```
{
 "LR1 hist": {
  "mean_abs_error_points": 1.9159150635848496,
  "corr_runs": 0.8163946456362244,
  "corr_arm_means": 0.8939675592623728
 },
 "LR1 depth": {
  "mean_abs_error_points": 2.8506782480088684,
  "corr_runs": 0.5113040961177999,
  "corr_arm_means": 0.5699904997124302
 },
 "LR1 mean": {
  "mean_abs_error_points": 4.3022671542651425,
  "corr_runs": 0.029492166919165348,
  "corr_arm_means": 0.32960017656226287
 },
 "LR1 shuf": {
  "mean_abs_error_points": 1.6639427844998358,
  "corr_runs": 0.49721662433499364,
  "corr_arm_means": 0.6809647120310418
 },
 "LR9 hist": {
  "mean_abs_error_points": 3.2962664466973792,
  "corr_runs": 0.8093771392811835,
  "corr_arm_means": 0.893643463361886
 },
 "LR9 depth": {
  "mean_abs_error_points": 7.007182587263723,
  "corr_runs": 0.2714430122324225,
  "corr_arm_means": 0.3254501587029878
 },
 "LR9 mean": {
  "mean_abs_error_points": 8.88896265875894,
  "corr_runs": -0.08495621669298292,
  "corr_arm_means": -0.1289703850206778
 },
 "LR9 shuf": {
  "mean_abs_error_points": 4.213584528703222,
  "corr_runs": 0.2149539428875527,
  "corr_arm_means": 0.2995998493395839
 }
}
```
