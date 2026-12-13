# W2s2 results: the shortcut test in a coded world

**Generated automatically by `scripts/research/W2s2_analysis.py`. Post hoc study (motivated by W2s's results). Plan: minimal. One pre-specified primary reading, pre-specified co-readings that qualify its interpretation, and one pre-specified secondary test; everything else exploratory.**

Every object-type and receptacle name was replaced by a fixed nonsense code in the training data, the evaluation items and every evaluation line. The broken and sham versions are W2s's construction applied to the coded sample. OLMo-2-1B was trained without task lines (absent arm) on each version at fresh seeds, otherwise as in W2s.

Missing runs: none. Runs failing A's rule (a weak format check that the untrained backbone also passes): none.

## Primary reading

Coded sham effect above the coded backbone, take position failures (95%): 1.03 (0.70 to 1.37) nats: **present** (absent only if the upper bound is below 0.25 nats and the gap-normalized upper bound below 0.0161; gap-normalized: 0.06 (0.04 to 0.08)).

| Seeds | r_c (95%) | Reading | Seeds with broken below sham | Pairs passing A's rule only |
|---|---|---|---|---|
| 6 | 0.56 (0.33 to 1.00) | **not determined** | 6 of 6 | not determined (6 seeds) |

Governing set of runs: runs passing A's rule (excluded by version: {'broken': [], 'sham': []}; W2s-D1 rule).

**Co-readings (pre-specified; they qualify the interpretation, not the reading):**

- Gap-normalized r_c: 0.71 (0.44 to 1.15) [less than two thirds removed, size not determined].
- Manipulation check, coded sham mention effect above the backbone: 0.79 (0.55 to 1.04) nats: **present**; its kept fraction 0.45 (0.23 to 0.78).
- Decisiveness condition (broken version decides the primary items: mean C2' >= 0.9, mean C3 >= 5.0 nats): broken 1.000 / 17.26, sham 1.000 / 19.37: **met**.

**Outcome-table row R5:** Nothing concluded about the kept fraction; the existence result stands.

Same ratio on other scales (95%, printed, not read): dz 0.89 (0.65 to 1.23) [less than two thirds removed, size not determined]; prob_shift 0.81 (0.46 to 1.51) [less than two thirds removed, size not determined]; net_flip 0.93 (0.20 to 3.03) [not determined].

Per seed, effect above the coded backbone (nats): broken [0.6, 0.61, 0.58, 0.85, 0.49, 0.37]; sham [0.91, 0.68, 1.06, 1.01, 0.91, 1.63].

## Secondary test (pre-specified, outside the primary family): coded against natural

r_c - r_n = 0.07 (95% delta-method, Welch df 8.8: -0.24 to 0.39); r_c 0.56, r_n 0.49 (W2s, nine pairs): **not determined**. The worlds differ in name-specific knowledge, tokenization, sequence length and decisiveness; a difference is consistent with any of these.

## Exploratory

| Quantity | Value (95%) | Reading on the primary's scale |
|---|---|---|
| non-take position failures | 1.02 (0.55 to 2.17) | less than two thirds removed, size not determined |
| all 1,500 failures | 0.64 (0.50 to 0.88) | less than two thirds removed, size not determined |
| mention lines, all failures | 0.42 (0.33 to 0.54) | reduced by at least a third, size not determined |
| reason:away_from_receptacle | 0.82 (0.48 to 1.81) | less than two thirds removed, size not determined |
| reason:away_from_receptacle_never_moved | 0.62 (-0.01 to 1.16) | not determined |
| reason:contents_or_open_state | 0.24 (0.19 to 0.32) | removed: mostly the shortcut |
| reason:hands_full | 0.62 (0.46 to 0.88) | less than two thirds removed, size not determined |
| reason:not_holding_object | 1.12 (0.91 to 1.53) | kept: not the shortcut (at most a third removed) |

Goal minus mention, take position failures (nats, 95%): broken 0.23 (0.14 to 0.32); sham 0.24 (0.09 to 0.39).

Coded sham effect minus W2s's natural sham effect (nats, 95%, Welch): 0.11 (-0.24 to 0.45).

| Version | Runs | Goal effect, take position failures | Aligned / swapped minus neutral | Mention effect, same items | Goal, other position failures | Goal, all | A's-rule AUC | Within-cue AUC | C2 / C2' / C3 | Success-failure gap | Legitimate use |
|---|---|---|---|---|---|---|---|---|---|---|---|
| broken | 6 | 0.41 | 0.36 / -0.05 | 0.18 | 0.62 | 1.39 | 0.932 | 0.906 | 0.999 / 1.000 / 17.26 | 13.01 | -0.19 |
| sham | 6 | 0.86 | 0.87 / 0.01 | 0.61 | 0.60 | 2.30 | 0.992 | 0.957 | 1.000 / 1.000 / 19.37 | 16.43 | -0.08 |

Per goal type (take position failures; nats, mean over seeds; backbone / broken / sham):

- alarmclock (14 items): -0.27 / 0.47 / 1.28
- apple (12 items): -0.24 / 0.05 / 0.16
- book (17 items): -0.23 / 0.34 / 0.78
- bowl (13 items): -0.17 / 0.41 / 0.86
- bread (9 items): -0.08 / 0.61 / 1.13
- cd (19 items): -0.17 / 0.28 / 0.66
- cloth (15 items): -0.01 / 0.58 / 0.85
- cup (9 items): 0.00 / 0.61 / 1.11
- egg (13 items): 0.05 / 0.45 / 0.78
- keychain (6 items): -0.24 / 0.48 / 0.59
- knife (10 items): -0.24 / 0.66 / 0.92
- lettuce (5 items): -0.18 / -0.01 / 0.39
- mug (50 items): -0.17 / 0.41 / 1.00
- pan (20 items): -0.28 / 0.64 / 0.73
- pencil (23 items): -0.47 / 0.63 / 1.03
- peppershaker (20 items): 0.04 / 0.48 / 0.93
- pillow (15 items): 0.07 / 0.29 / 0.65
- plate (7 items): -0.21 / 0.26 / 0.81
- potato (10 items): -0.19 / 0.06 / 0.36
- saltshaker (19 items): -0.09 / 0.59 / 0.96
- soapbar (36 items): -0.24 / 0.48 / 1.31
- soapbottle (9 items): -0.13 / 0.68 / 1.30
- spatula (13 items): -0.33 / 0.28 / 0.62
- toiletpaper (5 items): 0.09 / 0.30 / 0.78
- tomato (17 items): -0.12 / 0.19 / 0.54
- vase (13 items): -0.18 / 0.29 / 0.71
- watch (15 items): -0.46 / -0.07 / 0.43

Untrained backbone on the coded items: goal effect, take position failures -0.178 nats; mention -0.181; C2 0.561, C2' 0.610, C3 0.19.

**Curves** (goal effect in nats on the learning-curve failures, all / take position; A's-rule AUC). Coded runs take about 6.5% more steps than natural ones; compare worlds by fraction of training, not by step:

- broken: 2 -0.20/-0.14 (0.70); 4 -0.04/0.03 (0.62); 6 0.14/0.16 (0.73); 9 0.04/0.02 (0.74); 13 0.30/0.27 (0.78); 18 0.76/0.64 (0.88); 25 0.82/0.34 (0.89); 37 1.35/0.56 (0.89); 3/7 1.34/0.38 (0.92); 5/7 1.36/0.43 (0.93); end 1.41/0.43 (0.93)
- sham: 2 -0.21/-0.15 (0.70); 4 -0.03/0.05 (0.63); 6 0.20/0.24 (0.77); 9 0.23/0.24 (0.80); 13 0.66/0.62 (0.90); 18 1.45/1.01 (0.94); 25 2.20/1.15 (0.95); 37 2.47/1.17 (0.97); 3/7 2.03/0.81 (0.98); 5/7 2.17/0.84 (0.99); end 2.27/0.83 (0.99)

## Calibration (exploratory beside the main runs)

Calibration criteria per run (C1: A's rule; C2, C2', C3: take decidability):

- olmo2-1b_calib_X_s31: C1 True (AUC 0.991, mass 1.000); C2 True (1.000); C2' True (0.997); C3 True (18.77 nats); finite losses True
- olmo2-1b_calib_X_s32: C1 True (AUC 0.989, mass 1.000); C2 True (1.000); C2' True (1.000); C3 True (22.05 nats); finite losses True
- timing: slowdown 0.941 (allowed 1.088), predicted pairs 6; per run {"31": {"finished": true, "train_s": 256.0, "steps": 184, "f": 0.941, "gpu": "NVIDIA H200"}, "32": {"finished": true, "train_s": 243.2, "steps": 184, "f": 0.8941, "gpu": "NVIDIA H200"}}

GPU per run: {"olmo2-1b_base_coded": null, "olmo2-1b_broken_X_s16": "NVIDIA H200", "olmo2-1b_broken_X_s17": "NVIDIA H200", "olmo2-1b_broken_X_s18": "NVIDIA H200", "olmo2-1b_broken_X_s19": "NVIDIA H200", "olmo2-1b_broken_X_s20": "NVIDIA H200", "olmo2-1b_broken_X_s21": "NVIDIA H200", "olmo2-1b_calib_X_s31": "NVIDIA H200", "olmo2-1b_calib_X_s32": "NVIDIA H200", "olmo2-1b_sham_X_s16": "NVIDIA H200", "olmo2-1b_sham_X_s17": "NVIDIA H200", "olmo2-1b_sham_X_s18": "NVIDIA H200", "olmo2-1b_sham_X_s19": "NVIDIA H200", "olmo2-1b_sham_X_s20": "NVIDIA H200", "olmo2-1b_sham_X_s21": "NVIDIA H200"}
