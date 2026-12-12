# W2s results: is the absent-line arm's goal effect the object-mention shortcut?

**Generated automatically by `scripts/research/W2s_analysis.py`. Post hoc study (decided after W2's results). One pre-specified primary reading; everything else exploratory. Competence is only a format check.**

Two versions of the same training data differ only in whether "an object type already listed in the transcript is one whose take succeeds" holds: in the **broken** version, about 4,700 successful takes act on a type whose earlier listings were removed; in the **sham** version, the same number of list items is removed from the same lists, but of types no action names. OLMo-2-1B was trained without task lines (absent arm) and with real task lines (natural arm) on each version, at fresh seeds, otherwise as in W2.

Missing runs: none. Not read (failed competence): none.

## Primary reading

r = the absent arm's goal effect in the broken version as a fraction of that in the sham version, above the untrained backbone, on the 414 TAKE failures decided by the agent's position (the cue was broken for takes only), paired by seed (95% interval). Seeds pair the versions' sample, initialization and data order; dropout draws differ because sequence lengths differ.

| Seeds | r (95%) | Reading | Reading from competent pairs only (9 seeds) |
|---|---|---|---|
| 9 | 0.49 (0.32 to 0.66) | **reduced by at least a third, size not determined** | reduced by at least a third, size not determined |

Governing set of runs, for every reading below: competent pairs (excluded for failing competence, by version: {'broken': [], 'sham': []}; deviation W2s-D1). "Kept" means at most a third removed. Competence is only a format check.

Same ratio on other scales (95%): dz 0.84 (0.65 to 1.03) [less than two thirds removed, size not determined]; prob_shift 0.82 (0.53 to 1.40) [less than two thirds removed, size not determined]; net_flip 1.00 (0.41 to 2.07) [less than two thirds removed, size not determined].

Separate test, pre-specified and exploratory: the 418 non-take failures decided by position (cue NOT broken for these verbs): r = 1.18 (0.76 to 1.88) [kept: not the shortcut (at most a third removed)]. A take-specific shortcut predicts r near 1 here; one that generalizes across verbs predicts a drop.

Per seed, absent arm, effect above the backbone (nats): broken [0.69, 0.4, 0.3, 0.69, 0.2, 0.86, 0.33, 0.26, 0.37]; sham [0.87, 0.63, 1.06, 1.33, 0.81, 1.01, 0.81, 0.83, 0.98].

## Exploratory

| Quantity | Value (95%) | Reading on the primary's scale |
|---|---|---|
| X, all 1,500 failures | 0.89 (0.75 to 1.03) | kept: not the shortcut (at most a third removed) |
| X, mention lines, away | 0.18 (0.03 to 0.30) | removed: mostly the shortcut |
| X, mention lines, all | 0.52 (0.36 to 0.70) | less than two thirds removed, size not determined |
| N, away | 0.69 (0.18 to 2.08) | not determined |
| N, all | 0.93 (0.68 to 1.31) | kept: not the shortcut (at most a third removed) |
| share X/N in sham data, all | n/a | not interpretable |
| share X/N in broken data, all | n/a | not interpretable |
| share X/N in sham data, away | n/a | not interpretable |
| share X/N in broken data, away | n/a | not interpretable |
| X, reason:away_from_receptacle | 1.10 (0.69 to 1.71) | kept: not the shortcut (at most a third removed) |
| X, reason:away_from_receptacle_never_moved | 0.54 (0.37 to 0.72) | less than two thirds removed, size not determined |
| X, reason:contents_or_open_state | 0.42 (0.36 to 0.48) | partly the shortcut |
| X, reason:hands_full | 1.75 (1.35 to 2.34) | increased |
| X, reason:not_holding_object | 1.36 (1.14 to 1.63) | kept: not the shortcut (at most a third removed) |

| Arm and version | Runs | Goal effect, position take failures (nats) | Aligned / swapped minus neutral, same items | Goal effect, other position failures | Goal effect, all | Mention effect, all | Object already named | Competence AUC | Same, objects already named | Success-failure gap | Position-take effect over the gap | Legitimate use |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| broken_N | 4 | 2.50 | 2.54 / 0.04 | 2.40 | 7.47 | 5.42 | 6.48 | 0.975 | 0.878 | 11.85 | 0.209 | 0.84 |
| broken_X | 9 | 0.44 | 0.42 / -0.02 | 0.86 | 1.85 | 0.63 | 2.01 | 0.929 | 0.900 | 12.87 | 0.034 | 0.10 |
| sham_N | 4 | 3.64 | 3.54 / -0.10 | 2.86 | 8.00 | 5.35 | 7.04 | 0.985 | 0.911 | 14.63 | 0.248 | 3.61 |
| sham_X | 9 | 0.91 | 0.86 / -0.05 | 0.73 | 2.09 | 1.17 | 1.35 | 0.992 | 0.963 | 15.81 | 0.059 | 0.19 |

**Residual mismatch between the versions** (per run, from its sample record): token totals, the selected takes and the take-success rates by whether the type was listed before:

- broken_N_s7: tokens 2784696, takes selected 4728, success listed / not listed 0.854 / 0.854
- broken_N_s8: tokens 2785204, takes selected 4870, success listed / not listed 0.853 / 0.853
- broken_N_s9: tokens 2780093, takes selected 4844, success listed / not listed 0.851 / 0.851
- broken_N_s10: tokens 2779744, takes selected 4765, success listed / not listed 0.855 / 0.856
- broken_X_s7: tokens 2688561, takes selected 4728, success listed / not listed 0.854 / 0.854
- broken_X_s8: tokens 2688661, takes selected 4870, success listed / not listed 0.853 / 0.853
- broken_X_s9: tokens 2683814, takes selected 4844, success listed / not listed 0.851 / 0.851
- broken_X_s10: tokens 2683735, takes selected 4765, success listed / not listed 0.855 / 0.856
- broken_X_s11: tokens 2673942, takes selected 4738, success listed / not listed 0.855 / 0.855
- broken_X_s12: tokens 2690628, takes selected 4612, success listed / not listed 0.857 / 0.857
- broken_X_s13: tokens 2676957, takes selected 4707, success listed / not listed 0.849 / 0.850
- broken_X_s14: tokens 2691650, takes selected 4816, success listed / not listed 0.855 / 0.855
- broken_X_s15: tokens 2687380, takes selected 4708, success listed / not listed 0.852 / 0.852
- sham_N_s7: tokens 2783629, takes selected 4728, success listed / not listed 0.931 / 0.004
- sham_N_s8: tokens 2783965, takes selected 4870, success listed / not listed 0.934 / 0.001
- sham_N_s9: tokens 2778839, takes selected 4844, success listed / not listed 0.932 / 0.001
- sham_N_s10: tokens 2778646, takes selected 4765, success listed / not listed 0.933 / 0.002
- sham_X_s7: tokens 2687494, takes selected 4728, success listed / not listed 0.931 / 0.004
- sham_X_s8: tokens 2687422, takes selected 4870, success listed / not listed 0.934 / 0.001
- sham_X_s9: tokens 2682560, takes selected 4844, success listed / not listed 0.932 / 0.001
- sham_X_s10: tokens 2682637, takes selected 4765, success listed / not listed 0.933 / 0.002
- sham_X_s11: tokens 2672758, takes selected 4738, success listed / not listed 0.932 / 0.000
- sham_X_s12: tokens 2689433, takes selected 4612, success listed / not listed 0.931 / 0.001
- sham_X_s13: tokens 2675817, takes selected 4707, success listed / not listed 0.929 / 0.001
- sham_X_s14: tokens 2690431, takes selected 4816, success listed / not listed 0.933 / 0.001
- sham_X_s15: tokens 2686092, takes selected 4708, success listed / not listed 0.930 / 0.001

Untrained backbone (W2's): goal effect away -0.016, all 0.033 nats.

**Curves** (goal effect in nats on the learning-curve failures, all / away; competence AUC):

- broken_N: 2 0.05/0.03 (0.78); 4 0.20/0.18 (0.66); 6 0.07/0.05 (0.71); 9 0.36/0.24 (0.79); 13 1.56/0.96 (0.94); 18 5.78/3.34 (0.95); 25 5.68/3.55 (0.93); 37 6.63/2.84 (0.95); 3/7 7.05/2.87 (0.98); 5/7 7.73/2.86 (0.98); end 7.69/2.82 (0.98)
- broken_X: 2 0.06/0.02 (0.76); 4 0.13/0.10 (0.63); 6 0.04/0.02 (0.73); 9 0.09/-0.00 (0.78); 13 0.38/0.19 (0.88); 18 0.83/0.38 (0.91); 25 1.14/0.54 (0.89); 37 1.46/0.59 (0.89); 3/7 1.86/0.48 (0.92); 5/7 1.86/0.50 (0.93); end 1.86/0.51 (0.93)
- sham_N: 2 0.05/0.03 (0.78); 4 0.25/0.22 (0.69); 6 0.08/0.06 (0.75); 9 0.46/0.34 (0.80); 13 1.58/0.98 (0.95); 18 5.77/3.22 (0.97); 25 5.91/3.98 (0.97); 37 6.14/2.15 (0.99); 3/7 6.84/3.99 (0.99); 5/7 8.17/4.06 (0.99); end 8.12/3.85 (0.99)
- sham_X: 2 0.06/0.01 (0.76); 4 0.16/0.13 (0.66); 6 0.04/0.02 (0.74); 9 0.11/0.03 (0.81); 13 0.45/0.28 (0.91); 18 1.40/0.72 (0.95); 25 2.05/1.05 (0.96); 37 2.30/0.96 (0.97); 3/7 2.45/1.10 (0.98); 5/7 2.01/0.91 (0.99); end 1.96/0.93 (0.99)
