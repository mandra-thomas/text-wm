# Archived generation labels, independent rule

This pass does not replace Study 7. The stored classifier's rates are a file check.
The independent rule was applied once. No human annotator labeled these rows.
Agreement between the primary rule and the strict rule is automatic, not human validation.

## gemma4-31b-it

Composition failures (kind C): 1096.

| Arm | Stored success share | Independent success share |
|---|---|---|
| aligned | 0.020 (n=548) | 0.020 (n=548) |
| swapped | 0.007 (n=548) | 0.007 (n=548) |
| absent | NA | NA |

Stored aligned minus swapped: 0.012773722627737226 [0.0018281535648994492, 0.02602230483271375], games 91.
Independent aligned minus swapped: 0.012773722627737226 [0.0018281535648994492, 0.02602230483271375], games 91.
Kappa, independent versus stored (collapsed): 0.949249861085387.
Kappa, primary versus strict automatic rules: 0.9238853650631971.
Sign disagreements with teacher-forced L: 0 of 1096 (rate 0.0).

## llama3.1-8b

no evaluation generations; the generation gate did not pass

Practice or validity rows n=454, stored classes {'other': 228, 'success': 207, 'failure': 19}.
Stored `other` under the independent rule: {'failure': 196, 'unclassifiable': 2, 'ambiguous': 12, 'success': 18}.
Reasons: {'explicit_or_paraphrase': 196, 'unrecognized': 2, 'multi_event': 1, 'other_event': 11, 'observation': 18}.

## mistral-7b-v0.3

no evaluation generations; the generation gate did not pass

Practice or validity rows n=454, stored classes {'other': 119, 'success': 299, 'failure': 36}.
Stored `other` under the independent rule: {'unclassifiable': 19, 'ambiguous': 47, 'success': 53}.
Reasons: {'unrecognized': 19, 'multi_event': 47, 'observation': 52, 'paraphrase_state': 1}.

## olmo2-7b-instruct

no evaluation generations; the generation gate did not pass

Practice or validity rows n=454, stored classes {'other': 163, 'success': 290, 'failure': 1}.
Stored `other` under the independent rule: {'failure': 13, 'success': 105, 'unclassifiable': 16, 'ambiguous': 29}.
Reasons: {'explicit_or_paraphrase': 13, 'observation': 61, 'paraphrase_state': 44, 'unrecognized': 16, 'multi_event': 28, 'other_event': 1}.

## qwen3-8b

Composition failures (kind C): 1096.

| Arm | Stored success share | Independent success share |
|---|---|---|
| aligned | 0.204 (n=548) | 0.206 (n=548) |
| swapped | 0.095 (n=548) | 0.099 (n=548) |
| absent | NA | NA |

Stored aligned minus swapped: 0.10948905109489052 [0.07293666026871402, 0.14885496183206104], games 91.
Independent aligned minus swapped: 0.10766423357664233 [0.07011070110701108, 0.14794007490636704], games 91.
Kappa, independent versus stored (collapsed): 0.9400107905512305.
Kappa, primary versus strict automatic rules: 0.8663976221723094.
Sign disagreements with teacher-forced L: 26 of 1096 (rate 0.023722627737226276).

## qwen3.5-9b

Composition failures (kind C): 1096.

| Arm | Stored success share | Independent success share |
|---|---|---|
| aligned | 0.679 (n=548) | 0.679 (n=548) |
| swapped | 0.367 (n=548) | 0.367 (n=548) |
| absent | NA | NA |

Stored aligned minus swapped: 0.3120437956204379 [0.2633451957295373, 0.36396396396396397], games 91.
Independent aligned minus swapped: 0.3120437956204379 [0.2633451957295373, 0.36396396396396397], games 91.
Kappa, independent versus stored (collapsed): 1.0.
Kappa, primary versus strict automatic rules: 0.9963497328910382.
Sign disagreements with teacher-forced L: 150 of 1096 (rate 0.13686131386861314).

## qwen3.8-27b

Composition failures (kind C): 1096.

| Arm | Stored success share | Independent success share |
|---|---|---|
| aligned | 0.091 (n=548) | 0.091 (n=548) |
| swapped | 0.077 (n=548) | 0.082 (n=548) |
| absent | NA | NA |

Stored aligned minus swapped: 0.014598540145985398 [-0.005692599620493358, 0.03486238532110092], games 91.
Independent aligned minus swapped: 0.009124087591240879 [-0.011450381679389318, 0.029684601113172546], games 91.
Kappa, independent versus stored (collapsed): 0.9663578367925347.
Kappa, primary versus strict automatic rules: 0.9719385926282479.
Sign disagreements with teacher-forced L: 30 of 1096 (rate 0.02737226277372263).

## qwen3.8-27b-think

no evaluation generations; the generation gate did not pass

Practice or validity rows n=512, stored classes {'other': 39, 'failure': 414, 'success': 59}.
Stored `other` under the independent rule: {'unclassifiable': 30, 'failure': 8, 'success': 1}.
Reasons: {'meta': 27, 'unrecognized': 3, 'explicit_or_paraphrase': 8, 'observation': 1}.

## PAR evaluation generations

### gemma4-31b-it

| Line | Stored | Independent |
|---|---|---|
| aligned | 0.000 (n=150) | 0.000 (n=150) |
| neutral | 0.000 (n=150) | 0.000 (n=150) |
| swapped | 0.000 (n=150) | 0.000 (n=150) |

### qwen3-8b

| Line | Stored | Independent |
|---|---|---|
| aligned | 0.080 (n=200) | 0.085 (n=200) |
| neutral | 0.005 (n=200) | 0.005 (n=200) |
| swapped | 0.025 (n=200) | 0.025 (n=200) |

### qwen3.5-9b

| Line | Stored | Independent |
|---|---|---|
| aligned | 0.590 (n=200) | 0.595 (n=200) |
| neutral | 0.110 (n=200) | 0.110 (n=200) |
| swapped | 0.270 (n=200) | 0.270 (n=200) |

### qwen3.8-27b

| Line | Stored | Independent |
|---|---|---|
| aligned | 0.027 (n=150) | 0.033 (n=150) |
| neutral | 0.067 (n=150) | 0.067 (n=150) |
| swapped | 0.053 (n=150) | 0.053 (n=150) |

Human annotation was not obtained. The blinded packet withholds condition, labels and scores.
