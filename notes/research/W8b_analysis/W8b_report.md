# W8b report: is the task line's cost specific to the privileged-data models? (post hoc; auto-generated)

Design: `notes/research/W8b_design.md`. *Line cost* is the expected success an arm's planner loses when its models are asked with the task line instead of without it, in percentage points (positive: the line costs). Fresh episodes (seeds 3027 to 3029), 1,000 per training seed, the same for every arm of a seed.

Gate: passed. Runs on other episodes, dropped: none.

## Replication: P's line cost on fresh episodes

+5.5 (95% interval +4.8 to +6.1). W8 measured +5.6 (+3.9 to +7.2).

## Primary: P's line cost minus S's

Estimate +5.3 (95% interval +4.4 to +6.3; 90% interval +4.7 to +6.0); p = 0.002. Per seed: seed 0: +5.7 (+4.6 to +6.8); seed 1: +5.4 (+4.4 to +6.5); seed 2: +4.9 (+3.9 to +5.9).

Decomposition: P's cost minus S's with the line: +6.4 (90% interval +5.9 to +6.9).

Decomposition: P's cost minus S's without the line: +1.0 (90% interval +0.5 to +1.5).

**Reading: difference (worse).** (Margin ±2 points; S must be competent in every seed; P's line cost must replicate; attributable to P only if the gap without the line is within the margin.)

## Each arm

| Arm | Line cost (95% interval, three seeds) | Per seed | Cost against the exact planner without the line, per seed | Competent (without the line) in every seed | Cost with the line, per seed | Strict settled-failing takes with the line, per seed |
|---|---|---|---|---|---|---|
| P | +5.5 (+4.8 to +6.1) | +5.5, +5.7, +5.2 | +2.6, +2.1, +2.3 | yes | +8.1, +7.8, +7.5 | 0.02, 0.04, 0.00 |
| S | +0.1 (-0.5 to +0.7) | -0.2, +0.3, +0.3 | +2.0, +0.9, +1.1 | yes | +1.8, +1.1, +1.4 | 0.02, 0.01, 0.00 |
| PR | +0.3 (-2.2 to +2.9) | +1.4, -0.6, +0.2 | +10.0, +3.1, +2.4 | no | +11.4, +2.4, +2.5 | 0.01, 0.02, 0.01 |
| Q | +0.9 (-1.4 to +3.3) | +0.2, +0.6, +2.0 | +22.8, +12.0, +16.5 | no | +23.0, +12.6, +18.5 | 0.67, 0.55, 0.77 |
| R | +0.1 (-0.7 to +0.9) | +0.3, -0.2, +0.3 | +8.6, +5.3, +4.4 | no | +8.9, +5.1, +4.7 | 0.02, 0.04, 0.06 |

## Controls on the same episodes

seed 0: oracle (exact) planner succeeds in 43.1%, goal-free exact planner costs +0.0 against it and changes 0.0% of episodes; seed 1: oracle (exact) planner succeeds in 46.0%, goal-free exact planner costs +0.0 against it and changes 0.0% of episodes; seed 2: oracle (exact) planner succeeds in 45.2%, goal-free exact planner costs +0.0 against it and changes 0.0% of episodes.

## Lost episodes, with the task line (classification fixed in the design; first divergence only)

| Arm | Seed | Lost with the line | Oracle also fails | Line-mediated (mean expected shortfall) | Line-changed, to a third action | Not from the line | Line-mediated per 100 episodes | Line-mediated episodes won by the run without the line | Re-query agrees with the run without the line (where it reached the same history) | Counts add up |
|---|---|---|---|---|---|---|---|---|---|---|
| P | 0 | 618 | 470 | 134 (+1.9) | 5 (-5.0) | 9 (-3.3) | 13.4 | 55% | 95% of 144 | yes |
| P | 1 | 619 | 442 | 157 (+13.0) | 12 (+8.3) | 8 (-8.0) | 15.7 | 50% | 97% of 176 | yes |
| P | 2 | 604 | 448 | 142 (+10.4) | 3 (-11.7) | 11 (-5.2) | 14.2 | 46% | 96% of 153 | yes |
| S | 0 | 582 | 541 | 2 (+17.9) | 1 (+18.3) | 38 (-7.3) | 0.2 | 100% | 93% of 41 | yes |
| S | 1 | 553 | 498 | 9 (-4.4) | 23 (-4.7) | 23 (-7.7) | 0.9 | 67% | 74% of 53 | yes |
| S | 2 | 567 | 485 | 12 (-6.4) | 20 (-4.0) | 50 (-3.8) | 1.2 | 83% | 86% of 78 | yes |
| PR | 0 | 635 | 423 | 11 (-6.0) | 57 (-1.6) | 144 (+33.2) | 1.1 | 36% | 85% of 209 | yes |
| PR | 1 | 589 | 443 | 16 (-9.3) | 41 (-5.6) | 89 (-3.9) | 1.6 | 75% | 85% of 142 | yes |
| PR | 2 | 589 | 447 | 14 (-3.0) | 38 (-10.6) | 90 (-4.2) | 1.4 | 57% | 85% of 134 | yes |
| Q | 0 | 773 | 520 | 9 (+22.5) | 47 (+20.8) | 197 (+25.4) | 0.9 | 0% | 97% of 250 | yes |
| Q | 1 | 671 | 503 | 14 (+25.3) | 42 (+9.4) | 112 (+18.1) | 1.4 | 50% | 87% of 156 | yes |
| Q | 2 | 744 | 496 | 24 (+16.6) | 67 (+18.4) | 157 (+17.2) | 2.4 | 42% | 92% of 239 | yes |
| R | 0 | 637 | 449 | 6 (+9.8) | 43 (+1.8) | 139 (+19.1) | 0.6 | 50% | 96% of 185 | yes |
| R | 1 | 607 | 425 | 3 (-12.7) | 25 (+4.1) | 154 (+1.7) | 0.3 | 67% | 97% of 182 | yes |
| R | 2 | 576 | 455 | 6 (+3.6) | 27 (-5.8) | 88 (+4.1) | 0.6 | 67% | 93% of 120 | yes |

Outcome tables (lost or won with the line, by lost or won without it; keys with-without): P seed 0: {'00': 503, '01': 115, '10': 73, '11': 309}; P seed 1: {'00': 515, '01': 104, '10': 58, '11': 323}; P seed 2: {'00': 503, '01': 101, '10': 68, '11': 328}; S seed 0: {'00': 570, '01': 12, '10': 5, '11': 413}; S seed 1: {'00': 491, '01': 62, '10': 60, '11': 387}; S seed 2: {'00': 502, '01': 65, '10': 49, '11': 384}; PR seed 0: {'00': 580, '01': 55, '10': 67, '11': 298}; PR seed 1: {'00': 533, '01': 56, '10': 64, '11': 347}; PR seed 2: {'00': 543, '01': 46, '10': 46, '11': 365}; Q seed 0: {'00': 769, '01': 4, '10': 5, '11': 222}; Q seed 1: {'00': 614, '01': 57, '10': 49, '11': 280}; Q seed 2: {'00': 685, '01': 59, '10': 29, '11': 227}; R seed 0: {'00': 590, '01': 47, '10': 37, '11': 326}; R seed 1: {'00': 575, '01': 32, '10': 28, '11': 365}; R seed 2: {'00': 526, '01': 50, '10': 42, '11': 382}.

## Secondary (descriptive): P's line cost minus another arm's

| Comparator | Estimate (95% interval) | Per seed | Comparator competent in every seed |
|---|---|---|---|
| PR | +5.1 (+2.3 to +8.0) | +4.1, +6.4, +5.0 | no |
| Q | +4.6 (+1.7 to +7.4) | +5.3, +5.1, +3.2 | no |
| R | +5.3 (+3.9 to +6.7) | +5.2, +6.0, +4.8 | no |

## Runs

| Run | Status |
|---|---|
| P, 0, aligned | done |
| P, 0, neutral | done |
| S, 0, aligned | done |
| S, 0, neutral | done |
| P, 1, aligned | done |
| P, 1, neutral | done |
| S, 1, aligned | done |
| S, 1, neutral | done |
| P, 2, aligned | done |
| P, 2, neutral | done |
| S, 2, aligned | done |
| S, 2, neutral | done |
| PR, 0, aligned | done |
| PR, 0, neutral | done |
| Q, 0, aligned | done |
| Q, 0, neutral | done |
| R, 0, aligned | done |
| R, 0, neutral | done |
| PR, 1, aligned | done |
| PR, 1, neutral | done |
| Q, 1, aligned | done |
| Q, 1, neutral | done |
| R, 1, aligned | done |
| R, 1, neutral | done |
| PR, 2, aligned | done |
| PR, 2, neutral | done |
| Q, 2, aligned | done |
| Q, 2, neutral | done |
| R, 2, aligned | done |
| R, 2, neutral | done |

