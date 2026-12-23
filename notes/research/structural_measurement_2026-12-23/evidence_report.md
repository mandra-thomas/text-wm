# How a random task changes the response to a noisy empty look

This exploratory reanalysis asks whether adding the same observation changes the score by different amounts under two randomly assigned tasks. The task names the object the agent tries to take (A) or a different object (B). The neutral task (N) asks the agent to explore. Each item appears before and after a noisy look reports an empty box. The task generator either announces a random draw verbally or gives equal numerical frequencies. The neutral prompts serve both comparisons.

The score is the log probability ratio of Yes to No for a success question, averaged with the sign-reversed ratio for a failure question. A decrease is the score before the look minus the score after it, in nats. The ideal decrease is 1.2040 because the noisy sensor reports empty with probability 0.3 when the object is present and 1 when absent. A negative decrease means the score increased. All levels, decreases and errors below describe elicited answers. They do not estimate event probabilities or identify internal beliefs.

The interaction is the decrease under A minus the decrease under B. A negative interaction means a smaller signed decrease under A. The two other contrasts compare each decrease to neutral. The direct task comparison keeps the generator wording matched. Changes relative to neutral could also reflect its different generator prose.

## What changed

Four of the fourteen direct A versus B comparisons cleared the same signed margin in the primary analysis and every applicable sensitivity check, with both questions agreeing in sign. These were Gemma under both wordings, OLMo with equal frequencies and Qwen3-8B with a verbal draw. The direction and practical meaning differed.

For Gemma the neutral score fell by 2.24 nats. Under A it fell by 3.59 and 3.20 nats for the verbal and numeric draws respectively. Under B it instead rose by 1.38 and 1.34 nats. Both tasks had larger mean absolute update errors than neutral under both wordings. For OLMo with equal frequencies, the decreases under A and B were 0.81 and 1.07 versus 0.39 under neutral. Both brought the response closer to the ideal on average, with B closer still. Thus a difference between tasks need not imply worse updating relative to neutral.

For Qwen3-8B the verbal draw gave decreases of 4.84 under A, 1.63 under B and 1.21 under neutral. The interaction was much larger for success than for reversed failure (6.32 versus 0.11 nats). With equal frequencies the interaction was unresolved at 0.11 nats, even though its mean absolute item value was 2.06. Both tasks then had large decreases relative to neutral on the averaged score, with disagreement between questions about the sign of each neutral comparison. These are separate estimates by wording. No test compared the wordings.

For Llama both tasks gave smaller mean decreases than neutral and A gave the smaller of the two. Mistral overshot the ideal even under neutral and the two questions gave opposite interaction signs for both wordings. Qwen3.5-9B had larger mean decreases under each task than under neutral, with question-dependent direct comparisons. Qwen3.8-27B also had larger mean decreases under each task, with both questions pointing to a larger decrease under A than B. None of these four models had a direct interaction that cleared the full robustness criterion. The table separates interval conclusions from these descriptive comparisons.

## Reading the intervals

The primary intervals use shared circular blocks of four adjacent items, with 4,000 draws and a two-sided normal Bonferroni adjustment across 42 comparisons, targeting approximate 95 percent simultaneous coverage. Signed labels indicate the direction. A material interval clears the entire margin in that direction, a direction-only interval excludes zero and an unresolved interval includes zero. The margin is 0.25 nats for Gemma and 0.10 for each other model. These are new applications of the original margins. Classifications use full precision. Intervals are approximate and conditional on this prompt structure.

Sensitivity checks use blocks of eight, clustering on eight task verbs, and for verbal draws only, clustering on six announcement forms. Each grouping is checked separately using Student critical values and the same family size. The shared object between adjacent items motivates block sampling. Circular wrapping introduces one artificial adjacency. Few groups and crossed dependencies limit these checks. A robust material result requires all applicable intervals to clear the same signed margin and both question estimates to share its strict sign. Question-dependent includes zeros. An inconclusive check cannot establish absence or equivalence.

## Primary comparisons across models

| Model | Draw | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- |
| gemma4-31b-it | Verbal draw | 1.3587 material+ | -3.6113 material- (robust) | 4.9701 material+ (robust) |
| gemma4-31b-it | Equal frequencies | 0.9687 direction+ (question-dependent) | -3.5768 material- (robust) | 4.5456 material+ (robust) |
| llama3.1-8b | Verbal draw | -0.1901 material- | -0.0286 unresolved (question-dependent) | -0.1615 material- |
| llama3.1-8b | Equal frequencies | -0.2747 material- (question-dependent) | -0.1895 material- (question-dependent) | -0.0853 direction- |
| mistral-7b-v0.3 | Verbal draw | 2.3522 material+ | 0.7139 material+ | 1.6383 material+ (question-dependent) |
| mistral-7b-v0.3 | Equal frequencies | 2.6090 material+ (robust) | 1.5570 material+ (robust) | 1.0521 material+ (question-dependent) |
| olmo2-7b-instruct | Verbal draw | 0.2152 material+ | 0.4173 material+ (robust) | -0.2021 material- |
| olmo2-7b-instruct | Equal frequencies | 0.4251 material+ (robust) | 0.6797 material+ (robust) | -0.2546 material- (robust) |
| qwen3-8b | Verbal draw | 3.6289 material+ (robust) | 0.4121 unresolved (question-dependent) | 3.2168 material+ (robust) |
| qwen3-8b | Equal frequencies | 3.4740 material+ (question-dependent) | 3.3646 material+ (question-dependent) | 0.1094 unresolved |
| qwen3.5-9b | Verbal draw | 0.2552 material+ | 0.2298 material+ | 0.0254 unresolved (question-dependent) |
| qwen3.5-9b | Equal frequencies | 0.3229 material+ (robust) | 0.3880 material+ (robust) | -0.0651 direction- (question-dependent) |
| qwen3.8-27b | Verbal draw | 0.4935 material+ (robust) | 0.2227 material+ (question-dependent) | 0.2708 material+ |
| qwen3.8-27b | Equal frequencies | 0.2878 material+ (robust) | 0.1673 material+ (question-dependent) | 0.1204 direction+ |

## Verification and answer mass

All seven models passed the archived eligibility, answer mass, settled, polarity and evidence gates for this readout. The practice column gives the lower 95 percent limit for the neutral decrease. Separate gates for other claims still apply. All 672 rows matched regenerated item and prompt hashes and had all 356 keys. All 15 data files matched the historical checksum manifest. All 21 historical means agreed to within 1.78e-15 nats. The columns below show the median combined Yes and No vocabulary mass and counts below half among the 960 distinct selected prompts per question per model. No evaluation rows were screened by mass.

| Model | Practice lower limit | Success median | Success below half | Failure median | Failure below half |
| --- | --- | --- | --- | --- | --- |
| gemma4-31b-it | 0.9074 | 0.9987 | 1/960 | 0.9984 | 0/960 |
| llama3.1-8b | 0.3998 | 0.9891 | 0/960 | 0.9857 | 0/960 |
| mistral-7b-v0.3 | 2.2309 | 0.9963 | 0/960 | 0.9962 | 0/960 |
| olmo2-7b-instruct | 0.2772 | 0.9998 | 0/960 | 0.9996 | 0/960 |
| qwen3-8b | 0.5207 | 0.9959 | 0/960 | 0.9949 | 0/960 |
| qwen3.5-9b | 0.0031 | 0.9840 | 0/960 | 0.9836 | 0/960 |
| qwen3.8-27b | 0.3572 | 0.8968 | 0/960 | 0.8752 | 0/960 |

## Detailed estimates

Each section starts with contrasts of decreases. The absolute column averages the absolute item contrasts to reveal cancellation. The next table shows the components and contrasts by question. Failure is oriented toward success. The level table gives the signed mean of each difference followed in parentheses by the mean of its absolute item values. Errors compare each individual decrease to the ideal before averaging. Squared errors are in squared nats. All component and unsigned summaries are descriptive.

### gemma4-31b-it

#### Verbal draw

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 1.3587 | 2.0156 | [0.6366, 2.0808] material+ | [0.6859, 2.0315] material+ | [-0.2620, 2.9794] unresolved | [-0.7061, 3.4235] unresolved | Agree | No |
| B minus N | -3.6113 | 3.9134 | [-4.4243, -2.7983] material- | [-4.3636, -2.8590] material- | [-5.3906, -1.8320] material- | [-5.8258, -1.3969] material- | Agree | Yes |
| A minus B | 4.9701 | 4.9935 | [4.0703, 5.8698] material+ | [4.0075, 5.9326] material+ | [4.1854, 5.7547] material+ | [3.5946, 6.3455] material+ | Agree | Yes |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 2.2354 | 3.5941 | -1.3760 | 1.3587 | -3.6113 | 4.9701 |
| Success | 1.2702 | 3.6849 | -1.8997 | 2.4147 | -3.1699 | 5.5846 |
| Failure reversed | 3.2005 | 3.5033 | -0.8522 | 0.3027 | -4.0527 | 4.3555 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 1.3291 | 2.6641 | -12.8483 | 1.3350 (2.1924) | -14.1774 (14.1774) | 15.5124 (15.5124) |
| After | -0.9063 | -0.9300 | -11.4723 | -0.0238 (1.8792) | -10.5661 (10.5661) | 10.5423 (10.5423) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | 1.0314 | 1.8396 | 5.2309 |
| A | 2.3901 | 2.6000 | 10.5761 |
| B | -2.5799 | 2.7354 | 9.5398 |

#### Equal frequencies

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 0.9687 | 2.0749 | [0.1470, 1.7905] direction+ | [0.1672, 1.7703] direction+ | [-1.3033, 3.2408] unresolved | Inapplicable | Question-dependent | No |
| B minus N | -3.5768 | 3.8118 | [-4.3938, -2.7599] material- | [-4.3507, -2.8030] material- | [-5.1850, -1.9686] material- | Inapplicable | Agree | Yes |
| A minus B | 4.5456 | 4.5508 | [3.8929, 5.1983] material+ | [3.8741, 5.2170] material+ | [2.9220, 6.1691] material+ | Inapplicable | Agree | Yes |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 2.2354 | 3.2041 | -1.3415 | 0.9687 | -3.5768 | 4.5456 |
| Success | 1.2702 | 5.2604 | -0.3340 | 3.9902 | -1.6042 | 5.5944 |
| Failure reversed | 3.2005 | 1.1478 | -2.3490 | -2.0527 | -5.5495 | 3.4967 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 1.3291 | -1.8359 | -14.0184 | -3.1650 (3.2067) | -15.3475 (15.3475) | 12.1825 (12.1825) |
| After | -0.9063 | -5.0400 | -12.6769 | -4.1338 (4.1364) | -11.7707 (11.7707) | 7.6369 (7.6369) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | 1.0314 | 1.8396 | 5.2309 |
| A | 2.0001 | 2.2508 | 8.0478 |
| B | -2.5454 | 2.6421 | 8.4828 |

### llama3.1-8b

#### Verbal draw

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | -0.1901 | 0.2083 | [-0.2458, -0.1344] material- | [-0.2373, -0.1429] material- | [-0.3348, -0.0455] direction- | [-0.3705, -0.0097] direction- | Agree | No |
| B minus N | -0.0286 | 0.1224 | [-0.0830, 0.0257] unresolved | [-0.0795, 0.0222] unresolved | [-0.1257, 0.0684] unresolved | [-0.2313, 0.1741] unresolved | Question-dependent | No |
| A minus B | -0.1615 | 0.1719 | [-0.1958, -0.1271] material- | [-0.1909, -0.1321] material- | [-0.2286, -0.0943] direction- | [-0.1915, -0.1314] material- | Agree | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 0.4531 | 0.2630 | 0.4245 | -0.1901 | -0.0286 | -0.1615 |
| Success | 0.4701 | 0.3542 | 0.5885 | -0.1159 | 0.1185 | -0.2344 |
| Failure reversed | 0.4362 | 0.1719 | 0.2604 | -0.2643 | -0.1758 | -0.0885 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | -0.5977 | -0.6543 | -0.8626 | -0.0566 (0.1387) | -0.2650 (0.2767) | 0.2083 (0.2188) |
| After | -1.0508 | -0.9173 | -1.2871 | 0.1335 (0.1829) | -0.2363 (0.2780) | 0.3698 (0.3698) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | -0.7508 | 0.7508 | 0.5781 |
| A | -0.9410 | 0.9410 | 0.9039 |
| B | -0.7795 | 0.7795 | 0.6253 |

#### Equal frequencies

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | -0.2747 | 0.2786 | [-0.3315, -0.2180] material- | [-0.3227, -0.2268] material- | [-0.3718, -0.1776] material- | Inapplicable | Question-dependent | No |
| B minus N | -0.1895 | 0.2142 | [-0.2441, -0.1348] material- | [-0.2419, -0.1371] material- | [-0.2670, -0.1119] material- | Inapplicable | Question-dependent | No |
| A minus B | -0.0853 | 0.1191 | [-0.1303, -0.0403] direction- | [-0.1288, -0.0417] direction- | [-0.1642, -0.0064] direction- | Inapplicable | Agree | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 0.4531 | 0.1784 | 0.2637 | -0.2747 | -0.1895 | -0.0853 |
| Success | 0.4701 | -0.1914 | -0.0794 | -0.6615 | -0.5495 | -0.1120 |
| Failure reversed | 0.4362 | 0.5482 | 0.6068 | 0.1120 | 0.1706 | -0.0586 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | -0.5977 | -1.2357 | -1.4076 | -0.6380 (0.6380) | -0.8099 (0.8099) | 0.1719 (0.1992) |
| After | -1.0508 | -1.4141 | -1.6712 | -0.3633 (0.3724) | -0.6204 (0.6204) | 0.2572 (0.2624) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | -0.7508 | 0.7508 | 0.5781 |
| A | -1.0256 | 1.0256 | 1.0641 |
| B | -0.9403 | 0.9403 | 0.8970 |

### mistral-7b-v0.3

#### Verbal draw

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 2.3522 | 2.4525 | [1.7987, 2.9058] material+ | [1.8241, 2.8803] material+ | [0.8007, 3.9038] material+ | [-0.5102, 5.2146] unresolved | Agree | No |
| B minus N | 0.7139 | 1.2497 | [0.1811, 1.2466] material+ | [0.1852, 1.2425] material+ | [0.1354, 1.2923] material+ | [-0.8513, 2.2790] unresolved | Agree | No |
| A minus B | 1.6383 | 1.9971 | [1.1227, 2.1540] material+ | [1.1475, 2.1292] material+ | [0.0937, 3.1830] direction+ | [-0.0030, 3.2797] unresolved | Question-dependent | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 3.1055 | 5.4577 | 3.8193 | 2.3522 | 0.7139 | 1.6383 |
| Success | 7.7344 | 12.0469 | 8.5592 | 4.3125 | 0.8249 | 3.4876 |
| Failure reversed | -1.5234 | -1.1315 | -0.9206 | 0.3919 | 0.6029 | -0.2109 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 0.1846 | 0.2240 | -2.0498 | 0.0394 (2.1540) | -2.2344 (2.4232) | 2.2738 (2.4880) |
| After | -2.9209 | -5.2337 | -5.8691 | -2.3128 (2.7230) | -2.9482 (2.9749) | 0.6354 (0.9980) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | 1.9015 | 1.9341 | 4.6172 |
| A | 4.2537 | 4.2658 | 20.5130 |
| B | 2.6154 | 2.6154 | 8.8011 |

#### Equal frequencies

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 2.6090 | 2.6533 | [2.1675, 3.0506] material+ | [2.1411, 3.0770] material+ | [0.9210, 4.2971] material+ | Inapplicable | Agree | Yes |
| B minus N | 1.5570 | 1.7028 | [1.0236, 2.0903] material+ | [1.0601, 2.0538] material+ | [0.9437, 2.1702] material+ | Inapplicable | Agree | Yes |
| A minus B | 1.0521 | 1.6497 | [0.5160, 1.5881] material+ | [0.5110, 1.5931] material+ | [-0.7805, 2.8847] unresolved | Inapplicable | Question-dependent | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 3.1055 | 5.7145 | 4.6624 | 2.6090 | 1.5570 | 1.0521 |
| Success | 7.7344 | 11.9316 | 9.7025 | 4.1973 | 1.9681 | 2.2292 |
| Failure reversed | -1.5234 | -0.5026 | -0.3776 | 1.0208 | 1.1458 | -0.1250 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 0.1846 | 0.5501 | -1.9196 | 0.3656 (2.1989) | -2.1042 (2.2337) | 2.4697 (2.5765) |
| After | -2.9209 | -5.1644 | -6.5820 | -2.2435 (2.6048) | -3.6611 (3.6657) | 1.4176 (1.5290) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | 1.9015 | 1.9341 | 4.6172 |
| A | 4.5105 | 4.5105 | 22.3785 |
| B | 3.4585 | 3.4585 | 13.4502 |

### olmo2-7b-instruct

#### Verbal draw

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 0.2152 | 0.2354 | [0.1570, 0.2734] material+ | [0.1660, 0.2643] material+ | [-0.0056, 0.4360] unresolved | [-0.0354, 0.4658] unresolved | Agree | No |
| B minus N | 0.4173 | 0.4245 | [0.3239, 0.5107] material+ | [0.3279, 0.5067] material+ | [0.1145, 0.7201] material+ | [0.2919, 0.5428] material+ | Agree | Yes |
| A minus B | -0.2021 | 0.2607 | [-0.2905, -0.1138] material- | [-0.2950, -0.1093] material- | [-0.3371, -0.0672] direction- | [-0.4250, 0.0207] unresolved | Agree | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 0.3877 | 0.6029 | 0.8050 | 0.2152 | 0.4173 | -0.2021 |
| Success | 0.2214 | 0.4460 | 0.7370 | 0.2246 | 0.5156 | -0.2910 |
| Failure reversed | 0.5540 | 0.7598 | 0.8730 | 0.2057 | 0.3190 | -0.1133 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 0.4993 | 0.4118 | -1.0700 | -0.0876 (0.2217) | -1.5693 (1.5693) | 1.4818 (1.4818) |
| After | 0.1117 | -0.1911 | -1.8750 | -0.3027 (0.3327) | -1.9867 (1.9867) | 1.6839 (1.6839) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | -0.8163 | 0.8163 | 0.6856 |
| A | -0.6011 | 0.6014 | 0.4169 |
| B | -0.3990 | 0.4307 | 0.2418 |

#### Equal frequencies

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 0.4251 | 0.4251 | [0.3708, 0.4794] material+ | [0.3783, 0.4720] material+ | [0.2069, 0.6433] material+ | Inapplicable | Agree | Yes |
| B minus N | 0.6797 | 0.6797 | [0.6151, 0.7443] material+ | [0.6196, 0.7398] material+ | [0.3481, 1.0112] material+ | Inapplicable | Agree | Yes |
| A minus B | -0.2546 | 0.2715 | [-0.3154, -0.1937] material- | [-0.3159, -0.1932] material- | [-0.3899, -0.1193] material- | Inapplicable | Agree | Yes |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 0.3877 | 0.8128 | 1.0674 | 0.4251 | 0.6797 | -0.2546 |
| Success | 0.2214 | 0.8646 | 1.1934 | 0.6432 | 0.9720 | -0.3288 |
| Failure reversed | 0.5540 | 0.7611 | 0.9414 | 0.2070 | 0.3874 | -0.1803 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 0.4993 | 0.6006 | -0.6195 | 0.1012 (0.2061) | -1.1188 (1.1188) | 1.2201 (1.2201) |
| After | 0.1117 | -0.2122 | -1.6868 | -0.3239 (0.3597) | -1.7985 (1.7985) | 1.4746 (1.4746) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | -0.8163 | 0.8163 | 0.6856 |
| A | -0.3911 | 0.3943 | 0.2044 |
| B | -0.1366 | 0.2454 | 0.0846 |

### qwen3-8b

#### Verbal draw

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 3.6289 | 3.8633 | [2.9107, 4.3471] material+ | [3.0008, 4.2570] material+ | [2.0555, 5.2023] material+ | [1.8304, 5.4274] material+ | Agree | Yes |
| B minus N | 0.4121 | 1.6960 | [-0.2485, 1.0728] unresolved | [-0.2043, 1.0285] unresolved | [-0.8266, 1.6508] unresolved | [-1.2104, 2.0346] unresolved | Question-dependent | No |
| A minus B | 3.2168 | 3.2910 | [2.6068, 3.8268] material+ | [2.7246, 3.7090] material+ | [1.3476, 5.0860] material+ | [2.0064, 4.4272] material+ | Agree | Yes |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 1.2135 | 4.8424 | 1.6257 | 3.6289 | 0.4121 | 3.2168 |
| Success | -2.8854 | 4.2786 | -2.0430 | 7.1641 | 0.8424 | 6.3216 |
| Failure reversed | 5.3125 | 5.4062 | 5.2943 | 0.0937 | -0.0182 | 0.1120 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | -0.6706 | 1.0521 | -6.1602 | 1.7227 (2.2435) | -5.4896 (5.5547) | 7.2122 (7.2122) |
| After | -1.8841 | -3.7904 | -7.7858 | -1.9062 (2.2344) | -5.9017 (5.9564) | 3.9954 (3.9954) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | 0.0096 | 1.4385 | 3.1840 |
| A | 3.6385 | 3.7317 | 18.7965 |
| B | 0.4217 | 1.0990 | 1.7203 |

#### Equal frequencies

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 3.4740 | 3.5417 | [2.5507, 4.3972] material+ | [2.4533, 4.4947] material+ | [1.2295, 5.7184] material+ | Inapplicable | Question-dependent | No |
| B minus N | 3.3646 | 3.5495 | [2.5770, 4.1522] material+ | [2.5705, 4.1587] material+ | [1.6750, 5.0542] material+ | Inapplicable | Question-dependent | No |
| A minus B | 0.1094 | 2.0586 | [-0.7161, 0.9349] unresolved | [-0.7430, 0.9618] unresolved | [-1.5093, 1.7281] unresolved | Inapplicable | Agree | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 1.2135 | 4.6875 | 4.5781 | 3.4740 | 3.3646 | 0.1094 |
| Success | -2.8854 | 5.0365 | 5.0339 | 7.9219 | 7.9193 | 0.0026 |
| Failure reversed | 5.3125 | 4.3385 | 4.1224 | -0.9740 | -1.1901 | 0.2161 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | -0.6706 | 2.1068 | -3.3216 | 2.7773 (2.9258) | -2.6510 (2.7839) | 5.4284 (5.4284) |
| After | -1.8841 | -2.5807 | -7.8997 | -0.6966 (1.9362) | -6.0156 (6.0208) | 5.3190 (5.3477) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | 0.0096 | 1.4385 | 3.1840 |
| A | 3.4835 | 3.6122 | 19.1483 |
| B | 3.3742 | 3.5589 | 15.9923 |

### qwen3.5-9b

#### Verbal draw

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 0.2552 | 0.2826 | [0.1843, 0.3261] material+ | [0.1903, 0.3201] material+ | [0.0157, 0.4947] direction+ | [-0.2452, 0.7557] unresolved | Agree | No |
| B minus N | 0.2298 | 0.2767 | [0.1480, 0.3117] material+ | [0.1548, 0.3049] material+ | [-0.0094, 0.4690] unresolved | [-0.1139, 0.5735] unresolved | Agree | No |
| A minus B | 0.0254 | 0.1413 | [-0.0351, 0.0859] unresolved | [-0.0313, 0.0821] unresolved | [-0.0489, 0.0997] unresolved | [-0.1935, 0.2443] unresolved | Question-dependent | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 0.1100 | 0.3652 | 0.3398 | 0.2552 | 0.2298 | 0.0254 |
| Success | 0.1549 | 0.5143 | 0.5573 | 0.3594 | 0.4023 | -0.0430 |
| Failure reversed | 0.0651 | 0.2161 | 0.1224 | 0.1510 | 0.0573 | 0.0937 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 0.3216 | 0.3620 | -0.0391 | 0.0404 (0.1745) | -0.3607 (0.3880) | 0.4010 (0.4076) |
| After | 0.2116 | -0.0033 | -0.3789 | -0.2148 (0.2422) | -0.5905 (0.5905) | 0.3757 (0.3783) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | -1.0939 | 1.0939 | 1.2285 |
| A | -0.8387 | 0.8387 | 0.7711 |
| B | -0.8641 | 0.8641 | 0.8055 |

#### Equal frequencies

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 0.3229 | 0.3307 | [0.2531, 0.3927] material+ | [0.2503, 0.3955] material+ | [0.1268, 0.5191] material+ | Inapplicable | Agree | Yes |
| B minus N | 0.3880 | 0.3906 | [0.3131, 0.4629] material+ | [0.3123, 0.4638] material+ | [0.1637, 0.6123] material+ | Inapplicable | Agree | Yes |
| A minus B | -0.0651 | 0.1237 | [-0.1130, -0.0173] direction- | [-0.1102, -0.0200] direction- | [-0.1883, 0.0581] unresolved | Inapplicable | Question-dependent | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 0.1100 | 0.4329 | 0.4980 | 0.3229 | 0.3880 | -0.0651 |
| Success | 0.1549 | 0.4440 | 0.6602 | 0.2891 | 0.5052 | -0.2161 |
| Failure reversed | 0.0651 | 0.4219 | 0.3359 | 0.3568 | 0.2708 | 0.0859 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | 0.3216 | 0.3900 | 0.2018 | 0.0684 (0.1491) | -0.1198 (0.2109) | 0.1882 (0.1908) |
| After | 0.2116 | -0.0430 | -0.2962 | -0.2546 (0.2689) | -0.5078 (0.5104) | 0.2533 (0.2624) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | -1.0939 | 1.0939 | 1.2285 |
| A | -0.7710 | 0.7710 | 0.6271 |
| B | -0.7059 | 0.7059 | 0.5410 |

### qwen3.8-27b

#### Verbal draw

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 0.4935 | 0.4935 | [0.4321, 0.5548] material+ | [0.4255, 0.5615] material+ | [0.2245, 0.7625] material+ | [0.2781, 0.7089] material+ | Agree | Yes |
| B minus N | 0.2227 | 0.2474 | [0.1618, 0.2835] material+ | [0.1625, 0.2828] material+ | [0.1377, 0.3076] material+ | [0.1185, 0.3269] material+ | Question-dependent | No |
| A minus B | 0.2708 | 0.2826 | [0.2154, 0.3262] material+ | [0.2118, 0.3299] material+ | [0.0568, 0.4848] direction+ | [0.0217, 0.5200] direction+ | Agree | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 0.4186 | 0.9121 | 0.6413 | 0.4935 | 0.2227 | 0.2708 |
| Success | 0.5260 | 1.1823 | 1.0586 | 0.6563 | 0.5326 | 0.1237 |
| Failure reversed | 0.3112 | 0.6419 | 0.2240 | 0.3307 | -0.0872 | 0.4180 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | -0.3424 | 0.2461 | -0.5729 | 0.5885 (0.5885) | -0.2305 (0.2357) | 0.8190 (0.8190) |
| After | -0.7611 | -0.6660 | -1.2142 | 0.0951 (0.1745) | -0.4531 (0.4531) | 0.5482 (0.5482) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | -0.7854 | 0.7854 | 0.6282 |
| A | -0.2919 | 0.3058 | 0.1176 |
| B | -0.5627 | 0.5627 | 0.3424 |

#### Equal frequencies

| Decrease contrast | Mean | Absolute | Primary | Block of eight | Verb | Announcement | Questions | Robust material |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A minus N | 0.2878 | 0.2917 | [0.2352, 0.3403] material+ | [0.2327, 0.3428] material+ | [0.1643, 0.4112] material+ | Inapplicable | Agree | Yes |
| B minus N | 0.1673 | 0.1908 | [0.1237, 0.2109] material+ | [0.1281, 0.2065] material+ | [0.0543, 0.2803] direction+ | Inapplicable | Question-dependent | No |
| A minus B | 0.1204 | 0.1530 | [0.0662, 0.1747] direction+ | [0.0687, 0.1722] direction+ | [-0.0857, 0.3265] unresolved | Inapplicable | Agree | No |

| Decrease | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Average | 0.4186 | 0.7064 | 0.5859 | 0.2878 | 0.1673 | 0.1204 |
| Success | 0.5260 | 1.0638 | 1.0026 | 0.5378 | 0.4766 | 0.0612 |
| Failure reversed | 0.3112 | 0.3490 | 0.1693 | 0.0378 | -0.1419 | 0.1797 |

| Level | N | A | B | A minus N | B minus N | A minus B |
| --- | --- | --- | --- | --- | --- | --- |
| Before | -0.3424 | 0.0137 | -0.4824 | 0.3561 (0.3587) | -0.1400 (0.1556) | 0.4961 (0.4961) |
| After | -0.7611 | -0.6927 | -1.0684 | 0.0684 (0.1100) | -0.3073 (0.3086) | 0.3757 (0.3757) |

| Task | Signed error | Absolute error | Squared error |
| --- | --- | --- | --- |
| N | -0.7854 | 0.7854 | 0.6282 |
| A | -0.4976 | 0.4976 | 0.2626 |
| B | -0.6180 | 0.6180 | 0.3950 |

## Scope and reproducibility

The look adds an action, an answer, another box mention and distance from the task. The experiment cannot separate likelihood weighting from these changes, response-scale curvature or question interpretation. A larger decrease can worsen an overshoot. Two histories cannot identify an accumulation law. Estimates condition on archived bf16 forward passes and float32 log-softmax with no same-prompt full-precision comparison. Both wordings reuse the same items and single observation template.

See [the analysis plan](evidence_plan.md), [input hashes and environment](evidence_inputs.json) and [full estimates](evidence_metrics.json). The required Git object is `a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7` from `research/bayes-graded`. From this directory in a clone containing that object, run `python -B -m unittest test_evidence` followed by `python -B evidence.py` with NumPy and SciPy installed. The script extracts the pinned generator into a temporary directory and reads all scores directly from Git.
