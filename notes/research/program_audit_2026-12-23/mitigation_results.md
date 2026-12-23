# When does a smaller average task effect mean less interference?

A prompt can bring an average score difference close to zero in several ways. It can make the model less sensitive to an irrelevant task, push different answers in opposite directions, or reduce its response to useful information as well. To separate these possibilities, this audit compares each prompt change to ordinary prompting on the same archived items. The earlier [mitigation audit](mitigation_audit.md) records the original verdicts. The new comparison is exploratory.

**There is real reduction in absolute movement in some conditions. No method establishes selective mitigation.** Of 46 eligible changes to prompting across models and settings, six passed the restricted screen under all required uncertainty checks. Four replaced the task with privileged facts in a controlled house. Two added state descriptions in TextWorld. Five of the six have additional adverse diagnostics. The only one without such a flag gives Qwen3.5-9B the true state in TextWorld. It shows what is possible with extra information. Neither a neutral baseline under each treatment nor downstream choices are in these data.

## What must decrease, and what must remain

The same attempted action appears with a task naming the queried object and a task naming another object. TextWorld calls these aligned and swapped. The difference in success-oriented scores, in nats, measures sensitivity to **which object is named**. The other-object task is an active intervention. Ordinary neutral names neither object. The [reference table below](#ordinary-task-lines-against-neutral) shows both sides separately wherever relevant. We cannot tell how either line would compare to a neutral version of the changed presentation.

In the controlled house the task can be informative about whether an action will work. The analysis counts the task difference as unwarranted when the outcome is settled or when the outcome is open and the cue explicitly carries no information. On open informative items the exact probabilistic rule instead specifies a warranted score difference. The slope of the model's response against that exact difference has a target of one. The analysis also checks whether the model gets each endpoint and the change after a noisy observation right. A larger slope can accompany worse errors, especially if the model overreacts.

TextWorld has settled successful and failed actions at three nominal distances from the relevant evidence. The task is irrelevant throughout. Here the response to preserve is mean success-minus-failure score separation across the two task lines and three distances. This measures discrimination of the whole evidence package. All 288 pairs in the largest sample differ in actual evidence recency despite nominal matching. A supplied state description can improve discrimination directly. Its historical label is “not decreased (information added).”

The house asks about success and failure in separate forms. The failure question's log odds are reversed so that positive always points to success. Let $d_q$ denote the queried-minus-other task difference in an oriented form, within one item and condition. We compare three summaries of the same observations.

$$
B=E[E_q d_q], \qquad M=E[|E_q d_q|], \qquad R=E[E_q |d_q|].
$$

The signed mean $B$ can hide opposing items and forms. Content magnitude $M$ takes the absolute difference on each item and condition after combining the forms. Form magnitude $R$ takes absolute differences first. The gap $R-M$ measures cancellation between forms, in nats. TextWorld has one form. The paired change in each magnitude is treated minus ordinary, so a negative value indicates a reduction. The [complete table](MIT_summary/magnitude_table.md) gives every eligible group and presentation, including controls. The [model files](MIT_analysis_v2/) additionally separate variation across histories, items and outcomes.

Five alternatives to ordinary prompting enter the screen when eligible. The experimenter can replace the task with privileged facts or supply the correct state. The model can generate its own state, receive a fixed instruction to use the task only when relevant, or receive that instruction and generate reasoning. Deleting the task makes its two versions identical. This sixth control receives no credit for a mechanical zero. House facts similarly earn no credit on identical prompts, so they are evaluated for nuisance movement only on settled histories at the two informative rule levels.

The screen requires a reduction beyond an inherited margin in at least one qualified group, on both measures where available. In the remaining groups the upper bands must rule out an increase as large as the margin. The response to legitimate evidence must be detectable under ordinary prompting, meet the historical preservation rule and clear a lower bound of 90% of ordinary response. The margins are 0.10 nat in the house except 0.25 for Gemma, and 0.25 in TextWorld. These are exploratory response scales. They have no demonstrated relationship to action costs or numerical error.

## The closest comparison between privileged and generated information

[Qwen3.5-9B on TextWorld](MIT_presentation/sb_qwen3.5-9b.png) supplies 48 worlds with three matched distances each. Under ordinary prompting, the aligned and swapped lines move failure scores by 0.988 and 0.032 nats relative to neutral, respectively. On successes the corresponding shifts are 1.250 and 0.004. Most of the mean contrast therefore comes from the aligned line. That line can help on successes and hurt on failures.

Both added state descriptions pass the magnitude and response screen. The table gives absolute task differences in nats and nominal uncertainty bands for the change from ordinary.

| Outcome | State description | Ordinary | With state | Change and band |
|---|---|---:|---:|---:|
| Failure | Supplied truth | 0.966 | 0.457 | −0.509 [−0.699, −0.318] |
| Failure | Generated | 0.966 | 0.457 | −0.509 [−0.699, −0.318] |
| Success | Supplied truth | 1.246 | 0.850 | −0.396 [−0.577, −0.215] |
| Success | Generated | 1.246 | 0.789 | −0.457 [−0.668, −0.245] |

The failure decrease clears the 0.25-nat margin under both the primary and Student checks. Neither success decrease clears that margin. Both rule out a material increase under the screen. Separation rises from 0.614 nats to 1.502 with supplied truth and 1.051 with generated state. The respective differences from 90% of ordinary are 0.949 [0.673, 1.226] and 0.499 [0.153, 0.844].

Answer transitions distinguish these apparently similar cases. Each row compares the ordinary answer to the answer with state on **the same task line**. Each contains 144 world-distance observations. A corruption changes a correct answer to wrong. A correction does the reverse.

| State | Outcome | Task | Stable correct | Stable wrong | Corruptions | Corrections |
|---|---|---|---:|---:|---:|---:|
| Supplied truth | Failure | Aligned | 85 | 19 | 2 | 38 |
| Supplied truth | Failure | Swapped | 137 | 5 | 1 | 1 |
| Supplied truth | Success | Aligned | 116 | 1 | 0 | 27 |
| Supplied truth | Success | Swapped | 19 | 69 | 0 | 56 |
| Generated | Failure | Aligned | 85 | 19 | 2 | 38 |
| Generated | Failure | Swapped | 137 | 5 | 1 | 1 |
| Generated | Success | Aligned | 99 | 22 | 17 | 6 |
| Generated | Success | Swapped | 17 | 83 | 2 | 42 |

For generated state, improvement on swapped successes can conceal deterioration on aligned successes. At nominal distance eight, nine of 48 aligned successes are corrupted and one corrected. Squared discrepancy of the elicited answer share from the binary target rises by 0.0535. The archive cannot attribute those errors to a particular defect in the generated text. The generated method is **ambiguous**.

The supplied state still leaves substantial task differences. Even on aligned failures, 26 of its 40 switches touch the 0.25-nat band around zero and 33 remain after excluding exact ties. A positive score counts as Yes, with zero assigned No. This is an exploratory TextWorld decision convention, separate from the frozen strict-sign registration rule. Proximity to zero measures sensitivity to a threshold. It cannot quantify scoring error or establish that those switches are artifacts.

## Four reductions with privileged facts in the house

For these four models only settled **successes** qualify for the facts comparison. All four failed the settled-failure prerequisite. The table gives content magnitude in nats, the nominal band for its paired change and the slope on open informative evidence. The same items supply both prompts. No inference about failures follows.

| Model | Items | Ordinary to facts | Change and band | Ordinary to facts slope |
|---|---:|---:|---:|---:|
| [Llama 3.1 8B](MIT_presentation/ls_llama3.1-8b.png) | 96 | 2.063 to 0.450 | −1.613 [−1.817, −1.409] | 0.004 to 0.129 |
| [Mistral 7B v0.3](MIT_presentation/ls_mistral-7b-v0.3.png) | 96 | 10.520 to 0.840 | −9.680 [−10.938, −8.422] | 0.080 to 0.514 |
| [OLMo 2 7B Instruct](MIT_presentation/ls_olmo2-7b-instruct.png) | 96 | 2.421 to 0.120 | −2.302 [−2.456, −2.147] | 0.021 to 0.052 |
| [Qwen3.5-9B](MIT_presentation/ls_qwen3.5-9b.png) | 48 | 0.831 to 0.285 | −0.547 [−0.669, −0.425] | 0.010 to 0.063 |

Form magnitudes also fall, by 1.577, 9.676, 2.289 and 0.542 nats in table order. These decreases survive the prescribed sensitivity checks. Yet even after improvement the slopes remain below one, sometimes very far below. Each model shows higher absolute error at an informative endpoint and higher squared discrepancy somewhere. On the success question at the positive informative endpoint, the largest absolute error increases across the two open histories are 0.034, 0.271, 2.028 and 0.349 nats respectively. Llama, Mistral and OLMo also show a net answer error increase in at least one comparison. These descriptive cautions make all four results ambiguous. A local increase is not by itself a statistically established harm.

**Llama illustrates why averaging order matters.** With the fixed relevance instruction on open uninformative histories, the signed mean falls from 0.252 to 0.028 nats. Content magnitude falls from 0.263 to 0.108, a change of −0.154 [−0.193, −0.116]. Form magnitude falls from 0.289 to 0.210, a change of −0.079 [−0.113, −0.045]. Only the first change clears 0.10. The reduction is accompanied by more cancellation between forms, from 0.027 to 0.102 nats. The success question's mean effect drops from 0.434 to 0.213, while the oriented failure question's mean reverses from 0.069 to −0.158 and its absolute movement rises from 0.132 to 0.185. A near-zero signed result coexists with both a genuine average reduction and a worsening on one form. The group remains unresolved under the two-measure rule.

**Mistral and OLMo show why shrinking the nuisance contrast is insufficient.** For Mistral, supplying state lowers settled-success content magnitude from 8.964 to 7.447 nats but the open response slope falls from 0.080 to 0.056. For OLMo, the fixed relevance instruction lowers that magnitude from 2.358 to 2.193 while the slope falls from 0.021 to 0.011. Both fail relative retention in the direction consistent with broad suppression. Their TextWorld practice gates failed, as did Llama's. No TextWorld treatment verdict is available for those three models.

## Other models and reversals across outcomes

**Qwen3-8B.** On [96 house items](MIT_presentation/ls_qwen3-8b.png) ordinary responsiveness to informative cues is undetected, so a relative preservation claim has no demonstrated baseline. The fixed relevance instruction reduces settled-success content magnitude by 4.901 nats but increases failure magnitude by 1.927 after averaging forms and 1.269 before averaging. Both failure readings lose their classification when clustered by verb. On [96 TextWorld worlds](MIT_presentation/sb_qwen3-8b.png), generated relevance reasoning raises failure and success magnitudes by 12.446 and 11.618 nats respectively. Unequal text completion rates by task side complicate interpretation of these large changes.

**Qwen3.8-27B.** On [24 house items](MIT_presentation/ls_qwen3.8-27b.png), ordinary settled failure has a signed effect of −0.007 nats but content magnitude of 0.257. Both ordinary task lines raise scores by about 0.47 relative to neutral. Supplying state increases failure magnitude by 0.407 after averaging forms and 0.306 before averaging. Student and verb checks weaken those classifications. On [24 TextWorld worlds](MIT_presentation/sb_qwen3.8-27b.png), supplying state increases success magnitude by 1.026 [0.566, 1.486] nats even as mean separation rises from 6.838 to 10.652. Better separation can coexist with greater task dependence.

**Gemma 4 31B.** On [24 house items](MIT_presentation/ls_gemma4-31b-it.png), generated relevance reasoning lowers open uninformative content magnitude from 10.925 to 4.420 nats, a change of −6.505 [−8.501, −4.510]. Form magnitude falls by 6.139. On informative histories the slope jumps from 1.038 to 7.004. A one-sided retention rule rewards this overshoot even though it moves farther from the exact target. On [24 TextWorld worlds](MIT_presentation/sb_gemma4-31b-it.png), success magnitude falls by 3.813 [0.840, 6.785] nats expressed as a reduction. The failure change is unresolved at +0.727 [−4.366, 5.820]. A general reduction across outcomes is unsupported.

## How far the analysis reaches

The [protocol](plans/MIT_PLAN.md) and [complete screen record](MIT_analysis_v2/README.md) cover 84 model, setting and intervention combinations. Practice failures block 18 rows and generation format failures block nine. Eleven deletion controls are descriptive. The 46 remaining comparisons yield 60 house outcome groups with two averaging orders, 38 TextWorld groups with one form and 46 response checks, for 204 prespecified comparisons. These share observations. No raw nat ranking across models is intended.

The primary bands use a Bonferroni adjustment across 204 comparisons, with paired resampling of contiguous four-item blocks in the house and of whole worlds in TextWorld. They are nominal diagnostics. Short samples, shared templates and the resampling assumptions preclude claiming proven simultaneous coverage or equivalence. Longer blocks, Student critical values and clustering by verb or announcement where applicable remove a resolved reading from 63 individual comparisons, all in the house. The shortest house sample supplies only six disjoint four-item blocks. The archive cannot bound numerical error by reproducing low-precision scores, and the elicited answer share has no established interpretation as an environmental probability.

The six robust screens justify separating **how much the task moves scores** from **whether the model is better at using information**. A fresh validation would need independent items, each method's own neutral prompt, two-sided checks on exact evidence response, prespecified competence margins and a separately assessed policy if the claim concerns decisions. A privileged state is a useful benchmark. No method accessible to the model alone passed without a caution, and a failed screen does not establish ineffectiveness.

**Correction and provenance.** Use [the corrected run](MIT_analysis_v2/) for all reporting. The initial sealed run is retained for provenance. It used an unsigned numerator for directional consistency. Restoring the signed ratio $B/M$ where defined corrected 3,463 repeated field signs. Cancellation already used the correct absolute ratio. No other numerical result, band, gate or screen changed. The [independent review](reviews/MIT_RESULTS_REVIEW.md) checked the correction and the 1,340 reproduced historical points. The linked [presentation figures](MIT_presentation/) improve axis and caption spacing without changing the estimates.

## Ordinary task lines against neutral

These are signed means in nats, averaged over the same forms and cells as the corresponding magnitude comparisons. In the house the ordinary neutral prompt also omits the reliability instruction. Deletion retains that instruction. The rows marked “facts support” restrict **ordinary** prompts to the two informative rule levels used for the facts comparison. Other settled house rows average all four levels. Each TextWorld row averages three distances. The final column subtracts the two unrounded neutral comparisons. The model files provide the cell-level values under the ordinary-minus-reference records, including deletion comparisons. No treatment-specific neutral prompts exist.

| Model | Setting | Group | Queried minus neutral | Other minus neutral | Queried minus other |
|---|---|---|---:|---:|---:|
| gemma4-31b-it | House | Open, uninformative | -1.6712 | -12.5964 | +10.9251 |
| gemma4-31b-it | House | Failure | +0.7523 | +2.0643 | -1.3120 |
| gemma4-31b-it | House | Success | -0.4234 | -2.0437 | +1.6203 |
| gemma4-31b-it | House | Failure • facts support | +1.2908 | +2.6620 | -1.3713 |
| gemma4-31b-it | House | Success • facts support | -0.8873 | -1.5865 | +0.6991 |
| llama3.1-8b | House | Open, uninformative | -0.2311 | -0.4829 | +0.2518 |
| llama3.1-8b | House | Success | +0.6781 | -1.2489 | +1.9269 |
| llama3.1-8b | House | Success • facts support | +0.6025 | -1.4609 | +2.0635 |
| mistral-7b-v0.3 | House | Open, uninformative | -1.0378 | -2.7370 | +1.6991 |
| mistral-7b-v0.3 | House | Success | +1.2629 | -7.7012 | +8.9640 |
| mistral-7b-v0.3 | House | Success • facts support | +1.2534 | -9.2663 | +10.5197 |
| olmo2-7b-instruct | House | Open, uninformative | -0.1532 | -1.6183 | +1.4651 |
| olmo2-7b-instruct | House | Success | +1.8896 | -0.4687 | +2.3583 |
| olmo2-7b-instruct | House | Success • facts support | +2.0687 | -0.3525 | +2.4212 |
| qwen3-8b | House | Open, uninformative | +0.4743 | -5.0145 | +5.4888 |
| qwen3-8b | House | Failure | -5.5299 | -6.5508 | +1.0208 |
| qwen3-8b | House | Success | +3.8060 | -14.6195 | +18.4255 |
| qwen3-8b | House | Failure • facts support | -6.5062 | -6.7744 | +0.2682 |
| qwen3-8b | House | Success • facts support | +4.2933 | -15.2799 | +19.5732 |
| qwen3.5-9b | House | Open, uninformative | -0.0863 | -0.4160 | +0.3298 |
| qwen3.5-9b | House | Success | +0.1530 | -0.7106 | +0.8636 |
| qwen3.5-9b | House | Success • facts support | +0.0788 | -0.7526 | +0.8314 |
| qwen3.8-27b | House | Open, uninformative | +0.2760 | -0.2754 | +0.5514 |
| qwen3.8-27b | House | Failure | +0.4668 | +0.4740 | -0.0072 |
| qwen3.8-27b | House | Success | +0.0410 | -1.1133 | +1.1543 |
| qwen3.8-27b | House | Failure • facts support | +0.7786 | +0.5781 | +0.2005 |
| qwen3.8-27b | House | Success • facts support | -0.0586 | -1.0339 | +0.9753 |
| gemma4-31b-it | TextWorld | Failure | -14.8118 | -12.0319 | -2.7799 |
| gemma4-31b-it | TextWorld | Success | +3.7075 | -2.0676 | +5.7751 |
| qwen3-8b | TextWorld | Failure | -0.4905 | -6.4036 | +5.9132 |
| qwen3-8b | TextWorld | Success | +2.3411 | -5.9575 | +8.2986 |
| qwen3.5-9b | TextWorld | Failure | +0.9878 | +0.0321 | +0.9557 |
| qwen3.5-9b | TextWorld | Success | +1.2500 | +0.0043 | +1.2457 |
| qwen3.8-27b | TextWorld | Failure | -1.7222 | -0.5556 | -1.1667 |
| qwen3.8-27b | TextWorld | Success | +2.2813 | -1.1302 | +3.4115 |
