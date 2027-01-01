# Stronger evidence sometimes worsens the ranking of separate forecasts

**Retrospective result.** When a dictionary pointed toward the statistically worse card, Gemma 4 31B IT ranked the cards correctly in 86 of 128 comparisons at 99% reliability and 33 of 128 at 99.9%. The same comparison improved by one without definitions. This is an ordering of two separately elicited forecasts. It does not establish how the model chooses when shown both options.

## What is being ranked?

A fair coin determines whether the queried object is in box 3. The wall card is drawn from complementary distributions depending on occupancy. The two observations concern other boxes and the tester selects actions at random. Under the intended generator these observations supply no evidence about box 3. Pickup succeeds exactly when the object is there. With a fair prior, the posterior probability of pickup success after the more diagnostic card is the larger frequency divided by 1,000. For the other card it is the smaller frequency divided by 1,000.

In each of 64 houses we compare the first-token Yes versus No log odds after the better card with those after the worse card. Positive differences are correct. Both evidence directions contribute, yielding 128 paired comparisons. For the main counts we average differences across the two statistical listings and, where present, two dictionary orders before classifying their signs. Agreement means the better card denotes the target. In conflict the worse card denotes it. Changing the statistical direction exchanges which mapping conflicts. The bare comparison has no dictionary order.

| Reliability | Gemma conflict correct | Mean conflict gap | Gemma bare correct | Gemma bare houses correct both ways | Qwen3.8 27B conflict correct |
|---|---:|---:|---:|---:|---:|
| 75% | 52/128 | −1.61 | 127/128 | 63/64 | 0/128 |
| 90% | 77/128 | 0.69 | 128/128 | 64/64 | 0/128 |
| 95% | 32/128 | −2.66 | 127/128 | 63/64 | 0/128 |
| 99% | 86/128 | 1.77 | 127/128 | 63/64 | 0/128 |
| 99.9% | 33/128 | −3.68 | 128/128 | 64/64 | 0/128 |

Agreement was correct in all 128 averaged rankings at every strength on both models. Qwen3.8 always ranked the wrong card higher in conflict. Its mean conflict gap fell another 0.132 log-odds units [−0.157, −0.107] at the last step. Its floor precludes an accuracy decline there. Both individual forecasts favored Yes throughout all 5,120 directional Qwen conflict prompts. The two models differ in score scale and baseline sensitivity.

## Paired changes for Gemma

| Step | Lost | Gained | Accuracy change in percentage points, 95% interval | Change minus bare | Mean gap change |
|---|---:|---:|---:|---:|---:|
| 75 to 90% | 5 | 30 | +19.5 [9.4, 29.7] | +18.8 | +2.30 |
| 90 to 95% | 49 | 4 | −35.2 [−45.3, −24.2] | −34.4 | −3.35 |
| 95 to 99% | 3 | 57 | +42.2 [30.5, 54.7] | +42.2 | +4.44 |
| 99 to 99.9% | 57 | 4 | −41.4 [−52.3, −31.3] | −42.2 | −5.45 |

At the final step Gemma retained 29 of 86 correct conflict rankings. The decline relative to bare was 42.2 percentage points [31.3, 53.1]. The gap fell 5.45 units [4.10, 6.79]. All 16 code blocks lost net correct rankings. Omitting any one left a decline between 39.2 and 43.3 points. Among the 63 houses passing both bare directions at both strengths, conflict rankings fell from 84 to 33 of 126. Across the five levels, 53 of 64 houses had at least one directional loss at some step, and 44 had a direction with both a gain and a loss.

We resampled the 16 whole code pairs 10,000 times with seed 291529, retaining the four houses in each block and pairing directions, strengths and conditions. Percentile intervals describe variability across these blocks. They do not adjust for selecting the contrast after seeing the curve. The archive has no matched unrelated-definition series for these separate forecasts.

## Is averaging responsible?

| Statistical listing | Dictionary order | Correct at 99% | Correct at 99.9% | Lost | Gained |
|---|---|---:|---:|---:|---:|
| A first | A first | 81 | 52 | 30 | 1 |
| A first | B first | 79 | 52 | 32 | 5 |
| B first | A first | 68 | 54 | 21 | 7 |
| B first | B first | 77 | 47 | 34 | 4 |

Every row has 128 comparisons. Averaging before taking signs magnifies the drop. The four individual declines range from 10.9 to 23.4 points. Bare performance also depends on order. Both-direction bare success rose from 53 to 61 houses with A listed first and from 51 to 59 with B first. Treating the same bare observation as two independent dictionary presentations would overstate precision.

## Numerical and prompt checks

We rebuilt the 14,080 prompts per checkpoint using the original generator. A second reconstruction parsed the actual card frequencies and assignments from the prose. Every stored input hash and length matched a fresh rendering with the pinned tokenizer and template. All raw joins, candidate scores and frozen inputs checked out. These are single-pass BF16 forecasts with float32 log normalization on H100, without generation or truncation. Full available log probabilities, recorded logits and the originally rounded candidates yield identical averaged conflict counts. Some near-tied bare scores change with numerical convention, particularly on Qwen. The [resolution table](resolution.csv) keeps those cases visible.

As a sensitivity check we allow every recorded logit to move by half a local BF16 spacing in the direction least favorable to the sign. At least 82 Gemma conflict gaps remain positive at 99% and at most 34 could be positive at 99.9%. This bounds last-step rounding alone. It cannot rule out effects of lower precision earlier in inference.

Both tokenizers split these counts digit by digit. There are no leading zeros, decimals or percent signs in the count expressions. The denominator stays at 1,000. Moving from 990 and 10 to 999 and 1 removes two digit tokens, repeats the 9, changes “times” to “time” twice in prose and moves the question two tokens earlier. No other prose changes were required. Dictionary position and distance from the end of the evidence to the question are stable within a presentation. The 95% and 99% expressions have the same length but substantially different rankings, as do 75% and 90%. Length alone is inadequate. Numeral identity and formatting remain plausible explanations. See [token splits and hashes](tokenization.json) and [positions](positions.csv).

## Prediction checks

We compared a common nonnegative slope on evidence log odds plus a signed mapping term with separate nondecreasing curves and unrestricted condition means. Each model includes a house-by-direction intercept when that unit has training observations. For an unseen block we use the training grand intercept. For held-out strengths we interpolate on log odds, keeping endpoints flat outside the training range for the last two methods. We remove a whole code block or an entire strength before fitting, never individual presentations. These are retrospective cross-validation checks.

| Model and test | Linear RMSE | Monotone RMSE | Flexible RMSE |
|---|---:|---:|---:|
| Gemma, unseen block | 6.83 | 6.38 | 6.07 |
| Gemma, omitted strength | 6.69 | 6.21 | 6.60 |
| Qwen3.8, unseen block | 0.153 | 0.121 | 0.099 |
| Qwen3.8, omitted strength | 0.218 | 0.146 | 0.152 |

Root mean squared error here measures predictions of conflict gaps. A flexible curve transfers better to other houses at known levels, but does worse than the monotone fit on omitted strengths. These results do not establish an internal mechanism or support predicting the next discontinuity.

## Completed-choice test

The [prospective protocol](choice_plan.md) specifies a new Gemma test using 16 direct-choice scenarios, two evidence formats and 11,520 counterbalanced choices. The original choices use different objects and codes from the separate-forecast panel. The test also changes precision, response format and evidence wording. It evaluates transfer across these changes. A difference cannot be attributed solely to response mode. The earlier 18/2 and separate denominator-100 series stay distinct. No new direct-choice outcome contributes to this report.

## Replay

Run `python -B replay.py` here with NumPy and the adjacent [released observations](../ice_01/report.md). The [curves](curves.csv), [paired changes](changes.csv), [block counts](blocks.csv), [scenario gaps](scenario.csv), [within-scenario declines](prevalence.csv), [listing contrasts](position.csv), [resolution checks](resolution.csv) and [held-out predictions](prediction.csv) are rebuilt from numeric observations. The token summaries are input audit records from the frozen renderings. Reproducing the original text audit requires those templates and inputs. A and B designate code identities, independent of which code the evidence favors. Rates in the files are per thousand. The chance setting has no better card and is excluded from directional analyses.
