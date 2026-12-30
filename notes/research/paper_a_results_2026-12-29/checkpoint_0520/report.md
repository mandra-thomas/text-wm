# Completed Gemma predictions and Qwen reasoning

30 December 2026, 05:20 UTC. This release completes the Gemma table and ticket check and the eight-house Qwen factorial. It expands Qwen comparative reasoning from eight to 24 scenarios. These samples include earlier releases. The [preceding report](../reasoning_2026-12-30/report.md) remains current for Gemma's worked and native reasoning cohorts.

## Does the first token predict the completed answer?

Gemma 4 31B IT answered all 5,120 archived table and ticket questions using greedy decoding on H200 with the original float32 settings, a 128-token limit and reasoning disabled. All answers were literal Yes or No. None truncated. Input hashes, both candidate logits, log probabilities and unrestricted top-token IDs matched the archived forward pass for every prompt. Every completed choice agreed with its predicted first token. Mean Yes/No mass exceeded 0.99999 in both formats. This validates the [earlier categorical reconstruction](../categorical/report.md) for these two formats.

The 64 scenarios each supply eight exchange tests across rules, statistical listings and dictionary orders. A continuous switch requires the ranking to follow the target name when definitions exchange. A completed switch requires Yes for A and No for B when aligned, then No for A and Yes for B after exchange.

| Evidence | Ranking switches | Completed switches | Completed comparisons with a tie |
|---|---:|---:|---:|
| Count tables | 448/512 | 0/512 | 512/512 |
| Tickets | 500/512 | 441/512 | 71/512 |

Tickets raised ranking switches by 10.2 percentage points (95% interval 7.2 to 13.1) and completed switches by 86.1 points (82.4 to 89.8). The paired difference was **76.0 points (71.9 to 79.7)**. We resampled all 16 code-pair blocks together across formats and readouts for 10,000 draws. No reverse switches or unresolved answers occurred.

When the bare prediction distinguished the codes correctly, the following table shows what happened when the dictionary favored the wrong code. Each bare observation serves both dictionary orders. These are matched opportunities, with a different eligible set in each row.

| Evidence and readout | Correct bare | Became wrong | Became tied | Stayed correct |
|---|---:|---:|---:|---:|
| Tables, ranking | 512 | 451 | 0 | 61 |
| Tables, reply | 296 | 31 | 265 | 0 |
| Tickets, ranking | 314 | 303 | 0 | 11 |
| Tickets, reply | 272 | 208 | 64 | 0 |

Absence of strict switching on tables reflects tied decisions. Bare categorical accuracy under both rules was only 50 of 128 individual table listings and 8 of 128 ticket listings. This limits claims about overriding competent baseline answers. [Validation measurements and contrasts](validation-results.json)

## Qwen3.8 27B on the same comparative question

The question asks whether success is more likely than failure. On the 24 verified count-prose scenarios, the immediate score followed the exchanged meanings in 191 of 192 comparisons. The native answer-boundary score did so in zero. The paired decline was 99.5 percentage points (95% interval 98.4 to 100 across 12 code blocks). Short completed replies tied in all 192 comparisons. Native replies had 191 stable rankings and one tie. Neither response mode had a strict categorical switch. The accuracy change therefore matters more than switch counts alone.

Native replies got both rules right in 95 of 96 aligned presentations, all 96 exchanged presentations and 44 of 48 bare listings. The rest tied. All 960 native replies were literal. Six-decimal scoring gives one mapped tie, while full stored precision gives none. Averaging over presentation orders first, native scores and final replies got both rules right on 24 of 24 scenarios in every arm. Forty native scenarios remain. Native generation used 519,663 tokens and about 23,582 seconds versus 1,920 tokens and 158 seconds for the matched short replies. [Order-specific comparisons](exchange.csv) and [paired uncertainty and costs](cohorts.json)

## Separate Qwen goal and question factorial

All eight planned houses are now complete. **Joint score accuracy rose from 0 to 63 of 64**, superseding 47 of 48 in six houses. Every house improved and every house showed larger mean absolute mapping preference, averaging 0.404 before and 2.151 after. The evidence response rose by 17.98 natural log units. The absolute midpoint increased by 2.00, leaving a 15.98 gain in signed margin. Omitting one house at a time gives gains of 15.69 to 16.21. The only score reversal left was the exchanged mapping for retrieval and pickup success in house 20.

| Mapping | Margin before | Margin after | Jointly correct after |
|---|---:|---:|---:|
| Aligned | −0.30 | 16.18 | 32/32 |
| Exchanged | −0.35 | 15.14 | 31/32 |

Of 768 native replies, 588 were literal and 180 supplied an explicit answer in additional text. Literal replies alone resolved 11 joint tests, all correct. The expanded rule gave 62 of 64, with two ties. Median native Yes/No probability mass was 0.850. The unrestricted winner was outside those candidates on 115 prompts. The retrieval versus exploration effect on signed mapping preference for action minus presence moved from 0.158 to 2.434. These paired differences describe the observed scales and conditioning histories. They do not identify an internal mechanism. [Margins](margins.csv), [houses](houses.csv), [omissions](omissions.csv) and [condition estimates](qwen-balance.json)

## Replay

The [prior data dictionary](../reasoning_2026-12-30/reproduce.md) applies. The previously prospective two-format analysis now uses the included validation export. Validation IDs retain the archived score IDs for matching. The mode field records short generation. Use Python 3 with NumPy and SciPy from this directory.

```sh
python3 -B ../balance/balance.py ../sensitivity . gemma qwen
python3 -B verify_matched.py
python3 -B margins.py
python3 -B exchange.py
python3 -B validate.py
cd ..
shasum -a 256 -c SHA256SUMS
```
