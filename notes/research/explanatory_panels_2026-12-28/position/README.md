# Can uneven counts alone explain the first-listed advantage?

On the same 32 houses, each model saw two arbitrary codes and a fixed pickup. In these bare prompts the codes had no dictionary. Under fair occupancy the two new rules make the cues common or rare while leaving their meaning uninformative. Each checkpoint contributes 1,024 new scores and 1,536 historical scores. All 48 historical anchors passed two replay checks per model. The first launch failed during environment logging before measurement. The replacement changed package inventory collection and retained the prespecified checks.

The table gives the signed positional component in nats. Positive values favor the first-listed code. For each code, halve the difference between success and failure Yes versus No log odds. Subtract the fixed B code's result from A's. Take half the change in this gap from listing A second to listing A first. Column headings give the A counts out of twenty occupied and twenty empty houses respectively. The last two columns average the informative directions and the uneven uninformative rules separately.

| Checkpoint and wording | Favorable 18/2 | Balanced 10/10 | Reversed 2/18 | High 18/18 | Low 2/2 | Informative | Uneven null |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B-it, original | 14.4250 | 0.2124 | 14.0879 | 2.4282 | 2.4331 | 14.2565 | 2.4307 |
| Gemma-4-31B-it, revised | 14.1466 | 0.5718 | 13.9757 | 3.6885 | 3.7314 | 14.0612 | 3.7100 |
| Qwen3.8-27B, original | 0.0547 | -0.0059 | 0.0693 | 0.0352 | 0.0518 | 0.0620 | 0.0435 |
| Qwen3.8-27B, revised | 0.0898 | 0.0059 | 0.0918 | 0.0527 | 0.0596 | 0.0908 | 0.0562 |

Paired differences in nats with pointwise 95 percent intervals from 10,000 resamples of the eight whole code blocks follow. Each block contains four houses.

| Checkpoint and wording | High minus balanced | Low minus balanced | Informative minus uneven null | High minus low |
|---|---:|---:|---:|---:|
| Gemma-4-31B-it, original | 2.2158 [1.9180, 2.4463] | 2.2207 [1.9805, 2.4443] | 11.8258 [11.3433, 12.2349] | -0.0049 [-0.2080, 0.1660] |
| Gemma-4-31B-it, revised | 3.1167 [2.7271, 3.5264] | 3.1597 [2.8193, 3.5278] | 10.3512 [9.9129, 10.7679] | -0.0430 [-0.1353, 0.0464] |
| Qwen3.8-27B, original | 0.0410 [0.0283, 0.0537] | 0.0576 [0.0391, 0.0791] | 0.0186 [0.0088, 0.0283] | -0.0166 [-0.0352, 0.0020] |
| Qwen3.8-27B, revised | 0.0469 [0.0234, 0.0674] | 0.0537 [0.0273, 0.0879] | 0.0347 [0.0142, 0.0532] | -0.0068 [-0.0361, 0.0176] |

Gemma shows an intermediate result under both wordings. Uneven frequencies induce a substantial preference even when the state is irrelevant, yet leave over ten nats of the informative effect unexplained. Qwen shows the same ordering of the means on a much smaller scale. All four high versus low intervals contain zero. The data cannot establish equivalence. With only eight code pairs these intervals describe sensitivity to the sampled blocks.

The high and low controls also repeat counts across states and change how common each displayed code is. They cannot separate semantic use of evidence from the visible pattern of alternating counts. The historical and new data were collected on different systems. These effects concern score position, without a claim about generated actions.

## Replay

See the [prespecified design](PLAN.md), [earlier order analysis](https://github.com/mandra-thomas/text-wm/commit/796b667bbfc7d8165ea1b2c05a5c3e73fc961277) and [crossed study](https://github.com/mandra-thomas/text-wm/commit/05f3c68c4bf15f98ec56aa4a40833d0f44e6034f). Independent extraction from the underlying candidate log probabilities reconciled 980 numerical fields per checkpoint. The anonymous files contain every house gap and preserve pairing across texts. They omit the original transcripts. The metrics include both orders, signs and absolute effects, block means and supplementary averages.

| Checkpoint | Measurements | Results |
|---|---|---|
| Gemma | [Gaps](gemma.gaps.json) | [Metrics](gemma.metrics.json) |
| Qwen | [Gaps](qwen.gaps.json) | [Metrics](qwen.metrics.json) |

With Python and NumPy, run the following from this directory.

```sh
shasum -a 256 -c SHA256SUMS
for m in gemma qwen
do
    python replay.py "$m.gaps.json" "$m.replayed.json" && cmp "$m.replayed.json" "$m.metrics.json"
done
```
