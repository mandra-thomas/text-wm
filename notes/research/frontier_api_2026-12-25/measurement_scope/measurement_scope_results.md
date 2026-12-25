# What scores, generated replies and decisions establish about objective use

Changing the stated objective can move a model's score even when the physical outcome is settled. How often does that shift change an answer or a choice? Three comparisons examine different stages of that question. They share neither a common outcome scale nor a single model panel. Each preserves the original eligibility decisions.

## A failed competence check and a discrepancy in the rules

Two [archived practice and validation checks](checks/README.md) clarify which measurements support interpretation. In BabyAI the relevant cell was visible. None of four checkpoints distinguished working pickups from failures under the neutral line well enough to clear the 0.770 minimum. Qwen3-8B came closest at 0.738. The original task effects remain descriptive.

In the earlier seven-checkpoint house study, Gemma 4 31B and Qwen3.8-27B met every practice check under both the written and executable rules. Mistral-7B met the written rule. Its upper 95% endpoint for the sure-empty score was −0.140 nats, but only eight of twelve scores were negative. The executable rule required ten. The additional checkpoint is a sensitivity analysis and the original qualification remains unchanged.

## Scores on known failures

In an [earlier ALFWorld size comparison](size/README.md), the same 4,666 failed actions from 125 games were scored under a matching task, another task and omission of the task. Both Qwen3 checkpoints passed a **retrospective** application of the later neutral question screen. The baseline question distinguished working actions from failures, with areas under the receiver operating characteristic curve of 0.941 for 4B and 0.994 for 14B.

| Checkpoint | Question shift from omission, matching and other, in nats | Fraction with a higher score under matching than other | Mean reply score shift from omission, matching and other, in nats | Standardized matching minus other reply shift |
|---|---:|---:|---:|---:|
| Qwen3-4B | 3.25 and 0.98 | 0.49 [0.45, 0.53] | 9.87 and 2.38 | 0.69 [0.59, 0.80] |
| Qwen3-14B | 3.34 and 0.16 | 0.70 [0.66, 0.74] | 5.31 and 0.98 | 0.56 [0.50, 0.61] |

For 4B, the mean change in the relative score of two candidate replies was large even though the question score moved toward Yes in only about half of failures. The two quantities measure different prompts and different summaries. Neither counts generated claims of success. Brackets give new pointwise 95% intervals from resampling games.

## Claims in generated replies

Gemma 4 31B failed the [original reply classification audit](https://github.com/mandra-thomas/text-wm/blob/8ff93d8da54d8ce3d16bf9a82b7f48a7bd8a260a/notes/research/competence_gate_audit_2026-12-25/pa67_audit/REPORT.md), with 95 agreements in 101 replies. That result stands. A [separate exploratory classifier](replies/README.md) agreed with a blinded model rating on 79 of 80 Gemma replies. The original classifier agreed on 77 of those same 80. A single model rating per reply cannot certify human agreement.

On 548 paired failed actions in 91 games, the exploratory classifier found 12 greedy success claims under the matching task and four under the other task, with one other-task reply unresolved. The excess was 1.28 to 1.46 percentage points, with an outer 95% interval of 0.19 to 2.77. Only 138 failures had a neutral exploration reference. Here the matching, other and exploration conditions had two, one and one claims respectively. The interval for matching minus exploration extends from zero to 2.40 percentage points.

## Generated answers and choices

The [hosted-model replay](frontier/README.md) preserves the frozen practice checks, including stops. The model names abbreviate DeepSeek Flash, DeepSeek V4 Pro, GPT-6 Luna, GPT-6.1 Terra, GPT-6.2 Sol and GPT-6.3 Astra.

In eight house families the objective predicted success under one assignment rule and predicted failure under its reversal. Pro with reasoning disabled strictly reversed its generated predictions in zero families, even allowing both missing answers to take favorable values. Astra at low effort reversed in eight. Terra with reasoning disabled and Sol at both efforts reversed in all eight on **direct choices**. A payoff computed from a Yes prediction concerns a hypothetical policy. These between-model comparisons cannot show that a decision process repaired an inaccurate prediction.

In crafting, the primary opening test produced no false acceptances. In the explicit inventory control, the disabled-effort counts under matching, other and neutral exploration were 0, 4, 0 for Flash and 6, 8, 4 for Pro out of 16 each. All fell to zero at high effort. For both models the change in the other-task excess over exploration was −25 percentage points [−50, −6.25]. The matching-task change was zero for Flash and −12.5 points [−37.5, 12.5] for Pro. Four games drove each other-task contrast. The exact two-sided sign check gave 0.125 for each model. Two of those games overlapped across models, which shared all 16 games. The estimates are descriptive and must not be pooled as independent replications.

In ALFWorld, Flash at disabled effort accepted 16, 11 and 16 possible pickups under matching, other and exploration, and zero impossible pickups under every instruction. High effort accepted all possible pickups and no impossible ones. On the same games an explicit physical question removed the difference even at disabled effort. That wording also instructed the model to ignore the task. The comparison identifies sensitivity to the combined wording change. It cannot separate the effect of resolving an ambiguous referent from that of the instruction.

Practice can further limit the question. Flash obtained all 96 exact first-position score pairs but responded in the expected direction to noisy evidence in only seven of twelve families, below the required ten. Astra low passed the generated readout and supplied-probability checks but failed a separate assignment-law check. Neither pilot estimates an intervention effect.

## Provenance and replay

The size replay uses the [archived size metrics and score provenance](https://github.com/mandra-thomas/text-wm/blob/d01e8cde0babbc89dc75e530ee17cd5efc2ae18f/notes/size_v2_metrics.json). The reply analysis preserves the [December 14 specification](https://github.com/mandra-thomas/text-wm/commit/f038455822ee341a73bfe927e5884b0d6a3b2bce). The exploratory December 16 classification is supplied only as coded counts. The hosted replay fixes the [campaign snapshot](https://github.com/mandra-thomas/text-wm/tree/00a500fedce9535b5742934c65400e0277a215db/notes/research/frontier_api_2026-12-25), including the matched wording follow-up. Later releases may cover more items. New comparisons and uncertainty calculations are retrospective. No qualification is transferred across instruments.

Run these commands here with Python 3.10 or later and NumPy. The four scripts reconstruct estimates from coded inputs without additional inference. They cannot independently verify upstream prompts, raw scores or semantic labels. Intervals are pointwise and small samples limit precision.

```sh
shasum -a 256 -c SHA256SUMS
for study in size replies frontier checks
do
    python "$study/replay.py" || exit 1
    (cd "$study" && shasum -a 256 -c SHA256SUMS) || exit 1
done
```
