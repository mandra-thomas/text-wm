# TextCraft development inventory and precision sensitivity

Only task definitions and published pilot summaries enter this CPU calculation. No proposal was generated. The original single-batch solver and the new integer program agreed for all 147 targets outside the reserved pool. The 100 targets absent from the pilot have no plan lengths from 15 through 28. The pilot itself had 15 banners among 20 long targets and 5 groups under the rule below.

A new order requires multiple successful batches of one target. This changes the task. The first two columns after batch count restrict optimal length to 15 through 28. The remaining columns also remove recipe shapes present in either the pilot or reserved pool. A group joins remaining targets that share an anonymous recipe shape or final noun, transitively. These groups are a design sensitivity, with no guarantee of statistical independence or novelty in the model's training data.

| Batches | Targets | Shapes | Retained targets | Retained shapes | Groups |
|---|---:|---:|---:|---:|---:|
| 4 | 0 | 0 | 0 | 0 | 0 |
| 8 | 64 | 27 | 36 | 19 | 13 |
| 12 | 74 | 36 | 61 | 27 | 18 |

The precision scenarios in metrics.json reuse the standard deviation of paired interaction savings on the previously measured long single-batch tasks for Qwen3.8-27B. They vary the assumed correlation among four seeds within a group. They do not estimate a repeated-order effect or certify power. The planner timing scenario uses the historical twelve-completion pace on a maximum-length visit count with no cache sharing. New prompts, verification, startup and queue time require independent measurement. A natural-exposure campaign remains unqualified.
