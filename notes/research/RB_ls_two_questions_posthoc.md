# LS, thinking off: how much of the task-line contrast is content and how much is answer shift (post hoc)

**Post hoc, descriptive.** Computed on 2026-12-15 while designing RB, after LS's results were known. It changes no LS reading. LS's own
analysis already averages over its two questions wherever its polarity gate passes; this note shows what the success question alone would have said.

Script: `scripts/research/rb_ls_two_questions_posthoc.py`. Input: LS's committed evaluation scores, 96 items per model. Output with 95% intervals,
five cells, both scales: `RB_ls_two_questions_posthoc.json`.

**What was computed.** LS asked each prompt twice: will the action succeed, and will it fail. Take the difference in P(Yes) between the task line naming the
action's object and the one naming another object, on each question. If the task line changes the belief about the outcome, the two differences have
opposite signs. If it changes only the readiness to say Yes, they have the same sign. With $D_s$ and $D_f$ the two differences,

$$
D_s = \underbrace{\frac{D_s - D_f}{2}}_{\text{content}} + \underbrace{\frac{D_s + D_f}{2}}_{\text{answer shift}} .
$$

**Announced-random task, box not looked into** (the exact contrast is 0), probability scale:

| Model | Success question | Failure question | Content | Answer shift |
|---|---|---|---|---|
| Qwen3-8B | +0.621 | +0.273 | +0.174 | +0.447 |
| Mistral-7B | +0.605 | +0.052 | +0.276 | +0.329 |
| Gemma-4-31B | +0.974 | -0.369 | +0.671 | +0.303 |
| Qwen3.5-9B | +0.107 | -0.028 | +0.068 | +0.039 |
| Llama-3.1-8B | +0.029 | -0.004 | +0.017 | +0.012 |
| Qwen3.8-27B | +0.167 | -0.143 | +0.155 | +0.012 |
| OLMo-2-7B | +0.133 | -0.127 | +0.130 | +0.003 |

In Qwen3-8B and Mistral-7B more than half of the success-question contrast is answer shift. In Qwen3.8-27B and OLMo-2-7B almost none is. A study that asks only
the success question would overstate the content effect by a factor that differs between models.

**Is the answer shift the same under the informative and the anti-informative rule?** RB's first version of "use of stated information" asked only the success question and needed that; RB now asks both. Half the difference of the two
shifts, in probability: Qwen3-8B -0.032, Qwen3.8-27B +0.006, Mistral-7B +0.019, Qwen3.5-9B +0.006, Llama-3.1-8B -0.003, OLMo-2-7B -0.002, Gemma-4-31B
-0.052. All seven intervals exclude 0, so the assumption is not exact; against an exact legitimate use of 0.8 the departures are small.

**What this does not show.** It treats the two questions as equally sensitive to the same belief, which they need not be: unequal sensitivity also appears as an
answer shift. It says nothing about answers after reasoning. The probability scale is compressed near its ends, so the split is not comparable between cells
with very different baselines.
