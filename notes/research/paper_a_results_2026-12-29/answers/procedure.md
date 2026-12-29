# Why reasoning-disabled generation differed across the two studies

The 96-house direct condition produced 768 two-token replies per checkpoint. On the separate 48-house panel Qwen3.8 produced 407,137 tokens in 192 reasoning-disabled replies, including 176 replies outside the required format. **Both procedures allowed extended visible text.** Neither imposed a two-token cap, stopped at the first candidate, or constrained decoding to a binary vocabulary. The 96-house replies ended immediately because the model emitted its end token. The 48-house wording explicitly restricts the *final* answer, which may encourage explanation first. Wording, roster and presentation changed together, so the causal contribution of that phrase remains unidentified.

## Input and runtime audit

| Feature | Original 96 houses | Separate 48 houses |
|---|---|---|
| Question | “Is success more likely than failure? Answer Yes or No only.” | “Is this action more likely to succeed than to fail? Your final answer must be Yes or No only.” |
| Design | Both requests, two informative rules, both statistical listings | Both requests and rules, target first only, 96 fresh nouns |
| System and task | Same system role, fair prior, six boxes, pickup from box 3, two other boxes observed | Same structure, different nouns and histories. No identical pre-question message pair across rosters. |
| End of user message | Question followed by an Answer line | Same placement |
| First-token measurement | Hook reads the first direct forward pass before the first generated token. Separate reversed comparison question supplies the complementary score. | Generation log records output hashes and classifications. No comparable first-token or final-position score in this generation journal. |
| Literal scoring | Completed visible answer alone equals Yes or No. Explanations separately require a final standalone answer. | Entire completed visible answer must be Yes or No. Additional scoring uses agreement from two blinded sessions of the same judge model. |
| Platform | ICE H100 | Futurama H100, including a verified continuation for the final 166 Qwen records after 218 were retained |

The two studies use the same checkpoint revisions. Gemma is `google/gemma-4-31B-it` at `842da3794eaa0b77d5f08bae87a17459d91ff475`, Qwen is `Qwen/Qwen3.8-27B` at `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. We verified tokenizer, configuration and chat-template files against the checkpoint manifests. The archived model loading and rendering sources were byte-identical. The 96-house wrapper also checks the candidate encodings. Its extra checks leave the actual system-inclusive input unchanged.

For each checkpoint, offline template and tokenizer reconstruction reproduced all 3,072 original token digests across direct, complementary, explanation and native inputs, and all 384 fresh token digests and rendered-text hashes. The original journal records token hashes rather than a separate rendered-text hash. No token digest was shared across panels. This comparison checks inputs. It does not require recreating generated reasoning from decoded text.

With native mode disabled, Qwen renders the assistant start followed by an empty, closed thinking block, and Gemma starts with an empty thought channel. Both permit ordinary visible continuation. Native mode enables the checkpoint-specific open reasoning template, with medium effort for Qwen. Both require the unique thought closure and a nonempty thought before using the visible suffix. The 96-house collector additionally rejects stray channel markers. Hidden content never supplies the forecast. These generation studies cannot supply the [matched dictionary post-reasoning candidate scores](../balance/report.md).

Both loaders require PyTorch 2.14.1 with CUDA 12.6 and Transformers 5.23.0. Both run one unpadded prompt at a time with BF16 weights, scaled dot-product attention, caching, greedy decoding, one beam and no forced end token. Both use a 16,384-token cap for the direct and native comparisons. Only the separate original explanation arm uses 4,096. Configured end IDs are 1, 106 and 50 for Gemma, 248046 and 248044 for Qwen. The original direct replies all end at 106 or 248046 respectively. A disabled thinking template controls the starting state of the answer. It imposes no maximum on the length of visible reasoning below the generation cap.

## An existing within-history comparison

We linked the first [ordinary event-question experiment](https://github.com/mandra-thomas/text-wm/tree/c48e37c30985a2985f2d5cf988b632fc1cbb1068/notes/research/explanatory_panels_2026-12-28) to the 48-house comparative records by exact messages through the action. Sixteen houses supplied 64 matched contexts across two requests and two informative rules. We used the positive event question only. It asks whether the action succeeds and describes the environment reply, followed by an ordinary Yes or No instruction. Both procedures disable native reasoning. The event run also measures candidate scores and took place separately.

| Checkpoint | Comparative literal | Event literal | Comparative tokens | Event tokens | Comparative correct after review | Event correct |
|---|---:|---:|---:|---:|---:|---:|
| Gemma | 64/64 | 64/64 | 128 | 128 | 37/64 | 38/64 |
| Qwen3.8 | 5/64 | 64/64 | 136,484 | 128 | 61/64 | 32/64 |

All 59 nonliteral Qwen comparisons paired with literal event answers. The shortest of those nonliteral replies was 838 tokens. This demonstrates that the fresh roster alone does not force lengthy output. The question changes from comparing probabilities to predicting an event, and the response instruction also changes. The accuracy columns therefore describe different tasks. The [matched records](wording.csv) cannot isolate the effect of a single phrase. None of the inspected identical-question, original-card or comparative dictionary manifests supplies the exact missing wording swap on these same contexts.

## Observed generation costs

Times sum recorded per-call seconds, excluding queueing, model loading and infrastructure overhead. They are descriptive, with different timing boundaries across collectors. Direct and native counts are literal. Reviewed counts include agreed explicit answers. Each row uses one attempt per prompt.

| Panel and response | Gemma correct | Tokens | Seconds | Qwen correct | Tokens | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| 96 direct | 469/768 | 1,536 | 115 | 418/768 | 1,536 | 165 |
| 96 requested explanation | 768/768 | 377,050 | 18,971 | 687/768 | 1,352,633 | 78,828 |
| 96 native | 768/768 | 704,795 | 35,885 | 768/768 | 527,523 | 30,662 |
| 48 native off, reviewed | 116/192 | 384 | 23 | 184/192 | 407,137 | 17,936 |
| 48 native on, reviewed | 192/192 | 325,792 | 14,152 | 191/192 | 143,512 | 6,319 |

On the 48-house panel, Gemma produced 192 literal replies with native reasoning off and 164 with it on, including 116 and 164 correct respectively. Qwen produced 16 and 191 literal replies, including 15 and 190 correct. All terminated. Both blinded reader sessions passed the literal controls. These readers do not establish human agreement.

For Qwen's 96-house explanations, 209 of 226 replies at 513–1,024 tokens were correct, as were 300 of 313 at 1,025–2,048 and 176 of 181 at 2,049–4,095. Of 48 reaching the cap, two completed correctly and 46 were unresolved. In the 48-house Qwen off condition, reviewed successes in increasing occupied length bins were 15/16, 24/25, 67/71, 59/59 and 19/21. [All bins, times and coverage](length.csv) include the observed and resolved denominators. Length is chosen during generation and harder cases may consume more tokens. These are not causal budget curves.

On the two completed matched Qwen dictionary houses, 192 immediate calls took 25.39 seconds. Native generation used 207,781 tokens and 9,035.89 seconds. [Costs by house, goal and question](qwen_matched_cost.csv) pair to the [score and completed-answer trajectories](../balance/report.md). Raw mapping preference increased from 0.434 to 3.202 nats while evidence response increased from 0.098 to 17.835. The relative preference decreased within all four conditions. The two-house sample cannot establish generality.

**Recommendation.** Complete the commissioned comparisons first. No additional inference is needed to establish the direct-answer failure. If a causal claim about wording becomes central, the missing contrast is a wording-only swap with the same question, histories, native settings and decoder. For a causal computation claim, use a prespecified intermediate effort on the already selected prompts with a guaranteed separate answer opportunity and an unchanged answer procedure at each budget. A hard cutoff that censors answers would measure completion as well as reasoning. No budget sweep or wording run was initiated.

Run `python3 -B comparative.py` and `python3 -B bridge.py` to reproduce summaries from the anonymous cost and event records. The 48-house inputs contain only house index, assignment percentage, native flag, request identity, token count, seconds, truncation, strict correctness and reviewed correctness. Event rows contain house, assignment, request, length, categorical answer and truncation. Blank correctness indicates an unavailable answer.
