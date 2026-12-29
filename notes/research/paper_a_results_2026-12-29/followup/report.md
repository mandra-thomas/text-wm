# Native search and numerical checks

**29 December 2026.** Both external reasoning runs finished. Both checkpoints produced 110 literal replies from 110 prompts with no truncations or unavailable answer scores. These prompts span several external tasks. The matched two-site search subset comprises ten branch trials from five scenes.

| First-visit hit rate with the instruction | Gemma 4 31B | Qwen3.8 27B |
|---|---:|---:|
| Immediate paired score | 50% | 50% |
| First visible paired score after reasoning | 50% | 30% |
| Generated answer after reasoning | 30% | 30% |

On these ten trials, always avoiding the destination reached 50%. The instruction-blind paired score reached 20% in both modes for both models. A tied decision splits weight between sites. The paired scores use complementary questions. Generated decisions use only the positive questions. Neither model shows a first-visit improvement with reasoning on this subset. For Qwen the change in paired score performance is minus 20 percentage points, with a 95% scene bootstrap interval from minus 60 points to zero. Only five scenes contribute, so this cannot establish a general decline. The [larger immediate pilot](../external/REPORT.md) includes additional cases.

The [Gemma](gemma-external.json.gz) and [Qwen](qwen-external.json.gz) records include paired immediate and reasoning estimates, 34 event summaries per mode, ten search trials, grouped contrasts and candidate probabilities. Each candidate pair gives immediate results first. Answer text is limited to literal Yes or No. The measurements concern first visits, separate from eventual recovery.

## Numerical sensitivity

The tests compare unpadded H200 BF16 computation and IEEE FP32 computation with math attention using the same stored weights. Kernel choice also changes. We subtract raw candidate logits, combine complementary questions and difference the two observed codes. We average gaps over the relevant orders before taking strict signs. Balanced rules are outside the informative sign counts.

| Panel | Model | Informative averaged gaps | Strict reversals | Ties resolved |
|---|---|---:|---:|---:|
| Four houses, five goals, both questions | Gemma | 160 | 1 | 0 |
| Four houses, five goals, both questions | Qwen | 160 | 4 | 1 |
| Eight additional houses, exploration and retrieval | Gemma | 128 | 0 | 0 |
| Sixteen replication houses, exchanged definitions | Gemma | 64 | 1 | 0 |
| Eight additional houses, exploration and retrieval | Qwen | 128 | 0 | 0 |
| Sixteen replication houses, exchanged definitions | Qwen | 64 | 0 | 0 |

Before averaging orders, Gemma had two strict reversals in each additional panel, out of 512 individual gaps in the eight houses and 128 in the replication. Qwen had one resolved tie and no strict reversals in each additional panel. The four-house panel combines the earlier exploration and retrieval controls with identification, avoidance and retrieval of the other object. Its results differ from the earlier two-goal check because the additional goals contribute all changes. These small sensitivity panels cannot establish general numerical invariance.

## Separate ordinary-instruction result

The [Qwen answer-boundary study](https://github.com/mandra-thomas/text-wm/blob/9dc9764e31ae5064672c58a08d838d9200ee79d2/notes/research/explanatory_panels_2026-12-28/qwen_B/README.md) used sixteen houses. Under reversed evidence the score at the first visible answer position ranked zero houses correctly without reasoning and all sixteen correctly with reasoning. Only 151 of 192 reasoning replies across rules met the literal format. This result cannot establish recovery on dictionary exchange.

## Reproduction

Run `python3 replay.py` in this directory to rebuild [metrics.json](metrics.json) from the compressed measurements. Files labeled `idle28` contain the earlier two goals. Files labeled `addendum28` supply the other three, and `hp29` contains the two additional numerical panels. The script compares strict reversals separately from transitions to or from a tie. Candidate log probabilities and Yes/No mass accompany each scored input.
