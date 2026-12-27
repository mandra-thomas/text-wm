# Wall-card order averaging on Qwen/Qwen3.8-27B

A family counts as correct when its target-linked cue scores higher under favorable assignment and lower under reversed assignment. Strict ties count as incorrect. Each count is out of 32 matched houses.

| Representation | Target code first | Target code second | Averaged | Favorable after averaging | Reversed after averaging |
|---|---:|---:|---:|---:|---:|
| Original wall-card wording | 24 | 29 | 30 | 32 | 30 |
| Wall card with matched dictionary | 0 | 0 | 0 | 32 | 0 |
| Assigned pickup instruction | 0 | 0 | 0 | 32 | 0 |

After averaging, 0 families passed only with the dictionary-matched wall card, 0 only with the pickup instruction, 0 with both and 32 with neither.

The first wall card reproduces the original count prose on fresh examples. The second preserves the instruction dictionary and occupied/empty wording. The cue wording, goal and assignment description also differ from the pickup instruction. Intervals in metrics.json resample eight whole code-pair blocks.
