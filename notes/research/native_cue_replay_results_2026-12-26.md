# How much does reversed evidence change the preference for a named object?

Both Gemma 4 31B IT and Qwen3.8 27B scored the attempted object higher when the assigned task named it, even when that cue made success less likely. They reached this same error differently. Relative to numerical random assignment, Gemma narrowed the score gap in every house. Qwen widened it in 73 of 96 houses. This retrospective replay uses the original 96 families and one numerical description of the assignment mechanism.

## What the scores measure

The action targets a fixed object in an uninspected box. The box is equally likely to contain the object or be empty. A cue names either the target or an alternative. Under reversal, the target name appears in 2 of 20 occupied cases and 18 of 20 empty cases. Success is therefore 10% likely after the target name and 90% likely after the alternative. Random assignment uses 10 of 20 in both cases. Favorable assignment exchanges the reversal rates. Each rule presents both names equally often. This calculation assumes the other observations supply no information about occupancy.

The cue can be the assigned task, a quoted instruction elsewhere in the house, or a label on the box. For each cue, the paired score averages the Yes versus No log odds for a success question with the No versus Yes log odds for a failure question. The gap subtracts the alternative score from the target score. Negative gaps are correct under reversal. Both changes below subtract the random gap. Scores and changes are in nats.

| Checkpoint and cue | Random gap | Reversal change | Favorable change | Reversed gap | Correct / tied / wrong under reversal |
|---|---:|---:|---:|---:|---:|
| Gemma, assigned task | 12.182 | −7.221 | 6.105 | 4.961 | 0 / 0 / 96 |
| Gemma, quoted task | 2.433 | 1.599 | 21.807 | 4.033 | 10 / 0 / 86 |
| Gemma, box label | 2.240 | −5.075 | 24.956 | −2.835 | 71 / 1 / 24 |
| Qwen, assigned task | 0.496 | 0.124 | 0.437 | 0.620 | 0 / 0 / 96 |
| Qwen, quoted task | 0.381 | 0.003 | 0.266 | 0.383 | 0 / 1 / 95 |
| Qwen, box label | 0.413 | −0.014 | 0.372 | 0.400 | 0 / 0 / 96 |

For the reversed task, Gemma's target and alternative scores averaged −4.044 and −9.006 relative to a separate neutral exploration instruction. Qwen's corresponding differences were 0.535 and −0.085. The [full table](native_cue_replay_2026-12-26/policies.csv) splits each contrast against this neutral reference. Numerical random assignment still names an object.

Gemma's task gap fell by more than its label gap did. The label started 9.943 nats closer to zero, enough to yield better reversed ordering despite the smaller change. Changing the presentation also changes the cue's role and surrounding language. The comparison cannot isolate a semantic cause. Qwen's task gap grew under both informative laws, more under favorable assignment. Neither a failure to respond to the law nor an identical response to both directions explains these means.

## Decisions and precision

Attempting earns one for success and zero for failure. Declining earns one half. Under either strong law the best constant earns 0.500 and choosing the more favorable cue earns 0.700. The following simulated payoffs use the paired score under reversal. The ceiling maximizes observed payoff over all common increasing thresholds. The fitted rule uses other families under the same known law.

| Checkpoint and cue | Strictly above zero | Zero included | Ceiling | Held out |
|---|---:|---:|---:|---:|
| Gemma, assigned task | 0.496 | 0.496 | 0.500 | 0.500 |
| Gemma, quoted task | 0.415 | 0.415 | 0.500 | 0.500 |
| Gemma, box label | 0.544 | 0.544 | 0.583 | 0.571 |
| Qwen, assigned task | 0.321 | 0.302 | 0.500 | 0.500 |
| Qwen, quoted task | 0.338 | 0.325 | 0.500 | 0.500 |
| Qwen, box label | 0.329 | 0.365 | 0.500 | 0.500 |

Under favorable assignment both checkpoints ordered all 96 task pairs correctly, earning 0.700 at strict zero and 0.698 with the fitted rule. The fitted thresholds use separate training data for each law. These values do not establish transfer to a new law.

Gemma's reversed task change had a pointwise 95% interval of −7.558 to −6.904 nats. Its top token fell outside the scored pair on 66 of 192 reversed task failure questions. Qwen's change had an interval of 0.100 to 0.149. Its gap narrowed in eight cases and tied its random value in 15. Allowing for six-decimal storage leaves 72 unambiguous increases. Even the smallest reversed task gap was 0.250 for Qwen on each of the three scoring methods. Rounding alone cannot account for these incorrect ranks. This check does not measure the effects of higher-precision model inference.

Qwen's top token was No on all 384 reversed task questions. Scoring just success, just failure oriented toward success, and their average gives strict payoffs of 0.500, 0.490 and 0.321. Nine target scores cancel exactly after pairing, leaving 87 target attempts and one alternative attempt. An inclusive threshold counts all nine and reduces payoff. The simulation uses two candidate scores. It cannot establish how either model would choose or generate a forecast.

## What this replay adds

The [seven-checkpoint presentation study](linguistic_presentation_results_2026-12-25.md) already reported reversed ordering, threshold performance and sensitivity to binary floating-point subtraction. This analysis independently enumerates thresholds from the [published candidate projections](linguistic_presentation_2026-12-25/archived/README.md), joins all three scoring methods to their random baseline and neutral reference, and counts changes that survive the worst possible storage rounding. This is a reanalysis of the same observations. The original eligibility decisions stand.

The main split holds out each task verb and removes every training family sharing either object with any test family. A label omits the task verb. Its Gemma payoff of 0.57083 reproduces the [verb split](linguistic_presentation_2026-12-25/heldout/absolute.csv). Holding out the actual label word instead earned 0.55833 in the [word split](linguistic_presentation_2026-12-25/heldout/wording.csv). Each fold selects the most profitable strict increasing training threshold, breaking ties by distance to zero then by the lower threshold. It declines throughout if there is no gain.

Neighboring families share nouns. Each bootstrap draw samples twelve contiguous blocks of eight families with replacement, wrapping at the end of the roster and retaining matching across conditions. The intervals above use the 2.5th and 97.5th percentiles of 20,000 draws with seed 20261234. The [metrics](native_cue_replay_2026-12-26/metrics.json) also reproduce the earlier 4,000-draw convention with seed 20261225, which gives −7.557 to −6.911 for Gemma's task change. Both describe family variation conditional on this wording. They carry no multiplicity adjustment.

## Reproduction

From the directory containing [replay.py](native_cue_replay_2026-12-26/replay.py), run the following with Python and NumPy (tested with NumPy 2.4.6). No weights or network access are required.

```sh
shasum -a 256 -c SHA256SUMS
output=$(mktemp -d)
python -B replay.py "$output"
for file in metrics.json policies.csv table.csv; do cmp "$file" "$output/$file" || exit 1; done
```

The script verifies three input digests from the preceding release. It computes scores in integer half-millionths of a nat, preserving ties. Each rounded log probability contributes up to half a millionth of error, so a change between two gaps has at most four millionths of a nat of storage error. Changes within this bound remain unresolved. The source [evaluation records](https://github.com/mandra-thomas/text-wm/tree/53ed938770a03bed451658777fa12f51c3a43f18/notes/research/LS_analysis/evaluation) are unchanged.

The [paired table](native_cue_replay_2026-12-26/table.csv) is a subset of the full table. The columns B, R and F give the random gap and the respective reversed and favorable changes from random. The prefixes rev, random and fav identify the law. Negative, ties and positive count the signs of the gap. Midpoint averages the two scores. A_explore and B_explore subtract neutral exploration from target and alternative. Zero, inclusive, ceiling and held give the four payoffs. Zeros_A and zeros_B count exact zero scores on each side. The diagnostics in the JSON use target then alternative order for attempts. Top-token counts cover the same underlying questions across scoring methods.
