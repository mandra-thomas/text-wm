# Gemma matched reasoning evaluation

Each mode answered the same 192 prompt contexts using a common 16,384-token ceiling. Unresolved outcomes remain in the accuracy bounds. Primary rows pool the named and coded cues within each of sixteen families.

| Readout | Immediate correct / valid / total | Reasoning correct / valid / total | Paired accuracy change bounds | Outer 95% family interval |
|---|---|---|---|---|
| strict | 63 / 107 / 128 | 95 / 95 / 128 | [0.0859375, 0.5078125] | [-0.0078125, 0.5859375] |
| semantic | 84 / 128 / 128 | 124 / 124 / 128 | [0.3125, 0.34375] | [0.2578125, 0.3984375] |

See metrics for each arm and rule, all-four-correct bounds, complete-case accuracy, tokens and truncations. Semantic eligibility is checkpoint specific.
