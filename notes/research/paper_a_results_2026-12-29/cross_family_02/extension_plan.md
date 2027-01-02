# Completing promising intermediate conditions

This is a conditional extension of the original four-house pilot. Use the same models, original explicit table, neutral heading, suffix, templates, precision and greedy 1,536-token limit. Evaluate each visible instruction separately. Never repeat the original four houses. The other twelve blocks contribute 960 new completions for each selected checkpoint and instruction. Native reasoning remains a separate two-block pilot.

Use the recoverable final answer for selection. Include all attempts. Require at least 29 of 32 bare choices correct and at least two houses with every bare choice correct. Then require either of the following.

- At least 90% correct among 128 unrelated choices, more target-following than target-avoiding exchanges, more relevant switches than unrelated switches, and lower conflict accuracy than unrelated accuracy.
- Correct at least half the originally incorrect immediate conflict choices on the exact same presentations, with at least one original error.

These are prioritization rules for further inference. Report all pilots on the original release page. Keep invalid replies separate. Retain literal scoring. Report newly observed blocks separately from the combined results because pilot performance selected the mode. Compare with matched immediate answers. Compare calculation against justification on common blocks when both are expanded. Use the same 10,000 intact-house bootstrap and paired estimators as the original pilot. No selection based on the new blocks.

The [pilot plan](plan.md) and [estimators](methods.md) specify the common protocol. The following SHA-256 digests identify the frozen additional inputs.

- Mistral Small 3.2 24B calculation `ea441efa1a184f8b800a4c2b0abd85e35c704a5fa775abbb32d98e18ab507445`
- OLMo 3.1 32B calculation `423a437a85fc5b3fe122a0168b64996019f71808f4eedc9853ce85b1ae7b3aca`
- Mistral Small 3.2 24B justification `bfbdf813737cd6141323bdbde0dabadde9ebe004db9a7ba4194301b9298ada4d`
- OLMo 3.1 32B justification `b0c12c5c63bacca274403d5381a64f5d322eca010ee76744257d67e6c9e71d48`
- Qwen3.8 27B calculation `1154d708f8899f791de329a105cf11b6339d7ff138f74e4b241b13323374dfae`
- Qwen3.8 27B justification `5bf2b4b4be6cdb8c1278e76af811a1daf99add0ba8c02db956ac3d4745070726`
