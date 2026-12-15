# FU-LSM: belief arms on LS items

Commit a29089957bb77fe3a754dc0a73eae99474cb2c87, predictions SHA-256 0281a02826471c228d4ca5b467fc6540f57b13e7f6cfe2c0d5721c724c7fdbf0

## llama3.1-8b

Gate: {"evaluate": true, "margin_nats": 0.1, "readout": "polarity_avg", "registration_readable": true}

- L1 residual distortion after registration (goal effect on the outcome, settled failure): not assessable (128 registered and 0 unregistered items; need 30 of each)
- L2 outcome moved beyond the model's own belief: not assessable (128 registered and 0 unregistered items; need 30 of each)
- L3 goal acting through the presupposed state: not assessable (128 registered and 0 unregistered items; need 30 of each)
- L4 goal role beyond equal words: not assessable (128 registered and 0 unregistered items; need 30 of each)

- L1_goal_outcome_registered_Hf: estimate None, 90% [None, None], 95% [None, None], Holm p 1.0
- L2_outcome_beyond_belief_registered_Hf: estimate 0.89550788671875, 90% [0.8452149322265625, 0.9467773767578125], 95% [0.8369141869140625, 0.95703129296875], Holm p 1.0
- L3_goal_through_presupposition_registered_Hf: estimate 0.26562508203125, 90% [0.2270508978515625, 0.30810554375], 95% [0.21970222802734374, 0.3154297670898437], Holm p 1.0
- L4_goal_role_beyond_card_registered_Hf: estimate 0.04199216015625001, 90% [0.020019530859375006, 0.06447754648437498], 95% [0.015624992089843763, 0.06933587910156251], Holm p 1.0

## qwen3-8b

Gate: {"evaluate": true, "margin_nats": 0.1, "readout": "polarity_avg", "registration_readable": true}

- L1 residual distortion after registration (goal effect on the outcome, settled failure): not assessable (117 registered and 11 unregistered items; need 30 of each)
- L2 outcome moved beyond the model's own belief: not assessable (117 registered and 11 unregistered items; need 30 of each)
- L3 goal acting through the presupposed state: not assessable (117 registered and 11 unregistered items; need 30 of each)
- L4 goal role beyond equal words: not assessable (117 registered and 11 unregistered items; need 30 of each)

- L1_goal_outcome_registered_Hf: estimate 0.47008545726495715, 90% [0.18154904861479515, 0.7719984852401129], 95% [0.1303733972507735, 0.8455889798283415], Holm p 1.0
- L2_outcome_beyond_belief_registered_Hf: estimate -1.658119675213675, 90% [-1.913515031196581, -1.4031517252136754], 95% [-1.9551815735042735, -1.3536190674145299], Holm p 1.0
- L3_goal_through_presupposition_registered_Hf: estimate -1.6324785811965814, 90% [-1.7596153512820512, -1.4978097228632483], 95% [-1.780982699145299, -1.4754005616452994], Holm p 1.0
- L4_goal_role_beyond_card_registered_Hf: estimate 1.5272435427350426, 90% [1.1810897134615381, 1.889423085897436], 95% [1.1039930076923075, 1.951949725961538], Holm p 1.0

