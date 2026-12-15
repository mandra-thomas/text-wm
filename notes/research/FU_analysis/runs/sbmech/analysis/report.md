# FU-SBM: mechanism arms on PA-SB items

Commit a29089957bb77fe3a754dc0a73eae99474cb2c87, predictions SHA-256 ac1db4ad2d00e43c90802c2e6f076d1d838ee01fea120be10d319988da91cc95

## olmo2-7b-instruct

Gate: {"evaluate": false, "readout": "success_only"}



## qwen3-8b

Gate: {"evaluate": true, "readout": "polarity_avg"}

- S1 generic success bias (yes-shift part of the goal effect): yes-shift part present (positive)
- S2 semantic priming (equal-words card over goal): differs from both nulls (above 1)
- S3 residual goal effect on registered failures: persists on registered failures
- S4 outcome effect beyond the object-naming inference (registered failures): outcome moved beyond the object-naming inference (positive)

- S1_yes_shift: estimate 1.674479166723629, 90% [1.495572920022963, 1.857851567296213], 95% [1.4570182286149904, 1.8945963486771427], Holm p 0.0025
- S2_card_vs_0: estimate 5.6270833199696915, 90% [5.1996484249400625, 6.0711848763993395], 95% [5.108040358237481, 6.164335917855541], Holm p 0.0025
- S2_card_vs_goal: estimate 1.2859375073046755, 90% [0.9725781424677789, 1.5989713436735664], 95% [0.8973893527837902, 1.654166672316888], Holm p 0.0025
- S3_goal_registered: estimate 5.523161946888245, 90% [3.9210176349988926, 7.283796022610257], 95% [3.6042929288148002, 7.657847181251753], Holm p 0.0025
- S4_outcome_beyond_inference: estimate 3.3601190164313275, 90% [2.324352988118386, 4.406949484592545], 95% [2.1248511578453417, 4.627788286922687], Holm p 0.0025

