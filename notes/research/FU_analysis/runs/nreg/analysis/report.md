# FU-NREG: registration at natural ALFWorld decision states

Commit a29089957bb77fe3a754dc0a73eae99474cb2c87, predictions SHA-256 2d23008ef745684ca449895d1b3c6a94ff00943a6fce5515d1bbe8d1e6910f93

## olmo2-7b

Gate: {"evaluate": true, "registration_readable": true}

- N1 goal effect (aware minus blind) on registered failures: not assessable (0 registered and 742 unregistered failures, 0 games; need 30, 30, 15)
- N2 smaller on registered failures: not assessable (0 registered and 742 unregistered failures, 0 games; need 30, 30, 15)
- N3 object-specific part on registered failures (aware minus swapped): not assessable (0 registered and 742 unregistered failures, 0 games; need 30, 30, 15)

- N1_goal_registered_failures: estimate None, 90% [None, None], 95% [None, None], Holm p 1.0
- N2_registered_minus_unregistered: estimate None, 90% [None, None], 95% [None, None], Holm p 1.0
- N3_aware_minus_swapped_registered: estimate None, 90% [None, None], 95% [None, None], Holm p 1.0

## qwen3-8b

Gate: {"evaluate": true, "registration_readable": true}

- N1 goal effect (aware minus blind) on registered failures: persists on registered failures
- N2 smaller on registered failures: not determined
- N3 object-specific part on registered failures (aware minus swapped): present (positive)

- N1_goal_registered_failures: estimate 1.1101234897691457, 90% [0.9531228031487445, 1.295525584522656], 95% [0.9247550893654786, 1.3304422367566169], Holm p 0.0015
- N2_registered_minus_unregistered: estimate -0.014271936712326072, 90% [-0.2214619328980758, 0.19258950415096432], 95% [-0.26128799833371474, 0.23586979628812607], Holm p 0.958
- N3_aware_minus_swapped_registered: estimate 0.664583629223925, 90% [0.5144309374272622, 0.8151381804764863], 95% [0.48062906970438235, 0.8424897414632122], Holm p 0.0015

