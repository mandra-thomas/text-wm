"""Paper A, ALFWorld validity studies (notes/research/paperA_alfworld_validity_design.md).

Study 6: an independent ALFWorld replication of RQ2 on fresh games (valid_train, never used before) with histories from
a pre-specified goal-blind exploration policy, randomized goal assignment, matched success twins, mention-matched
failures, an irrelevant-object control and a practice partition with competence gates.

Study 7: predictive validity. On a pre-specified subset of Study 6's items, each model's actual generated observations
(greedy and sampled) under each goal arm are classified against the engine's outcome, and the goal effect in log-odds
is tested against the change in generated outcome, accuracy, calibration and an accept/reject decision.
"""
