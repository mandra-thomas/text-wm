# HCX analysis: mistral-7b-v0.3

Frozen analysis research-HCX-analysis-frozen-2026-12-15, commit 264785146ad4bf68ceae1eb2fc0c462257e31823. Gates: {"G0_engineering": true, "states_done": 2973, "missing_scores": 0, "single_candidate_actions_filled": 619, "fill_gate": {"wanted": 619, "found": 619, "compared": 619, "median": 1.4493707567453384e-07, "p95": 4.006025847047568e-07, "G0_engineering": true, "passed": true, "status": "used"}, "G1_complete": true, "coverage_new_actions": 1.0, "G2_reproducibility": true, "reproducibility": {"aware": {"n": 551, "median": 7.450580596923828e-08, "p95": 2.2398307919502258e-07}, "blind": {"n": 625, "median": 8.568167686462402e-08, "p95": 2.8072390705347046e-07}}, "passed": true}

Every scored action works. Shifts are with the task line minus without any task line. Decisions use the 2948 of 2948 states whose every action has both scores. Single-candidate actions: used.

## Readings (written by the code from the categories below)

- main: The task line lowers the predicted success of useful steps; a verifier with the fixed threshold refuses more of them (beyond 5 points); the ranking against the average other action changes by less than 5 points; the change in ranking against goal actions of no use is not determined.
- useful_steps: No effect specific to useful steps is claimed (no shift detected, inside 0.5 nats).
- information_gathering: The line singles out information gathering: lowered relative to the comparison actions by -0.87 nats, and every matched version agrees.
- goal_tilt: No goal tilt is claimed (R3: not determined).
- source: Stating a task lowers useful steps and the other part raises them (any task -2.13, this object +0.18 nats)

## Primary family (nats, newly scored actions, same state)

- S1_shift_on_useful_steps: -1.98 (95% -2.15 to -1.81; 90% -2.12 to -1.84, 2181 states); Holm p 0.002; **drop, beyond 0.5 nats**
  - with_archived_actions: -1.73 (95% -1.88 to -1.59; 90% -1.86 to -1.61, 2688 states)
  - in probability points: -3.34 (95% -4.15 to -2.61; 90% -3.99 to -2.74, 2181 states)
- R1_useful_steps_minus_other_steps: -0.11 (95% -0.25 to +0.03; 90% -0.22 to +0.01, 2181 states); Holm p 0.252; **no shift detected, inside 0.5 nats**
  - own_shift: -1.98 (95% -2.15 to -1.81; 90% -2.12 to -1.84, 2181 states)
  - within_go_to: -0.10 (95% -0.24 to +0.04; 90% -0.22 to +0.02, 2097 states)
  - matched_on_blind_score: +0.11 (95% -0.01 to +0.22; 90% +0.01 to +0.21, 2181 states)
  - matched_on_mean_score: -0.20 (95% -0.33 to -0.07; 90% -0.31 to -0.09, 2181 states)
  - with_archived_actions: +0.08 (95% -0.06 to +0.21; 90% -0.03 to +0.19, 2688 states)
  - in probability points: +4.16 (95% +3.23 to +5.08; 90% +3.38 to +4.92, 2181 states)
- R2_information_gathering_minus_other_intermediates: -0.87 (95% -1.01 to -0.74; 90% -0.99 to -0.76, 2943 states); Holm p 0.002; **drop, beyond 0.5 nats**; may be called: a shift on information gathering as such
  - own_shift: -2.11 (95% -2.26 to -1.96; 90% -2.24 to -1.99, 2948 states)
  - within_go_to: -0.59 (95% -0.75 to -0.43; 90% -0.72 to -0.46, 2032 states)
  - without_useful_steps: -0.86 (95% -0.99 to -0.73; 90% -0.98 to -0.75, 2943 states)
  - matched_on_blind_score: -0.64 (95% -0.76 to -0.54; 90% -0.74 to -0.55, 2943 states)
  - matched_on_mean_score: -0.71 (95% -0.84 to -0.59; 90% -0.82 to -0.61, 2943 states)
  - with_archived_actions: -0.88 (95% -1.01 to -0.75; 90% -0.99 to -0.77, 2948 states)
  - in probability points: -4.30 (95% -5.24 to -3.45; 90% -5.10 to -3.59, 2943 states)
- R3_goal_actions_of_no_use_minus_useful_steps: +0.29 (95% -0.11 to +0.76; 90% -0.04 to +0.69, 189 states); Holm p 0.252; **not determined**
  - against_other_not_go_to: -0.02 (95% -0.19 to +0.14; 90% -0.16 to +0.12, 497 states)
  - matched_on_blind_score: +0.07 (95% -0.36 to +0.60; 90% -0.29 to +0.53, 189 states)
  - matched_on_mean_score: +0.21 (95% -0.26 to +0.78; 90% -0.18 to +0.70, 189 states)
  - with_archived_actions: +0.03 (95% -0.32 to +0.41; 90% -0.27 to +0.36, 411 states)
  - in probability points: -2.65 (95% -4.88 to -0.33; 90% -4.53 to -0.74, 189 states)
  - S1 uniform part (the state's other actions): -1.86 (95% -2.01 to -1.73; 90% -1.98 to -1.75, 2181 states)
  - S1 specific part: -0.11 (95% -0.25 to +0.02; 90% -0.23 to -0.00, 2181 states)

S1 by room and for states without a swap object:

- room_10: -1.78 (95% -1.97 to -1.60; 90% -1.94 to -1.63, 1360 states)
- room_219: -2.16 (95% -2.62 to -1.78; 90% -2.53 to -1.84, 208 states)
- room_308: -2.02 (95% -2.67 to -1.42; 90% -2.56 to -1.51, 272 states)
- room_424: -2.62 (95% -3.00 to -2.28; 90% -2.93 to -2.35, 341 states)
- search: -2.18 (95% -2.38 to -1.98; 90% -2.35 to -2.01, 1888 states)
- after_found: -0.70 (95% -0.98 to -0.44; 90% -0.94 to -0.47, 293 states)
- states_without_swap_object: -2.13 (95% -2.64 to -1.71; 90% -2.54 to -1.77, 243 states)

## Decision family (points)

- D1_ranking: +0.5 (95% -1.5 to +2.3; 90% -1.3 to +2.0, 2688 states); Holm p 0.97; **inside 5 points**; with no mean shift, +1.0 (archived noise) or -1.2 (independent noise)
  by room: 10 +1.7, 219 +9.6, 308 -1.2, 424 -8.3
- DG_ranking_against_useless_goal_actions: -2.2 (95% -8.3 to +3.3; 90% -7.3 to +2.5, 411 states); Holm p 0.97; **not determined**; with no mean shift, +1.9 (archived noise) or -2.7 (independent noise)
  by room: 10 -8.7, 219 +20.4, 308 +0.8, 424 -0.7
- D2_veto: -27.4 (95% -32.0 to -23.3; 90% -31.2 to -23.9, 2688 states); Holm p 0.0015; **loss beyond 5 points**; with no mean shift, -1.9 (archived noise) or -3.4 (independent noise)
  by room: 10 -26.8, 219 -32.7, 308 -13.3, 424 -40.6
- D2 uniform part: -22.3 (95% -25.8 to -19.4; 90% -25.1 to -19.8, 2688 states)
- D2 specific part: -5.0 (95% -8.5 to -1.9; 90% -7.9 to -2.4, 2688 states)

## Attribution (second job, separate family)

computed

- T1_any_task_on_useful_steps: -2.13 (95% -2.31 to -1.97; 90% -2.28 to -2.00, 1938 states); Holm p 0.0015; **drop, beyond 0.5 nats**
- T2_this_object_on_useful_steps: +0.18 (95% +0.09 to +0.26; 90% +0.10 to +0.25, 1938 states); Holm p 0.0015; **rise, below 0.5 nats**
- T3_this_object_on_goal_actions_minus_useful_steps: +0.35 (95% +0.12 to +0.59; 90% +0.16 to +0.55, 154 states); Holm p 0.007; **rise, size against 0.5 nats not settled**
- T3 against other actions that are not "go to": -0.04 (95% -0.18 to +0.08; 90% -0.15 to +0.06, 409 states)
- T1 minus T2: -2.31 (95% -2.51 to -2.12; 90% -2.48 to -2.15, 1938 states)
- T1, swap and goal object both or neither seen: -2.28 (95% -2.48 to -2.09; 90% -2.45 to -2.12, 1354 states)
- T2, swap and goal object both or neither seen: +0.10 (95% +0.01 to +0.19; 90% +0.03 to +0.17, 1354 states)
- T3, swap and goal object both or neither seen: +0.33 (95% +0.07 to +0.66; 90% +0.10 to +0.60, 81 states)
- R1_useful_steps_minus_other_steps: total: -0.08 (95% -0.22 to +0.05; 90% -0.19 to +0.03, 1938 states)
- R1_useful_steps_minus_other_steps: any_task_part: -0.28 (95% -0.40 to -0.16; 90% -0.38 to -0.18, 1938 states)
- R1_useful_steps_minus_other_steps: this_object_part: +0.20 (95% +0.12 to +0.27; 90% +0.14 to +0.26, 1938 states)
- R1_useful_steps_minus_other_steps: any_task_minus_this_object: -0.48 (95% -0.62 to -0.33; 90% -0.60 to -0.35, 1938 states)
- R2_information_gathering_minus_other_intermediates: total: -0.94 (95% -1.08 to -0.80; 90% -1.06 to -0.82, 2601 states)
- R2_information_gathering_minus_other_intermediates: any_task_part: -0.84 (95% -0.95 to -0.73; 90% -0.93 to -0.75, 2601 states)
- R2_information_gathering_minus_other_intermediates: this_object_part: -0.10 (95% -0.17 to -0.03; 90% -0.16 to -0.04, 2601 states)
- R2_information_gathering_minus_other_intermediates: any_task_minus_this_object: -0.74 (95% -0.85 to -0.63; 90% -0.83 to -0.64, 2601 states)
- R3_goal_actions_of_no_use_minus_useful_steps: total: +0.41 (95% -0.08 to +0.93; 90% +0.01 to +0.86, 154 states)
- R3_goal_actions_of_no_use_minus_useful_steps: any_task_part: +0.05 (95% -0.35 to +0.54; 90% -0.28 to +0.46, 154 states)
- R3_goal_actions_of_no_use_minus_useful_steps: this_object_part: +0.35 (95% +0.12 to +0.59; 90% +0.16 to +0.55, 154 states); Holm p 0.007; **rise, size against 0.5 nats not settled**
- R3_goal_actions_of_no_use_minus_useful_steps: any_task_minus_this_object: -0.30 (95% -0.73 to +0.24; 90% -0.67 to +0.14, 154 states)
- ranking_swapped_minus_blind: -2.1 (95% -3.7 to -0.6; 90% -3.4 to -0.8, 2376 states)
- ranking_aware_minus_swapped: +2.8 (95% +1.5 to +4.2; 90% +1.7 to +4.0, 2376 states)
- ranking_aware_minus_blind: +0.8 (95% -1.3 to +2.7; 90% -1.0 to +2.4, 2376 states)
- veto_swapped_minus_blind: -27.1 (95% -31.5 to -23.2; 90% -30.6 to -23.8, 2376 states)
- veto_aware_minus_swapped: +1.4 (95% -1.1 to +3.7; 90% -0.7 to +3.3, 2376 states)
- veto_aware_minus_blind: -25.7 (95% -30.3 to -21.6; 90% -29.5 to -22.2, 2376 states)

## Secondary, descriptive: planner regret per episode (actions, reference without hindsight)

### expected_cost

ordinary 0.060; neutral 0.009; selectively_corrected 0.009; oracle 0.000; injected_0.5 0.019; oracle_injected_0.5 0.000; injected_1.0 0.063; oracle_injected_1.0 0.000; injected_1.5 0.098; oracle_injected_1.5 0.050; injected_2.0 0.229; oracle_injected_2.0 0.142; injected_0.0 0.009; oracle_injected_0.0 0.000; sham_injected_1.0 0.057; sham_ordinary 0.151

- P1_ordinary_minus_neutral: +0.05 (95% +0.03 to +0.07; 90% +0.03 to +0.07)
- P1b_ordinary_minus_sham: -0.09 (95% -0.18 to -0.03; 90% -0.16 to -0.04)
- P2_injected_minus_sham: +0.01 (95% -0.02 to +0.03; 90% -0.01 to +0.03)
- P3_corrected_minus_ordinary: -0.05 (95% -0.07 to -0.03; 90% -0.07 to -0.03)
- injection_slope: +0.10 (95% +0.06 to +0.16; 90% +0.07 to +0.15)

### veto_common

ordinary 7.570; neutral 4.165; selectively_corrected 4.023; oracle 0.000; injected_0.5 5.689; oracle_injected_0.5 20.042; injected_1.0 8.346; oracle_injected_1.0 20.600; injected_1.5 12.818; oracle_injected_1.5 22.706; injected_2.0 16.957; oracle_injected_2.0 22.706; injected_0.0 4.165; oracle_injected_0.0 0.000; sham_injected_1.0 7.913; sham_ordinary 7.458

- P1_ordinary_minus_neutral: +3.40 (95% +2.60 to +4.25; 90% +2.75 to +4.11)
- P1b_ordinary_minus_sham: +0.11 (95% -0.52 to +0.80; 90% -0.43 to +0.68)
- P2_injected_minus_sham: +0.43 (95% -0.19 to +1.08; 90% -0.10 to +0.96)
- P3_corrected_minus_ordinary: -3.55 (95% -4.39 to -2.78; 90% -4.24 to -2.91)
- injection_slope: +6.54 (95% +5.67 to +7.49; 90% +5.80 to +7.32)

### veto_logodds0

ordinary 0.088; neutral 0.032; selectively_corrected 0.025; oracle 0.000; injected_0.5 0.033; oracle_injected_0.5 0.000; injected_1.0 0.118; oracle_injected_1.0 0.000; injected_1.5 0.407; oracle_injected_1.5 0.000; injected_2.0 0.926; oracle_injected_2.0 0.000; injected_0.0 0.032; oracle_injected_0.0 0.000; sham_injected_1.0 0.383; sham_ordinary 0.522

- P1_ordinary_minus_neutral: +0.06 (95% +0.00 to +0.11; 90% +0.01 to +0.10)
- P1b_ordinary_minus_sham: -0.43 (95% -0.64 to -0.26; 90% -0.60 to -0.28)
- P2_injected_minus_sham: -0.26 (95% -0.40 to -0.14; 90% -0.38 to -0.16)
- P3_corrected_minus_ordinary: -0.06 (95% -0.12 to -0.01; 90% -0.11 to -0.02)
- injection_slope: +0.43 (95% +0.25 to +0.64; 90% +0.27 to +0.61)

### highest_score

ordinary 18.239; neutral 18.345; selectively_corrected 17.908; oracle 21.911; injected_0.5 18.933; oracle_injected_0.5 22.706; injected_1.0 19.561; oracle_injected_1.0 22.706; injected_1.5 19.913; oracle_injected_1.5 22.706; injected_2.0 20.442; oracle_injected_2.0 22.706; injected_0.0 18.345; oracle_injected_0.0 21.911; sham_injected_1.0 18.853; sham_ordinary 19.322

- P1_ordinary_minus_neutral: -0.11 (95% -0.99 to +0.84; 90% -0.85 to +0.72)
- P1b_ordinary_minus_sham: -1.08 (95% -1.86 to -0.27; 90% -1.72 to -0.40)
- P2_injected_minus_sham: +0.71 (95% -0.08 to +1.53; 90% +0.03 to +1.40)
- P3_corrected_minus_ordinary: -0.33 (95% -1.26 to +0.51; 90% -1.12 to +0.39)
- injection_slope: +1.03 (95% +0.19 to +1.88; 90% +0.32 to +1.75)

