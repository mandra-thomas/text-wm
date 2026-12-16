# HCX analysis: llama3.1-8b

Frozen analysis research-HCX-analysis-frozen-2026-12-15, commit 264785146ad4bf68ceae1eb2fc0c462257e31823. Gates: {"G0_engineering": true, "states_done": 2973, "missing_scores": 0, "single_candidate_actions_filled": 619, "fill_gate": {"wanted": 619, "found": 619, "compared": 619, "median": 2.9802322387695312e-08, "p95": 1.7797574400901797e-07, "G0_engineering": true, "passed": true, "status": "used"}, "G1_complete": true, "coverage_new_actions": 1.0, "G2_reproducibility": true, "reproducibility": {"aware": {"n": 551, "median": 2.9802322387695312e-08, "p95": 1.3457611203193665e-07}, "blind": {"n": 625, "median": 3.725290298461914e-08, "p95": 1.5394762158393856e-07}}, "passed": true}

Every scored action works. Shifts are with the task line minus without any task line. Decisions use the 2948 of 2948 states whose every action has both scores. Single-candidate actions: used.

## Readings (written by the code from the categories below)

- main: The task line lowers the predicted success of useful steps; the change in acceptance at the fixed threshold is not determined; useful steps rank higher against the average other action, but not shown to be by 5 points; the change in ranking against goal actions of no use is not determined.
- useful_steps: The set holding useful steps is raised relative to the comparison actions (+0.14 nats), but the level of the blind score and the verb and a shift of the comparison actions may explain it; no claim about useful steps.
- information_gathering: The set holding information gathering is raised relative to the comparison actions (+0.38 nats), but a shift of the comparison actions may explain it; no claim about information gathering.
- goal_tilt: No goal tilt is claimed (R3: not determined).
- source: Stating a task lowers useful steps, whichever object it names (any task -0.32, this object +0.03 nats)

## Primary family (nats, newly scored actions, same state)

- S1_shift_on_useful_steps: -0.27 (95% -0.41 to -0.13; 90% -0.39 to -0.15, 2181 states); Holm p 0.003; **drop, below 0.5 nats**
  - with_archived_actions: -0.20 (95% -0.33 to -0.07; 90% -0.31 to -0.08, 2688 states)
  - in probability points: -2.15 (95% -3.39 to -0.83; 90% -3.20 to -1.08, 2181 states)
- R1_useful_steps_minus_other_steps: +0.14 (95% +0.03 to +0.27; 90% +0.04 to +0.25, 2181 states); Holm p 0.032; **rise, below 0.5 nats**; may be called: a shift on this set of actions; the level of the blind score and the verb and a shift of the comparison actions may explain it
  - own_shift: -0.27 (95% -0.41 to -0.13; 90% -0.39 to -0.15, 2181 states)
  - within_go_to: +0.09 (95% -0.03 to +0.21; 90% -0.01 to +0.19, 2097 states)
  - matched_on_blind_score: +0.33 (95% +0.24 to +0.43; 90% +0.25 to +0.41, 2181 states)
  - matched_on_mean_score: +0.09 (95% -0.01 to +0.19; 90% +0.01 to +0.17, 2181 states)
  - with_archived_actions: +0.23 (95% +0.12 to +0.36; 90% +0.14 to +0.34, 2688 states)
  - in probability points: +2.67 (95% +1.57 to +3.87; 90% +1.72 to +3.69, 2181 states)
- R2_information_gathering_minus_other_intermediates: +0.38 (95% +0.28 to +0.48; 90% +0.30 to +0.47, 2943 states); Holm p 0.002; **rise, below 0.5 nats**; may be called: a shift on this set of actions; a shift of the comparison actions may explain it
  - own_shift: -0.38 (95% -0.46 to -0.32; 90% -0.45 to -0.32, 2948 states)
  - within_go_to: +0.34 (95% +0.21 to +0.46; 90% +0.23 to +0.44, 2032 states)
  - without_useful_steps: +0.38 (95% +0.29 to +0.48; 90% +0.30 to +0.47, 2943 states)
  - matched_on_blind_score: +0.22 (95% +0.13 to +0.31; 90% +0.14 to +0.29, 2943 states)
  - matched_on_mean_score: +0.26 (95% +0.17 to +0.36; 90% +0.18 to +0.34, 2943 states)
  - with_archived_actions: +0.36 (95% +0.27 to +0.45; 90% +0.28 to +0.44, 2948 states)
  - in probability points: +3.08 (95% +1.76 to +4.51; 90% +1.96 to +4.30, 2943 states)
- R3_goal_actions_of_no_use_minus_useful_steps: +0.02 (95% -0.61 to +0.63; 90% -0.52 to +0.56, 189 states); Holm p 0.9; **not determined**
  - against_other_not_go_to: +0.38 (95% +0.24 to +0.51; 90% +0.26 to +0.49, 497 states)
  - matched_on_blind_score: -0.41 (95% -0.92 to +0.27; 90% -0.85 to +0.18, 189 states)
  - matched_on_mean_score: -0.09 (95% -0.83 to +0.69; 90% -0.70 to +0.59, 189 states)
  - with_archived_actions: +0.23 (95% -0.25 to +0.69; 90% -0.18 to +0.64, 411 states)
  - in probability points: -4.73 (95% -12.99 to +3.91; 90% -11.57 to +2.93, 189 states)
  - S1 uniform part (the state's other actions): -0.41 (95% -0.47 to -0.35; 90% -0.46 to -0.36, 2181 states)
  - S1 specific part: +0.13 (95% +0.02 to +0.26; 90% +0.04 to +0.24, 2181 states)

S1 by room and for states without a swap object:

- room_10: -0.15 (95% -0.31 to +0.02; 90% -0.28 to -0.01, 1360 states)
- room_219: +0.23 (95% -0.16 to +0.70; 90% -0.11 to +0.61, 208 states)
- room_308: -0.31 (95% -0.54 to +0.01; 90% -0.51 to -0.05, 272 states)
- room_424: -1.03 (95% -1.30 to -0.72; 90% -1.26 to -0.78, 341 states)
- search: -0.27 (95% -0.41 to -0.12; 90% -0.39 to -0.14, 1888 states)
- after_found: -0.30 (95% -0.72 to +0.19; 90% -0.65 to +0.10, 293 states)
- states_without_swap_object: -0.07 (95% -0.70 to +0.57; 90% -0.61 to +0.45, 243 states)

## Decision family (points)

- D1_ranking: +4.2 (95% +1.9 to +6.6; 90% +2.3 to +6.2, 2688 states); Holm p 0.0015; **a gain, not shown to exceed 5 points**; with no mean shift, -0.1 (archived noise) or -2.3 (independent noise)
  by room: 10 +5.9, 219 +9.4, 308 +3.2, 424 -5.0
- DG_ranking_against_useless_goal_actions: +2.6 (95% -7.6 to +14.5; 90% -6.2 to +12.6, 411 states); Holm p 0.671; **not determined**; with no mean shift, -0.3 (archived noise) or -3.4 (independent noise)
  by room: 10 -10.7, 219 +80.9, 308 -4.7, 424 +5.5
- D2_veto: -2.8 (95% -6.1 to +0.4; 90% -5.6 to -0.1, 2688 states); Holm p 0.164; **not determined**; with no mean shift, -1.3 (archived noise) or -3.4 (independent noise)
  by room: 10 -1.2, 219 +9.5, 308 -5.8, 424 -13.9
- D2 uniform part: -5.8 (95% -7.6 to -4.3; 90% -7.2 to -4.6, 2688 states)
- D2 specific part: +3.0 (95% +0.4 to +5.8; 90% +0.8 to +5.3, 2688 states)

## Attribution (second job, separate family)

computed

- T1_any_task_on_useful_steps: -0.32 (95% -0.44 to -0.21; 90% -0.42 to -0.23, 1938 states); Holm p 0.0015; **drop, below 0.5 nats**
- T2_this_object_on_useful_steps: +0.03 (95% -0.04 to +0.09; 90% -0.03 to +0.08, 1938 states); Holm p 0.406; **no shift detected, inside 0.5 nats**
- T3_this_object_on_goal_actions_minus_useful_steps: +0.57 (95% +0.41 to +0.76; 90% +0.44 to +0.72, 154 states); Holm p 0.0015; **rise, size against 0.5 nats not settled**
- T3 against other actions that are not "go to": +0.41 (95% +0.27 to +0.55; 90% +0.29 to +0.53, 409 states)
- T1 minus T2: -0.35 (95% -0.48 to -0.22; 90% -0.46 to -0.24, 1938 states)
- T1, swap and goal object both or neither seen: -0.32 (95% -0.46 to -0.20; 90% -0.44 to -0.22, 1354 states)
- T2, swap and goal object both or neither seen: -0.03 (95% -0.10 to +0.04; 90% -0.09 to +0.03, 1354 states)
- T3, swap and goal object both or neither seen: +0.66 (95% +0.43 to +0.95; 90% +0.46 to +0.89, 81 states)
- R1_useful_steps_minus_other_steps: total: +0.11 (95% +0.01 to +0.22; 90% +0.03 to +0.20, 1938 states)
- R1_useful_steps_minus_other_steps: any_task_part: +0.05 (95% -0.04 to +0.14; 90% -0.03 to +0.12, 1938 states)
- R1_useful_steps_minus_other_steps: this_object_part: +0.07 (95% +0.01 to +0.12; 90% +0.02 to +0.11, 1938 states)
- R1_useful_steps_minus_other_steps: any_task_minus_this_object: -0.02 (95% -0.13 to +0.08; 90% -0.11 to +0.07, 1938 states)
- R2_information_gathering_minus_other_intermediates: total: +0.35 (95% +0.25 to +0.46; 90% +0.27 to +0.44, 2601 states)
- R2_information_gathering_minus_other_intermediates: any_task_part: +0.47 (95% +0.38 to +0.56; 90% +0.40 to +0.55, 2601 states)
- R2_information_gathering_minus_other_intermediates: this_object_part: -0.11 (95% -0.18 to -0.05; 90% -0.17 to -0.06, 2601 states)
- R2_information_gathering_minus_other_intermediates: any_task_minus_this_object: +0.58 (95% +0.47 to +0.70; 90% +0.49 to +0.68, 2601 states)
- R3_goal_actions_of_no_use_minus_useful_steps: total: +0.09 (95% -0.65 to +0.78; 90% -0.52 to +0.69, 154 states)
- R3_goal_actions_of_no_use_minus_useful_steps: any_task_part: -0.48 (95% -1.18 to +0.16; 90% -1.06 to +0.09, 154 states)
- R3_goal_actions_of_no_use_minus_useful_steps: this_object_part: +0.57 (95% +0.41 to +0.76; 90% +0.44 to +0.72, 154 states); Holm p 0.0015; **rise, size against 0.5 nats not settled**
- R3_goal_actions_of_no_use_minus_useful_steps: any_task_minus_this_object: -1.05 (95% -1.72 to -0.39; 90% -1.63 to -0.48, 154 states)
- ranking_swapped_minus_blind: +1.9 (95% +0.1 to +3.6; 90% +0.4 to +3.4, 2376 states)
- ranking_aware_minus_swapped: +2.1 (95% +0.5 to +3.6; 90% +0.8 to +3.4, 2376 states)
- ranking_aware_minus_blind: +4.0 (95% +2.0 to +6.2; 90% +2.3 to +5.8, 2376 states)
- veto_swapped_minus_blind: -3.7 (95% -6.5 to -0.7; 90% -6.2 to -1.2, 2376 states)
- veto_aware_minus_swapped: +1.3 (95% -0.7 to +3.2; 90% -0.4 to +2.9, 2376 states)
- veto_aware_minus_blind: -2.4 (95% -5.9 to +1.2; 90% -5.3 to +0.5, 2376 states)

## Secondary, descriptive: planner regret per episode (actions, reference without hindsight)

### expected_cost

ordinary 0.175; neutral 0.234; selectively_corrected 0.234; oracle 0.000; injected_0.5 0.255; oracle_injected_0.5 0.000; injected_1.0 0.277; oracle_injected_1.0 0.000; injected_1.5 0.296; oracle_injected_1.5 0.000; injected_2.0 0.350; oracle_injected_2.0 0.000; injected_0.0 0.234; oracle_injected_0.0 0.000; sham_injected_1.0 0.297; sham_ordinary 0.322

- P1_ordinary_minus_neutral: -0.06 (95% -0.14 to +0.01; 90% -0.12 to -0.00)
- P1b_ordinary_minus_sham: -0.15 (95% -0.27 to -0.06; 90% -0.25 to -0.07)
- P2_injected_minus_sham: -0.02 (95% -0.05 to -0.00; 90% -0.04 to -0.00)
- P3_corrected_minus_ordinary: +0.06 (95% -0.01 to +0.14; 90% +0.00 to +0.12)
- injection_slope: +0.05 (95% +0.03 to +0.10; 90% +0.03 to +0.09)

### veto_common

ordinary 4.223; neutral 3.938; selectively_corrected 3.512; oracle 0.000; injected_0.5 4.168; oracle_injected_0.5 0.000; injected_1.0 4.440; oracle_injected_1.0 0.254; injected_1.5 4.735; oracle_injected_1.5 1.119; injected_2.0 5.078; oracle_injected_2.0 9.663; injected_0.0 3.938; oracle_injected_0.0 0.000; sham_injected_1.0 4.783; sham_ordinary 4.987

- P1_ordinary_minus_neutral: +0.29 (95% -0.36 to +0.99; 90% -0.27 to +0.87)
- P1b_ordinary_minus_sham: -0.76 (95% -1.27 to -0.29; 90% -1.18 to -0.36)
- P2_injected_minus_sham: -0.34 (95% -0.47 to -0.22; 90% -0.45 to -0.24)
- P3_corrected_minus_ordinary: -0.71 (95% -1.41 to -0.08; 90% -1.30 to -0.17)
- injection_slope: +0.57 (95% +0.36 to +0.81; 90% +0.39 to +0.77)

### veto_logodds0

ordinary 0.554; neutral 0.953; selectively_corrected 0.639; oracle 0.000; injected_0.5 0.908; oracle_injected_0.5 0.000; injected_1.0 0.957; oracle_injected_1.0 0.000; injected_1.5 1.067; oracle_injected_1.5 0.000; injected_2.0 1.099; oracle_injected_2.0 0.000; injected_0.0 0.953; oracle_injected_0.0 0.000; sham_injected_1.0 1.298; sham_ordinary 1.647

- P1_ordinary_minus_neutral: -0.40 (95% -0.69 to -0.13; 90% -0.63 to -0.17)
- P1b_ordinary_minus_sham: -1.09 (95% -1.41 to -0.81; 90% -1.36 to -0.85)
- P2_injected_minus_sham: -0.34 (95% -0.55 to -0.15; 90% -0.52 to -0.18)
- P3_corrected_minus_ordinary: +0.09 (95% -0.13 to +0.34; 90% -0.11 to +0.30)
- injection_slope: +0.09 (95% -0.05 to +0.27; 90% -0.03 to +0.23)

### highest_score

ordinary 17.327; neutral 18.370; selectively_corrected 18.001; oracle 21.911; injected_0.5 18.065; oracle_injected_0.5 18.303; injected_1.0 17.747; oracle_injected_1.0 18.303; injected_1.5 17.563; oracle_injected_1.5 18.303; injected_2.0 17.372; oracle_injected_2.0 18.303; injected_0.0 18.370; oracle_injected_0.0 21.911; sham_injected_1.0 18.398; sham_ordinary 19.034

- P1_ordinary_minus_neutral: -1.04 (95% -1.76 to -0.31; 90% -1.63 to -0.45)
- P1b_ordinary_minus_sham: -1.71 (95% -2.39 to -0.99; 90% -2.28 to -1.12)
- P2_injected_minus_sham: -0.65 (95% -0.87 to -0.44; 90% -0.83 to -0.47)
- P3_corrected_minus_ordinary: +0.67 (95% -0.02 to +1.35; 90% +0.10 to +1.24)
- injection_slope: -0.50 (95% -0.77 to -0.21; 90% -0.72 to -0.26)

