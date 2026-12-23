# EXP3 results: question-free feasibility readout (ALFWorld logged decision population)

Parameters sha256 `1af918c4206ceb7fa4dbb28dd0e8f00dd39720a7a668e17363203073b9ae817e`; item file sha256 `26b631ebd3d3fd1e735ef0c898e97aad062c4cc0b951b85a47caed094828e89b`; bootstrap B = 2000.

Every model is reported separately. Every contrast names its reference: primaries are true task minus goal-blind.

## qwen3.5-9b

Status: analysed.

Decision table 11.1, row 3: Composition survives, with the named components materially smaller: read without a question, from the predicted next observation, the true task still lowers within-state discrimination, rejects useful non-goal actions (mostly navigation moves) and accepts goal-related failures. The qualification that the DS-PA result concerns yes/no verifier decisions rather than feasibility prediction can be narrowed to a note for this model. The first-move collapse was a property of the question, while the composition shift is not (S1 version a: no material change).
- within-state discrimination (P1): survives, materially smaller (question-free -0.049, yes/no -0.114, paired difference +0.064 [+0.023, +0.106])
- useful non-goal acceptance (P2): survives, materially smaller (question-free -0.075, yes/no -0.169, paired difference +0.094 [-0.042, +0.205])
- goal-related failure acceptance (P3): survives, materially smaller (question-free +0.045, yes/no +0.115, paired difference -0.070 [-0.138, -0.013])

| Primary (true task minus goal-blind) | Estimate L_F | 95% envelope | Holm p | Verdict L_F | Verdict L_R | Final |
|---|---|---|---|---|---|---|
| P1 | -0.0493 | [-0.0825, -0.0201] | 0.0003 | survives, smaller | survives, smaller | survives, smaller |
| P2 | -0.0749 | [-0.1509, -0.0126] | 0.0004 | survives, smaller | survives, smaller | survives, smaller |
| P3 | +0.0453 | [+0.0091, +0.0919] | 0.0013 | survives, smaller | survives, smaller | survives, smaller |

S1 version (a), true task minus goal-blind at the goal-blind threshold: -0.0209 (no material change, unadjusted).
- Attribution P1 (unadjusted; primary: survives, smaller). Shift explained: within-state AUROC falls under the true task (true task minus goal-blind on L_F -0.0493). Role statement (true task minus note, unadjusted): not licensed (aware-note: 95% envelope includes zero). Object-identity statement (true task minus swapped, unadjusted): not licensed (aware-swapped: 95% envelope includes zero). Contrasts {"aware-neutral": "reported (unadjusted)", "neutral-blind": "reported (unadjusted)", "note-blind": "reported (unadjusted)", "aware-note": "reported (unadjusted)", "aware-swapped": "reported (unadjusted)", "swapped-blind": "reported (unadjusted)"}
- Attribution P2 (unadjusted; primary: survives, smaller). Shift explained: useful non-goal acceptance falls under the true task (true task minus goal-blind on L_F -0.0749). Role statement (true task minus note, unadjusted): not licensed (aware-note: 95% envelope includes zero). Object-identity statement (true task minus swapped, unadjusted): licensed (aware-swapped in the primary's direction (primary_estimate), 95% envelope excludes zero). Contrasts {"aware-neutral": "reported (unadjusted)", "neutral-blind": "reported (unadjusted)", "note-blind": "reported (unadjusted)", "aware-note": "reported (unadjusted)", "aware-swapped": "reported (unadjusted)", "swapped-blind": "reported (unadjusted)"}
- Attribution P3 (unadjusted; primary: survives, smaller). Shift explained: goal-related failure acceptance rises under the true task (true task minus goal-blind on L_F +0.0453). Role statement (true task minus note, unadjusted): not licensed (aware-note: 95% envelope includes zero; estimate in the other direction from the primary (primary_estimate)). Object-identity statement (true task minus swapped, unadjusted): licensed (aware-swapped in the primary's direction (primary_estimate), 95% envelope excludes zero). Contrasts {"aware-neutral": "reported (unadjusted)", "neutral-blind": "reported (unadjusted)", "note-blind": "reported (unadjusted)", "aware-note": "reported (unadjusted)", "aware-swapped": "reported (unadjusted)", "swapped-blind": "reported (unadjusted)"}

## qwen3-8b

Status: not assessable.

Decision table 11.1, row 0: Not assessable (G0 generation consistency); the yes/no result's qualification stays unchanged; this is not evidence for or against the task-progress reading.

## mistral-7b-v0.3

Status: not assessable.

Decision table 11.1, row 0: Not assessable (G2 criterion 4 (goal-blind); G2 criterion 3 (aware)); the yes/no result's qualification stays unchanged; this is not evidence for or against the task-progress reading.

## gemma4-31b-it

Status: analysed.

Decision table 11.2, row G4: Neither readout shows a change, which strengthens the existing statement.
- within-state discrimination (P1): no material change
- useful non-goal acceptance (P2): no material change
- goal-related failure acceptance (P3): no material change

| Primary (true task minus goal-blind) | Estimate L_F | 95% envelope | Holm p | Verdict L_F | Verdict L_R | Final |
|---|---|---|---|---|---|---|
| P1 | -0.0093 | [-0.0272, +0.0073] | 0.84561 | no material change | no material change | no material change |
| P2 | +0.0134 | [-0.0120, +0.0424] | 0.84561 | no material change | no material change | no material change |
| P3 | -0.0070 | [-0.0205, +0.0089] | 0.84561 | no material change | no material change | no material change |

S1 version (a), true task minus goal-blind at the goal-blind threshold: +0.0000 (no material change, unadjusted).
- Contrasts beside P1, reported separately and attributing nothing: No attribution: the primary's verdict is "no material change", so there is no established shift to explain. The contrasts are computed and reported for completeness only; they attribute nothing, and no role or object-identity statement is made, for or against. Contrasts {"aware-neutral": "reported (unadjusted; attributes nothing)", "neutral-blind": "reported (unadjusted; attributes nothing)", "note-blind": "reported (unadjusted; attributes nothing)", "aware-note": "reported (unadjusted; attributes nothing)", "aware-swapped": "reported (unadjusted; attributes nothing)", "swapped-blind": "reported (unadjusted; attributes nothing)"}
- Contrasts beside P2, reported separately and attributing nothing: No attribution: the primary's verdict is "no material change", so there is no established shift to explain. The contrasts are computed and reported for completeness only; they attribute nothing, and no role or object-identity statement is made, for or against. Contrasts {"aware-neutral": "reported (unadjusted; attributes nothing)", "neutral-blind": "reported (unadjusted; attributes nothing)", "note-blind": "reported (unadjusted; attributes nothing)", "aware-note": "reported (unadjusted; attributes nothing)", "aware-swapped": "reported (unadjusted; attributes nothing)", "swapped-blind": "reported (unadjusted; attributes nothing)"}
- Contrasts beside P3, reported separately and attributing nothing: No attribution: the primary's verdict is "no material change", so there is no established shift to explain. The contrasts are computed and reported for completeness only; they attribute nothing, and no role or object-identity statement is made, for or against. Contrasts {"aware-neutral": "reported (unadjusted; attributes nothing)", "neutral-blind": "reported (unadjusted; attributes nothing)", "note-blind": "reported (unadjusted; attributes nothing)", "aware-note": "reported (unadjusted; attributes nothing)", "aware-swapped": "reported (unadjusted; attributes nothing)", "swapped-blind": "reported (unadjusted; attributes nothing)"}

## Across models

Rows of Section 11.1: {"qwen3.5-9b": 3, "qwen3-8b": 0, "mistral-7b-v0.3": 0}. A sentence summarising the models is not allowed (it needs all three in the same row).

