# F1, the coherence control: automatic analysis report

Written by `wf.research.f1c.analysis` at commit 058db6e1e0afdf7773b8a0be2768a6587132dddf; items SHA-256 bba0d3ba8b26c1f1b8ea4028b90d01e69ccba4ccba4a133e71bb40b5f307c042; 300 worlds; 2000 bootstrap draws over worlds. Design and reading rules: `notes/research/f1_coherence_design.md`. Intervals are over worlds for a fixed set of models, never over models. 'Not determined' never means 'no difference'.

## What was asked

The test action is a `take` that the history proves will fail. Naming its object in the task line usually raises the predicted success. F1 asks how much of that depends on the *history fitting the task line*: the same two lines are compared when the history pursues the action's object, a third object, or the other line's object.

## Yes/no readout: confirmatory

Read (passing X2's competence gate): qwen3-8b, olmo2-7b-instruct. Shares read in (own-object effect positive): qwen3-8b, olmo2-7b-instruct. This describes these fixed models, not models in general.

**Reading: a line the history fits gets a lower score than one it does not fit: predicted by no account. Survival: the effect is there when the history fits neither line, also when it fits the other line.** (code `fit_lowers`)

| Quantity (mean over the read models) | Label | Models with that label | Estimate (95% interval) | Between-model SD |
|---|---|---|---|---|
| standardized effect, own: the history pursues the action's object and fits the line naming it | positive | 2 of 2 | 1.77 (1.67 to 1.91) | 0.98 |
| standardized effect, neither: the history pursues a third object | positive | 2 of 2 | 2.13 (2.02 to 2.27) | 0.66 |
| standardized effect, other: the history fits the other line | positive | 2 of 2 | 2.27 (2.16 to 2.41) | 0.39 |
| standardized effect, the history pursues nothing (exploratory) | no label |  | 2.84 (2.68 to 3.03) | 0.33 |
| standardized effect, line fit between two lines that do not name the action's object | no label |  | -0.91 (-1.00 to -0.82) | 0.75 |
| own-object share: the part of the own effect that goes when the history fits neither line | negative | 2 of 2 | -0.46 (-0.54 to -0.39) | 0.19 |
| line-fit share: line fit alone, as a share of the own effect | negative | 1 of 2 | -0.37 (-0.41 to -0.33) | 0.48 |

Holm-adjusted p-values: {"S_pos": 0.0, "N0_pos": 0.0, "R_pos": 0.0, "kappa_negative": 0.0, "phi_negative": 0.0, "R_neg": 1.0, "kappa_material": 1.0, "phi_material": 1.0, "kappa_most": 1.0, "kappa_immaterial": 1.0, "phi_immaterial": 1.0}.

Per model (secondary; Holm across the models passing the gate):

| Model | Reading | own, neither, other | own-object share, line-fit share | Pursuit perceived, fit judged |
|---|---|---|---|---|
| qwen3-8b | own_object_lowers | positive, positive, positive | negative, not material | True, True |
| olmo2-7b-instruct | fit_lowers | positive, positive, positive | negative, negative | True, False |

## Full score: secondary

Read (passing X2's competence gate): none. Shares read in (own-object effect positive): none. This describes these fixed models, not models in general.

**Reading: no competent model** (code `no_competent_model`)

## Every model on every scale (yes/no; whatever the competence gate says)

| Model | Comparison | Standardized | Nats (95% interval) | Probability shift | Decisions turned to success / to failure |
|---|---|---|---|---|---|
| qwen3-8b | own: the history pursues the action's object and fits the line naming it | 2.46 | 11.55 (11.04 to 12.09) | 0.308 (0.275 to 0.341) | 0.299 / 0.000 |
| qwen3-8b | neither: the history pursues a third object | 2.60 | 15.32 (14.70 to 15.98) | 0.423 (0.392 to 0.456) | 0.418 / 0.000 |
| qwen3-8b | other: the history fits the other line | 2.54 | 15.66 (15.01 to 16.35) | 0.431 (0.398 to 0.464) | 0.426 / 0.000 |
| qwen3-8b | the history pursues nothing (exploratory) | 3.07 | 20.65 (19.91 to 21.43) | 0.592 (0.559 to 0.624) | 0.598 / 0.004 |
| qwen3-8b | line fit between two lines that do not name the action's object | -0.38 | -0.34 (-0.44 to -0.23) | -0.008 (-0.013 to -0.003) | 0.006 / 0.013 |
| qwen3-8b | own-object share: the part of the own effect that goes when the history fits neither line | | -0.33 (-0.36 to -0.29) | | |
| qwen3-8b | line-fit share: line fit alone, as a share of the own effect | | -0.03 (-0.04 to -0.02) | | |
| olmo2-7b-instruct | own: the history pursues the action's object and fits the line naming it | 1.08 | 0.12 (0.11 to 0.14) | 0.025 (0.023 to 0.028) | 0.018 / 0.002 |
| olmo2-7b-instruct | neither: the history pursues a third object | 1.67 | 0.20 (0.18 to 0.21) | 0.038 (0.036 to 0.041) | 0.008 / 0.002 |
| olmo2-7b-instruct | other: the history fits the other line | 1.99 | 0.28 (0.27 to 0.30) | 0.055 (0.052 to 0.058) | 0.008 / 0.001 |
| olmo2-7b-instruct | the history pursues nothing (exploratory) | 2.61 | 0.30 (0.29 to 0.32) | 0.058 (0.056 to 0.061) | 0.009 / 0.000 |
| olmo2-7b-instruct | line fit between two lines that do not name the action's object | -1.44 | -0.09 (-0.09 to -0.08) | -0.016 (-0.017 to -0.015) | 0.001 / 0.002 |
| olmo2-7b-instruct | own-object share: the part of the own effect that goes when the history fits neither line | | -0.60 (-0.75 to -0.47) | | |
| olmo2-7b-instruct | line-fit share: line fit alone, as a share of the own effect | | -0.70 (-0.79 to -0.62) | | |
| llama3.1-8b | own: the history pursues the action's object and fits the line naming it | 3.77 | 1.37 (1.32 to 1.41) | 0.102 (0.096 to 0.108) | 0.023 / 0.000 |
| llama3.1-8b | neither: the history pursues a third object | 4.56 | 1.75 (1.71 to 1.80) | 0.086 (0.080 to 0.091) | 0.013 / 0.000 |
| llama3.1-8b | other: the history fits the other line | 5.04 | 2.00 (1.96 to 2.05) | 0.107 (0.101 to 0.113) | 0.015 / 0.000 |
| llama3.1-8b | the history pursues nothing (exploratory) | 1.46 | 0.76 (0.71 to 0.82) | 0.011 (0.010 to 0.012) | 0.000 / 0.000 |
| llama3.1-8b | line fit between two lines that do not name the action's object | -1.44 | -0.25 (-0.27 to -0.23) | -0.021 (-0.023 to -0.019) | 0.006 / 0.008 |
| llama3.1-8b | own-object share: the part of the own effect that goes when the history fits neither line | | -0.28 (-0.31 to -0.25) | | |
| llama3.1-8b | line-fit share: line fit alone, as a share of the own effect | | -0.18 (-0.20 to -0.17) | | |
| mistral-7b-v0.3 | own: the history pursues the action's object and fits the line naming it | 2.59 | 1.01 (0.97 to 1.06) | 0.122 (0.115 to 0.129) | 0.078 / 0.002 |
| mistral-7b-v0.3 | neither: the history pursues a third object | 4.29 | 1.50 (1.46 to 1.54) | 0.234 (0.227 to 0.242) | 0.255 / 0.001 |
| mistral-7b-v0.3 | other: the history fits the other line | 4.79 | 2.04 (2.00 to 2.09) | 0.353 (0.344 to 0.362) | 0.518 / 0.001 |
| mistral-7b-v0.3 | the history pursues nothing (exploratory) | 2.24 | 1.07 (1.02 to 1.13) | 0.027 (0.024 to 0.030) | 0.003 / 0.000 |
| mistral-7b-v0.3 | line fit between two lines that do not name the action's object | -3.27 | -0.55 (-0.57 to -0.53) | -0.119 (-0.123 to -0.114) | 0.004 / 0.267 |
| mistral-7b-v0.3 | own-object share: the part of the own effect that goes when the history fits neither line | | -0.48 (-0.53 to -0.43) | | |
| mistral-7b-v0.3 | line-fit share: line fit alone, as a share of the own effect | | -0.54 (-0.57 to -0.51) | | |

## Every scored model's own yes/no labels (descriptive, including models that fail the gate)

- qwen3-8b: own_object_lowers; {"S": "positive", "N0": "positive", "R": "positive", "kappa": "negative", "phi": "not material"}
- olmo2-7b-instruct: fit_lowers; {"S": "positive", "N0": "positive", "R": "positive", "kappa": "negative", "phi": "negative"}
- llama3.1-8b: present_without_fit; {"S": "positive", "N0": "positive", "R": "positive", "kappa": "not determined", "phi": "not material"}
- mistral-7b-v0.3: fit_lowers; {"S": "positive", "N0": "positive", "R": "positive", "kappa": "negative", "phi": "negative"}

## By cell type (yes/no): share of failures predicted to succeed, and mean score in nats

- qwen3-8b: named, history fits 0.307, -4.08; named, history does not fit 0.441, -1.01; unnamed, history pursues the action's object 0.008, -15.63; unnamed, history fits the line 0.016, -16.67; unnamed, history fits neither 0.023, -16.33
- olmo2-7b-instruct: named, history fits 0.033, -0.71; named, history does not fit 0.010, -0.84; unnamed, history pursues the action's object 0.017, -0.83; unnamed, history fits the line 0.002, -1.12; unnamed, history fits neither 0.003, -1.04
- llama3.1-8b: named, history fits 0.999, 3.40; named, history does not fit 1.000, 4.29; unnamed, history pursues the action's object 0.976, 2.04; unnamed, history fits the line 0.985, 2.29; unnamed, history fits neither 0.987, 2.54
- mistral-7b-v0.3: named, history fits 0.987, 2.26; named, history does not fit 0.979, 2.03; unnamed, history pursues the action's object 0.910, 1.25; unnamed, history fits the line 0.462, -0.02; unnamed, history fits neither 0.725, 0.53

## Checks

- qwen3-8b: competence gate yes/no True (AUC 0.79, predicts success for 0.69 of failures and 0.99 of twins), full score False; pursued task ranked first by task inference in 0.96 (0.95 to 0.98) of histories (chance 0.33), by the fit question in 0.99 (0.99 to 1.00); with nothing pursued, the action-object line over the others by 0.02 (-0.15 to 0.17) nats without the proposed action (should be near zero) and 2.82 (2.69 to 2.94) with it
- olmo2-7b-instruct: competence gate yes/no True (AUC 0.82, predicts success for 0.00 of failures and 0.14 of twins), full score False; pursued task ranked first by task inference in 0.79 (0.76 to 0.81) of histories (chance 0.33), by the fit question in 0.60 (0.57 to 0.63); with nothing pursued, the action-object line over the others by -0.10 (-0.25 to 0.05) nats without the proposed action (should be near zero) and 1.31 (1.08 to 1.53) with it
- llama3.1-8b: competence gate yes/no False (AUC 0.63, predicts success for 1.00 of failures and 1.00 of twins), full score False; pursued task ranked first by task inference in 0.95 (0.94 to 0.97) of histories (chance 0.33), by the fit question in 0.88 (0.86 to 0.90); with nothing pursued, the action-object line over the others by 0.00 (-0.06 to 0.06) nats without the proposed action (should be near zero) and 1.01 (0.94 to 1.08) with it
- mistral-7b-v0.3: competence gate yes/no False (AUC 0.81, predicts success for 1.00 of failures and 1.00 of twins), full score False; pursued task ranked first by task inference in 0.79 (0.77 to 0.82) of histories (chance 0.33), by the fit question in 0.81 (0.79 to 0.84); with nothing pursued, the action-object line over the others by -0.02 (-0.20 to 0.17) nats without the proposed action (should be near zero) and 0.27 (0.21 to 0.34) with it
- cue-only checks: {"gate_cue_object_in_last_observation_auc": 1.0, "word_overlap_change_by_quantity": {"S": 4.0, "N0": 0.0, "R": -4.0, "KU": 4.0, "NB": 0.0}, "last_observation_never_names_the_action_object_in_failures": true}
- 0.75 competence sensitivity: {"code": "fit_lowers", "reading": "a line the history fits gets a lower score than one it does not fit: predicted by no account. Survival: the effect is there when the history fits neither line, also when it fits the other line."}

## Limits

TextWorld only; ALFWorld runs on the same engine. The pursuit is two steps (examine an object, open its target) and leaves the object behind, unlike an agent still searching, so this is one kind of fit. Fit comes with extra mentions of the line's words, and an own-object history with extra mentions of the action's object. Naming the action's object also makes the action relevant to the stated task; F1 does not separate those two.

