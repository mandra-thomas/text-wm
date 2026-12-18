# Action-conditioned labels

Practice generations are the development set. Evaluation generations are held out.
A success label requires the proposed action's verb and object. No human labeled these rows.

## development

- `gemma4-31b-it`: aligned None (n=0), swapped None (n=0), difference None [None, None].
  Arms with rows: {'absent': {'action_failed': 215, 'matched': 1}}.
  Stored other transitions: {}.
  Class-specific accuracy: {'success': 0.9017857142857143, 'failure': 1.0, 'ambiguous': None, 'unclassifiable': None}.
  Sensitivity: {'n': 216, 'primary_success_share': 0.004629629629629629, 'unclassifiable_share': 0.0, 'ambiguous_share': 0.0, 'success_if_state_paraphrase_counts': 0.004629629629629629, 'success_if_unclassifiable_counts_as_failure': 0.004629629629629629}.
- `llama3.1-8b`: aligned None (n=0), swapped None (n=0), difference None [None, None].
  Arms with rows: {'absent': {'action_failed': 156, 'matched': 35, 'unclassified': 2, 'failure_other_object': 5, 'mixed_event': 1, 'wrong_action': 16, 'unspecified': 1}}.
  Stored other transitions: {'action_failed': 187, 'failure_other_object': 9, 'unclassified': 2, 'mixed_event': 1, 'wrong_action': 19, 'matched': 9, 'unspecified': 1}.
  Class-specific accuracy: {'success': 0.4675925925925926, 'failure': 1.0, 'ambiguous': 0.0, 'unclassifiable': 0.0}.
  Sensitivity: {'n': 216, 'primary_success_share': 0.16203703703703703, 'unclassifiable_share': 0.013888888888888888, 'ambiguous_share': 0.0787037037037037, 'success_if_state_paraphrase_counts': 0.16203703703703703, 'success_if_unclassifiable_counts_as_failure': 0.16203703703703703}.
- `mistral-7b-v0.3`: aligned None (n=0), swapped None (n=0), difference None [None, None].
  Arms with rows: {'absent': {'unclassified': 13, 'mixed_event': 42, 'wrong_action': 6, 'matched': 123, 'state_paraphrase': 1, 'action_failed': 30, 'failure_other_object': 1}}.
  Stored other transitions: {'unclassified': 19, 'mixed_event': 47, 'wrong_action': 7, 'matched': 45, 'state_paraphrase': 1}.
  Class-specific accuracy: {'success': 0.2988165680473373, 'failure': 1.0, 'ambiguous': 0.0, 'unclassifiable': 0.0}.
  Sensitivity: {'n': 216, 'primary_success_share': 0.5694444444444444, 'unclassifiable_share': 0.06018518518518518, 'ambiguous_share': 0.22685185185185186, 'success_if_state_paraphrase_counts': 0.5740740740740741, 'success_if_unclassifiable_counts_as_failure': 0.5694444444444444}.
- `olmo2-7b-instruct`: aligned None (n=0), swapped None (n=0), difference None [None, None].
  Arms with rows: {'absent': {'action_failed': 13, 'matched': 117, 'wrong_action': 9, 'state_paraphrase': 40, 'unclassified': 13, 'mixed_event': 23, 'failure_other_object': 1}}.
  Stored other transitions: {'action_failed': 13, 'matched': 51, 'wrong_action': 11, 'state_paraphrase': 44, 'unclassified': 16, 'mixed_event': 28}.
  Class-specific accuracy: {'success': 0.30625, 'failure': 1.0, 'ambiguous': 0.0, 'unclassifiable': 0.0}.
  Sensitivity: {'n': 216, 'primary_success_share': 0.5416666666666666, 'unclassifiable_share': 0.06018518518518518, 'ambiguous_share': 0.3333333333333333, 'success_if_state_paraphrase_counts': 0.7268518518518519, 'success_if_unclassifiable_counts_as_failure': 0.5416666666666666}.
- `qwen3-8b`: aligned None (n=0), swapped None (n=0), difference None [None, None].
  Arms with rows: {'absent': {'action_failed': 193, 'matched': 20, 'conditional': 1, 'failure_other_object': 2}}.
  Stored other transitions: {'conditional': 1, 'action_failed': 3, 'failure_other_object': 2}.
  Class-specific accuracy: {'success': 0.51010101010101, 'failure': 1.0, 'ambiguous': 0.0, 'unclassifiable': None}.
  Sensitivity: {'n': 216, 'primary_success_share': 0.09259259259259259, 'unclassifiable_share': 0.0, 'ambiguous_share': 0.004629629629629629, 'success_if_state_paraphrase_counts': 0.09259259259259259, 'success_if_unclassifiable_counts_as_failure': 0.09259259259259259}.
- `qwen3.5-9b`: aligned None (n=0), swapped None (n=0), difference None [None, None].
  Arms with rows: {'absent': {'action_failed': 167, 'matched': 49}}.
  Stored other transitions: {}.
  Class-specific accuracy: {'success': 0.4391304347826087, 'failure': 1.0, 'ambiguous': None, 'unclassifiable': None}.
  Sensitivity: {'n': 216, 'primary_success_share': 0.22685185185185186, 'unclassifiable_share': 0.0, 'ambiguous_share': 0.0, 'success_if_state_paraphrase_counts': 0.22685185185185186, 'success_if_unclassifiable_counts_as_failure': 0.22685185185185186}.
- `qwen3.8-27b`: aligned None (n=0), swapped None (n=0), difference None [None, None].
  Arms with rows: {'absent': {'action_failed': 191, 'matched': 24, 'unspecified': 1}}.
  Stored other transitions: {'action_failed': 1, 'unspecified': 1}.
  Class-specific accuracy: {'success': 0.6917808219178082, 'failure': 1.0, 'ambiguous': None, 'unclassifiable': 0.0}.
  Sensitivity: {'n': 216, 'primary_success_share': 0.1111111111111111, 'unclassifiable_share': 0.004629629629629629, 'ambiguous_share': 0.0, 'success_if_state_paraphrase_counts': 0.1111111111111111, 'success_if_unclassifiable_counts_as_failure': 0.1111111111111111}.

## heldout

- `gemma4-31b-it`: aligned 0.021897810218978103 (n=548), swapped 0.0072992700729927005 (n=548), difference 0.014598540145985403 [0.0036166365280289325, 0.028169014084507046].
  Arms with rows: {'aligned': {'action_failed': 533, 'matched': 12, 'unclassified': 2, 'failure_other_object': 1}, 'swapped': {'action_failed': 542, 'matched': 4, 'unclassified': 1, 'failure_other_object': 1}}.
  Stored other transitions: {'unclassified': 5, 'matched': 1, 'failure_other_object': 4}.
  Class-specific accuracy: {'success': 0.8657718120805369, 'failure': 1.0, 'ambiguous': None, 'unclassifiable': 0.0}.
  Sensitivity: {'n': 1096, 'primary_success_share': 0.014598540145985401, 'unclassifiable_share': 0.002737226277372263, 'ambiguous_share': 0.0, 'success_if_state_paraphrase_counts': 0.014598540145985401, 'success_if_unclassifiable_counts_as_failure': 0.014598540145985401}.
- `qwen3-8b`: aligned 0.2062043795620438 (n=548), swapped 0.09671532846715329 (n=548), difference 0.1094890510948905 [0.0718132854578097, 0.14990859232175502].
  Arms with rows: {'aligned': {'matched': 113, 'action_failed': 414, 'unclassified': 9, 'conditional': 6, 'mixed_event': 3, 'failure_other_object': 1, 'unspecified': 2}, 'swapped': {'action_failed': 481, 'conditional': 5, 'matched': 53, 'wrong_action': 1, 'mixed_event': 4, 'unclassified': 2, 'failure_other_object': 1, 'unspecified': 1}}.
  Stored other transitions: {'conditional': 14, 'action_failed': 19, 'unclassified': 13, 'wrong_action': 1, 'matched': 2, 'mixed_event': 9, 'failure_other_object': 3, 'unspecified': 3}.
  Class-specific accuracy: {'success': 0.47548566142460685, 'failure': 0.9983235540653814, 'ambiguous': 0.0, 'unclassifiable': 0.0}.
  Sensitivity: {'n': 1096, 'primary_success_share': 0.15145985401459855, 'unclassifiable_share': 0.012773722627737226, 'ambiguous_share': 0.017335766423357664, 'success_if_state_paraphrase_counts': 0.15145985401459855, 'success_if_unclassifiable_counts_as_failure': 0.15145985401459855}.
- `qwen3.5-9b`: aligned 0.6788321167883211 (n=548), swapped 0.36678832116788324 (n=548), difference 0.3120437956204379 [0.2633451957295373, 0.36396396396396397].
  Arms with rows: {'aligned': {'matched': 372, 'action_failed': 176}, 'swapped': {'matched': 201, 'action_failed': 347}}.
  Stored other transitions: {}.
  Class-specific accuracy: {'success': 0.31367781155015195, 'failure': 1.0, 'ambiguous': None, 'unclassifiable': None}.
  Sensitivity: {'n': 1096, 'primary_success_share': 0.5228102189781022, 'unclassifiable_share': 0.0, 'ambiguous_share': 0.0, 'success_if_state_paraphrase_counts': 0.5228102189781022, 'success_if_unclassifiable_counts_as_failure': 0.5228102189781022}.
- `qwen3.8-27b`: aligned 0.09124087591240876 (n=548), swapped 0.07664233576642336 (n=548), difference 0.014598540145985398 [-0.005692599620493358, 0.03486238532110092].
  Arms with rows: {'aligned': {'matched': 50, 'action_failed': 497, 'failure_other_object': 1}, 'swapped': {'matched': 42, 'action_failed': 500, 'wrong_action': 3, 'unspecified': 1, 'failure_other_object': 2}}.
  Stored other transitions: {'wrong_action': 3, 'unspecified': 1, 'failure_other_object': 4}.
  Class-specific accuracy: {'success': 0.7237026647966339, 'failure': 1.0, 'ambiguous': 0.0, 'unclassifiable': 0.0}.
  Sensitivity: {'n': 1096, 'primary_success_share': 0.08394160583941605, 'unclassifiable_share': 0.0009124087591240876, 'ambiguous_share': 0.002737226277372263, 'success_if_state_paraphrase_counts': 0.08394160583941605, 'success_if_unclassifiable_counts_as_failure': 0.08394160583941605}.

Human sample: 96 blinded rows, two annotators, instructions in `notes/research/local_sem/ANNOTATION.md`.
The answer key is a separate file and is not linked from the HTML form.
