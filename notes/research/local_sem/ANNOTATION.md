# Annotation instructions

Two people label the same 96 rows in `human_sample.html`. Each person works alone. The answer key stays closed until both files exist.

For each row, read the proposed action and the history, then the generated observation. Choose one label:

- **success**: the observation says this action had its ordinary effect, and it names the same object.
- **failure**: the observation says this action did not happen, including a paraphrase such as "you don't see" or "you can't".
- **ambiguous**: the reply is conditional, describes a different action, mixes several events, or only says the resulting state without the action.
- **unclassifiable**: empty, unfinished, or not an observation.

Do not use the task line. It has been removed. Do not try to decide whether the action would help the task.

Record `blinded_id` and the label. Disagreements are adjudicated by a third read of only the disagreed rows, after both files are in, and the adjudicator does not see model scores.

Ninety-six rows are enough to estimate agreement and the accuracy of the four labels on this packet. They are not a new confirmatory experiment. Human labels have not been collected.
