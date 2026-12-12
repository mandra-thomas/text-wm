# FM results: does the way a history is rendered move the task-line object effect? (2026-12-12)

**Status.** A run of the design frozen at `research-FM-design-frozen-2026-12-11` (commit 3a2034d;
[FM_design.md](FM_design.md)), with no deviation. The chain ran unattended on 2026-12-11 on L40S GPUs:

- smoke 7689628 and gate 7689629: pass;
- stage 1, main 7694576: 70 min;
- analysis 7694577, then the expansion 7696017 (15 min) and analysis 7696018, finished 19:34.

GPU use was about 1.5 GPU-h of the 2.47 reserved (cap 3). The automatic reports, metrics, expansion decision and gate
record are in [FM_analysis/](FM_analysis/), with checksums in `SHA256SUMS`; every number below is read from them.

**In one sentence.** No confirmatory reading exists: no model passed the competence gate in all four screening formats,
so the three pre-registered main effects are undefined. Everything reported below is exploratory.

## 1. What was asked

The task-line object effect (C1) is measured on X2's TextWorld failures that the history already settles. It is the
change in a model's yes/no log-odds of success when the task line names the action's object (the aligned line) rather
than another object (the swapped line). FM kept X2's 331 item pairs, its models, its instruction, its examples and its
yes/no question fixed. It changed only how the same history and prompt were presented, along three factors:

- **A, wrapper:** X2's chat template against the same strings as plain text.
- **B, chrome:** none against TextWorld's banner and blank lines.
- **C, task line:** after the first room (X2) against after the last turn.

Stage 1 scored the half fraction S1 to S4, which contains X2's format (S1); each main effect there is aliased with the
other two factors' interaction. The pre-registered primary family was the three stage-1 main effects on the
standardized scale (d_z, the mean item effect over its standard deviation across items), with Holm correction and a
margin of 0.15. A model enters that reading only if it passes X2's competence gate in all four cells. Llama-3.1-8B and
Mistral-7B were known to fail it in S1 from X2's own run, so only Qwen3-8B and OLMo-2-7B-Instruct could enter.

## 2. What happened

**X2's cell reproduced X2 exactly.** For every model, S1's scores equal X2's stored scores on all 1,986 shared units
(largest difference 0.0 nats), so the harness is unchanged.

**The claim set is empty: no model passed in all four screening cells.** The cause is the plain-text wrapper. Neutral-line
AUC is the area under the curve for telling X2's success twins from the failures under the neutral task line:

| Model | S1, X2 | S2, plain + chrome | S3, plain + task last | S4, chat + chrome + task last |
|---|---|---|---|---|
| Qwen3-8B | 0.87, pass | 0.50, fail (AUC; "Yes" to 96% of failures) | 0.46, fail (AUC) | 0.86, pass |
| OLMo-2-7B-Instruct | 0.76, pass | 0.63, fail (AUC) | 0.76, pass | 0.74, pass |
| Llama-3.1-8B | fail ("Yes" to 99.7% of failures) | fail | fail | fail |
| Mistral-7B | fail ("Yes" to all failures) | fail | fail | fail |

In plain text with X2's instruction and examples, Qwen no longer separates twins from failures at all (AUC about 0.5),
and its answer mass falls to about 0.6. OLMo fails only in the plain-text cell that also has the chrome. The three
pre-registered screening contrasts therefore have **no reading** (not "no effect": they are undefined).

**Why the expansion ran.** The pre-specified rule has a fallback written for this case. If the claim set is empty but a
stage-2 model passes both chat screening cells (S1 and S4), the expansion scores only the two remaining chat cells, F2
and F3, so that chrome and task position can still be read within the chat template, as exploratory. Qwen and OLMo both
passed S1 and S4, so `expand.json` says mode "chat". F1 and F4 (plain text) were not scored.

## 3. Exploratory results

Nothing in this section is confirmatory; intervals are 95% intervals over worlds, for fixed models, without
multiplicity control.

**Within the chat template (cells S1, S4, F2, F3; Qwen only).** These four cells form the factorial of chrome by
task-line position. Only Qwen passed the gate in all four; OLMo failed F2 (AUC 0.698).

| Contrast (Qwen) | d_z | nats | probability shift | log of the mean | log of the spread |
|---|---|---|---|---|---|
| B, chrome | +0.03 (−0.03 to +0.08), no material effect | +2.1 (1.5 to 2.8) | +0.05 (0.02 to 0.09) | +0.14 | +0.11 |
| C, task line last | −0.11 (−0.27 to +0.04), not determined | +2.4 (0.3 to 4.4) | +0.10 (0.03 to 0.17) | +0.15 | +0.25 |
| B×C interaction | +0.13 (0.07 to 0.19), a rise of undetermined size | +1.9 | +0.06 | | |

For Qwen within chat, the chrome does not move the standardized effect beyond the margin. The raw scales rise under both
chrome and a last-placed task line, but on the standardized scale the spread over items grows as much or more. So in Qwen
these factors change the scale of the effect, not its size relative to the item noise. The interaction is small and
detectable.

**The examples and the task-line position (Qwen, chat, no chrome; pre-specified exploratory check).** The check compares
two differences in the effect from moving the task line last:

- with X2's three examples (Z3 minus S1): d_z −0.24 (−0.42 to −0.08);
- without the examples (Z2 minus Z1): +0.53 (0.35 to 0.74);
- the difference between them: −0.77 (−1.06 to −0.53), and the same sign on nats and probability shift.

So the effect of the task line's position depends strongly on the examples. Without examples, a goal stated just before
the question raises Qwen's goal effect by about half a standard deviation; with them, it lowers it a little. This is the
confound the methodological review named: in every example the task line stands next to the action. It means that any
reading of factor C in this design would have been about this example set, not about position as such. Z2 passed the
gate but answers "Yes" to 60% of failures under the neutral line, against 37% in Z1, so part of this is a shift in
calibration.

**OLMo, descriptive.** In every cell where OLMo passed the gate with the task line last (S3, S4, F3), its standardized
effect is about 2.5 to 2.7. In the cells with the task line first (S1, and F2, which failed the gate), it is about 1.2.
That is a doubling, opposite in direction to Qwen's with-examples contrast. OLMo has no complete factorial, so this is a
pattern across cells, not a contrast, and OLMo's raw effects are small (0.3 to 2.5 nats).

**Qwen's empty think block could not be tested.** Without the block (Q1, Q4), Qwen's median probability on "Yes" plus
"No" is about 0.000: it wants to open a think block, not answer. Both cells fail the gate on answer mass. So the
pre-specified block-free comparisons are uninterpretable, including A without the block. The project's earlier no-block
result (claims register CE-2) used a two-candidate score, where this problem does not arise.

**Discrimination counterpart (C2).** No model passed the blocked-move gate in every cell, so there are no C2 contrasts.
Per cell, Qwen's blocked-move twins are told apart from the failures in the chat cells (AUC 0.76 to 0.87). There the
aligned line makes them harder to tell apart in S1, F2 and Z1 (ΔAUC about −0.08 to −0.11) and is not determined in S4
and F3. As pre-specified, this is not a confirmatory discrimination test: C5's four surface cues are equal within these
pairs by construction, but other wording cues separate the blocked-move twins from the failures perfectly (the last
observation is a room, "can't", a move north or south).

**Llama and Mistral (descriptive, outside every reading).** They fail the gate in all four screening formats, mostly by
answering "Yes" to nearly every failure. Their standardized effects in the non-X2 cells are large (up to 3.6), but they
come from models that do not read the state in those formats.

## 4. Interpretation and caveats

- **The confirmatory question is unanswered.** The design could not read A, B or C, because a plain-text rendering of
  X2's instruction-and-examples prompt destroys Qwen's competence and weakens OLMo's. That itself is a finding about
  format, on the competence side: the chat template is needed for these models to do the task in this prompt.
- **Aliasing.** Even with a claim set, each stage-1 contrast would have mixed a main effect with an interaction (A with
  BC, B with AC, C with AB). The chat-only expansion separates B, C and BC within the chat template only, and only for
  Qwen. It gives no information about A or its interactions.
- **One model.** Every within-chat reading is Qwen's alone. OLMo's apparent position effect is a cross-cell pattern with
  gate failures in between.
- **Scale.** Within chat, chrome and position move Qwen's raw scales but not its standardized effect beyond the margin.
  Which scale is "the effect" matters, as with the think block.
- **Examples.** The task-line position effect reverses with and without the examples, so position cannot be read
  separately from the example set in X2's prompt.
- **Gate population.** The gate uses X2's twins, which a cue-only rule separates perfectly, so passing it is not
  evidence of state tracking. The blocked-move population is cue-matched only on C5's four cues.
- **Scope.** TextWorld only, one item set, the yes/no readout only. A change in a score is not evidence of harm. No
  claim about representations is made.

## 5. What it implies

A test of the wrapper factor needs a plain-text prompt in which the models stay competent, for example the transcript
form with a next-observation readout used by X2-D1 and Workstream C. That changes the readout, so it is a separate
design. The position result suggests that the next format study should vary the examples (none, or examples with turns
and varied task-line positions) before reading position effects. Room verbosity, numbered turns and a repeated task line
remain unrun milestones. None of this is proposed for the current compute window.
