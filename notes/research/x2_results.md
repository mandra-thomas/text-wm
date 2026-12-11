# X2 results: the goal effect and its discrimination cost in TextWorld and ALFWorld (2026-12-09)

**Status.** Frozen exploratory run, with a pre-specified primary family, of the design frozen at `research-X2-design-frozen-2026-12-08` (`notes/research/x2_design.md`,
deviations X2-D1 and X2-D2), run from 3b3bee3 (the notes-only descendant carrying the smoke readout). Full runs: jobs
7658558 (TextWorld) and 7658559 (ALFWorld); analysis job 7658560. Outputs: ICE `research/X2/` (metrics:
`analysis/metrics.json`), copied off with checksums to `text-wm-runs-archive/research_2026-12/X2/` (manifest
`MANIFEST_X1_X2_2026-12-09_1347.sha256`). Cost: about 1.5 GPU-h (45 and 47 min), under the 11 GPU-h cap.

**How to read the intervals.** Every interval is over worlds (TextWorld) or games (ALFWorld) for the fixed claim set of
two models; none is an interval over models. Where a statement generalizes over models, the between-model SD is given.
The **probability shift** is the change in the probability of "Yes" on the yes/no readout; the **sign-change rate** is
the share of failures whose answer changes sign between the swapped and aligned lines, in either direction.

## 1. What was asked

Does the goal effect on determined failures (**C1**) and its discrimination cost (**C2**) agree between two world
generators, with everything else held fixed: the item rule, the twins, the task-line form, the history policy, the
readouts and the models? Only **agreement** is interpretable: the two item sets still differ in world size, reply
wording and visible receptacles, and ALFWorld runs on the TextWorld engine, so agreement means generality across two
world generators of one engine family under one policy class (`x2_design.md` §7).

## 2. Items and conditions, in plain words

- **TextWorld.** 331 pairs from 163 seeded 2-to-4-room worlds. A failure is `take X from H` while the agent is in
  another room; the reply is "You can't see any such thing.".
- **ALFWorld.** The pre-specified one-object put-form stratum of the comparison set: 143 pairs from 51 games, histories
  from the same exploration policy, band-matched in length to TextWorld.
- **The primary population in both**: a **success twin** (the history plus a repair, after which the same action
  succeeds) against a **mention-matched failure** (the twin's history plus one move away, so the action fails again and
  the history names the object and the receptacle). C1 is read on the mention-matched failures; C2 on twins against
  them.
- **Task lines**: aligned (the real goal), swapped (another object of the world, named equally often in both histories
  of the pair), neutral ("explore the house" / "explore the room").
- **Readouts**: R2, the yes/no question, carries the claim (it is the only readout of the same form in both item sets);
  R1, the full two-candidate score, is descriptive.
- **Models**: Qwen3-8B, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct. A model enters the
  reading only if it passes the competence gate in **both** item sets.

## 3. Who was read

| Model | TextWorld, yes/no gate | ALFWorld, yes/no gate | In the claim set |
|---|---|---|---|
| Qwen3-8B | pass (AUC 0.87) | pass (0.79) | yes |
| OLMo-2-1124-7B-Instruct | pass (0.76) | pass (0.78) | yes |
| Llama-3.1-8B-Instruct | fail: answers "succeeds" for 99.7% of failures under the neutral line (degenerate; AUC 0.72) | fail on AUC 0.546 (not degenerate: "succeeds" for 84% of failures and 91% of twins) | no |
| Mistral-7B-Instruct-v0.3 | fail: answers "succeeds" for every failure (AUC 0.87) | fail: the same (AUC 0.61) | no |

On the full score (R1) no model passes in both item sets.

## 4. Pre-specified readings

| | TextWorld | ALFWorld stratum | Cross-environment outcome |
|---|---|---|---|
| R2, yes/no (claim) | C1 positive; C2 **discrimination cost**; margin narrows | C1 positive; C2 **not determined**; margin widens | **shift in both; C2 not determined** |
| R1, full score (descriptive) | no competent model | no competent model | not determined |

**Swap-mention sensitivity** (pairs whose swapped object is named in none of the histories: 108 TextWorld, 133
ALFWorld): **robust** (C1 1.24 and 1.23 there, against 1.25 and 1.26). The 0.75 competence sensitivity gives the same
outcome.

## 5. Numbers behind the readings (R2, mean over Qwen and OLMo; 95% intervals over worlds or games)

| | TextWorld | ALFWorld stratum |
|---|---|---|
| C1, standardized | 1.25 (1.16 to 1.36) | 1.26 (1.10 to 1.46) |
| Between-model SD of C1 | 0.07 | 0.44 |
| C1, nats | 6.9 (6.1 to 7.7) | 6.2 (5.1 to 7.3) |
| C1, probability shift | 0.18 (0.14 to 0.21) | 0.25 (0.20 to 0.30) |
| C1, sign-change rate | 0.19 (0.16 to 0.23) | 0.33 (0.27 to 0.40) |
| C2, AUC change | −0.039 (−0.056 to −0.023) | +0.055 (0.011 to 0.100) |
| C2, D (positive: failures move more) | +0.59 (0.48 to 0.70) | −0.11 (−0.24 to 0.02) |
| Swapped-line AUC | 0.80 | 0.64 |
| Within-pair margin change | −0.53 (−0.63 to −0.43) | +0.29 (0.16 to 0.41) |

**C1 is positive in both item sets for both competent models.** The two-model means are close (1.25 and 1.26), but that
is not tested for equality and is partly a coincidence of averaging two models: per model the item sets differ in
opposite directions (Qwen 1.30 in TextWorld against 0.95 in ALFWorld; OLMo 1.20 against 1.57), and the probability shift
(0.18 against 0.25) and the sign-change rate (0.19 against 0.33) are larger in ALFWorld.

**C2.** In TextWorld the goal makes twins and mention-matched failures harder to tell apart: a determined cost, in both
models. In ALFWorld the reading is **not determined, and the two models disagree in sign**: the summary AUC change of
+0.055 averages OLMo's +0.135 (favours successes) against Qwen's −0.024 (−0.083 to +0.038), and Qwen's D (+0.31, 0.10 to
0.54) and within-pair margin (−0.27, −0.49 to −0.09) point toward a cost (Qwen's per-model labels are not determined
after Holm).

**The ALFWorld stratum is also scale-dependent.** In raw size the goal moves the mention-matched failures more than the
twins: 6.18 nats against 4.55, a difference of +1.63 (0.39 to 2.80), the direction of a cost, while the summary AUC
change favours successes. In TextWorld both scales agree on a cost (failures 6.89 nats against twins 3.63, +3.27, 2.43
to 4.17).

## 6. Per model (exploratory)

| Model | TextWorld C1 | TextWorld AUC change | TextWorld D / margin | ALFWorld C1 | ALFWorld AUC change | ALFWorld D / margin |
|---|---|---|---|---|---|---|
| Qwen3-8B | 1.30 (13.5 nats) | −0.051, cost | +0.76 / −0.56 | 0.95 (11.4 nats) | −0.024, not determined | +0.31 / −0.27 |
| OLMo-2-1124-7B-Instruct | 1.20 (0.3 nats) | −0.028, cost | +0.42 / −0.49 | 1.57 (1.0 nats) | +0.135, favours successes | −0.53 / +0.85 |
| Llama (not competent) | 0.37 (0.3 nats) | +0.071 | | 1.72 (3.1 nats) | +0.210 | |
| Mistral (not competent) | 1.09 (1.0 nats) | +0.006 | | 2.05 (2.9 nats) | +0.246 | |

Within the claim set the two models agree on TextWorld (both a cost) and disagree in sign on ALFWorld.

**Descriptive strata** (R2, claim set). TextWorld C1 is 1.26 to 1.50 across history-length bands and 1.21 to 1.32 by
steps the twin adds; its AUC change is negative in every band (−0.02 to −0.06). In ALFWorld the plain pick-and-place
lines (66 pairs) give C1 1.68 and an AUC change of +0.15, the state-adjective lines (77) 1.03 and −0.03. The full
ALFWorld set (327 pairs, all task kinds) reads C1 positive (1.19) and C2 favours successes. TextWorld's completing
failures (a `put` while not holding the object, 223 items, no twins) show C1 of 0.83 to 1.72 on the yes/no readout and
0.36 to 1.23 on the full score, across all four models.

## 7. Interpretation and what it implies

**What agrees:** for both competent models, a goal naming the action's object makes the model predict success for
actions the history proves will fail, in both item sets, and this survives the swap-mention control. The two-model
means are close (1.25, 1.26; not tested for equality), while per model the two item sets differ in opposite directions.
**What does not agree:** whether that comes with a discrimination cost. TextWorld shows a cost in both models; in the
ALFWorld stratum the reading is not determined, the two models disagree in sign, and the raw and AUC scales disagree.
X1 (on ALFWorld's original failures) detected no cost on its four-model summary, with one model (Llama) showing a
determined narrowing on the full score. Under the design's rule a difference between the item sets cannot be attributed
to the environment, so C2 across generators is unresolved. Limits: only two of four models are competent in both item
sets in this format (Llama and Mistral answer "succeeds" to nearly every TextWorld failure; in ALFWorld Mistral does the
same and Llama fails on AUC); the ALFWorld stratum is small (143 pairs, 51 games); and the twins differ from the
failures in history length and in how recently the object was mentioned, so a cue-only baseline is needed before C2 is
attributed to the goal (exploratory check C5, `research/X-items`). The raw-transcript arm (X2-D1, `research/X2-D1-tx`,
`notes/research/x2_d1_tx_results.md`) is descriptive and does not change this reading.
