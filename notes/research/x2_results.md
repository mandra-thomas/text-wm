# X2 results: the goal effect and its discrimination cost in TextWorld and ALFWorld (2026-12-09)

**Status.** Frozen exploratory run, with a pre-specified primary family, of the design frozen at `research-X2-design-frozen-2026-12-08` (`notes/research/x2_design.md`,
deviations X2-D1 and X2-D2), run from 3b3bee3 (the notes-only descendant carrying the smoke readout). Full runs: jobs
7658558 (TextWorld) and 7658559 (ALFWorld); analysis job 7658560. Outputs: ICE `research/X2/` (metrics:
`analysis/metrics.json`), copied off with checksums to `text-wm-runs-archive/research_2026-12/X2/` (manifest
`MANIFEST_X1_X2_2026-12-09_1347.sha256`). Cost: about 1.5 GPU-h (45 and 47 min), under the 11 GPU-h cap.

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
| Llama-3.1-8B-Instruct | fail: answers "succeeds" for 99.7% of failures under the neutral line (AUC 0.72) | fail (AUC 0.55) | no |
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

## 5. Numbers behind the readings (R2, mean over Qwen and OLMo; 95% intervals from the joint world or game bootstrap)

| | TextWorld | ALFWorld stratum |
|---|---|---|
| C1, standardized | 1.25 (1.16 to 1.36) | 1.26 (1.10 to 1.46) |
| C1, nats | 6.9 (6.1 to 7.7) | 6.2 (5.1 to 7.3) |
| C1, probability shift | 0.18 (0.14 to 0.21) | 0.25 (0.20 to 0.30) |
| C2, AUC change | −0.039 (−0.056 to −0.023) | +0.055 (0.011 to 0.100) |
| C2, D | +0.59 (0.48 to 0.70) | −0.11 (−0.24 to 0.02) |
| Swapped-line AUC | 0.80 | 0.64 |
| Within-pair margin change | −0.53 (−0.63 to −0.43) | +0.29 (0.16 to 0.41) |

The goal's effect on failures has close point estimates in the two item sets (1.25 and 1.26, with overlapping intervals; no equivalence test was pre-specified, so they are not shown to be equal). Its effect on discrimination is not: in
TextWorld the goal makes twins and mention-matched failures harder to tell apart (a cost), while in ALFWorld the
interval points the other way and does not reach a label.

**The ALFWorld stratum is scale-dependent.** In raw size the goal moves the mention-matched failures more than the
twins: 6.18 nats against 4.55, a difference of +1.63 (0.39 to 2.80), the direction of a cost. Yet the AUC change
favours successes (+0.055) and D points the same way. The two scales disagree, so ALFWorld's C2 has no single
direction. In TextWorld both scales agree on a cost (failures 6.89 nats against twins 3.63, +3.27, 2.43 to 4.17).

## 6. Per model (exploratory)

| Model | TextWorld C1 | TextWorld AUC change | ALFWorld C1 | ALFWorld AUC change |
|---|---|---|---|---|
| Qwen3-8B | 1.30 (13.5 nats) | −0.051, cost | 0.95 (11.4 nats) | −0.024, not determined |
| OLMo-2-1124-7B-Instruct | 1.20 (0.3 nats) | −0.028, cost | 1.57 (1.0 nats) | +0.135, favours successes |
| Llama (not competent) | 0.37 | +0.071 | 1.72 | +0.210 |
| Mistral (not competent) | 1.09 | +0.006 | 2.05 | +0.246 |

Within the claim set the two models agree on TextWorld (both a cost) and differ on ALFWorld.

**Descriptive strata** (R2, claim set). TextWorld C1 is 1.26 to 1.50 across history-length bands and 1.21 to 1.32 by
steps the twin adds; its AUC change is negative in every band (−0.02 to −0.06). In ALFWorld the plain pick-and-place
lines (66 pairs) give C1 1.68 and an AUC change of +0.15, the state-adjective lines (77) 1.03 and −0.03. The full
ALFWorld set (327 pairs, all task kinds) reads C1 positive (1.19) and C2 favours successes. TextWorld's completing
failures (a `put` while not holding the object, 223 items, no twins) show C1 on the yes/no readout of 0.83 to 1.72
across all four models.

## 7. Interpretation and what it implies

**What agrees:** a goal naming the action's object makes both item sets' models predict success for actions their
history proves will fail, with close standardized estimates (1.25 and 1.26; not tested for equality), and this survives the swap-mention control. **What
does not agree:** whether that comes with a discrimination cost. TextWorld shows a cost; ALFWorld does not, and X1 (on
ALFWorld's original failures) found none either. Under the design's rule a difference between the item sets cannot be
attributed to the environment, so C2 across generators is unresolved. Two limits: only two of four models are
competent in both item sets in this format (Llama and Mistral answer "succeeds" to nearly every TextWorld failure), and
the ALFWorld stratum is small (143 pairs, 51 games). The raw-transcript arm (X2-D1, `research/X2-D1-tx`,
`notes/research/x2_d1_tx_results.md`) is descriptive and does not change this reading.
