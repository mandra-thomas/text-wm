# F2 (cue-free C2): run record

Design: `F2_cuefree_design.md`, frozen at `research-F2-design-frozen-2026-12-11` (95eaf9d). ICE folder: `research/F2`
(checkout `code/`, detached at the tag's commit). PACE ICE, account coc, QOS coc-ice, nice 0.

## Before the freeze (CPU; no model loaded)

| Job | What | Result |
|---|---|---|
| 7688338 | trial item build (480 worlds) | 1,920 items, no pair dropped |
| 7688412 | cue gate on the trial build | pass |
| 7688370 | tests and simulation, earlier version | cancelled when the analysis rule was restored |
| 7688487 | simulation (`F2_power_sim.json`) and tests | 25 tests passed |
| 7688844 | tests at cb45dc0 | 25 passed |

## Items

Job 7688926 at the tag. `items/items_f2.jsonl`, SHA-256
`791ec8285e97004958e822dc0f870e6987c46f8e5872455ed01a4026869532a0`, identical to the trial build's. TextWorld 1.8.0,
Python 3.11.18, Linux (`twenv/`).

## Chain, submitted 2026-12-11 (`pace/research/F2_submit.sh`)

| Job | Name | Dependency | Time limit |
|---|---|---|---|
| 7688994 | F2-cuegate (CPU) | none | 1 h |
| 7688995 | F2-smoke (L40S; 10 worlds, four models) | afterok 7688994 | 20 min |
| 7688996 | F2-smokegate (CPU) | afterany 7688995 | 1 h |
| 7688997 | F2-mainA (L40S; Qwen3-8B, Llama-3.1-8B-Instruct) | afterok 7688996 | 1 h 20 min |
| 7688998 | F2-mainB (L40S; Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct) | afterok 7688996 | 1 h 20 min |
| 7688999 | F2-analyse (CPU) | afterany 7688997 and 7688998 | 1 h |

Every job has `--kill-on-invalid-dep=yes`. The submitted environments were read back with `sacct --env-vars` and match.
Worst case 3.0 GPU-h, reserved in the shared ledger (cap 4).

**If a gate or job fails.** A failed cue gate or smoke gate is final: do not resubmit. An infrastructure failure
(node failure, preemption) allows one resubmission of the failed stage and everything after it, from `F2/code` at the
tag, with the same variables; scoring resumes from saved records. Record it here.

## Outcome (2026-12-11)

All six jobs COMPLETED; no retry. GPU time: smoke 4 min 44 s, mainA 51 min 8 s, mainB 45 min 16 s, together about 1.7
GPU-h. Analysis ended 09:33 EST. Results: `F2_results.md`; automatic report, verbatim: `F2_report.md`.
