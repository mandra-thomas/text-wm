# F3 run record

Design: `F3_belief_design.md`. ICE checkout `/storage/ice1/2/1/gmat3/research/F3/code`.

## Before the freeze (CPU only; no F3 score)

- 7688580: tokenizer checks and tests at 872cf5b, pass. 7689143: cancelled (malformed script). 7689148: tests and the
  planted-world simulation at fbb7e3a, pass.
- 7689364: the 38 tests at abbd611 in the job environment (torch 2.14.1+cu126, transformers 5.23.0), pass.

## The chain (submitted 2026-12-11 06:41 EST)

Tag `research-F3-design-frozen-2026-12-11` (abbd611), from the ICE checkout at the tag:
`bash pace/research/F3_submit_chain.sh`. Account coc, QOS coc-ice, nice 0. Ledger reservation 3.50 GPU-h (worst case), made
before submission; cap 4.

| Job | Id | Partition, time limit | Depends on |
|---|---|---|---|
| F3-smoke (three arms, 8 pairs per item set) | 7689419 | ice-gpu (L40S), 0:15 | none |
| F3-gate | 7689420 | ice-cpu, 0:15 | afterany 7689419 |
| F3-main-qwen_block | 7689421 | ice-gpu (L40S), 1:05 | afterok 7689420 |
| F3-main-qwen_plain | 7689422 | ice-gpu (L40S), 1:05 | afterok 7689420 |
| F3-main-olmo | 7689423 | ice-gpu (L40S), 1:05 | afterok 7689420 |
| F3-analysis | 7689424 | ice-cpu, 0:45 | afterany 7689421, 7689422, 7689423 |

The ICE checkout must stay at the tag while these jobs are queued. If an arm fails the gate its main job exits without work:
release 1.083 GPU-h per such arm in the ledger.

## Outcome (2026-12-11)

| Job | Id | State | GPU time | Ran (EST) |
|---|---|---|---|---|
| F3-smoke | 7689419 | completed | 0:04:26 | 07:37 to 07:41 |
| F3-gate | 7689420 | completed: pass, all three arms | none | 07:42 |
| F3-main-qwen_block | 7689421 | completed | 0:51:28 | 10:39 to 11:30 |
| F3-main-qwen_plain | 7689422 | completed | 0:47:21 | 10:39 to 11:27 |
| F3-main-olmo | 7689423 | completed | 0:46:05 | 10:53 to 11:39 |
| F3-analysis | 7689424 | completed | none | 11:39 |

2.49 GPU-h in all (reserved 3.50, cap 4). 116,784 scores, complete; no retry, no deviation. X2's stored scores reproduced
exactly by both chat arms. ICE folder 178 MB.

**Result:** all six cells "not assessable (competence)"; E1 and E2 are not read (`F3_results.md`, automatic report
`F3_report.md`).

# F3b run record (post hoc, exploratory follow-up; `F3b_location_design.md`)

- 7692451 (CPU, 30 min): engine check of the added step, 1,316 of 1,316 items as expected (`F3/f3b/check_*.jsonl`).
- 7692707 (CPU): 66 tests (F3 and F3b) and the real tokenizers' A/B check at ffdb38e, pass.

Submitted 2026-12-11 12:24 EST at tag `research-F3b-design-frozen-2026-12-11` (ffdb38e), from `research/F3/code_f3b`
(`pace/research/F3b_submit.sh`). Ledger reservation 0.92 GPU-h, made first.

| Job | Id | Partition, limit | Depends on |
|---|---|---|---|
| F3b-gpu (three arms, both stages) | 7692746 | ice-gpu (L40S), 0:55 | none |
| F3b-analysis | 7692747 | ice-cpu, 0:20 | afterany 7692746 |

The checkout `code_f3b` must stay at the tag while these are queued.

F3b outcome: 7692746 completed in 42:26 (12:46 to 13:28 EST), 7692747 completed; 0.71 GPU-h (reserved 0.92). 34,216 scores,
complete; F3 reproduced exactly; no retry, no deviation. Results: `F3b_results.md`, automatic report `F3b_report.md`.
