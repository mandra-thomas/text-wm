# W2 run record

Design: [W2_format_acq_design.md](W2_format_acq_design.md). Branch `research/W2-format-acq`.

## Before the freeze (no model score exists)

- **Rate probe**, GPU job 7687915 (2026-12-11 05:46, L40S, 2.5 min, 0.04 GPU-h): throughput only. 1B training ran at
  about 7,900 tokens per second at 31 GB; it ran out of memory at a 16,384-token micro-batch before timing scoring.
- **Development CPU checks**, jobs 7688111 (crashed on an `inventory` action; fixed), 7688449 and 7688550 (all passed;
  the last with the final control encoding). Outputs in `W2/devout`, never read by a real job.
- **Simple cues on the competence items** (AUC, no model): object named in the history 0.965; object in the last
  observation 0.783; history length 0.623; verb alone 0.593.

## Freeze

Annotated tag `research-W2-design-frozen-2026-12-11` at 08e9caf. ICE checkout `research/W2/code`, clean, at the tag.
CPU check at the tag: job 7688719, 2 min 25 s; 14 unit tests and all 68 checks passed; `gates/data_gate.json` true
(`data/check.json` SHA-256 `c3296f63...`).

## Chain (submitted 2026-12-11 06:18 EST, `bash pace/W2_submit.sh chain`)

| Job | Name | What it does | Time limit | Starts after | Gates it checks itself |
|---|---|---|---|---|---|
| 7688787 | W2-stage0 | untrained 1B scores, engineering smoke, learning-rate sweep; writes the smoke and hp gates | 1:15 | nothing | data |
| 7688788 | W2-screenA | natural, absent, symbolic, format-only at seeds 1, 3, 5 | 3:15 | 7688787 | data, smoke, hp |
| 7688789 | W2-screenB | the same at seeds 2, 4, 6 | 3:15 | 7688787 | data, smoke, hp |
| 7688790 | W2-anchor | OLMo-2-7B, format-only control, seed 1 | 1:45 | 7688787 | data, smoke |
| 7688791 | W2-E1 | constant, randomized, object-free at seeds 1 to 4 | 2:45 | 7688788, 7688789 | data, smoke, hp, then computes and checks expand |
| 7688792 | W2-analysis | metrics and report (CPU) | 1:00 | 7688791, 7688790 | none |

All dependencies are `afterany`: a job whose gates have not passed exits without work. `--nice=300`; GPU jobs need an
H100 or H200. The ledger reservation is 12.25 GPU-h (the sum of the GPU limits), for 12.29 of 14 with the probe. That
leaves 1.71 for a retry, which covers stage 0 but not the anchor (1.75), a screening job or E1. Exact commands are in
`W2/jobs.txt` on ICE.

**Reading a run log.** Each log's `START` line prints the tag, commit and arguments. Runs the smoke's time plan dropped
print "not in the smoke plan; skipped".
