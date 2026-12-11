# W2 run record

Design: [W2_format_acq_design.md](W2_format_acq_design.md). Branch `research/W2-format-acq`.

## Before the freeze (no model score exists)

- **Rate probe**, GPU job 7687915 (2026-12-11 05:46, L40S, 2.5 min, 0.04 GPU-h): throughput only. 1B training ran at
  about 7,900 tokens per second at 31 GB; it ran out of memory at a 16,384-token micro-batch before timing scoring.
- **Development CPU checks**, jobs 7688111 (crashed on an `inventory` action; fixed), 7688449 and 7688550 (all passed;
  the last with the final control encoding). Outputs in `W2/devout`, never read by a real job.
- **Simple cues on the competence items** (AUC, no model): object named in the history 0.965; object in the last
  observation 0.783; history length 0.623; verb alone 0.593.
