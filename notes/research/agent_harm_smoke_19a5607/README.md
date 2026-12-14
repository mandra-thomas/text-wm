# Agent-harm smoke checks (commit 19a5607, job 7644794)

Copied from ICE (`research/AH/runs/`) on 2026-12-09, before the smoke gate (7644798) and the A/A comparison (7644799) ran; the A/A rerun (7644795) was still queued. The smoke readout itself is committed to `agent_harm_design.md` after the gate, as the design requires.

- `label_check.json`: labels of 154 smoke candidates replayed in the environment; 154 agree (G0 needs at least 99%).
- `cache_check.json`: cache replay on game train/1856 across all 18 arms; `ok: true`.

The smoke loop wrote 36 episodes (2 train games × 18 arms) with no episode errors and no format errors.
