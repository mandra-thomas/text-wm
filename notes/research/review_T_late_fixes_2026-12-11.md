# Fresh review of Study T's late fixes (tag research-T-design-frozen-2026-12-11, ef2ec90)

(Saved verbatim from a fresh independent reviewer, 2026-12-11, while the chain waited in the queue; no T score existed.
Scope: `git diff 1ade1d87..ef2ec90`.)

**Verdict: no real bug. Leave the jobs queued.** Smoke 7689842 and mains 7689843 and 7689844 were still pending when I last checked. I computed no aligned-minus-swapped contrast on stored scores.

## What I checked, and how
1. **Second pairing (ran on the real items).** There are 331 pairs in each of cb, ceq and count. All 331 cb pairs end in 3 vs 2 `inventory` steps with equal length. All 331 ceq pairs end in 2 vs 2 with the success one step shorter. Task lines, action, candidate replies and game match within every pair. The cue AUCs printed in LIMIT reproduce. In `family`, p-values are the larger of the two pairings, and blocked tests enter Holm at p = 1. E1 and E3 need both pairings to agree.
2. **Ceiling rule.** E1 checks the neutral AUC, E3 the aligned and swapped AUCs, at both checkpoints and on both pairings. The suffix breaks no string match: `_cls` and `combined` use prefixes or the "negligible" substring. The exact match `r in ("higher","lower")` applies only to `c1_dz`, which never gets the suffix. Format dependence uses E2 only.
3. **Strict readout.** Arithmetic is right. The dry-run log (job 7689683) shows decision index 1 on every TextWorld item and 0 on every ALFWorld and A-format item. A missing next token is guarded. `_full_beside` keys match.
4. **GPU job (traced, not executed).**
   - Normal, refused and smoke paths are sound. The subshell does not run the parent's EXIT trap, and `python3` (3.9) only parses JSON.
   - `sacct --env-vars` on main A shows `T_UNITS` and no `T_LIMIT`. I did not check main B, but the same script submitted it.
   - Even with a leaked `T_LIMIT`, scores go to `smoke/`, and the analysis reads only `runs/`.
   - The ICE checkout is clean at ef2ec90. The train environment's torch, transformers and peft match the assert.
5. **Submission scripts.** `sacct -S 2026-12-11T07:00:53` exits 0. `ice-cpu` has `AllocNodes=ALL` and an 18 h limit, so the 8 h analysis fits. Lock, marker, dependency and retry logic are sound. The train environment works on `ice-cpu` (the dry run used it). *Not verified:* a live `sbatch` from a GPU node; if it fails, `ANALYSIS_NOT_SUBMITTED` stays in place.
6. **Partial data (ran, b = 20, real items with synthetic scores).** Cases: nothing scored; job B missing; one checkpoint missing; truncated, one-row and empty score files plus a missing item set; and everything. `run`, `reproducibility`, JSON and report all finish. I called these functions directly, not `main()`. `reproducibility` ran with no X2 files; I only confirmed that ICE's X2 files have the fields it reads. Timing extrapolates to about 27 minutes for 4,000 draws on the laptop, far below 8 h.

## RISK (no cancellation needed)
- **Do not move the ICE checkout until the smoke has started.** The smoke requires HEAD == tag (`T_gpu.sbatch`). The laptop branch is already one notes commit ahead (783345e). Pulling it on ICE now would make the smoke refuse, and both mains would then do no work.
- **Job A can be dropped whole** if its projected primary part exceeds 2.55 h (`T_smoke_gate.py`). The rate comes from only 9 to 18 items, including first-pass warm-up, and the base's slowest load is charged five times. My pessimistic estimate (600 s cold loads plus 0.1 s/item warm-up) is about 2.45 h, so it should pass. Check `stop_rule` in `gates/smoke_gate_<job>.json`.

## MINOR (post-hoc; do not resubmit)
- `_fam_table`: E1's co-scales (neutral gap, Brier) lack the † that LIMIT says they carry.
- At the ceiling, E3 "higher/lower [an AUC is at the ceiling]" still counts as determined in `combined`, as the design specifies. The probit scale is steep there, so a few pairs can drive the reading. Treat such readings cautiously.
- `T_metrics.json` contains bare `NaN`: Python reads it, strict JSON parsers do not.
