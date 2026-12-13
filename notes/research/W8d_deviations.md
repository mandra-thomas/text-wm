# W8d: deviations from the frozen design

Append-only, dated. Each entry is written before any affected result is read.

## W8d-D1 (2026-12-13, about 01:20 EST): the planner is resumed with a longer limit and stop time

*Written before the resumed units ran. The coordinator has not opened the analysis that job 7711190 wrote on the
partial units (`run1/analysis/`); it will be overwritten by the resumed job's analysis.*

**What happened.** W8d-lm 7711190 (one H200) ran 2 h 27 min 42 s. Its smoke and both gates passed. Each threshold unit
on W8's configuration took 1,119 to 1,224 s, against the design's 98 s × 3.1 to 4 = 304 to 392 s (section 10): a factor
of about 12 over W8c's 1B rate, not 3.1 to 4. By the 145-minute stop, seeds 3, 4 and 5 (P and PR) and P seed 6 had
finished; PR seed 6, P and PR seeds 7 and 8, and all six P value-of-information units were not run (stop time). As it
stood, S1 had 3 complete seeds (minimum 5) and S3 none: both would be *not computed*. This is a costing error, not a
failed gate.

**Decision.** The coordinator presented four options to the owner, who was present; the owner chose (about 00:25 EST)
to complete W8d: the remaining threshold units and the six P value-of-information units.

**Change.** None to code or design. The resume is the one section 10 provides: the same run folder and commit
(9c6fb54, tag `research-W8d-design-frozen-2026-12-12`), finished units skipped, smoke and gates rerun, coordinator's
decision. Only the job's limits change: one H200, limit 5 h 15 min, `STOP_MIN=272`, `--deadline` Dec 16 17:00;
reservation 5.25 GPU-hours in the ledger. Expected time: about 10 minutes of smoke and gates, 5 threshold units at about
20 minutes, 6 value-of-information units at about 16 to 32 minutes (from the 7B smoke's rate; W8c's 1B unit took 442 s
at 500 episodes), analysis: about 3.5 to 5 hours. If a value-of-information unit does not start before the stop time,
it is the highest seed's and it is listed (section 10). The W8 run order (threshold units before value-of-information
units) is unchanged.

## W8d-D2 (2026-12-13, recorded AFTER the results were read): an analysis defect in two secondary readings

*Unlike W8d-D1, this entry was written after the results were read; it is recorded here so the deviations file lists
every departure from the design, with its timing stated.*

`wf/research/w8d/analysis.py` (frozen at 9c6fb54) applies `MARGIN = 2.0`, which is in points of expected success, to the
first-action take share, which is stored as a fraction between 0 and 1. The reading therefore can never be "not
determined": the automatic reading "no difference" for the overall share and for the share in the empty-look prefix
stratum is a units artefact. Read at 2 percentage points, as the design intends, both rows are *not determined* (overall
90% interval −5.6 to +4.7 percentage points). The results note gives both readings, labels the automatic one as the
artefact, and sets that prediction's verdict to "not established". The code was not patched. The primary tests S1 and
S3 and every other reading are unaffected. Found by the results writer and its independent reviewer.
