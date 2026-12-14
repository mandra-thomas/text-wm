# Handoff: Workstreams 5 and 6 (theory of learning from agent experience; iterated learning)

**Status: COMPLETE (2026-12-14).** A second, unattended cloud session finished the work the first session left
incomplete (2026-12-13). The work was CPU and writing only: no GPU, cluster, job submission or model download. Only the
branch `research/theory-agent-experience` was written to.

**Push status:** see the last section.


## What exists

**Notes**
- `theory_agent_experience.md`: formal model; Propositions A to E; classical versus open parts, with verified citations;
  predictions and comparisons in sections 4.1 to 4.6 and 5; limitations; candidate blind tests.
- `iterated_learning_dynamics.md`: the reduced-world loop (sections 1 to 3); the step-mixed collector with amplification
  and finite samples (section 5); W9's exact house loop (section 6).
- `theory_ae_preregistration_2026-12-14.md`: predictions committed before reading, with an addendum for the house loop.
- `review_theory_agent_experience_2026-12-13.md`: the first review, verbatim.
- `review_theory_agent_experience_2026-12-14.md`: the second review, verbatim, with a response table. It raised 3
  blocking and 15 non-blocking findings; all were accepted and fixed. The fixes have not been re-reviewed.

**Outputs**
- `theory_ae_scenarios.json`
- `theory_ae_planning_sweep.json`
- `theory_ae_length_comparison.json`
- `theory_ae_house_loop.json`

**Code** (in `wf/research/theory_ae/`)
- `model.py`
- `iterated.py`
- `scenarios.py`
- `prereg.py`
- `length_compare.py`
- `planning_sweep.py`: needs a checkout of `origin/research/DR3p` and scipy; run it as a script from that checkout.
- `house_loop.py`: about 30 min for the full run.

**Copied modules** (unchanged; their SHA-256 hashes match the source branches)
- `wf/research/house/` from DR3;
- `wf/research/dr/family.py` from DR3;
- `wf/research/iterated/` from W9 at 69f5fc7.

**Tests:** `tests/research/test_theory_ae.py`, 15 tests, under 1 s on one CPU (`python -m pytest -q
tests/research/test_theory_ae.py`).

## What the first session's handoff listed, and what happened to each item

| Item | Outcome |
|---|---|
| Planning comparison on DR3p | Done with DR3p's own planners and the shrinkage learner (section 4.5). The archived caches were not used: they are not on any branch. |
| B2 mixture curve | The privileged-share arms are B's (M25 to M75), not B2's. Done in section 5 via Proposition D. |
| Arm-specific leak weights | Done for the history-blind statistic (section 4.4). This is not blind: DR3's per-arm retry values were known. |
| Port of the iterated analysis to W9's house loop | Done (iterated note, section 6). |
| Collector whose coupling depends on the predictor | Done (section 5): the amplification case. |
| Finite-sample noise | Done (scenario S9, reduced world). |
| Comparison with W9's toy run | Not done on purpose: that run is labelled "not a finding" (lookup-table learner, 600 episodes, one seed). |
| Blind test of the side asymmetry by length | Done as a prediction written before reading (section 4.6). |
| Re-review | Done (one fresh reviewer, file paths only). |
| Literature | Verified, or marked as cited from memory. |

## Open items as the second session left them (status after the third session in brackets)

- The candidate blind tests in section 7 of the theory note. [Turned into executable tests; the CPU ones were run, the
  GPU one is written and not submitted; see the third-session section.]
- A probe-level test of the post hoc second-channel account of the step at length 1. It needs probe-level model
  outputs, which are archived, not committed. [Done from the archive: section 4.8.]
- The house loop with finite samples.
- A trained learner in the house loop, for which W9's spec gates any compute.

## Third session (2026-12-14b, local, laptop)

Started from 8c51b4a (the cloud commits, pushed by the owner). Pushed directly to `origin/research/theory-agent-experience`
(fast-forward only). Prediction records were committed **and pushed** before each comparison, so their order is on the
remote: 4c91bb2 (planning transplant; second channel), bd32c13 (profile law), 8862f96 (low-dose GPU test; formula moved out of a bullet in abf747d and a pre-data amendment added after the review, values unchanged).

**Added.**
- Theory note: Proposition F and its comparison with DR3 and B2 (section 4.4); section 4.7, planning from DR3p's archived
  cached predictions (transplant and profile law, both fail; a first-order derivation of why level shifts cancel);
  section 4.8, the second-channel test on DR3's archived probe-level scores (rule reads "second channel supported" on
  lengths 1 and 2, its size confounded with the base success rate in a post hoc check; not on 3 to 5); section 5, the exact privileged-share curve; section 7 rewritten as a table of
  executable tests; all citations verified with volumes and pages.
- Code: `wf/research/theory_ae/mixture.py`, `leak.py`; `scripts/research/theory_planning_transplant.py`,
  `theory_planning_compare.py`, `theory_profile_law.py`, `theory_second_channel.py`, `theory_mixture_curve.py`,
  `theory_second_channel_posthoc.py`, `theory_leak_compare.py`, `theory_lowdose_run.py`, `theory_lowdose_analysis.py`; `pace/research/theory_lowdose.sbatch`.
- Tests: `tests/research/test_theory_ae_tests.py` (6 tests); with the earlier file, 21 tests in about 2 s.
- Inputs copied unchanged: `notes/research/theory_ae_inputs/` (DR_datastats.json from DR3x, B2_exposure.json from B2).

**Reproducing the archive-based results.** They read the laptop archive
`text-wm-runs-archive/research_2026-12/` (DR3p `run_full`, DR3 `probes` and `runs/D`, B and B2 `probes`) and an export of
DR3p's code (`git archive origin/research/DR3p wf | tar -x -C DIR`, passed as `--code`). Each script's docstring has its
command. Run times on one laptop CPU: transplant 4 min, profile law about 15 min, second channel 20 s, curves 3 s.

**Open.** The low-dose GPU job (section 7, about 2.5 GPU-hours, not submitted; commands in the note). The new-platform
tests (a) and (c) need a backbone choice. The theory has no derived account of the second channel's steeper-than-exact dependence on
short histories (a probe set varying it at a fixed base rate, scored by DR3's existing adapters, would separate it from
a base-rate dependence) or of the anti-informed models' avoided planning cost.

## Push status (second session)

Every push from this cloud session was refused with HTTP 403: Claude has no GitHub access to this repository. This
applied to both `research/theory-agent-experience` and the fallback `claude/theory-agent-experience`. The commits exist
only in the session's container. They were also sent to the owner as a git bundle file through the session. To restore
them:

1. Download the bundle.
2. Run `git fetch <bundle> research/theory-agent-experience:research/theory-agent-experience`, or `git pull <bundle>`
   on that branch.
3. Push as usual.

Re-enabling access means reconnecting GitHub in claude.ai settings, or installing the Claude GitHub App on the
repository.
