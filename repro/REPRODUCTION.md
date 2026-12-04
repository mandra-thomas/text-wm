# Reproduction index for the course report

This maps every table, figure and major result of the course report ("When the Goal Changes the Prediction") to the code that produced it, the inputs it needs, the command, the expected output, the hardware and the approximate cost. All commands run from the top level of the extracted submission ZIP (or a clone) in the Python 3.11 environment of `repro/requirements-rq2.txt`, on Linux or macOS.

## Four levels, which are different things

| Level | What it means | Needs | Supported here |
| --- | --- | --- | --- |
| **A. Figure values from aggregate metrics** | read the reported numbers out of the committed metrics files in `notes/` | CPU, seconds | every study (`scripts/paper_figures/figure_values.py`, `scripts/paper_figures/SOURCES.md`) |
| **B. Statistics from per-item data** | rerun the study's analysis on stored per-item scores and compare every number with the committed metrics file | CPU, about 1–5 minutes per study | the headline test (README) and the study groups in `repro/secondary/` (table below); exceptions listed at the end |
| **C. Re-score the models** | run the models again on the same items to regenerate the per-item scores | GPU, model weights from Hugging Face (Llama models are gated), the recorded environments (`repro/environments/`) | code included (on `main`, or `repro/snapshots/` for six studies); not run for this submission |
| **D. Rerun complete experiments** | recollect items with the agent and the ALFWorld server, then score and analyse | GPU cluster, ALFWorld server and data (`notes/reproducing.md`) | code included; not run for this submission |

Level C reproduces scores exactly only in the same hardware and software environment. The headline scores were made on NVIDIA A40 GPUs (shards 0–2) and an L40S (shard 3); rescoring on other GPU types gave 6.10 and 1.64 nats instead of 6.121 and 1.646. Nothing is trained in this project, so there are no checkpoints to obtain or reproduce.

## One command for level B

```bash
# headline test (README, "Reproduce the headline result"), then:
python scripts/paper_figures/table1_values.py runs          # Table 1 rows 2-5 from the headline inputs
python scripts/paper_figures/fig2_score_distributions.py runs   # Figure 2 from the headline inputs
python repro/secondary/run_all.py                          # every secondary study group
```

`run_all.py` prints one line per group, `OK <group>: N compared, N match (...)`, and `k of k groups reproduce their committed metrics`; it exits non-zero if any group does not. Each group's `README.md` says exactly what it compares and what it leaves out.

## Report item → source

Runtimes are approximate, for a 16-core laptop CPU (Intel, macOS) with nothing else running; on 3 December, with all groups (and TextCraft's three rounds) running at once from a fresh extraction of the final submission ZIP, each took 10 to 37 minutes and all of them 38 minutes. Run one after another, `run_all.py` takes well over an hour (TextCraft alone about 80 minutes). "Exact" means every compared number is bit-identical; otherwise the largest relative difference is given (from floating-point library differences between the cluster's Linux and macOS).

| Report item | Level B command (CPU) | Code it reruns | Inputs | Expected output | Time |
| --- | --- | --- | --- | --- | --- |
| Table 1 row 1 (preregistered ΔL 6.12 / 1.65, intervals, Holm p, verdicts) | README, "Reproduce the headline result" (`python -m wf.runs rq2_analysis`, then `repro/compare_rq2_metrics.py`) | `wf/rq2.py` on main | `repro/rq2-headline-inputs.tar.gz` | `MATCH` (466 numbers) | ~1 min |
| Table 1 rows 2–5, 7 (standardized 1.02 / 0.85, share 0.88 / 0.83, +5.9 / +16.4 points, flips 5.9% / 19.7%, yes/no No→Yes 0.2% / 16.5%) | `python scripts/paper_figures/table1_values.py runs` | formulas of `scripts/qwen_audit/analyze.py` (point estimates) | headline inputs; `repro/secondary/alfworld-readouts/data/` | `table1_values: MATCH` | seconds |
| Table 1 row 6 (yes/no change 2.80 / 2.21); Section 5 example sets (6.10, 8.71, 6.20; 1.64, 2.21, 1.65); Figure 4 Qwen3 sizes | `python repro/secondary/run_all.py alfworld-readouts` | `wf/rq1v.py`, `wf/rq1x.py`, `wf/sizes.py`, `wf/rq1.py` on main | `repro/secondary/alfworld-readouts/data/` | 5,336 compared, all match (max 4.9e-16) | ~9–30 min |
| Figure 2 (score distributions) | `python scripts/paper_figures/fig2_score_distributions.py runs` | script | headline inputs | histogram coordinates as plotted | seconds |
| Section 5: 788 seen-without-object items (4.49 / 2.81); Table 2 starting layout (−66% / −71%), "ignore" note (9% / none), object-free description (61% / 92%); Appendix D written-prediction lean (Table 8); Appendix E injected errors (Table 9) | `python repro/secondary/run_all.py prereg-secondary` | `wf/audit.py`, `wf/rq1.py`, `wf/analysis/rq3_stats.py` on main | its `data/` and the headline inputs | 1,421 compared, all exact | ~2 min |
| Table 2 facts note (−25% / −2%), stated rules (+64% / +28%); Section 6 usefulness and wishful optimism (0.42; Mistral 1.82); mechanism battery 2 | `python repro/secondary/run_all.py alfworld-mechanism` | `wf/mech.py`, `wf/mech2.py`, `scripts/mech2_dx.py` on main | its `data/` and the headline inputs | 21,100 compared, all exact | ~5–10 min |
| Figure 3; Table 2 sentence rows (129% / 93%, denial −42% / −68%, listing 95% / 44%, homonym, description); "no single account" in 30 cells | `python repro/secondary/run_all.py lexsem` | `wf/lexsem_analysis.py` on main (frozen at `46e255b`, unchanged) | its `data/` | 289,577 of 289,615 match (max 1.0e-12); 38 interval endpoints of an uninterpreted arm flagged ill-conditioned (zero denominators), not counted | ~1–4 min |
| Section 6 controlled six-box world; Section 6 provenance (bridge); Section 7 post-training stages (Qwen3-8B, Llama-3.1-8B, Tülu 3) | `python repro/secondary/run_all.py late-controls` | `wf/bayesenv/`, `wf/bridge_analysis.py`, `wf/posttrain_analysis.py` on main | its `data/` | 35,509 compared, all match (max 1.0e-12); 3,212 post-training interval/p entries of 0/0 bootstrap ratios not compared (estimates compared) | ~4 min |
| Figure 4 lower half (wave B), wave A; Section 7 "across models"; Qwen3.5-9B base vs released | `python repro/secondary/run_all.py cross-model` | `wf/families.py` from snapshot `families-waveb-0ef4672` (wave B) and main (wave A) | its `data/` | 9,195 compared, all match (max 6.3e-16) | ~10 min |
| Section 6 τ-bench authorization (+2.30, removed −0.09, 24/24); Section 7 and Table 6 τ-bench rows | `python repro/secondary/run_all.py taubench` | `wf/tau/pipeline.py` (main), `wf/tau/families.py` (snapshot `tau-families-a078a8d`), `wf/tau/auth.py` (snapshots `tau-auth-f70b285`, `-a70e652`) | its `data/` | 10,163 compared, all match (max 1.1e-16) | ~4 min |
| Section 7 and Table 6 TextCraft rows (rounds 1–3) | `python repro/secondary/run_all.py textcraft` | `wf/textcraft/analysis.py` on main (round 1); `wf/textcraft/r2_analysis.py` from snapshot `textcraft-r2-4ccf84b`; `wf/textcraft/r3_analysis.py` and its environment check from snapshot `textcraft-r3-f0ac203` | its `data/` | 28,476 compared, all match (max 1.4e-12: 105 values differ in the last bits, from LAPACK, `erf` and set-order summation) | ~80 min alone (round 3 ~41 min); `recompute.py r1` ~2 min |
| Section 8 and Figure 5 (closed loop 67.1% / 39.6%, success −1.2 [−3.0, 0.0]; fixed menus; agent candidates; exposure 4.3%); Table 7 | `python repro/secondary/run_all.py verifiers` | `wf/optionc*.py` from snapshot `optionc-01cad81`; `wf/decisionsim.py`, `wf/decisionsim_agent.py`, `scripts/decisionsim_agent_exposure.py` on main | its `data/` | 28,774 compared, all exact | ~7 min |
| Table 10 (the preregistration verdicts) | the rows above for RQ2, RQ1 and RQ3 | | | | |

**Levels C and D for the same items.** Model scoring: `pace/rq2_score.sbatch` with `RQ2_RUN=<run>` for the ALFWorld scoring runs, and each study's own `pace/*_score*.sbatch` (on main or in its snapshot), one GPU per job (A40, L40S or A100; 4–40 GB), from about 1 GPU-hour (small studies) to 38 (TextCraft round 3); per-study costs are in the report's Appendix A ("Compute") and `notes/reproducing.md`, section 6. Full experiments add item collection (about 22 GPU-hours for ALFWorld, with the ALFWorld server) and, for the agent studies, a served agent (the injected-error study alone took 60.5 GPU-hours).

## What cannot be recomputed from per-item data in this archive

- **Word2World checkpoints.** Their outputs are excluded (licence unspecified), so their numbers cannot be recomputed: the Word2World rows of the written-prediction study, the Word2World arm of the post-training pilot (first-token −0.19, full −0.17, AUC 0.99) and Word2World's entries in the audit's first-token report.
- **Studies not packaged** (reported from aggregate metrics only, level A): the interpretability pilot (its activations are 8.4 GB), the thinking-mode probe beyond the ratio in the audit, the Qwen3-8B effect-size audits other than Table 1's rows, the post hoc Stage 1a runs of Gemma-2-9B, Llama-3.2-3B and Mistral-7B (`notes/decisionsim_dx.md`), the τ-bench and TextCraft follow-up diagnostics, the numerical-sensitivity analysis, and the cross-study provenance of the post-training lexical arms.
- **Values not compared inside packaged studies:** provenance blocks (paths, hosts, jobs), tokenizer and token-check reports written at scoring time, environment-check gates that read GPU records (their committed verdict is used, as in the original analysis), bootstrap intervals and p-values of ratios whose draws are 0/0 (lexsem: 38, post-training: 3,212; their estimates are compared), and fields that would carry text (chosen-action strings, written answers). Each group's README lists them, and each script prints them as `NOT COMPARED`.
- **Numerical environment.** A few hundred values differ from the committed ones in the last bits (at most about 1e-12 relative) because macOS and the cluster's Linux differ in `exp` and summation order; scripts state their tolerance (1e-9 relative at most). Where the order of a sum decides whether a bootstrap denominator is exactly zero, intervals can differ more; those are the values flagged above.

## Data in `repro/secondary/`

Each group's `data/` holds numbers and anonymous identifiers only: project item ids, ALFWorld game indices, condition, readout and model labels, derived categorical labels and stored scores at full precision. It holds no prompt, observation, action, task, generated text, recipe or database record. τ-bench ids are salted hashes; object names, where the analysis needs to match them, are salted hashes (they can be recovered by hashing ALFWorld's public object vocabulary, which is not a licensing or privacy concern). Outputs of the Word2World fine-tuned checkpoints, whose licence is "other", are excluded; every other scored model's licence places no restriction on sharing such numeric outputs (Apache-2.0; Llama 3.1/3.2 Community Licences, whose output clause concerns only training a distributed model; Gemma Terms of Use §3.3, "Google claims no rights in Outputs"), read on 2026-12-03. `data/SOURCES.json` in each group records the source run folders, their commits and the SHA-256 of every file read; `extract.py` is the script that built `data/` from the run folders (it needs the run archive, which is not distributed).
