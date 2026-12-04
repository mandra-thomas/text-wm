# ALFWorld readouts: yes/no question, object-free goal and example sets, Qwen3 size series

This folder recomputes three exploratory ALFWorld studies, on the same items as the headline test, from per-item
scores, with the studies' own analysis code on `main`, and checks every number against the committed metrics.

## What it backs

- `notes/rq1v_v2_metrics.json` (yes/no readout and counterfactual task; `wf/rq1v.py`): the report's Table 1 row
  "Yes/no score change" (Qwen3-8B 2.80, Llama-3.1-8B 2.21 nats, `<model>.yes_no.goal_effect_failures.delta_L_nats`).
  The neighbouring row "No→Yes flips" (0.2%, 16.5%) is **not** in this file; it comes from the model-families study
  (`notes/families_results.md`, `notes/cross_model_summary.md`) and is not covered here.
- `notes/rq1x_v2_metrics.json` (object-free goal, working actions, failure reasons; `wf/rq1x.py`), including the
  example-set-1 effect 6.10 / 1.64 nats (`<model>.named_goal`).
- `notes/rq1_v2_metrics.json`, `per_model.<Qwen3-8B, Llama-3.1-8B>.rq2_secondary`, the parts listed below,
  including `per_example_set`: the sentence "holds with each of three few-shot example sets (Qwen 6.10, 8.71, 6.20;
  Llama 1.64, 2.21, 1.65)" and its intervals and the SD across sets.
- `notes/size_v2_metrics.json` (Qwen3 0.6B to 32B; `wf/sizes.py`): the Qwen3 points of Figure 4 and the size slope
  behind "no monotonic trend with size".

## Command

From the top level of the repository or the extracted ZIP, in the environment of `repro/requirements-rq2.txt`:

```bash
python repro/secondary/alfworld-readouts/recompute.py            # everything (the four parts run in parallel)
python repro/secondary/alfworld-readouts/recompute.py rq1v rq1   # a subset of: rq1v rq1x size rq1
```

Expected last line (full run): `alfworld-readouts: 5336 compared, 5336 match (max relative difference 4.9e-16); <seconds> s`.
Per file: rq1v_v2 671, rq1x_v2 2111, size_v2 1582, rq1_v2 parts 972, all matching (most bit-identical, the rest within
5e-16 relative). It exits 0 only if every compared number matches. It also prints two `NOTE` lines: `main`'s
`cluster_bootstrap` adds an `n_dropped` count (0 here) that the analysis commit did not write, passed through into
`rq1v`'s `top_candidate_fails.difference`; it is reported and not compared.

Runtime is long because the analyses run thousands of pure-Python game bootstraps (2,000 resamples) and
permutation tests (1,000): on an Apple-silicon laptop the four parts took 38 minutes one after another (the size
series is the slowest part); run in parallel the wall time was 8.5 minutes (511 s). `rq1v` and `rq1` alone finish
sooner.

## How it works

`recompute.py` builds a temporary `runs/` folder: the item collection from `repro/rq2-headline-inputs.tar.gz` (the
12,987 items the analyses read; the archive's copy lacks only `hidden_state`, which these analyses do not read), the
committed `runs/FILED.txt`, and one folder per original scoring shard rebuilt from `data/` with the records in their
original order. It then runs `python -m wf.runs rq1v_analysis_v2`, `rq1x_analysis_v2` and `size_analysis_v2`
(the entry points and `wf/config/*.yaml` that produced the committed files, at commit 28b4d30; the analysis code
these use is unchanged in substance on `main`), and calls `wf.rq1._secondary` (the function that wrote
`rq2_secondary` in `rq1_v2_metrics.json`) on the rebuilt `rq1_score` records. Seeds, resample counts and game order
are the code's own, so intervals and p-values are compared too, not only point estimates. Comparison is exact, with
a relative tolerance of 1e-9 as a fallback (the maximum observed difference is printed).

## Data (`data/`)

One gzip'd CSV per scoring run, one row per score record: shard, model id, opaque item id (`t_NNNNNN`), condition,
game index (`valid_unseen/k`), and the four numbers the analyses read, `L`, `L_first` (`=` where it equals `L`
bit for bit, as for every one-token yes/no score), `p_success`, `first_mass`, at full stored precision (`c_hat` is
rebuilt as `L_first - L`, which is how it was computed; `extract.py` checks this for every record). No prompt,
observation, task, action or generated text. `rq1x_checks.csv.gz` holds the object-free manipulation check as
(model, salted hash of the object type, correct); the models' written answers are left out. `SOURCES.json` lists
every source file with its run folder, commit and SHA-256 (all equal to the hashes in the committed provenance).
`extract.py` built `data/` from the archived run folders (not needed by the grader).

## Covered and not covered

- Models: Qwen3-8B and Llama-3.1-8B-Instruct (few-shot), Qwen3-0.6B/1.7B/4B/8B/14B/32B. The two Word2World
  checkpoints' records in `rq1_score` are excluded (licence); none of the four compared blocks reads them, so no
  compared number is lost. (`rq1_v2_metrics.json`'s W2W blocks, its asymmetry A and H1 results, which need written
  predictions, are outside this folder.)
- Not compared: the values of `manipulation_check.wrong` in `rq1x_v2_metrics.json` (the models' written answers;
  the list of objects answered wrongly is compared), `rq2_secondary.full_state`, `.ignore_goal` and the full-state
  and ignore-the-goal arms' `mean_p_success` in `rq1_v2_metrics.json` (those arms are not in `data/`), and every
  `provenance` block.
