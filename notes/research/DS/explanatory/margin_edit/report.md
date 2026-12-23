# Margin-edit splice on logged DepDAG states (Qwen3.5-9B)

Exploratory and post hoc. The class split was chosen after the closed-loop results were seen, on states that had already been inspected. One model, Qwen3.5-9B. Numbers are from `metrics.json` in this folder.

## Question

The goal line raises Qwen3.5-9B's failing selections on logged DepDAG confirmatory states by `+0.507` per episode under policy pv10 (aware `1.573`, blind `1.067`; 150 games, 1,031 states). The policy executes the first candidate whose log-odds clear the 10% false-positive threshold, and the first proposed candidate if none clears it. Which error class carries that gap: feasible actions the goal line pushes below the threshold (suppression), or infeasible actions it pushes above it (inflation)?

`interventions/` answered this with a raw copy: the blind log-odds were copied onto the selected candidates and the state was re-decided at the aware threshold. The aware threshold (`1.484` nats) is higher than the blind one (`0.516`). A suppressed candidate is by definition above the blind threshold, but most stay below the aware one after the copy: 296 of the 338 suppressed useful candidates were still rejected. The raw copy therefore barely restores suppressed actions, and its `−0.040` says little about suppression.

The margin edit restores each selected candidate to its goal-blind margin, log-odds minus the blind threshold, and leaves every other candidate at its aware margin. It is the same edit as the closed-loop `corr_suppression` and `corr_inflation` arms (`dscl_depdag/metrics.json` on research/paperA-downstream). The reference is the unedited goal-aware verifier; each delta is edited minus unedited. Each sham restores the same number of candidates per state, drawn at random, with the same edit (20 draws, mean).

## Result

Failing selections per episode, yes/no question format, delta versus the unedited verifier (95% whole-game bootstrap, 2,000 resamples):

| candidates restored | n | margin edit | margin sham | raw copy |
|---|---:|---:|---:|---:|
| suppressed useful | 338 | `−0.593` [−0.707, −0.473] | `−0.180` | `−0.040` |
| suppressed feasible, not useful | 396 | `−0.273` [−0.367, −0.187] | `−0.080` | `−0.013` |
| all suppressed feasible | 734 | `−0.693` [−0.833, −0.553] | `−0.254` | `−0.053` |
| inflated infeasible | 138 | `−0.280` [−0.373, −0.200] | `−0.077` | `−0.280` |

Restoring suppressed feasible actions to their blind margin removes `0.693` failing selections per episode, more than the whole `+0.507` gap; the edited policy fails `0.880` per episode, below the blind verifier's `1.067`. Restoring inflated infeasible actions removes `0.280`. Both remove more than a count-matched random restoration (`0.254` and `0.077`). The inflated arm is identical under both edits, because an inflated candidate lies below the blind threshold, hence below the aware one, either way.

The class deltas are not shares of the gap and do not add to it. Each edit leaves every other candidate at its aware margin, so it also changes which later candidate in the list is executed.

The question-free outcome format (B1 scores, same states, its own thresholds `0.906` and `1.922`) gives the same ordering: gap `+0.433`; margin edits `−0.567` (suppressed useful, 264), `−0.160` (feasible not useful, 162), `−0.640` (all suppressed feasible, 426), `−0.180` (inflated, 106). Shams were not computed for this format.

An independent re-implementation (`scripts/derive.py`, numpy bootstrap with seed 7) reproduces every point estimate and candidate count exactly. Its interval ends differ from `splice.py`'s in the third decimal (for example `−0.727` against `−0.707` for suppressed useful).

## Reading

On logged states, under the edit used in closed loop, suppression carries more of Qwen3.5-9B's failing-selection gap than inflation does. This agrees in direction with the closed-loop result, where restoring suppressed feasible actions lowered the interaction count and restoring inflated ones did not detectably change it. The earlier reading that restoring suppressed useful actions "barely moves the fail bit" came from the raw copy and does not hold.

Limits: logged states only, so the successor states a different action would reach are not scored; one model; post hoc classes; the edits use the `works` and `useful` labels and are not deployable.

## Files

- `metrics.json`: all numbers above, the input hashes (states file, score folders, threshold sources) and the script and output hashes.
- `scripts/splice.py` (margin edit and raw copy, bootstrap `random.Random(11)`), output `splice_out.txt`.
- `scripts/sham.py` (count-matched random restorations), output `sham_out.txt`.
- `scripts/derive.py` (independent re-derivation; writes `metrics.json`).

Run from a checkout of research/paperA-downstream at `0f208e3` (`CODE`) with the DSPA score folders (`RUNS`): `python scripts/splice.py CODE RUNS > splice_out.txt`, `python scripts/sham.py CODE RUNS > sham_out.txt`, then `python scripts/derive.py CODE RUNS .`. A rerun on 23 Dec reproduced both outputs byte for byte.
