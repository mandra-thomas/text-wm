# Independent reproduction of the numerical LS replay

## Analysis fixed before running the replay

Use the supplied mathematical definitions on commit a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7. The exploratory code is excluded. Fit separately in every model, holding out evaluation items 000 through 047 and then 048 through 095. Every prompt variant of a family stays together. Compare ordinary, blind, random-level subtraction, projected and public-rule updates, with no fitting, training on nonzero open cells, and training on all numerical cells. Use two sequential bounded soft-label cross-entropy fits, no intercept. Report probability squared error against the exact posterior, absolute change from each method's corresponding neutral prediction and regret against a safe payoff of 0.65. Use the open nonzero cells for the headline and give both signs, numerical random cells and settled cells separately. Additional subsets are supplied for unambiguous matching. The verbal random goal and label/card arms are used only in checks of original LS statistics. Source audits must pass before replay. This analysis is exploratory on historical data.

Before any comparison against the supplied script, freeze a SHA-256 manifest of the independent implementation, tests and all predictions. All dimensions and labels for arrays are documented in the Python module.


## Sources and checks

The pinned generator in `wf/research/ls/world.py` gives equal prior odds for a present and empty box. The uninspected box retains that prior. A noisy empty look occurs for 6 of 20 present cases and all empty cases, giving posterior $6/26$. A perfect empty look and seeing the object fix the posterior at zero and one. The numbers of A assignments among 20 houses with and without the object are respectively 2 and 18, 5 and 15, 10 and 10, 15 and 5, and 18 and 2. B uses the complementary frequencies. Hence the likelihood ratio for the observed assignment is $3^{sq}$, where $s$ is positive one for A and negative one for B. Independently counting all 800 equiprobable combinations of box state, cue draw and sensor draw per condition verified all 40 reference probabilities within $3\times10^{-16}$ of

$$
p^*=\frac{p_0\,3^{sq}}{1-p_0+p_0\,3^{sq}}.
$$

With a baseline plus a signed evidence update, changing A to B doubles the single-name update in the naming contrast. Subtracting the contrast under reversed reliability doubles it again. The resulting projection is

$$
U(q,s)=s\frac{D(q)-D(-q)}{4}.
$$

Either swap negates the update and both swaps preserve it. Zero reliability forces zero movement even with an erroneous neutral score. Equal positive and negative aggregate errors follow from exchanging A and B in a balanced design. The projection preserves any component with this joint sign pattern, including systematically wrong responses. The planted test includes such a response.

All 96 files in the SHA-256 manifest passed. The manifest itself matches the pinned Git object. Re-rendering the original messages with the pinned builder reproduced the item and prompt hashes for the full 128-item evaluation design and 12 practice families. The archive contains the first 96 evaluation families per model. Each has 356 distinct prompt keys. Of these, 80 numerical goal prompts give 40 paired named cells per item, plus eight prompts for the neutral “explore the house” line. No task-omission arm occurs in this panel. The tokenization gate records Yes then No on the first family. Message hashes verify prompt text, without independently rerunning tokenization or inference. All seven runs report bfloat16. The pinned scorer converts final logits to float32 before log-softmax and stores log probabilities rounded to six decimal places. Extra precision in the derived probabilities does not establish extra precision in the model logits.

Recomputing the original seven primary LS estimates and their item-level 95% intervals for every model agreed with the archived preferred analysis to at most $1.78\times10^{-15}$ in absolute difference. All practice decisions agreed. All seven pass response mass, basic settled contrast, polarity, noisy evidence and settled-success gates. Qwen3-8B and OLMo fail the label-control gate. OLMo also fails provenance. Llama, Mistral, OLMo and Qwen3.5 fail the specific settled-failure registration gate. Their settled-failure errors remain descriptive and cannot establish override of recognized evidence. The new calibration analysis has no independent admission or confirmation status.

## Replay findings

These are the all-cell training results. Open error is mean squared probability error on the two uncertain histories at nonzero reliability. The public rule uses the same learned neutral baseline as the other methods. Settled error includes all numerical levels on both decisive histories.

| Model | Ordinary open | Projected open | Public rule open | Ordinary settled | Projected settled |
|---|---:|---:|---:|---:|---:|
| Gemma-4-31B | .087704 | .018994 | .015540 | .000011 | .000009 |
| Llama-3.1-8B | .149851 | .145128 | .023941 | .029577 | .032062 |
| Mistral-7B | .119748 | .071337 | .019815 | .015246 | .045968 |
| OLMo-2-7B | .119467 | .105414 | .030937 | .084854 | .138232 |
| Qwen3-8B | .124908 | .120339 | .014312 | .011002 | .036028 |
| Qwen3.5-9B | .110368 | .100040 | .029779 | .022958 | .082906 |
| Qwen3.8-27B | .099527 | .020459 | .003363 | .000028 | .000073 |

Gemma's corresponding uncalibrated open errors were .171777 and .059729. Qwen3.8 projected update slopes were 22.1343 and 20.4647 for held-out folds zero and one. All headline targets agree at the supplied four-decimal precision except Mistral ordinary, whose .11974784541215615 rounds to .1197 instead of .1198. No assumption was revised to force agreement. A comparison with the original implementation is separate from this independent analysis.

The optimizer bisects the soft-label cross-entropy derivative, checking both bounds and choosing zero for an identically flat slope objective. All learned feature vectors had nonzero variation in both training halves, so no fitted objective was identically flat. No slope reached 100. The open-only baseline slope reached zero on both halves for OLMo and Qwen3.5. Llama ordinary reached zero in both halves of both learned regimes, and Llama subtraction in both halves of all-cell calibration. Qwen3-8B projection reached zero in the second held-out half under both learned regimes.

## Reproduce

Run the following commands from a repository containing the specified commit, pointing the two shell variables at the implementation directory and extracted archive. The archive root is the directory containing SHA256SUMS_ALL. The tests use the default archive location under the implementation directory. The generated source audit contains all input hashes, original contrasts and admission decisions. The summary contains one row per model, regime and method. Each NPZ stores row keys, neutral and named scores by polarity, evidence updates, truth and out-of-fold probabilities. Coefficients in the metrics file use the held-out fold number.

```sh
replay_dir=/path/to/implementation
ls_archive="$replay_dir/source/notes/research/LS_analysis"
mkdir -p "$replay_dir/source"
git archive a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7 notes/research/LS_analysis | tar -x -C "$replay_dir/source"
.venv/bin/python "$replay_dir/independent_replay.py" --source "$ls_archive" --out "$replay_dir/recomputed"
.venv/bin/python -m pytest -q "$replay_dir/test_independent_replay.py"
```

The pre-comparison manifest `independent_outputs/SHA256SUMS` covers the implementation, tests and independent outputs using paths relative to the implementation directory. Its SHA-256 is `13624c99ea3faba98fb0d603cd56a3038c3fc8539ceff80a0661dfa21cca7cb8`. Six tests passed.

