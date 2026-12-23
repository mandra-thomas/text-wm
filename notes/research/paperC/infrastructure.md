# Paper C feasibility | What can transfer from the existing studies?

23 December 2026. The question is whether a predictor distinguishes how a signal enters a world when action, displayed signal and response vocabulary can be held fixed. The most useful new experiment would make that signal a physical input in one world, a noisy report in another and independent metadata in a third, with **all goal text removed**. This remains a proposal. The project has already tested many ingredients separately and jointly.

[Selected source inventory](INFRASTRUCTURE_SOURCES.json) gives 19 immutable Git revisions, 85 file paths and SHA-256 hashes, and 151 function or method signatures with line numbers. Branches identify provenance. Resolve the commit directly because several published result commits are ahead of local branch tips. For example, `git show a60c9e3:wf/research/bg/world.py` reads the exact module without switching checkouts. This review used an existing experiment inventory to locate sources and checked selected code and public notes directly. No raw outcomes, reserved episodes or new statistical contrasts entered. Test files in the inventory are integration pointers.

## What is reusable

| Source branch and commit | Verified interface and boundary |
|---|---|
| main at b3ad5ea8 | `wf/bayesenv/world.py` has `prior`, `posterior`, `exact` and a forward simulation check over hidden keys and locks. `wf/bayesenv/design.py` supplies `full_units`, `prompt_for`, `exact_for` and `unit_hash`. Reuse the separation between generation, rendering and truth. Its task-versus-tag items are historical. |
| research/bayes-graded at a60c9e3 | `wf/research/ls/world.py` models graded task, label and undesired-goal information with history evidence. `ls/gate.py` checks practice performance. `wf/research/bg/world.py` already has exact rational joint enumeration, closed-form verification, state and outcome probes, direct probabilities, action values, choice and value of information. `bg/build.py` constructs and hashes matched prompts. Changing signal strength alone repeats these studies. |
| research/synthetic-tsys at 818b2c6 | `wf/research/syn/items.py` supplies paired skeletons, shortcut features and matching checks. `syn/oracle.py:solve` parses only displayed rules, history and action, then replays compatible hidden assignments. This is a stronger check on rendering than two calculations from the same metadata. Its printed-switch model pilot was not assessable. |
| research/paperA-EXP1b at ec27205 | `wf/research/lsqb/build.py` already implements state questions, supplied posterior fractions and matched control text. `lsqb/score.py` separates practice from evaluation. A supplied answer can simplify reasoning or alter the response strategy. Agreement cannot identify an internal state representation. |
| research/paperA-CSA at 88b24f6 | `wf/research/csa/gen.py:exact_posterior` accepts reliability and target-name pairs plus optional settled evidence, assumes a balanced prior and conditional independence, and reads `objects.txt` at import. `family_records` and `prompt_hash` preserve variants. `gate.py` and `analysis.py` supply development-only checks and mirrored-pair aggregation. Reuse matching and tests, not that study's thresholds. |
| research/paperA-ADR at 979a553 | `wf/research/adr/items.py:exact` enumerates hidden state, cue generation and output. Action kernels already include positive, zero, reversed and deterministic cases. `score.py:gtok_check`, `score_prompt` and `float_check` separate token-form checks, code mass and validation. New work must add more than another action-dependent slope. |
| main at b3ad5ea8 and tau-auth at f70b285 | `wf/tau/retail.py:fresh_env` returns a retail backend with `call` and `call_bypassed`. `items.make_twin` replays the same history and bypasses only the violated check. `checker.check` and `verify.replay_problems` independently inspect or replay calls. Request-dependent authorization versus a task-blind backend already appears in `wf/tau/auth.py` on the separate tau-auth branch. An enforced permission rule for a new benchmark must actually execute on both branches. A described rule or bypass alone does not establish that intervention. |
| main at b3ad5ea8 and research/paperA-TRANSPLANT at 6b5f09e | `wf/env/replay.py:replay` resets ALFWorld and reruns a prefix. `step_counterfactual` consumes its handle, so restore a fresh one for each action and check the final observation. `wf/research/ds_pa/cf_replay.py:run_branch_server` is the execution example. Real execution needs the server and assets. Mock or shortest-path continuation is diagnostic only. |
| research/paperA-TRANSPLANT at 6b5f09e | `wf/research/ds_pa/dep_env.py` is standard-library Python. `make_episode` creates two crafting chains. `EnvState.copy`, `is_feasible`, `step` and `cost_to_go` allow counterfactuals with item consumption. `closed_loop_depdag.run_episode_all_conditions` rolls each policy forward separately. `transplant.py` edits scores on fixed menus. Those edits cannot generate new trajectories. |
| main at b3ad5ea8 and research/paperA-CLX-pilot at 509eace | `wf/textcraft/world.py` has `new_env`, `clone`, `step`, `replay`. `checker.decide` reconstructs inventory and `verify.replay_problems` checks the engine. `wf/research/clx/episode.py` supplies deterministic recipe displays and labels. `clx/ctg.py:cost_to_go` returns cost, exactness and search level. When the node cap binds, report a bound. The proposer pilot compared unfiltered actions with an oracle feasibility filter and varied no task line. |
| research/W8-planner at 89ee91c | `wf/research/house/world.py:posterior_weights` and `take_success_prob` separate conditioning on the acting policy from the physical transition. `wf/research/w8/planner.py` has `EpisodeState.queries`, `decide`, `act`, `run_many` and batched `run_lockstep`. Existing work already studies planner cost. A new claim needs prospective prediction on independent decisions. |

### CPU integration checks

I loaded the two standard-library modules directly from Git blobs in memory, without changing a checkout. For the graded Bayesian world, `exact` and `closed_form` agreed on all 216 constructed cases crossing three priors, three cue reliabilities, two action success rates, both cue names, three histories and both questions. On one freshly generated development crafting episode, a cloned inventory with the final two ingredients completed the final recipe, moving exact remaining cost from one to zero while the parent stayed unchanged. The inventory records the input grid and seed. These are interface checks. They establish neither language comprehension nor benchmark novelty.

For integration, isolate a pinned checkout or extract the two inspected standard-library modules into a scratch directory. For the latter route the following smoke check runs from a clone containing the listed objects, writes no tracked files and needs no model.

```sh
scratch=$(mktemp -d)
git show a60c9e3:wf/research/bg/world.py > "$scratch/bgworld.py"
git show 6b5f09e:wf/research/ds_pa/dep_env.py > "$scratch/depenv.py"
PYTHONPATH="$scratch" python3 -B - <<'PY'
from itertools import product
import bgworld, depenv
for args in product(('G',), (2,5,8), (1,5,9), (3,7), 'AB', ('open','seen','empty'), 'SO'):
    assert bgworld.exact(*args) == bgworld.closed_form(*args)
spec = depenv.make_episode(31041970301001, 'api-check', 'development', 2, 'explicit')
recipe = next(r for r in spec.recipes if r.output == spec.goal_item)
parent = depenv.EnvState(spec=spec, inv=list(recipe.inputs))
child = parent.copy()
assert parent.cost_to_go() == 1 and child.step('craft ' + recipe.output)[0]
assert child.won and child.cost_to_go() == 0
assert parent.inv == list(recipe.inputs) and not parent.won
PY
```

Other modules have study-specific imports, data, model templates or server dependencies. Their signatures were checked statically. They should be integrated through adapters and named tests in the inventory before any model use.

## Measurement and archived bridge

At main b3ad5ea8, `wf/scoring/logodds.py:LogoddsScorer.score_pair` teacher-forces entire candidate strings. `score_one_token_pair` refuses multi-token candidates on the real backend. `ScoreResult.first_mass` is the sum for the two first tokens and requires distinct tokens to represent disjoint events. `wf/families.py:template_reply` and `check_candidate` test what the chat template actually produces. At 88b24f6, `wf/research/csa/score.py:TorchBackend` exposes code, natural reply and greedy checks. At 979a553, `adr/score.py:score_prompt` sums alternative single-token forms per letter. These readouts have different sample spaces.

For new work pin model, tokenizer, template, stopping behavior and code forms. Verify disjoint forms after rendering every prompt. Retain both unnormalized event scores, other mass, polarity, code mapping, prompt hash, precision and invalid responses. Compute the two-code conditional probability per mapping, align event polarity, then average probabilities with fixed weights and report mapping disagreement. A normalized answer preference is a candidate forecast requiring validation. Low coverage, shared prefixes, reply wording and literal numeric reports can change its interpretation. Never combine these measures as though interchangeable. Test finite bounds, saturation, complementarity, alternative-form accounting, greedy compliance and deterministic rule comprehension on separate development families. Freeze precision, tolerances and refusal criteria prospectively. Keep failed models visible and mark conditional claims not assessable.

The smallest honest historical bridge is a transcription of the already published qualification table in `88b24f6:notes/research/CSA_results.md`, with metrics at `notes/research/CSA/analysis/metrics.json`. Each model had 64 development families. All passed the formatting, code mass, mapping and greedy checks. Gemma-4-31B-it passed every gate. Qwen3-8B failed the deterministic rule. Qwen3.5-9B failed that rule and the positive control. This demonstrates that readable answers can coexist with inadequate task competence. It cannot support a three-model capability ranking or a new dissociation. The Qwen3-8B development-only record at `979a553:notes/research/paperA_cpu/ADR_results_2026-12-23.md` separately records failed admission and a frozen analysis refusal over out-of-range two-code mass. Preserve both facts. No new estimate should be extracted from refused records.

## Scientific ownership and exclusions

Paper A already covers task-conditioned evidence use, state versus supplied posterior, direct reply versus questions, and action selection. Published records include the EXP1 and EXP3 main notes and Gemma addenda at c5205d3 and 2dec795, EXP1b at ec27205, outcome-format crafting replay at 0f208e3, and fixed-menu transfer at 6b5f09e. The latter includes a failed Gemma crafting harm forecast. At 6dd2806, `notes/research/structural_measurement_2026-12-23/rule_pilot.py` already ran 192 prerequisite transitions with planted conjunction shifts. Preserve the distinction between oracle validation and learned behavior.

Existing task-context, mitigation, planning and training studies retain their own analyses. We use no reserved episodes, unpublished results or previously scored forecasts as fresh evidence.

Paper B owns training-data origin, policy confounding and corrective training. Both later studies are complete. At `research/PB-ST` 952c1a7, `notes/research/PB_ST_results.md` reports opposite registered locked-box and carried-object effects despite pooled margins. `wf/research/pbst/world.py` and `items.py` provide exact replay and paired probes. At `research/PB-COR` 367d890, `notes/research/PB_COR_results.md` reports selectivity against a matched shrink control but weaker neutral settled discrimination and worse total regret in the informative world despite lower information regret. `wf/research/pbcor/exact.py` and `plan.py` implement exact learners and expectimax. Neither finding establishes a general post-training benefit for deployed language models.

## Smallest defensible fresh test

Generate independent latent worlds with a binary state, an observed symbol, a fixed queried action and an output. Randomize the symbol as an external control that changes the transition, sample it from the state as a noisy observation, or draw it independently without influence. Match symbol frequency, response balance and lexical realization across roles. Cross positive, null and reversed rules with hidden and explicitly revealed states. Include worlds where observing a symbol and setting a control imply the same marginal output forecast under hidden state. After state revelation, an evidential effect should vanish while a direct effect can persist. Independent metadata should leave both state and output unchanged. Reject impossible combinations. Validate by exact joint enumeration, separately coded formulas and a check of the rendered prompt. Weight complete matched families, including all code swaps, as one sampling unit.

Compare exact, constant, always-follow-symbol, always-ignore-symbol and role-confused predictors on the same items. Require incremental information over accuracy, proper score and calibration on families withheld from diagnostic fitting. Hold out structures and language templates together, keeping variants of one underlying problem together. Add one separately generated policy test with fixed utilities and a fresh menu only after the core checks qualify. A second engine must support the stated intervention semantics. A deterministic crafting adapter alone verifies physical prerequisites and metadata invariance, not hidden-state inference.

The implemented grid is a smaller arithmetic check and does not provide matched nonzero effect magnitudes across physical and observational roles. The full proposal above needs a separately reviewed common-support design.

This tests observable response patterns under controlled changes. Some latent-state and transition errors produce identical outputs, and explicit state probes can change the computation. Separate questions do not imply independent capabilities. A model can exploit wording or role labels, so remove role names, swap lexical cues and test an unseen rendering. If role-aware measurements add nothing over matched conventional baselines, or success depends on goal text, the case for a separate paper weakens substantially.
