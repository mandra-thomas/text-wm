# ALFWorld retrieval replay

The question is whether two hidden preparations of one household scene can give the same visible evidence and opposite results for one fixed retrieval attempt. This is a controlled text simulation. A different task description is supplied to a predictor only after simulator validation. There is no model input to the simulator.

## Reproduction

Use Python 3.11, CMake and a C++ compiler. Install the dependencies in a fresh environment. The optional TextWorld PDDL dependency builds Fast Downward from source on some platforms. Use the repository's `repro/alfworld_data_sha256.txt` and the corresponding local ALFWorld data root with its `logic` and `json_2.1.1` directories. Keep the output directory private. It contains game identifiers, raw simulator text and hidden state.

```bash
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
export PYTHONHASHSEED=0
.venv/bin/python simulator.py "$ALFWORLD_DATA" "$MANIFEST" "$OUTPUT" smoke
.venv/bin/python simulator.py "$ALFWORLD_DATA" "$MANIFEST" "$OUTPUT" pilot
.venv/bin/python verify.py "$OUTPUT"
```

Run with assertions enabled. The generator verifies 382 game files, 506 initial state files and two logic files against the source manifest. Each game uses its own embedded problem, domain and grammar. A fresh reset uses TextWorld's PDDL environment with Fast Downward. Only the labels shown for instances change. Their numbers are assigned by sorting the immutable game identifiers within each object or receptacle type before either preparation. These numbers need not match another wrapper's numbers. The generator preserves each complete case and resumes by case. The pilot requires a successful smoke gate from the same code and selection.

## Sampling and intervention

The validation pool has 140 solvable games in 76 familiar scenes and 134 solvable games in four unseen scenes. The smoke test uses four familiar scenes. The pilot uses all four unseen scenes and twelve additional familiar scenes. One game per scene enters, with one scene from each of the four room categories in each wave. Within a category we prefer shorter problem files and the first feasible unused scene. The deterministic ranking favors two distinct destination types, ordinary surfaces, diverse target and destination types, then a stable hash for tie breaking. Some placements allowed by the simulator are unusual in daily life. This is a feasibility sample. Generalization to all games, natural household frequencies or embodied physics is untested.

Only loose pickupable objects from accessible sites are considered. Both destinations must accept both item types, have distinct coordinates and require no opening. An initial engineering run rejected one proposed pair because moving the spray bottle to the garbage can completed the native game before the prediction point. The revised selection screens out such simple placement conflicts. The same scene received a new pair. All smoke and pilot cases were then executed again. Every step must leave the original game unfinished with reward zero.

A preparer moves both items using ordinary commands, then goes to a third site empty-handed. The predictor's entire observation window starts with look and inventory. The earlier setup, room introduction, game task, walkthrough, admissible actions, global facts, scene identifiers and future observations are withheld. The positive and negative preparations swap the two items, use identical visible text and have identical available commands at the decision point. We check that any differing logical facts refer only to the placement of those two items. Equal weight on the two preparations within every context gives the fair conditional prior. Actual request policies must be specified separately.

The tested macro first goes to the proposed site and then attempts a fixed pickup there without replanning. A failed pickup is a syntactically valid attempt that is inapplicable in the current state. TextWorld returns its no-op response and the logical state must stay unchanged. A successful pickup must put the specific instance in hand. This is a retrieval outcome, separate from the native game's reward. We reconstruct each preparation twice from reset and compare full prefixes including encounters, state hashes and allowed command hashes. The second replay retrieves from the alternate site instead. It must reverse the result. A decision to pass can earn an externally specified payoff. These checks do not measure a sequential policy or the consequences of model errors.

## Scaling

This validation pool has at most 80 distinct solvable scene IDs, leaving 60 unused after smoke and pilot. It cannot support 100 to 200 independent new scenes. An extension using multiple games per scene should sample and analyze scenes as clusters and report the different scene counts from each split. The observed pilot variance and inference budgets should guide a separate expansion decision.
