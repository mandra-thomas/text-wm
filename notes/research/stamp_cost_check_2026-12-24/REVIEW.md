# Independent review of the programmed planning-cost check

**24 December 2026. The results reproduce and support the stated mechanical comparison.** This is a single programmed decision with optimal continuation. It establishes how the same selection error can carry different costs across the specified environments. Its score edits contain no measurements of model behavior.

## Independent cost calculation

I checked the [design](DESIGN.md), solver, forward search, and [reported results](planted/report.md). The forward search uses its own inventory and bin transitions and the same recipe definitions. To check the construction independently, I calculated the following action costs directly from the stated recipes.

The optimum costs two actions when the bottleneck is ready to craft and three when its last raw ingredient still has to be gathered. The prerequisite is optimal in both cases. The unrelated craft adds its own duration, one or three. The impossible decoy costs one because it destroys no required input. A failed critical attempt without lost inputs also costs one additional unit.

A failed final craft with renewable loss adds two units, one for the wasted attempt and one to replace the shared raw. With a finite supply the goal is unreachable, so the increase is 46 after subtracting the original two-unit optimum. A second route still requires the same missing raw.

Let $d$ denote the number of crafts on the main chain. In the other starting state a premature bottleneck attempt destroys the held input before the last required raw is gathered. With renewable loss, restoring the input takes $d-1$ gathers and $d-2$ crafts. Including the failed attempt gives an increase of $2d-2$, or two and six units. With finite supply and a disjoint alternative, the replacement route needs $d+1$ gathers and $d$ crafts. Including the failure and subtracting the original three-unit optimum gives $2d-1$, or three and seven units. Without the alternative the increase is 45. The difference between dead-end increases 45 and 46 arises from the starting optimum. Both consume the same 48-unit budget.

I checked these costs for every initial candidate in all 48 physical cells and independently checked truncation for each integer budget from zero to 48. All 9,408 candidate and budget combinations agreed. The implementation's 432 comparisons count initial optima and both delay settings for each candidate. The delay variants share their post-action search.

## Rank, fallback and delay

I separately scanned the ordered candidates with strict threshold comparisons and earliest-rank maximum ties. I reconstructed all ten edits in quarter units, all 24 orderings and five policy and delay settings per physical cell. For each of 57,600 matched pairs, I independently computed acceptance, rejection, fallback, action, changed feasibility, dead ends, physical cost and cost after waiting. The saved decision tables and all aggregate counts, means and switch-conditional means agreed.

Suppressing the prerequisite to a tie leaves no accepted candidate. Rank-one fallback chooses a different action in 18 of the 24 orders. Maximum-score fallback retains the prerequisite in every order. Both threshold rules still examine and reject it, triggering the two-unit wait when enabled. The unconditional maximum incurs no delay. Across the full programmed grid, 4,320 pairs changed waiting time without changing action. In 216 other pairs a dead end absorbed the nominal wait entirely. These are counts of deterministic grid entries. They illustrate why waiting, physical regret and feasibility changes need separate accounting.

## Scope and reproduction

The eight focused tests passed. A fresh run reproduced the published metrics, report and checksums byte for byte. Run `python -m pytest -q tests/test_stamp_cost_check.py` and `python -m wf.research.stamp_cost_check.run --out FRESH` with a new destination.

The result covers the ten declared edits at fixed programmed margins. The broader 24-world study, full margin and placement sweeps, empirical donor interventions, learned cross-graph predictions and realized trajectories remain separate. The 48 physical cells and repeated ranks have no interpretation as independent games sampled from model use. Only the initial action is verifier-selected. Future errors and changes in which states are visited cannot be estimated here.

## Reviewed bytes

SHA-256 digests identify the reviewed versions.

```text
1e6f04fc9d9720bab88ed72fde8506b48db0d491a7ba0fe6f0dc4b7ad9bf8ced  wf/research/stamp_cost_check/__init__.py
7bd1b070c2987a2f4b1fef266ed990716fc2be53e2904000aeb478d572e91efa  wf/research/stamp_cost_check/oracle.py
6b91b8d945a640de77ba6efdb4214a59d8d7f32f17f6bfa37aa80179e252ca07  wf/research/stamp_cost_check/run.py
109685aa429c1d48aac7f112bb593b9b59df3c98d75d0c810fa354e981a06de2  wf/research/stamp_cost_check/world.py
ddf3ee3c38db1776093d8bdddaa816ed0c7f63c0e2cdaa86edf3257c232ed00a  tests/test_stamp_cost_check.py
b5341a60969d1e7c3fd4d64eeb3ea4ca51e2fdd28ba4412dc62d20863d180fb4  notes/research/stamp_cost_check_2026-12-24/DESIGN.md
ff51ed96f8a18efa6ba63f157a744f94256823651763dfa5b9675ad8682413d3  notes/research/stamp_cost_check_2026-12-24/planted/SHA256SUMS
```
