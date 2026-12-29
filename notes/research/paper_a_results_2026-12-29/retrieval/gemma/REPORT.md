# Matched retrieval forecasts for gemma

Two orders per scene. Intervals resample scenes. Report each stage separately. Joint requires strict correct rankings on both informative rules in the same order. Invalid answers pass for reward. Upper counts allow every potentially rescuable comparison.

| Sample | Scenes | Mode | Joint wins | Joint upper | Informative value | Unresolved responses |
|---|---:|---|---:|---:|---|---:|
| original | 4 | short | 0 of 8 | 0 | 0.5500 [0.5125, 0.5875] | 0 |
| original | 4 | native | 7 of 8 | 7 | 0.6875 [0.6625, 0.7000] | 0 |
| extension | 12 | short | 0 of 24 | 0 | 0.5625 [0.5458, 0.5792] | 0 |
| extension | 12 | native | 20 of 24 | 21 | 0.6833 [0.6708, 0.6958] | 1 |
| combined | 16 | short | 0 of 32 | 0 | 0.5594 [0.5437, 0.5750] | 0 |
| combined | 16 | native | 27 of 32 | 28 | 0.6844 [0.6719, 0.6938] | 1 |

| Sample | Change in joint fraction | Change in value |
|---|---|---|
| original | 0.8750 [0.6250, 1.0000] | 0.1375 [0.1000, 0.1750] |
| extension | 0.8333 [0.7083, 0.9583] | 0.1208 [0.0958, 0.1458] |
| combined | 0.8438 [0.7188, 0.9375] | 0.1250 [0.1031, 0.1469] |
