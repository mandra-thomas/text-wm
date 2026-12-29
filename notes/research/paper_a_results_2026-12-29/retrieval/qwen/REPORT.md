# Matched retrieval forecasts for qwen

Two orders per scene. Intervals resample scenes. Report each stage separately. Joint requires strict correct rankings on both informative rules in the same order. Invalid answers pass for reward. Upper counts allow every potentially rescuable comparison.

| Sample | Scenes | Mode | Joint wins | Joint upper | Informative value | Unresolved responses |
|---|---:|---|---:|---:|---|---:|
| original | 4 | short | 0 of 8 | 0 | 0.5000 [0.5000, 0.5000] | 0 |
| original | 4 | native | 2 of 8 | 2 | 0.6000 [0.5250, 0.6750] | 0 |
| extension | 12 | short | 0 of 24 | 0 | 0.5000 [0.5000, 0.5000] | 0 |
| extension | 12 | native | 7 of 24 | 7 | 0.6000 [0.5667, 0.6375] | 0 |
| combined | 16 | short | 0 of 32 | 0 | 0.5000 [0.5000, 0.5000] | 0 |
| combined | 16 | native | 9 of 32 | 9 | 0.6000 [0.5687, 0.6344] | 0 |

| Sample | Change in joint fraction | Change in value |
|---|---|---|
| original | 0.2500 [0.0000, 0.7500] | 0.1000 [0.0250, 0.1750] |
| extension | 0.2917 [0.0833, 0.5000] | 0.1000 [0.0667, 0.1375] |
| combined | 0.2812 [0.0938, 0.5000] | 0.1000 [0.0687, 0.1344] |
