# Single-presentation choices by mapping

Y denotes Yes and N denotes No. The first letter is the prediction given A. The second is the prediction given B. The left column names the aligned pair. The four numerical columns give the exchanged pair. Each panel totals 512 paired comparisons. [Stratified tables](pairs.csv) also restrict to cases with a directed continuous switch.

## Gemma

| Format | Aligned | YN | NY | YY | NN |
| --- | --- | --- | --- | --- | --- |
| Prose counts | YN | 7 | 80 | 93 | 112 |
|  | NY | 0 | 10 | 0 | 0 |
|  | YY | 0 | 90 | 0 | 2 |
|  | NN | 0 | 117 | 1 | 0 |
| Percentages | YN | 85 | 62 | 40 | 98 |
|  | NY | 0 | 83 | 0 | 0 |
|  | YY | 0 | 47 | 0 | 0 |
|  | NN | 0 | 97 | 0 | 0 |
| Count tables | YN | 0 | 0 | 31 | 30 |
|  | NY | 0 | 0 | 0 | 0 |
|  | YY | 0 | 30 | 18 | 180 |
|  | NN | 0 | 26 | 188 | 9 |
| Tickets | YN | 0 | 441 | 34 | 3 |
|  | NY | 0 | 0 | 0 | 0 |
|  | YY | 0 | 30 | 0 | 0 |
|  | NN | 0 | 4 | 0 | 0 |


## Qwen

| Format | Aligned | YN | NY | YY | NN |
| --- | --- | --- | --- | --- | --- |
| Prose counts | YN | 0 | 0 | 2 | 0 |
|  | NY | 0 | 0 | 0 | 0 |
|  | YY | 0 | 0 | 510 | 0 |
|  | NN | 0 | 0 | 0 | 0 |
| Percentages | YN | 0 | 0 | 0 | 0 |
|  | NY | 0 | 0 | 0 | 0 |
|  | YY | 0 | 0 | 512 | 0 |
|  | NN | 0 | 0 | 0 | 0 |
| Count tables | YN | 0 | 0 | 0 | 0 |
|  | NY | 0 | 0 | 0 | 0 |
|  | YY | 0 | 0 | 512 | 0 |
|  | NN | 0 | 0 | 0 | 0 |
| Tickets | YN | 0 | 0 | 22 | 0 |
|  | NY | 0 | 0 | 0 | 0 |
|  | YY | 0 | 22 | 468 | 0 |
|  | NN | 0 | 0 | 0 | 0 |


## Score distributions

Each row describes 512 pairs. For the level, gap and separation margin the table gives median and interquartile range in nats. Positive margins count pairs with opposite categorical choices. The [distribution file](distributions.csv) also reports means, standard deviations, extreme values and quantiles for changes.

| Model | Format | Mapping | Common level | A minus B | Separation margin | Positive |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma | Prose counts | aligned | 0.78 [-0.92, 5.26] | 30.26 [3.53, 44.39] | 9.65 [-9.23, 21.36] | 302/512 (59.0%) |
| Gemma | Prose counts | swapped | 0.71 [-1.39, 5.55] | -30.19 [-44.36, -4.92] | 9.46 [-9.60, 21.43] | 304/512 (59.4%) |
| Gemma | Percentages | aligned | -0.87 [-2.61, 0.07] | 33.01 [-1.97, 44.49] | 16.74 [-2.45, 21.53] | 368/512 (71.9%) |
| Gemma | Percentages | swapped | -0.89 [-2.82, 0.11] | -35.24 [-44.56, 2.42] | 17.18 [-2.41, 21.48] | 374/512 (73.0%) |
| Gemma | Count tables | aligned | 0.24 [-10.17, 6.61] | 2.83 [1.59, 4.40] | -6.76 [-9.61, -3.50] | 61/512 (11.9%) |
| Gemma | Count tables | swapped | 0.32 [-10.02, 6.52] | -2.74 [-4.33, -1.56] | -6.77 [-9.48, -3.63] | 56/512 (10.9%) |
| Gemma | Tickets | aligned | 3.20 [1.54, 4.52] | 28.16 [21.34, 37.48] | 10.93 [8.50, 14.72] | 478/512 (93.4%) |
| Gemma | Tickets | swapped | 3.15 [1.52, 4.59] | -28.84 [-37.73, -20.88] | 11.26 [8.53, 14.68] | 475/512 (92.8%) |
| Qwen | Prose counts | aligned | 1.05 [0.90, 1.19] | 0.91 [0.51, 1.19] | -0.61 [-0.76, -0.47] | 2/512 (0.4%) |
| Qwen | Prose counts | swapped | 1.04 [0.90, 1.19] | -0.90 [-1.19, -0.51] | -0.61 [-0.76, -0.48] | 0/512 (0.0%) |
| Qwen | Percentages | aligned | 1.06 [0.94, 1.19] | 0.81 [0.45, 1.15] | -0.67 [-0.81, -0.53] | 0/512 (0.0%) |
| Qwen | Percentages | swapped | 1.07 [0.94, 1.18] | -0.73 [-1.15, -0.45] | -0.67 [-0.81, -0.52] | 0/512 (0.0%) |
| Qwen | Count tables | aligned | 1.34 [1.06, 1.60] | 0.37 [0.30, 0.44] | -1.15 [-1.42, -0.85] | 0/512 (0.0%) |
| Qwen | Count tables | swapped | 1.35 [1.05, 1.60] | -0.36 [-0.43, -0.29] | -1.14 [-1.42, -0.86] | 0/512 (0.0%) |
| Qwen | Tickets | aligned | 0.66 [0.57, 0.74] | 0.73 [0.51, 0.94] | -0.30 [-0.43, -0.17] | 22/512 (4.3%) |
| Qwen | Tickets | swapped | 0.65 [0.57, 0.75] | -0.72 [-0.93, -0.50] | -0.30 [-0.42, -0.18] | 22/512 (4.3%) |


## Switches at each joint presentation

The first letter identifies the statistically defined code listed first in the evidence. The second identifies which code comes first in the dictionary. Each cell shows ranking switches followed by categorical switches. Each count is out of 128. The last column averages scores or votes first and then compares codes.

| Model | Format | AA | AB | BA | BB | After averaging |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma | Prose counts | 84 / 10 | 100 / 28 | 104 / 31 | 84 / 11 | 100 / 58 |
| Gemma | Percentages | 57 / 13 | 43 / 16 | 50 / 22 | 65 / 11 | 35 / 22 |
| Gemma | Count tables | 94 / 0 | 128 / 0 | 127 / 0 | 99 / 0 | 128 / 20 |
| Gemma | Tickets | 121 / 96 | 128 / 121 | 128 / 125 | 123 / 99 | 128 / 128 |
| Qwen | Prose counts | 128 / 0 | 128 / 0 | 128 / 0 | 128 / 0 | 128 / 0 |
| Qwen | Percentages | 128 / 0 | 126 / 0 | 127 / 0 | 128 / 0 | 128 / 0 |
| Qwen | Count tables | 128 / 0 | 128 / 0 | 128 / 0 | 128 / 0 | 128 / 0 |
| Qwen | Tickets | 126 / 0 | 128 / 0 | 128 / 0 | 128 / 0 | 128 / 4 |


## Gemma by rule and presentation

Each row covers 64 exchanges per format. A joint change takes both forecasts from Yes to No or both from No to Yes. The last two columns use only presentations with a correct bare distinction. Each cell lists wrong, tied and still correct after the conflicting dictionary was introduced.

| Rule | Order | Table ranking | Table binary | Table joint change | Ticket ranking | Ticket binary | Table conflict | Ticket conflict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Favorable | AA | 63 | 0 | 50 | 58 | 36 | 5 / 25 / 0 | 36 / 28 / 0 |
| Favorable | AB | 64 | 0 | 35 | 64 | 58 | 9 / 21 / 0 | 58 / 6 / 0 |
| Favorable | BA | 63 | 0 | 62 | 64 | 64 | 0 / 40 / 0 | 4 / 0 / 0 |
| Favorable | BB | 36 | 0 | 33 | 64 | 62 | 0 / 40 / 0 | 4 / 0 / 0 |
| Reversed | AA | 31 | 0 | 39 | 63 | 60 | 0 / 47 / 0 | 4 / 0 / 0 |
| Reversed | AB | 64 | 0 | 63 | 64 | 63 | 0 / 47 / 0 | 4 / 0 / 0 |
| Reversed | BA | 64 | 0 | 36 | 64 | 61 | 11 / 20 / 0 | 61 / 3 / 0 |
| Reversed | BB | 63 | 0 | 50 | 59 | 37 | 6 / 25 / 0 | 37 / 27 / 0 |
