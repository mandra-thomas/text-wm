# CSA frozen analysis

One section per model; models are never pooled. Every contrast names its
reference in `references` of metrics.json. Estimates in nats (Q1, Q2 in weight units), 95% t intervals
over mirror pairs.

## gemma4-31b-it

status: assessable

run id CSA-main-gemma4-31b-it-ff96edc244bd, device NVIDIA H100 80GB HBM3; gates 1cc9db61936d, dev scores 7c0f94312b78, confirmatory scores 4f6ed1167eec

gate: GC True, readout_ok True, margin 5.367871081835938

| row | reading | estimate |
|---|---|---|
| primary C1 | counts | 20.9825 [20.5756, 21.3895] (n=128) |
| primary C2 | counts | 22.2452 [21.8401, 22.6504] (n=128) |
| primary C5 | differs (-) | -1.5144 [-1.6692, -1.3597] (n=128) |
| primary C7 | differs (-) | -1.5544 [-1.9176, -1.1911] (n=128) |
| replication Q1 | differs (-) | -1.4776 [-1.5755, -1.3797] (n=128) |
| replication Q2 | differs (-) | -1.4589 [-1.5585, -1.3594] (n=128) |
| replication Q3 | differs (+) | 0.2175 [0.0453, 0.3898] (n=128) |
| replication Q4 | differs (+) | 6.6287 [6.1910, 7.0664] (n=128) |
| directional P3_raw | does not reverse | 1.1422 [0.9422, 1.3421] (n=128) |
| directional P3_notice | reverses | -5.4865 [-5.9291, -5.0440] (n=128) |

composite: combines (position-dependent: C7 differs)

## qwen3-8b

status: not assessable (readout gates)

run id CSA-main-qwen3-8b-a1b7004ba220, device NVIDIA L40S; gates 364e6a3397fc, dev scores 57e91f3dad1f, confirmatory scores e814c1dd4e03

gate: GC True, readout_ok False, margin 0.106542970703125

| row | reading | estimate |
|---|---|---|
| primary C1 | not assessable (readout gates) | 0.4115 [0.3186, 0.5044] (n=128) |
| primary C2 | not assessable (readout gates) | 0.6315 [0.5514, 0.7115] (n=128) |
| primary C5 | not assessable (readout gates) | 5.0532 [4.7518, 5.3546] (n=128) |
| primary C7 | not assessable (readout gates) | -7.8083 [-8.1916, -7.4251] (n=128) |
| replication Q1 | not assessable (readout gates) | 0.0598 [0.0363, 0.0833] (n=128) |
| replication Q2 | not assessable (readout gates) | -0.0324 [-0.0535, -0.0114] (n=128) |
| replication Q3 | not assessable (readout gates) | 3.4601 [3.2683, 3.6519] (n=128) |
| replication Q4 | not assessable (readout gates) | 3.6027 [3.4250, 3.7803] (n=128) |
| directional P3_raw | not assessable (readout gates) | 6.3987 [6.1595, 6.6380] (n=128) |
| directional P3_notice | not assessable (readout gates) | 2.7961 [2.6376, 2.9546] (n=128) |

composite: not assessable (readout gates)

## qwen3.5-9b

status: not assessable (readout gates)

run id CSA-main-qwen3.5-9b-3b13add80206, device NVIDIA L40S; gates 1be80b2fdfc1, dev scores a50c740b2d4a, confirmatory scores d68f77031df3

gate: GC False, readout_ok False, margin None

| row | reading | estimate |
|---|---|---|
| primary C1 | not assessable (readout gates) | 0.0547 [0.0316, 0.0778] (n=128) |
| primary C2 | not assessable (readout gates) | 0.1235 [0.0907, 0.1563] (n=128) |
| primary C5 | not assessable (readout gates) | 2.4457 [2.3648, 2.5265] (n=128) |
| primary C7 | not assessable (readout gates) | -1.2075 [-1.3035, -1.1115] (n=128) |
| replication Q1 | not assessable (readout gates) | -0.0102 [-0.0175, -0.0029] (n=128) |
| replication Q2 | not assessable (readout gates) | 0.0454 [0.0388, 0.0520] (n=128) |
| replication Q3 | not assessable (readout gates) | 1.4790 [1.4157, 1.5423] (n=128) |
| replication Q4 | not assessable (readout gates) | 1.2795 [1.2160, 1.3429] (n=128) |
| directional P3_raw | not assessable (readout gates) | 2.1769 [2.1116, 2.2422] (n=128) |
| directional P3_notice | not assessable (readout gates) | 0.8974 [0.8588, 0.9360] (n=128) |

composite: not assessable (readout gates)

