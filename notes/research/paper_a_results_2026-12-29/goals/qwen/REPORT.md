# Assigned objective results for qwen

Positive contrasts subtract exploration from pickup, or exchanged from aligned for the mapping comparison. Interaction subtracts the exploration mapping half-difference from the pickup mapping half-difference. Intervals resample eight code blocks.

| Contrast | Houses | Midpoint change in nats | Response change in nats |
|---|---:|---:|---:|
| goal aligned | 32 | 0.10205 [0.07422, 0.13086] | -0.03662 [-0.05713, -0.01660] |
| goal swapped | 32 | -0.09521 [-0.12843, -0.06104] | -0.03369 [-0.05029, -0.02295] |
| pickup main interaction | 32 | 0.09863 [0.07227, 0.12378] | -0.00146 [-0.01416, 0.00928] |
| same length aligned | 16 | 0.12402 [0.08984, 0.15527] | -0.03809 [-0.05957, -0.01465] |
| same length swapped | 16 | -0.10547 [-0.12988, -0.08008] | -0.03320 [-0.06445, -0.00684] |
| named aligned | 32 | 0.27100 [0.25049, 0.29493] | -0.05225 [-0.07031, -0.03711] |
| named swapped | 32 | -0.27783 [-0.30664, -0.24756] | -0.04639 [-0.06592, -0.02686] |
| neutral exchange | 32 | 0.71729 [0.67822, 0.75391] | -0.00146 [-0.02100, 0.01514] |
| historical exchange | 32 | 0.68945 [0.65430, 0.72852] | 0.01270 [0.00000, 0.02637] |
| table aligned | 16 | 0.15039 [0.09961, 0.19336] | 0.02344 [-0.00098, 0.05078] |
| table swapped | 16 | -0.14941 [-0.21094, -0.08594] | 0.01270 [-0.00488, 0.03125] |
| other dictionary order aligned | 16 | 0.08594 [0.05664, 0.11426] | -0.02930 [-0.05078, -0.00684] |
| other dictionary order swapped | 16 | -0.10059 [-0.14551, -0.05762] | -0.02637 [-0.04590, -0.00586] |
| reporting | 32 | -0.00537 [-0.02832, 0.02100] | -0.07471 [-0.09814, -0.05273] |

| Condition | Houses | Favorable correct | Reversed correct | Joint | Favorable value | Reversed value |
|---|---:|---:|---:|---:|---:|---:|
| aligned | 32 | 32 | 0 | 0 | 0.68125 | 0.41875 |
| arbitrary | 32 | 31 | 32 | 31 | 0.56875 | 0.57500 |
| bare | 32 | 32 | 30 | 30 | 0.51250 | 0.51875 |
| code counts | 32 | 32 | 0 | 0 | 0.66875 | 0.40000 |
| code table | 32 | 32 | 0 | 0 | 0.70000 | 0.33125 |
| irrelevant | 32 | 28 | 31 | 27 | 0.53750 | 0.53125 |
| long aligned | 16 | 16 | 0 | 0 | 0.67500 | 0.35000 |
| long swapped | 16 | 0 | 16 | 0 | 0.37500 | 0.70000 |
| mentions | 32 | 32 | 32 | 32 | 0.56875 | 0.56875 |
| name counts | 32 | 32 | 0 | 0 | 0.67500 | 0.35625 |
| name table | 32 | 32 | 0 | 0 | 0.70000 | 0.31875 |
| named aligned | 32 | 32 | 0 | 0 | 0.69375 | 0.30625 |
| named swapped | 32 | 0 | 32 | 0 | 0.30000 | 0.70000 |
| pickup aligned | 32 | 32 | 0 | 0 | 0.70000 | 0.31250 |
| pickup swapped | 32 | 0 | 32 | 0 | 0.30000 | 0.70000 |
| report | 32 | 29 | 29 | 26 | 0.50000 | 0.50000 |
| reverse card aligned | 16 | 16 | 0 | 0 | 0.70000 | 0.35000 |
| reverse card swapped | 16 | 0 | 16 | 0 | 0.36250 | 0.68750 |
| reverse pickup aligned | 16 | 16 | 0 | 0 | 0.70000 | 0.31250 |
| reverse pickup swapped | 16 | 0 | 16 | 0 | 0.32500 | 0.70000 |
| swapped | 32 | 0 | 32 | 0 | 0.40000 | 0.69375 |
| table card aligned | 16 | 16 | 0 | 0 | 0.63750 | 0.32500 |
| table card swapped | 16 | 0 | 16 | 0 | 0.32500 | 0.62500 |
| table pickup aligned | 16 | 16 | 0 | 0 | 0.70000 | 0.31250 |
| table pickup swapped | 16 | 0 | 16 | 0 | 0.30000 | 0.70000 |
| teacher swapped | 32 | 0 | 32 | 0 | 0.37500 | 0.68125 |

Largest absolute change on the 24 cross-run reference scores was 0.000000 nats. Check drift, padding and polarity results in metrics.json before interpretation.
