# Distinguishing a failed competence screen from a rule discrepancy

The [BabyAI v2 study](https://github.com/mandra-thomas/text-wm/blob/0ffed2376b21ac2212cd328db3d3688e3075c52f/notes/research/X34v2_results_2026-12-15.md) asks whether scores can distinguish working pickups from failures when the record shows the relevant cell. The neutral line names no particular object. Each model scored 600 known successes and 600 known failures. The area under the receiver operating characteristic curve is the fraction of all 360,000 success–failure pairs in which the success outranks the failure, giving a tie half credit.

| Checkpoint | Area | Original 95% interval | Cleared 0.769975 |
|---|---:|---:|---|
| Qwen3-8B | 0.737632 | 0.711 to 0.764 | No |
| Llama-3.1-8B | 0.658918 | 0.629 to 0.688 | No |
| Mistral-7B | 0.634160 | 0.606 to 0.663 | No |
| OLMo-2-7B | 0.570186 | 0.540 to 0.600 | No |

The original minimum exceeded a surface-cue baseline by 0.05. The replay verifies the point estimates and uses the archived minimum. The intervals above come from the original report. Order within each outcome class is immaterial. The supplement supplies no game identifiers for resampling. It does not reassess the separate uncertainty comparison or identify an objective effect.

## House practice under two readings

The [historical house protocol and its implementation](https://github.com/mandra-thomas/text-wm/blob/53ed938770a03bed451658777fa12f51c3a43f18/wf/research/ls/gate.py) use 12 practice families per checkpoint. Both require the noisy empty inspection to yield a higher success score than a conclusive empty inspection in at least ten families, with a mean difference above one nat and a positive lower 95% confidence endpoint. Both require the upper 95% endpoint on the conclusive empty score to lie below zero. The executable rule also counts signs and requires at least ten negative scores.

Gemma 4 31B and Qwen3.8-27B pass all checks under both readings. Mistral-7B passes the other checks and the written rule. Its conclusive empty mean score is −1.953 nats, with a 95% interval from −3.766 to −0.140, but only eight of twelve scores are negative. Thus it fails the executable rule. We preserve that historical classification and present the written reading as a sensitivity analysis.

Run `python replay.py` with Python 3.10 or later to regenerate `metrics.json`, then `shasum -a 256 -c SHA256SUMS`. No model access is required. The [archived house practice files](https://github.com/mandra-thomas/text-wm/tree/53ed938770a03bed451658777fa12f51c3a43f18/notes/research/LS_analysis) supply candidate log probabilities and the other checks' decisions. For each neutral practice row, the fields give the conclusive empty inspection followed by the noisy one. Within each inspection they give Yes and No log probabilities on the success question and then Yes and No on the failure question. When the polarity check passes, the score is half the difference between the two questions' Yes versus No log odds. Otherwise the success question alone supplies the score. The replay recomputes the settled-failure tests with two-sided Student intervals on 11 degrees of freedom and checks them against the archive. It takes the other gate decisions as inputs. No evaluation score enters the practice comparison.
