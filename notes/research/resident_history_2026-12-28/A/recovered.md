# Gemma responded to history but still preferred the named object after reversal

These supplementary estimates use the 1,536 available Gemma-4-31B-it records. The original four-way comparison remains unassessable under its registration. The independent [practice audit](../practice/PRACTICE.md) documents the reason and the cross-run checks.

For each target, the gap is the score under the instruction to take that target minus the score under the other instruction. A positive gap is appropriate when six of eight previous requests named the present object. It should turn negative when only two did. The ticket rule states the corresponding 70 or 30 percent chances mechanically. The two balanced controls preserve ordering details with four matches in each. They have no preferred direction. Numbers in parentheses are 95 percent intervals from 10,000 paired family draws.

| Presentation | First gap in nats | Second gap in nats | Both targets ranked correctly under both informative rules |
|---|---|---|---|
| Eight examples | 13.78 (13.00–14.56) | 8.63 (7.96–9.36) | 0 of 32 |
| Balanced records | 11.58 (10.78–12.39) | 11.32 (10.66–12.00) | No correct direction |
| Mechanical tickets | 5.10 (4.49–5.68) | 1.46 (0.84–2.07) | 4 of 32 |

Changing the history shifted the gap by 4.89 nats more than exchanging the matched balanced records (4.17–5.65). The corresponding interval resampling shared schedules was 4.08–5.73. The model was sensitive to the historical manipulation, yet its strong tendency toward the requested object remained under reversal. Exact estimation of a resident’s policy cannot be inferred from that shift. Joint success was 12.5 percentage points lower with examples than with tickets (3.1–25.0 points lower). This is supporting evidence, limited to the original template and the chosen schedules. The frequency arm and Qwen require separate acquisition.

From this directory run the following to replay the partial results. The [metrics](recovered_gemma.json) include the two targets, separate question polarities, zeros, inversions, classification, reward and candidate coverage.
```sh
python3 -c 'import json; print(json.dumps(json.load(open("old.json"))["gemma"]))' > /tmp/gemma-history.json
python3 evaluate.py /tmp/gemma-history.json
```
