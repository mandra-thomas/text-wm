# Blinded recovery of rejected practice forecasts

The original comparison stopped after practice. Each mode covered the same eight families. The checkpoint and task were held fixed within each comparison. Immediate responses had 128 tokens and deliberative responses had 16,384, with different native templates. Two blinded ratings in separate sessions of the same model were required for an actionable answer from a completed, exactly reproduced rejection. Truncated responses stay unresolved. The lower and upper accuracy bounds count every unresolved prediction as wrong or right, respectively. Agreement and accuracy describe a selected practice sample. They cannot establish a held-out effect of deliberation.

| Model and mode | Strict valid | Recovered | Correct among valid after review | All-case accuracy bounds |
|---|---:|---:|---:|---:|
| gemma/immediate | 76/96 | 0 | 60/76 | 62.5% to 83.3% |
| gemma/deliberative | 84/96 | 12 | 96/96 | 100.0% to 100.0% |
| qwen/immediate | 96/96 | 0 | 70/96 | 72.9% to 72.9% |
| qwen/deliberative | 38/96 | 58 | 96/96 | 100.0% to 100.0% |

The two automated readers identified 32/32 and 32/32 controls. The reliability rule requires each reader to recognize at least 31 controls. Within each checkpoint, at least ten completed rejected forecasts must be rateable. Exact category agreement must reach 90%, actionability agreement 95%, with zero opposite labels. A failed screen leaves the semantic tabulation descriptive.

Gemma passed the reader screen. Of 12 completed rejected forecasts scored, the readers agreed on 12 categories and 12 actionability decisions, with 0 opposite labels.

Qwen passed the reader screen. Of 58 completed rejected forecasts scored, the readers agreed on 58 categories and 58 actionability decisions, with 0 opposite labels.

The accompanying analyze.py reconstructs the public numeric tables from a verified endpoint summary. Item records and generated text are excluded.
