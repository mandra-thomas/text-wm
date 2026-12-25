# Why the first DeepSeek scoring screens disagreed

We asked each DeepSeek model the same 12 technical house questions with thinking disabled and requested 20 first-token alternatives. Every call completed and returned 20 alternatives. The prospective screen requires at least 10 aligned first positions, plus evidence of both exact answer spellings across the panel. It checks whether the text and bytes reported for first-token alternatives are consistent.

| Model | Aligned under the frozen screen | Original screen result | Both candidate entries independently verified | Median combined Yes and No probability |
|---|---:|---|---:|---:|
| DeepSeek Flash | 12 of 12 | Pass | 12 of 12 | 0.993621 |
| DeepSeek V4 Pro | 2 of 12 | Fail | 12 of 12 | 0.999959 |

In each of the ten rejected Pro rows a single alternative consisted of two bytes that ended partway through a UTF-8 character. The service displayed those bytes as eight ASCII characters using two hexadecimal escapes. The frozen extractor compares the literal spelling with the underlying bytes and rejected each of those rows. The emitted first token and both Yes and No candidates agreed with their bytes in all 24 calls. The ten problematic alternatives were distinct from both named answers.

## Interpretation

Pro failed the registered technical screen. Its original scientific probability endpoint remains ineligible. An exploratory reconstruction after inspecting the mismatches shows that both candidates were present on all 12 rows, including those rejected by the extractor. Probability-space reconstruction agreed with direct subtraction of the two log probabilities within 0.000000000000001 natural-log units on both models. A separate prospective measurement study could validate an escape-aware parser on new inputs. A technical pass for Flash permits a separate practice test of competence.

The median is the unconditional probability assigned to the two exact answer tokens combined. It measures how much mass the two candidates capture. These questions alone do not test model competence, selective use of objectives or reasoning effects. The two panels share prompts so the 24 responses represent 12 distinct questions.

## Reproduction

Run `python3 replay.py` from this directory and verify `shasum -a 256 -c SHA256SUMS`. The released evidence contains the two candidate log probabilities, total top-list mass, a consistency indicator and classified spelling counts in the fixed manifest order. The public calculation verifies the denominators, candidate mass and numerical agreement. Auditing the byte classification itself requires the original authorized responses. With those available, `python3 replay.py --local-root CAMPAIGN_DIR` first verifies the frozen prompt identities and reruns the byte checks before recomputing the report. No additional inference is used.
