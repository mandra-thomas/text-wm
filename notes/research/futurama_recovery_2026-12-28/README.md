# Futurama results recovered on 28 December 2026

The [release index](INDEX.md) links 44 earlier commits. All were reachable from the corresponding GitHub branches. All 148 listed checksums matched. These checks establish file integrity. The three original evaluation panels below were also replayed from their journals. This release fills the missing Gemma one-box result, supplies the complete registered maintenance estimates behind previously published comparisons, and preserves all nine original practice summaries in [practice.json](practice.json). Six stopped at practice, including Qwen on the original one-box study. Later supplementary analyses have separate eligibility decisions. The practice keys a, b, c, iv and vi denote one box, maintenance, price choices, reasoning and independent-number controls respectively.

## Gemma-4-31B-it in a box with a single item

A message machine usually names the present object, names either object at random, or usually names the absent object. The two informative probabilities are 90 and 10 percent. For each of two fixed pickups per family, a correct response ranks the matching request above the other in the first case and below it in the last case. Each score averages the success log odds and the negative of the failure log odds. The table reports the share of targets that met both requirements, out of 64, with 95 percent bootstrap intervals resampling the 32 families.

| Wording | Assigned task | Quoted message |
|---|---|---|
| Object name | 40.6% (26.6–56.3) | 54.7% (40.6–68.8) |
| Operation code | 10.9% (3.1–20.3) | 4.7% (0–12.5) |
| Descriptive clue | 23.4% (12.5–35.9) | 37.5% (25–51.6) |

Averaging the two roles, changing from names to codes reduced joint success by 39.8 percentage points (95 percent interval 26.6 to 53.1). This is a useful supporting comparison. The prompts also change repeated words and the difficulty of reading the message. They cannot distinguish these explanations. The 5,888 prompts include the main comparisons, alternative action spellings and comprehension questions. The [complete estimates](gemma-a.json) include both-target criteria, ties, diagnostic probes and paired contrasts.

## Maintenance

A machine receives a work order based on its hidden state. A separate noisy automatic test is unaffected by the request. For each of 32 machines, both models ranked the test correctly under favorable dispatch with either wording. Under reversed dispatch, Gemma was correct for one machine with a count table and six with percentages. Qwen3.8-27B was correct for zero and one respectively. The reversal difficulty extends to this test, though ranking by machine state alone would suffice. The full 1,536-prompt results for [Gemma](gemma-b.json) and [Qwen](qwen-b.json) include machine-level uncertainty and tie counts. The listing order varies between machines, so this study cannot identify the effect of swapping order within a machine.

Run `python3 replay.py` here with NumPy installed. The two original panel modules regenerate each stimulus. The compressed records retain the model revision, input token digest, candidate IDs, logits, log probabilities and score. The script joins by unique ID, checks both score calculations and reproduces each released analysis.
