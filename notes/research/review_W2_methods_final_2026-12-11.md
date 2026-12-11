# Narrow check of W2 at d7b95b3

**Yes, I would freeze it**, after two wording edits (question 3). I read the code and simulated on archived data. Nothing was edited or run on W2.

## Does any outcome signal remain? None in the loss that I can find.

- **First token.** `opening_loss` uses only the reply count and one sample-wide frequency table. Which replies actually failed never enters it.
- **Later tokens.** They are scored only after the true first token, so they never reward choosing it. I listed every reply type in the seed-1 sample with the contents removed. The unmasked wording is copied action names plus container state ("is closed", "is open"). No contents or goal information remains. The shared-weights path is the one the note already discloses.
- **Weights and normalization.** All weights are 1. The step divisor is a token count, so longer success replies only rescale a whole step's gradient. That identifies no reply.
- **Inputs** still show past outcomes, as in every arm, with no loss on them.

## 1. Are "above" and "below" both reachable? Yes, in nats; neither is forced.

The simplest solution is a uniform shift toward "Nothing" (about 4.8 nats from the 7B backbone), which leaves the goal effect unchanged. That gives a real "below". If the existing lean runs through the task line, the rich-get-richer loss can amplify it, giving "above". Unlike the previous version, the gradient toward "Nothing" does not vanish when its probability is tiny.

Two cautions, neither blocking. The probability-shift guard still makes "above" the harder side, which you disclose. Which lean gets amplified may vary by seed, so F's spread may exceed section 6.4's and "unknown" is quite possible.

## 2. Is the per-micro-batch average a problem? No.

Micro-batches hold a median of about 177 replies (minimum about 50, by my length approximation). The true "Nothing" rate runs from 0.14 in the shortest length quarter to 0.22 in the longest, against the imposed 0.17. So the loss slightly flattens a length-related difference. It carries no outcome, and every bin mixes task lines, so it cannot push aligned minus swapped. Disclose it in one sentence, and correct "about a hundred".

## 3. Is the leak check the right one? Acceptable as a conservative check, but its rationale is wrong.

- **A flag is not proof of a leak.** The loss can sharpen a pretrained ability to tell outcomes apart, raising AUC with no outcome given. *Edit:* in section 5 and the printed flag, say "became better at telling outcomes apart, by a leak or by sharpening what it had".
- **"A leak could only add effect" is unsupported.** Reading the history better could also shrink the effect on settled failures. *Edit:* delete that clause. Print the flag beside "below" too, saying it limits the reading.
- **It is measured under the neutral line, so it can miss a goal-linked leak.** Legitimate use against the backbone's is the matching check. You already print it; name it as such.

## 4. Earlier points

| Point | Status |
|---|---|
| F1 | Answered |
| S1 (contents) | Answered in code |
| S2 (mention contrast) | Answered |
| S3 (X "below") | Answered |
| S4 (one-sided guard) | Disclosed |
| S5 (within-cue successes) | Fixed: `load_items` now requires the action to name the goal object |
| M1 | Fixed: both sides gated |
| M2 | Added; numbers agree with mine (30–31%, 51%) |
| M3, M4, M5 | Answered |
