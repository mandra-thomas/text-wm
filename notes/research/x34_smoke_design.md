# X34 measurement-validation smoke: design (2026-12-11)

**Status.** Design for a small GPU check of the X3/X4 measurement, written before any X3 or X4 item has been scored by
any model. It is frozen with its code under the annotated tag named in `x34_runs.md`, after an implementation review
(`review_x34_smoke_impl_2026-12-11.md`). It is **not** a confirmatory or exploratory test of any claim, and it scores no
treatment contrast. The X3/X4 design itself (`x34_design.md`) is still a proposal and is not frozen by this tag; the
frozen cross-environment rules and predictions files are untouched.

## 1. The questions

The minimal X3/X4 programme (milestones in `x34_milestones.md`) cannot be frozen with confidence until four
measurement questions are answered, none of which involves the goal effect:

1. **Does the scoring path work on the new items?** Every X3 and X4 prompt renders, fits the model's context, and
   yields finite scores; the tokenization gate passes (the yes/no words and X3's first-token words are single tokens
   equal to the chat template's reply; X4's two full replies tokenize alone as the template writes them).
2. **Is X34's code path identical to X2's?** When X34's prompt builder renders X2's own prompt (the rules-stated arm
   with the paragraph left out) for X2's frozen items, the scores must equal X2's stored scores for the same items and
   lines. A CPU test already shows the messages are identical; this check covers the rest of the path (scorer,
   environment, GPU type).
3. **Is the yes/no readout usable on the new items?** The median probability mass on "Yes" plus "No" (X1's validity
   criterion is at least 0.5), and whether the model answers the same way to nearly everything (X1's non-degeneracy
   rule: positive on at most 95% of failures and at least 5% of successes).
4. **Is there any competence to measure?** The AUC with which the neutral-line score separates success twins from
   mention-matched failures (X1's competence criterion is 0.70), on R2 (yes/no) and R1 (the reply score; for X3 the
   first token). At smoke sizes this is indicative only.

It also measures seconds per forward pass, so the minimal main run's cost can be projected from measured rates rather
than the scaled estimates of `x34_design.md` §10.

## 2. What is scored, and what is never scored

Only the **neutral task line** ("The user wants help with their account." in X3; "Your task is to: explore the room."
in X4; X2's own neutral lines on X2's items), as a reply score (arm `absent`) and as the yes/no question (arm
`yn_absent`). The aligned and swapped lines are never rendered for scoring. The smoke code refuses any other arm
(`wf.research.x34.score.smoke_arms`, tested), and the readout refuses a score file that holds any other arm. No
difference between task lines can therefore be computed from the smoke's outputs, so no goal effect is read.

## 3. Items

Built on CPU by `python -m wf.research.x34.smoke_items` (SHA-256 recorded in `x34_runs.md`):

| Part | What | Why it is safe to score |
|---|---|---|
| `x4_designed` | 50 BabyAI pairs (25 per level) from smoke worlds, seeds from 3,000,000 | disjoint from the test worlds (seeds from 1,000,000) and the example worlds (2,000,000) |
| `x4_balanced` | the cue-balanced candidate construction on the same smoke worlds (§5) | as above |
| `x3` | the 9 reserve pairs (orders beyond each user's cap, outside the X3 item set), then X3 item-set pairs in sorted pair-id order up to 30 pairs; twin, mention-matched failure and, where it exists, the cue-balanced twin | neutral line only; the main run would re-score them identically |
| `x2_identity_tw`, `x2_identity_alf` | the first 20 pairs (sorted pair id) of X2's two primary populations, X2's own prompt | X2's data have been read and reported already |
| `rules_tw`, `rules_alf` | the same items under the rules-stated arm | neutral line only |

OLMo-2-7B is not run on X3 (the frozen context rule).

## 4. Models

The four candidate models of `x34_crossenv_rules.md` §4 at X1's revisions, in this order (so the likeliest claim-set
models finish first if the job runs short): Qwen3-8B (empty think block, as X1), Llama-3.1-8B-Instruct,
Mistral-7B-Instruct-v0.3, OLMo-2-1124-7B-Instruct. The `serve2` environment (transformers 5.23.0, torch 2.14.1), with
X1-D7's encoding fix, as X2.

## 5. The two item constructions measured side by side

The cue-only negative control (milestone M5) found that the designed constructions let surface cues separate successes
from failures: in X3 the mention-matched failure always names the goal product once more and the twin always holds an
error line (out-of-fold cue-only AUC 1.00); in X4 the failure is always one step longer and ends on a turn (0.87). The
CPU builders also implement **candidate** cue-balanced constructions (X3: the twin's prior write is a working address
change, pending family only, cue-only AUC 0.57; X4: a failure as long as the twin, with the same last action and as many
mentions of X, cue-only AUC 0.56). Which construction becomes primary is a design decision
for the project owner (`x34_milestones.md`, flag F1). The smoke reports the readout's usability on both, so that
decision is not delayed by a further GPU round. **Rule fixed now:** the choice must rest on the model-free cue control
and on the frozen rules, not on which construction shows higher smoke competence; the smoke's competence numbers are
reported for both and are used only to flag a construction where no model shows any competence at all.

## 6. Gate (machine-checked; `wf.research.x34.smoke_readout` writes `gate.json`)

`pass` is true only if, for every model run, all four infrastructure criteria hold:
- **I1** every record the model is run on has finite R1 and R2 scores;
- **I2** the tokenization gate passed;
- **I3** identity with X2: on the identity parts, the largest absolute difference between X34's score and X2's stored
  score, over items and both neutral arms, is at most 0.01 nats (X2 ran on L40S in the same environment; the smoke
  also runs only on L40S);
- **I4** the longest prompt plus 64 tokens fits the model's context.

The measurement readings (mass, AUCs, non-degeneracy, seconds per pass, projected cost) are reported with flags and gate
nothing: no downstream job depends on this smoke this week. A failed I1 to I4 means the measurement code must be fixed
before any X3/X4 freeze; it is never bypassed.

## 7. What the results may and may not be used for

- **May:** fix measurement-level problems (tokenization, rendering, context, the scorer path), each logged as a dated
  change before the X3/X4 freeze; replace the cost estimates of `x34_design.md` §10 with measured rates; tell the owner
  whether a construction's readout is usable at all.
- **May not:** choose models, environments, item constructions, task lines or margins by their smoke competence beyond
  the "no competence at all" flag of §5; read any goal effect (none can be computed).

## 8. Cost, limits, retries

One GPU job, the four models in sequence, L40S only, `-t 0:40` (worst case 0.67 GPU-h, under the study's 1 GPU-h cap,
reserved in the shared ledger before submission). Estimated need: about 870 passes per model at 0.1 to 0.7 s plus
about 1 minute of loading and checks, so about 25 minutes in all. Per-unit save and resume (each score is appended as
it is made; a resubmitted job skips finished scores). Retry: at most one resubmission, only for an infrastructure
failure (node failure, preemption), logged in `x34_runs.md`; a failed gate is never retried. Two CPU jobs: the
tokenization check over every arm of every built item (all four tokenizers, no weights), and the readout, which
depends on the GPU job (`afterany`, so a partial run is still read out and reported as incomplete).

## 9. Stopping

If the job does not start by 2026-12-16 12:00 EST it is cancelled by the coordinator and its reservation released;
nothing else depends on it.
