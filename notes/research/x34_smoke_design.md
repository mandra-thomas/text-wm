# X34 identity smoke: design (2026-12-11)

**Status.** Frozen with its code at the tag named in `x34_runs.md`. It replaces the larger smoke drafted at a3835ff,
which two independent reviews stopped (`review_x34_smoke_impl_2026-12-11.md`, `review_x34_smoke_method_2026-12-11.md`;
responses in `x34_smoke_review_responses_2026-12-11.md`). It scores no X3 or X4 item (`x34_deviations.md`, X34-D1) and
no treatment contrast.

## 1. The question

Does X34's scoring path give the same numbers as X2's? The cross-environment reading will compare X3 and X4 with
X2's items. A CPU test already shows that X34's prompt builder produces X2's messages exactly. This check covers the
rest of the path: the scorer, the software environment and the GPU type.

**What it can and cannot show.** A pass means the path reproduces X2's stored scores. It says nothing about X3 or X4:
not whether their prompts give a usable yes/no answer, not whether any model is competent there, and not how long
their longer prompts take. A pass is the expected result: X2's smoke and main runs of the same items were
bit-identical (implementation review).

## 2. What is scored

The success twin and the mention-matched failure of the first 20 pairs, in sorted pair-id order, of each of X2's two
primary populations (TextWorld; ALFWorld's one-object put-form stratum): 80 items. X2's own prompt, under the neutral
task line only, as the reply score and as the yes/no question. The four models of X1 and X2. The scorer refuses any
other item, prompt or line before a model is loaded.

## 3. Gate (`wf.research.x34.smoke_readout` writes `gate.json`)

Pass only if all five hold for every model:
- **I1** every item has a finite score in both forms;
- **I2** the tokenization gate passed;
- **I3** no score differs from X2's stored score by more than 0.01 nats, and none is missing;
- **I4** the longest prompt fits the model's context;
- **I5** the run is real, and its item file, commit and item hashes are the expected ones.

No job depends on this gate. A failure means the scoring path must be understood before X3/X4 are frozen.

## 4. Cost and rules

One job, the four models in turn, L40S only, 20 minutes: worst case 0.34 GPU-h of the 1 GPU-h cap, reserved in the
ledger before submission. Expected: about 6 minutes (X2 measured about 50 seconds of loading and 0.1 seconds per score).
Finished scores are kept and skipped on a resume. At most one resubmission, for an infrastructure failure only; a
failed gate is not retried. The readout job runs after the GPU job ends either way. Two CPU jobs use no GPU time: the
readout, and the tokenization check, which renders prompts and loads no model.

If the job has not started by 2026-12-16 12:00 EST it is cancelled and its reservation released. The ICE checkout stays at
the tag until the readout has run, because the gate compares commits.
