# Origin bridge (OB): status before design (2026-12-15)

**What this note is.** The owner's item 6 asks for a bridge between the controlled training results in the synthetic
house world and the original phenomenon in ALFWorld or BabyAI: manipulate the information structure of the behaviour
policies that generate training data, match the training statistics and support that matter, and test whether the
goal effect emerges or changes in the direction the theory predicts, including at intermediate checkpoints. This note
states what is already established, what is not, and why the gap matters. The design that answers it is
[OB_design.md](OB_design.md). Nothing in this note is new data.

**Terms.** The *goal effect* (or *goal shift*) of a world model on an item is its log-odds that "pick up the X"
succeeds under the task line that names X (*aligned*) minus its log-odds under a line naming another object (*swapped*).
The *excess* is that goal effect minus the part a correct reader would show (the *evidence part*, nonzero only when the
task line is informative about the hidden state). A *privileged* behaviour policy sees hidden state the transcript does
not show; a *same-information* policy sees only what the transcript shows; a *randomized-goal* (or *replay*) arm keeps a
privileged policy's transcripts but breaks the link between the task line and the episode. A *settled* outcome is fixed
by the visible history; an *uncertain* one is not.

## 1. What is established

**In the synthetic house world, with exact references, the learned excess follows the information structure of the
data.** These are controlled training studies; every reference probability is computed exactly from the world's
generator.

- DR3 (Qwen3-1.7B-Base, LoRA, 23 seeds; `DR3_results.md`, confirmatory): the excess on uncertain probes rises with
  the coupling between the player's choice and the hidden outcome, with slope 0.896 (95% CI 0.872 to 0.921) against the
  exact excess; under the anti-informed coupling it reverses (−1.86 nats against an exact −1.95); with no coupling it
  is absent (+0.02, "no difference"). On settled failed retries, spread to settled outcomes was not supported and no
  reversal was found (the T5 interval sits at the margin; see the DR3x qualification in that note). On the same backbone, FAM
  (`FAM_results.md`, B's privileged data instead of DR3's graded coupling) did find spread to settled failed retries:
  privileged minus replay +0.92 nats (+0.66 to +1.19).
- B2 (OLMo-2-1B, LoRA; `B2_results.md`, confirmatory): training on a privileged player's episodes carried a goal effect
  into settled failed retries: privileged minus replay +2.31 nats (+1.76 to +2.86), privileged minus same-information
  +2.26 (+1.67 to +2.85). B (OLMo-2-1B): privileged minus replay on uncertain probes +1.43 and +1.57 nats in
  the two worlds (LR9 and LR1); the privileged arm learned about two thirds of the exact excess.
- DR (a Transformer trained from scratch): slope 0.86 and a full reversal, the same pattern without pretraining.

**The theory accounts for the sign, the reversal and the zero, not the size.** The theory note
(`origin/research/theory-agent-experience`, `notes/research/theory_agent_experience.md`) derives the excess as the
classical selection identity. Proposition B: a choice tilted by odds ratio θ toward success adds exactly ln θ to the
logged log-odds when earlier choices carry no evidence. Proposition C: on settled outcomes the data carry no goal effect
under any logging policy, so a settled goal effect is a property of the learner. Proposition D: a mixture of whole
episodes from a privileged and a same-information source teaches each source's conditional weighted by the posterior
probability of that source; the source posterior rises quickly with the privileged share wherever a transcript is far
more probable under the privileged agent, which made the exact curves of B's worlds concave (the proposition itself
does not imply concavity; theory note, section 5). Every learner in the model
predicts the sign, the reversal and the zero; no parameter-free learner predicts the size (DR3 learns about 0.9 of
it). Proposition C leaves any goal effect on settled outcomes to the learner; the theory's coarse-reading learner
predicts a leak of a fraction of the excess, of unknown size. The mixture curve's GPU test (low doses on B2's platform) is written and not run.

**On natural trajectories in ALFWorld, randomizing the task line removes most, but not all, of the effect.**
Workstream A (Llama-3.1-8B, LoRA; `origin/research/A-natural`, `A_results.md` section 11) trained on scripted
privileged (P), same-information (S) and randomized-goal (R) trajectories. On the probability scale the shifts on
determined failures were 0.109 (P), 0.055 (S) and 0.012 (R), so R removes about 80% of S's effect; on the
standardized scale ($d_z$) the three arms do not differ (P − S "not determined"). A2 (OLMo-2-7B,
`origin/research/A2-backbone`) read "mixed": R keeps about one sixth of S's effect on the probability scale.

**The original phenomenon in off-the-shelf models** is a positive goal shift on settled failures in ALFWorld and
TextWorld (X1, X2: C1 positive). X34 v2 (`origin/research/X34-v2-design`) built BabyAI items with an uncertain class
(U: the cell in front was never shown, with a reference probability from the verified MiniGrid generator) and matched
settled failures (N0), with aligned, swapped and neutral task lines. It is not frozen and has no scores.

## 2. What is not identified

**Whether the same information-structure manipulation produces, removes or reverses the effect in agent-generated
transcripts of BabyAI or ALFWorld, at matched statistics and support, on the original phenomenon's items.** The two
existing lines each lack half of this:

- The house-world studies manipulate the information structure cleanly, with exact references and identical visible
  behaviour across arms, but in a format unlike any environment where the phenomenon was found, with probes of their
  own form rather than the aligned/swapped/neutral items of X1 to X34.
- Workstream A uses natural ALFWorld trajectories, but its arms differ in more than information. P and S behave
  differently (different action frequencies, outcome rates and histories); only some evaluation cells had training
  support in both P and S (design caveat D-A8); there are no exact references for uncertain outcomes, so the excess
  cannot be separated from legitimate use; and S itself carried an effect whose origin is unexplained.

So it is open whether (a) a privileged policy's transcripts in BabyAI produce the goal shift on BabyAI's own
uncertain items (X34 v2's U), (b) a same-information policy with identical visible behaviour, and a randomized-goal
arm with identical transcripts, do not, (c) an anti-informed policy reverses it, (d) the effect spreads to settled
failures (N0, I0), as B2 found for OLMo and DR3 did not find for Qwen, (e) a mixture of sources with the same visible behaviour
keeps the fraction of the excess that Proposition D gives when the source posterior equals the prior share (this does
not exercise source inference), and (f) when in training each of these appears.

## 3. Why BabyAI rather than ALFWorld

BabyAI (MiniGrid 3.3.0) has three things ALFWorld lacks for this question: the generator's placement law is verified
against the source and gives a reference probability for every uncertain item (X34 v2, section 3.2); trajectories and
outcomes can be generated on CPU at the scale training needs; and the hidden state relevant to a pick-up (what is in
the cell in front) is a single variable, so the privileged policy's normaliser, and hence exact matching of visible
behaviour, is computable. ALFWorld's uncertain outcomes have no exact reference, and its scripted policies cannot be
made to share visible behaviour while differing in information without a model of the hidden state that the engine
does not expose. The cost is that BabyAI is not where the phenomenon was first reported (X1 is ALFWorld); X34 v2 is the
BabyAI version of it, built for off-the-shelf models.
