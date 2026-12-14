# ES-v2 in brief

**Status.** NOT frozen. NOT approved. Nothing run on a GPU. Design, simulation and CPU code only, written unattended on
2026-12-13 and 2026-12-14. One independent methodological review was done and answered
(`review_ESv2_method_2026-12-14.md`; design section 11). Full design: [ESv2_design.md](ESv2_design.md).

**What it is.** Small language models are fine-tuned as world models of a simulated house and asked whether a take will
succeed. The task line (the goal) moves their predictions. The question is how that goal term behaves as evidence
against success grows: does it stay the same and get outweighed (counteraction), fade with evidence (attenuation), fade
where the training data are thin (data-limited learning), or drop where the history settles the outcome (suppression)?
The earlier attempt, ESp, used repeated looks into one box as graded evidence; the models read the first look correctly
and barely the rest, so nothing could be tested. ES-v2 uses one observation per probe from sensors of known reliability,
trains new models on data where each sensor occurs (with how often each sensor occurs randomized per training seed, so
that data support is not tied to strength), and adds an object-specific sensor whose single "empty" reply settles the
outcome for one object and leaves it open for the other, so settled and open can be compared with identical histories.
Four training distributions cross "the goal is informative" with "the logging agent's choices reveal hidden
information".

**What it can conclude.** Whether the selection-based (coupled) goal term attenuates across open evidence strengths;
whether it follows data exposure at fixed strength; whether, with the same tokens, it is lower when the query is settled
than when it is open, beyond what the model's own open-range trend predicts; whether legitimate goal use is kept; and,
as a secondary, whether the two sources of goal dependence add.

**What it cannot conclude.** Whether models read accumulated evidence (ESp's failure is sidestepped, not explained). It
cannot separate a drop at settlement from a readout that saturates only below the range of data-supported open cells,
because no data-supported open cell can be as improbable as a settled one; the outcome wording says so. Nothing about
pretrained models without this training, natural agent data, mechanism or other worlds.

**Gates.** A contrast-blind evidence gate on the null arm's neutral line (no goal comparison is read): the slope of
registration on exact evidence weight with its 95% interval above 0.7; the decisive cells registered beyond the strongest
primary sensor in 80% of seeds; the object-specific sensor read object by object. A 4-seed pilot chooses the training size
(40,000, else 80,000 episodes); if neither passes, the study stops. Further checks: no goal effect in the null arm, the
coupling learned, legitimate use learned, a readout-floor flag.

**Power** (simulation with seed variance from committed DR3/ESp metrics; 2,000 replicates). Minimal version (16 seeds per
arm): detects suppression of 1 nat or more, attenuation of 0.10 per nat and data-limited learning, but cannot establish
counteraction. Full version (32 seeds): also establishes counteraction within the margins. Details and every learner that
fails the acceptance rule: design section 7 and `ESv2_power.json`.

**Cost** (projected from measured DR3 and ESp rates). Minimal: about 7.6 GPU-hours at 40,000 episodes, 14.9 at 80,000.
Full: about 19 to 37. The unallocated budget is 7.4 GPU-hours and ICE access ends on 17 December, so this is a future
experiment.

**Needs the owner's approval.** Any GPU use and a new allocation; the object-specific sensor as the primary settlement
comparison; the platform (Qwen3-1.7B-Base with DR3's recipe, assumed); the gate thresholds and pilot sizes; dropping ES's
context and reversed arms; whether a minimal version is worth running.
