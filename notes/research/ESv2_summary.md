# ES-v2 in brief (DRAFT, INCOMPLETE)

**Status.** NOT frozen, NOT approved, nothing run on GPU. Design work only, done unattended on 2026-12-13 and stopped
early; see [ESv2_HANDOFF.md](ESv2_HANDOFF.md) for what is finished. No independent review yet.

**What the experiment is.** World models of B's house are asked whether a take will succeed. The question is whether a
model that errs less on settled failures does so by reading evidence more strongly while adding its goal term unchanged
("counteraction"), or by shrinking the goal term where the evidence settles the outcome ("suppression"). The previous
attempt, ESp, used a ladder of repeated empty looks as graded evidence, and the existing adapters did not read it: they
read the first look correctly and almost ignored the second, third and fourth. Repeated looks almost never occur in
their training data. ES-v2 replaces the ladder by single observations from sensors of known reliability (miss
probabilities 0.6 down to 0.01, plus a perfect sensor), trains new adapters on data in which every sensor is common and
informative, and adds an object-specific sensor that is perfect for one object and unreliable for the other, so that the
same token can settle one query and leave the other open.

**What it can conclude.** If the models read the sensors (the competence gate), whether the goal term stays flat across
open evidence strengths (counteraction), shrinks with evidence (attenuation), or drops when the same sensor reply
settles the outcome (suppression with the token held fixed). Under the conservative draft rule, a drop at settlement is
only claimed when attenuation across open cells is shown to be absent within ±0.25 nats.

**What it cannot conclude.** Whether models read accumulated evidence (the ESp failure is sidestepped, not explained);
anything about mechanism, other worlds, pretrained models without this training, or natural agent data.

**Gates.** A contrast-blind evidence gate on the null arm's neutral line (slope of registration on exact evidence weight
with 95% interval above 0.7; the perfect sensor registered above the 0.01 sensor in 80% of seeds), calibrated by a
pilot that picks the training size from a fixed list; failure stops the study with no retry. ES's null-arm and
coupling-learned checks carry over.

**Cost (preliminary).** Projected from DR3's measured rates (about 3.6 minutes per run at 626 steps on one H200, job
7711143): minimal version (4 arms, 16 seeds, 40,000 episodes) about 7 GPU-hours plus about 1 for the pilot; full version
(4 arms, 32 seeds) about 14 to 26 GPU-hours depending on training size. To be confirmed by a timing smoke on ES-house.

**Power (draft, 300 simulation replicates).** 16 seeds per arm detect a half-nat drop at settlement with probability
0.88 but rarely establish equivalence; 32 seeds detect it with 0.99 and establish flat attenuation in about 88% of null
runs.

**Needs the owner's approval.** Any GPU spending; the object-specific sensor as the primary settlement comparison (ES
amendment 4); the conservative outcome rule (option (a) in the design, section 4); the gate threshold of 0.7; the platform
(Qwen3-1.7B-Base with DR3's recipe, assumed but not decided).
