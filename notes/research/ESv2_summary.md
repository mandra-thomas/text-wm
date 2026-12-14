# ES-v2 in brief

**Status (2026-12-14, pipeline pass).** NOT frozen. Nothing submitted or run on a GPU. The design (one independent
methodological review, "not ready", every finding answered in [ESv2_design.md](ESv2_design.md) section 11) is now
implemented for PACE ICE: data generation, DR3's training loop, neutral-first scoring, a hashed Gate E before any goal
line, goal-line scoring, the automatic analysis, Slurm jobs and a submit helper ([ESv2_pipeline.md](ESv2_pipeline.md)).
One independent review of the implementation and the revised method ("ready after fixes": one blocking, five major,
ten minor findings) is saved in `review_ESv2_pipeline_2026-12-14.md`; every finding was fixed or answered before the
pass's first commit (ESv2_pipeline.md section 12), and the fixes were not re-reviewed. The timing and competence smoke (the
contrast-blind pilot: null arm, 4 seeds, 40,000 episodes, neutral line only) is ready for the coordinator to submit at a
freeze tag; reserve 1.08 GPU-h (about 0.6 expected).

**What it is.** Small language models are fine-tuned as world models of a simulated house and asked whether a take will
succeed. The task line (the goal) moves their predictions. The question is how that goal term behaves as evidence
against success grows. Four accounts compete:
- it stays the same and is outweighed (counteraction);
- it fades with evidence (attenuation);
- it fades where the training data are thin (data-limited learning);
- it drops where the history settles the outcome (suppression).

The earlier attempt, ESp, used repeated looks into one box as graded evidence; the models read the first look and barely
the rest, so nothing could be tested. ES-v2 makes four changes:
- it uses one observation per probe, from sensors of known reliability;
- it trains new models on data in which each sensor occurs;
- it randomizes, per training seed, how often each sensor occurs, so that data support is not tied to strength;
- it adds an object-specific sensor whose single "empty" reply settles the outcome for one object and leaves it open
  for the other, so that settled and open can be compared with identical histories.

Four training distributions cross "the goal is informative" with "the logging agent's choices reveal hidden
information".

**What it can conclude.**
- Counteraction: the selection-based goal term survives, within margins, both across open evidence strengths and at the
  same token's settled query.
- Attenuation across the open range.
- Whether the open-range goal term follows data exposure at fixed strength.
- Whether legitimate goal use is kept.
- As a secondary, in the full version only: whether the two sources of goal dependence add.

**What it cannot conclude.**
- **It cannot say "suppression."** A goal term that fades faster at stronger evidence, a goal term learned only where
  the data show successes (the settled query has none), and a readout that collapses below the open range all produce
  the same drop at the settled query. A drop is therefore reported with its mechanism open. The review established
  this.
- Whether models read accumulated evidence (ESp's failure is sidestepped, not explained).
- Anything about pretrained models without this training, natural agent data, mechanism or other worlds.

**Gates.** All are contrast-blind and are read from the null arm's neutral line, scored and frozen before any goal line
is scored:
- the slope of registration on exact evidence weight, with its 95% interval above 0.7;
- the decisive cells registered beyond the strongest primary sensor in 80% of seeds;
- the object-specific sensor read object by object.

A 4-seed pilot chooses the training size (40,000 episodes, else 80,000); if neither passes, the study stops. Further
checks: no goal effect in the null arm, the coupling learned, legitimate use learned.

**Power.** Simulated with seed variance from committed DR3/ESp metrics (failed-retry SDs for settled cells, open-cell SDs
rising as support thins). Establishing counteraction needs about **64 seeds per arm**: 0.95, or 0.50 to 0.65 under
pessimistic inputs. 32 seeds detect a 1-nat settled drop (0.97) and attenuation of slope −0.15 (0.95). 16 seeds detect
only large effects.

**Cost** (projected from measured DR3 rates with `scripts/research/ESv2_cost.py`; the smoke replaces the projection
with ES-v2's own measured rate):

| Version | Arms × seeds | Expected GPU-hours (40,000 / 80,000 episodes) | Reserve, one shard |
|---|---|---|---|
| detection only | 3 × 16 | 7.1 / 12.8 | 9.6 / 17.0 |
| minimal | 3 × 32 | 14.1 / 25.5 | 18.7 / 33.6 |
| full | 4 × 64 | 37.3 / 67.8 | 49.1 / 88.7 |

Only the full version is sized to establish counteraction (0.95 at 64 seeds under the base inputs; 0.36 at 32). No
version is a default: the smoke runs first, and the owner decides on any main version with its measured cost.
Plus the smoke (1.08 reserved, about 0.6 used) and, only if it fails its rule, the 80,000-episode pilot (1.67). The
unallocated budget was 7.4 GPU-hours on 2026-12-13 and ICE access ends on 17 December: the smoke fits; any main
version needs the owner's allocation.

**Decided in the pipeline pass (recorded in ESv2_pipeline.md section 9; the owner may overrule before the freeze).**
The object-specific sensor as the primary settlement comparison; the gate thresholds and the pilot ladder as simulated;
the context and reversed arms dropped; the pipeline's one independent review as the re-check of the post-review fixes;
seeds 1700 to 1763 and 1790 to 1793; Qwen3-1.7B-Base with DR3's recipe for the smoke.

**Still needs the owner's decision.**
- Whether a design that cannot read suppression is worth a main run, and which version (the GPU allocation).
- The main study's platform beyond the smoke (Qwen here, or the from-scratch CPU platform for 64 seeds).
- A hold-out variant that could address the zero-support limit.
