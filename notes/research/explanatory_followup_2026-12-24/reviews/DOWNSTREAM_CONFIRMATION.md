# Downstream review confirmation, 24 December 2026

**All five findings are resolved for the CPU package.** I checked the revised implementations, guard tests, report, response, parent assessment and regenerated files against the earlier review. No further correction is required.

## Numerical check

I reconstructed the previous all-game support rule in memory by evaluating each event-weighted contribution with the original all-game mean. I ran that comparison using the same public locks at `217ac6eb` and the digest-verified projected current and outcome panels, and compared the results with revised `downstream/ced_metrics.json`. All 750 point estimates, invalid-draw counts and retained interval endpoints were exactly unchanged. The 224 revised support counts now measure games containing the event while preserving every game in the loss denominator and bootstrap. Of 14 changed suppression reasons, two were already suppressed as constant. Exactly 12 intervals disappeared. For Gemma improvements relative to omission, the misleading task had one supporting game and the neutral task had four. Each lost one mass interval and five nonconstant loss-contribution intervals. No other comparison lost an interval.

## Protocol and interpretation

The cached QFL wrapper requires the released replay class and a blind line before a policy is constructed. Tests reject actual, neutral and misleading task lines. The archived prefix counts are explicitly hypothetical. The report and parent assessment require a separately frozen disjoint sample or authorized reuse of a compatible release. They distinguish three branches for one decomposition from four for the interaction. The report documents cache and nonfinite-score behavior, distinct reference trajectories and the two private CED projections. It names donor geometry and the zero-cost forecast baseline, distinguishes unconditional event scores from conditional performance, and limits the loss partition to accounting for realized outcomes.

All seven downstream file digests matched. All nine tests passed with the checkout at `d3703a68`, including the one-, four- and five-game support fixtures, published-field checks and exact replay of the revised QFL JSON. No task-line inference, reserved CED access or confirmation access occurred. The objective-aware first-divergence intervention remains unmeasured.
