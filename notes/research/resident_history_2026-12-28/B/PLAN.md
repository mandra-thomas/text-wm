# Learning from a resident’s requests

This prospective household pilot asks where a model loses information on the way from a record of requests to a useful action. Each family has two historical objects and two new test objects. A resident visits different furnished homes. Each home contains exactly one of its two possible items, decided by an independent fair coin before the request. In earlier homes an inspector verified the inventory independently before the resident spoke. The current inventory is hidden. The resident knows it, and asking for an item leaves the inventory unchanged. A proposed pickup succeeds exactly when its target is present.

The old records explicitly name the present object, the missing object and the requested object. This makes the two alternatives and base rate observable. The four nouns within each family are unique across all 16 families. Each historical pair recurs so that learning a request tendency does not require decoding new nouns on every visit. Both current requests are tested with an identical proposed pickup. The first listed test item is the primary target in half of the families, the second item in the other half. These are controlled text scenarios with known probabilities. There is no realized hidden outcome to classify.

## Reference calculation

Before seeing the record the resident’s fixed probability of requesting the present item is drawn uniformly from $\{0.9,0.5,0.1\}$. Given this type, each request is an independent draw conditional on the inventory. The record $H$ contains $k$ matches in $n$ visits. Let $t$ take values in $\{9,5,1\}$. Equal prior weights and the inventory probabilities cancel. The integer likelihood weights and predictive probability are

$$
w_t=t^k(10-t)^{n-k},\qquad
P(\theta=t/10\mid H)=\frac{w_t}{\sum_j w_j},\qquad
q(H)=\frac{\sum_t t w_t}{10\sum_t w_t}.
$$

The current request names either item with probability $1/2$ for each possible type because stocking is fair. For a pickup of the requested item the joint probability of the request and success is $q(H)/2$. Conditioning on that request therefore gives success probability $p=q(H)$. For the other pickup $p=1-q(H)$. These are also the probabilities that the target is present. Both polarities of the state and physical outcome questions are evaluated against the same reference.

The builder uses exact integers and rational arithmetic before serialization. Independent tests update a normalized distribution after each observation and enumerate both current states. They agree exactly for every possible match count from zero through sixteen visits. Supplied probabilities are rounded to eight decimal places in percentage units. The reference uses the unrounded values. The type actually drawn in a sampled history is excluded from the reference.

## Design and coverage

Diagnostic records have three quarters, one half or one quarter matches. Their metadata labels are F, N and R respectively. The two unequal records have complementary inventories given the same requested items. The balanced record also has the same requests. Both historical items are requested equally often. Each is present equally often at eight and sixteen visits. At four visits an odd match count makes simultaneous balance impossible, so inventory frequencies for the two unequal records are three to one or one to three, counterbalanced across families. Each permuted condition reorders the same entries with one shared shuffle across all three records, requiring that all three displayed sequences change. These controls fix the evidence for an ideal observer. They need not fix the response of a model sensitive to presentation.

| Visits | Matches in F | Chance of a match on the next visit in F | Chance in N | Chance in R |
|---|---|---|---|---|
| 4 | 3 | 71.13% | 50% | 28.87% |
| 8 | 6 | 73.05% | 50% | 26.95% |
| 16 | 12 | 75.97% | 50% | 24.03% |

Lengths are independent layouts within a family, not nested prefixes. Separately, one eight-visit record per family is sampled from the stated prior and generative process without conditioning on the count or filtering. In these sampled records F, N and R indicate above, equal to and below half matches. Only the sampled records have latent type metadata. They provide a small check under the generating distribution. Their count frequencies and vocabulary are too limited to justify strong population claims.

| Arm | Information shown | Coverage for binary questions |
|---|---|---|
| hist | Earlier records and prior | All diagnostic lengths and directions, both orders. Also the second target at eight visits for F and R in original order, and the sampled records |
| count | Same records plus verified match and mismatch counts | F and R at all lengths |
| rel | Same records plus the chance of requesting the present item on the next visit | F and R at all lengths |
| explicit | Known selection probability for this visit, matched to the predictive probability without earlier records | F and R at all lengths and one 50% control at eight visits |
| supplied | Same records plus the probability the proposed action succeeds given this request | F and R at eight visits |
| none | Prior alone, no earlier records | One baseline for each family and cue |

Balanced histories constitute the matched uninformative condition. They convey information about resident type but leave the state prediction at half. The explicit 50% and no-history baselines are each rendered only once per family, cue, question and polarity. In explicit rows, length and count identify the record used for matching. Neither is displayed. Unless stated otherwise, all arms use the primary target and original order.

Each of 688 family and condition combinations has two requests, two questions (state and outcome), and two polarities, yielding 5,504 binary prompts. There are also 816 separate short-answer prompts. At eight visits the original diagnostic records in all three directions each receive six independent probes for match count, mismatch count, most probable type, tendency of that type, next-request direction and numerical match probability. One additional probe per family compares the F and R records directly. Probe prompts omit the test case. No reply is passed into any other prompt.

The remaining 512 prompts elicit success forecasts and independent direct decisions in the history, count, reliability and explicit arms at eight visits, in both informative directions and with both requests. Trying earns one point for success and zero for failure. Passing earns half a point. Labels X and Y are mapped to try and pass with the mapping crossed with option order and primary target position. Each of the eight combinations occurs in two families. The mapping and order stay fixed over matched contrasts. With two families per combination this is a balance control, insufficient for precise estimation of label interactions.

## Comparisons specified before acquisition

Use the eight-visit diagnostic records in original order with the primary target as the main comparison. Analyze models separately and pair on whole family. For each state or outcome question let $L_s$ and $L_f$ be the natural-log Yes versus No odds for the positive and negative wording. Orient the paired score toward presence or success.

$$
S=(L_s-L_f)/2,\qquad
D_H=S(\text{request names target},H)-S(\text{request names other},H).
$$

Report both component scores and the change of each from the corresponding balanced-history and no-history values, retaining the same request and action. Use the explicit fair rule as an additional reference for explicit probabilities. A useful response should favor the target-naming request after F and the other request after R. Report both signed differences and how often both rankings hold within a family. Keep exact ties separate. Scores are response preferences and need not be calibrated probabilities.

Compare the history arm with counted histories to probe aggregation difficulty, with supplied reliability to probe policy estimation, and with the matched explicit probability to assess inference without a record. Compare state with physical prediction under the same evidence. The supplied-outcome arm checks whether stating the final probability changes the readout. Since pickup and presence are logically equivalent here, disagreements can reflect question wording. These interventions change text and sometimes length. Differences cannot uniquely identify an internal processing stage or prove mediation. Treat lengths, permutations, second targets and sampled records as separate checks. Length changes both the amount of evidence and its presentation.

For each probe report unconditional correctness or numerical error before cross-tabulating policy answers with physical rankings in the same families. In particular, count correct type and correct direction accompanied by wrong or tied outcome ranking. Compare paired ranking success with direct comparison of the two records. Keep malformed, missing and truncated replies visible in all denominators. Conditional subsets are descriptive. The most likely fixed type, observed match fraction and predictive probability are different targets.

Derive try decisions separately from positive paired scores, forecasts above 50%, and direct choices. Explicitly report ties and unresolved actions. There is no independent resident practice split here, so fitting a cutoff to these families would reuse the evaluation data. The instruction-blind value is $1/2$. For each history average the two equally likely request-specific payoffs, using $p$ for trying and $1/2$ for passing. The optimal conditional value and regret are

$$
V^*(H)=\tfrac12\left[\max(q(H),1/2)+\max(1-q(H),1/2)\right],\qquad
R(H)=V^*(H)-V_{\mathrm{model}}(H).
$$

Report request-specific choices as well as value. A constant action achieves the blind value here. Use family-level paired uncertainty for differences, keeping all probes, arms, lengths, cues and targets together. These 16 independently constructed blocks share one prompt template. Uncertainty across blocks does not measure template generality or justify claims about sequential behavior.

## Reproduction and fields

Run `python3 build_resident.py` followed by `python3 -B -m unittest -v test_resident` in this directory. The standard-library builder creates `B.jsonl.gz` alongside the script. Tests verify serialized rows, prompt uniqueness, displayed evidence and answer keys, permutation invariance of counts, posterior calculations and option balance. The row identifier is a stimulus key. Acquisition joins also require verifying hashes of rendered model inputs.

The fields `i`, `source` (diag, natural, none), `n`, `k`, `rule`, `arm`, `perm` (zero for original), and `primary` (true for the primary target and probes) specify the block and condition. The fields `cue` and `target` use A and B for the first and second test objects. The fields `q` and `p` give match and success probabilities on the unit interval. The field `latent` records the sampled fixed probability when applicable. The field `kind` identifies the question. Binary rows have `mode=score`, `pol=s` for presence or success and `pol=f` for missing or failure, with null `gold`. Generations have null polarity. Probe rows have null cue, target and success probability. The rank probe uses F metadata for the first reference condition and compares both unequal histories.

Numerical `gold` values use `unit=count` for match and mismatch counts or `unit=percent` for reliability and success forecasts. Choice rows store the correct letter in `gold`, answer meanings in `options` and display sequence in `order`. Meanings for type probes are percentages. Decisions also expose `try_label`, `pass_label` and `try_first`. Option letters in a prompt are unrelated to object codes in the metadata.

For numerical estimates report absolute error on valid replies, accuracy of direction relative to 50 percent and the number of invalid responses. Use a strict threshold and pass on equal scores or forecasts, recording ties. For malformed predictions report bounds over the two decisions and the value of a fallback to pass. Report paired percentile intervals from 10,000 family draws with seed 281410. Greedy short answers use at most 128 generated tokens. Allow three hours per model including setup. Using prior score latencies up to 0.2 seconds each and 5 seconds per short response gives roughly 1.44 hours before loading. Record observed lengths and time, without expansion.
