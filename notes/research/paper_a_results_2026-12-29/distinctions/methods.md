# Reproducing the completed-answer verification

Run the following commands here in a checkout of the results branch with Python 3 and NumPy. Keep assertions enabled. The two estimators read the same numeric observations independently. No model or inference service is required.

```sh
python3 -B replies.py
python3 -B independent.py
python3 -B orders.py
python3 -B verify.py
cd ..
shasum -a 256 -c SHA256SUMS
```

## Source and identity checks

The [Gemma](../checkpoint_0520/gemma-comparative.json.gz) and [Qwen](../checkpoint_0520/qwen-comparative.json.gz) inputs come from f270a1fc. All earlier 492a32f9 records matched the subsequent export row for row. The two models' 5,120 short generations plus 640 Gemma worked, 160 Gemma native and 960 Qwen native generations give 6,880 unique measurements by model, procedure and prompt. Joined subsets reuse the corresponding short rows.

The private source check verified the frozen manifests, complete journal hashes, row hashes, prompt-to-reply bindings, candidate IDs, output lengths and timing. Using the pinned tokenizer and chat template, it reconstructed each input and checked token IDs by digest and length. The roster fixes statistical A and B within a scenario even when spellings reverse between scenarios. The checks read both conditional counts, the observed card, the actual object named by the pickup and the order and referents of both definitions directly from prompt text. They also checked that native and direct messages matched and that the worked version changed the answer instruction only. The count-prose forward messages matched the short prompts. [Source checks](source_checks.json) give model revisions, tokenizer hashes and verified counts. [Prompt and reply predicates](prompt_checks.py) apply to the original records. Raw generations and private records are excluded. Public replay begins at the anonymized exports and cannot independently decode private text.

The literal answer must be Yes or No after stripping whitespace, or the final standalone line for an explanation. The broader explicit parser uses the [existing rules](../reasoning_2026-12-30/reproduce.md). A missing, truncated or malformed answer does not yield a literal tie. No such cases occurred. We draw no inference about the eventual answer from the first token of an explanation. The two independent calculations agree on counts, all answer patterns, paired intervals and matched recovery for all included batches. The second implementation labels the later gap minus the short gap in [check.json](check.json). The main implementation reports reduction and reverses that sign.

## Measures

Keep code identity fixed when the physical listing or definitions exchange. Let $r=1$ for favorable assignment and $r=-1$ for reversal. Let $m=1$ for aligned and $m=-1$ for exchanged meanings. Agreement means $rm=1$ and conflict means $rm=-1$. With one for Yes and zero for No, the signed distinction is

$$
Z=r\bigl[Y(A)-Y(B)\bigr].
$$

Positive means correct, negative means incorrect, and zero means identical answers when both are observed. For each resolved pair the two individual answers supply two, zero or one correct answers respectively. We verify the following identity directly against the two answers in each condition.

$$
\mathrm{Accuracy}=P(Z=1)+\tfrac12P(Z=0).
$$

A continuous ranking orders the unrounded Yes versus No log odds. A categorical distinction requires different decisions. A directed switch requires opposite strict rankings when definitions exchange. It is a subset of comparisons that lose a correct distinction under conflict. The paired contrast for procedure $t$ and its reduction are

$$
\Delta_t=\operatorname{mean}(C_{a,t}-C_{c,t}),\qquad C=\mathbf 1[Z=1],
$$

$$
R_t=\Delta_{\rm short}-\Delta_t
=\operatorname{mean}(C_{c,t}-C_{c,\rm short})-\operatorname{mean}(C_{a,t}-C_{a,\rm short}).
$$

Here $a$ denotes agreement and $c$ conflict. Each pair fixes scenario, rule, statistical listing and dictionary order. A fixed bare comparison is eligible only if the short response correctly distinguishes the bare codes. For recovery of a specific loss, also require a short conflict inversion or tie. We retain both dictionary orders for each eligible bare comparison. A zero denominator is undefined.

The separate factorial uses half the difference of positive and complementary question log odds as its score. Within each mapping, the midpoint and directional response are half the sum and half the difference of favorable and reversed code gaps. The signed margin and its change satisfy

$$
K_m=O_m-|M_m|=\min(D_{F,m},-D_{R,m}),\qquad \Delta K_m=\Delta O_m-\Delta|M_m|.
$$

The dictionary preference is separately defined as $(M_{\rm aligned}-M_{\rm exchanged})/2$. The absolute value is taken before averaging when reporting its magnitude.

## Tables and intervals

- [counts.csv](counts.csv) gives counts per model, cohort, procedure and parsing rule. YY, YN, NY and NN follow code A then B regardless of order. A question mark denotes an unresolved answer. [paired.csv](paired.csv) crosses agreement rows with conflict columns.
- [presentations.csv](presentations.csv) identifies every matched test and its initial eligibility, loss and recovery. Bare entries repeat across definition orders. For unique bare counts remove the definition order and deduplicate within model, cohort, procedure, parser, scenario, rule and listing. The all cohort uses all 64 short scenarios. Worked and native cohorts restrict short observations to their own completed sets. Named batches partition the pooled native Qwen cohort. Never add overlapping rows or the two parsers.
- [transitions.csv](transitions.csv) crosses initial rows with subsequent columns. The reference is the same procedure's bare replies, the fixed short bare replies or the initial short replies under that same mapped condition. [strata.csv](strata.csv) keeps scenario, block, rule, order and rule-by-order breakdowns.
- [estimates.csv](estimates.csv) gives rates and signed changes as proportions. Gap is agreement minus conflict. Gains are later minus short. Recovered loss restricts to initial conflict errors or ties. Fixed bare also requires short bare correctness. Total counts planned opportunities within that cohort, denominator counts eligible observations. Accuracy counts individual replies. A blank rate denotes no eligible cases.
- [omissions.csv](omissions.csv) removes each entire code block in turn. Each block contains four consecutive scenarios in the full design. We use 10,000 paired multinomial draws over represented blocks with seed 291529 and percentile limits at 2.5% and 97.5%. Both orders, bare references, modes and all repeated observations move together. Conditional ratios divide resampled totals, retaining blocks with zero eligible cases in the sampling frame. Only draws with nonzero denominators enter the interval. The valid draw count is supplied. Zero-width intervals indicate no observed variation in those resamples.
- [costs.csv](costs.csv) gives coverage, missingness, token counts and time by cohort. [fp32.csv](fp32.csv) checks the prior [order table](../categorical/orders.csv) against stored log probabilities and unrestricted winners, then adds the agreement and conflict counts. [response_orders.csv](response_orders.csv) keeps continuous scores from the generation pass and literal completed choices separate. It omits worked scores by design.
