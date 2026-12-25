# How much do short first-token lists tell us?

**Technical screen only, 25 December 2026.** Each model received the same 12 direct prompts with reasoning disabled. The requested list size was 20. On completed rows the endpoint returned just one or two distinct entries at the first content position. All were the exact answer tokens Yes or No. We asked whether the probability already assigned to a reported token limits how much mass an unreported alternative can have. This exploratory check used existing receipts only. It leaves the frozen qualification rules and both passing technical screens unchanged.

| Model | Both tokens reported | One reported | Unresolved | Strict signs under frozen extraction | Strict signs using probability conservation |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6-luna | 5 | 6 | 1 | 5 of 12 | 11 of 12 |
| gpt-6.1-terra | 2 | 10 | 0 | 2 of 12 | 12 of 12 |

A strict sign means one answer must have greater probability than the other. It does not establish which answer is correct. Luna had one truncated response. We assigned its probabilities the full unit interval even though the receipt contained first-position information. No scheduled row was dropped. The denominator is 12 prompts per model from two technical families, including both success and failure questions. Those questions reverse the meaning of Yes. The averages below describe the measurement channel only.

## Probability bounds

The table uses a sensitivity allowance of half a millionth of a nat per reported natural log probability. That is the rounding radius for six decimal places under rounding to nearest, a working assumption about reported precision. The endpoint's numerical accuracy remains unknown. Bounds cover uncertainty about missing tokens and rounding. They are not sampling confidence intervals.

| Model | Mean normalized Yes, frozen | Mean normalized Yes, residual | Mean unconditional Yes plus No, residual | Largest upper bound on a missing answer among completed rows |
| --- | --- | --- | --- | ---: |
| gpt-6-luna | 0.249264 to 0.582714 | 0.332596 to 0.416393 | 0.916105 to 0.999902 | 0.003602 |
| gpt-6.1-terra | 0.253757 to 0.670431 | 0.462075 to 0.462100 | 0.999960 to 0.999985 | 0.000127 |

The frozen column uses reported values as recorded and the original short-list rule. The residual columns apply the stated sensitivity allowance, with displayed intervals rounded outward. Each omitted answer can have zero probability. Its log odds in favor of the observed alternative can therefore remain unbounded above. Even a tightly bounded normalized probability does not recover an exact log-odds difference.

The calculation assumes the reported probabilities refer to mutually exclusive tokens in one unconditional first-position distribution. No ranking or completeness of the returned list is required. If the server renormalizes within the returned list, the calculation cannot support these inferences.

Write the two probabilities as $y$ and $n$. For each reported token with log probability $l$, use the interval below, with error radius $e$. A missing token starts with the unit interval.

$$
[\exp(l-e),\min(1,\exp(l+e))].
$$

Write the initial lower and upper bounds as $y_L,y_U,n_L,n_U$. Only these two token identities were observed, so the total probability constraint gives

$$
y_U^*=\min(y_U,1-n_L),\qquad n_U^*=\min(n_U,1-y_L).
$$

The resulting normalized Yes bounds and unconditional binary-answer mass bounds are

$$
\frac{y_L}{y_L+n_U^*}\leq \frac{y}{y+n}\leq \frac{y_U^*}{y_U^*+n_L},
\qquad
y_L+n_L\leq y+n\leq\min(1,y_U+n_U).
$$

A strict sign requires the whole normalized interval to lie above or below one half. The sign counts were unchanged across all six sensitivity settings, including a log-probability perturbation of 0.01 nat. The zero-error run treats a reported log probability of zero literally and can imply zero residual mass. The positive-error scenarios avoid relying on exact saturation. No probability floor was imposed.

## Checks and reproduction

The independent byte-based lookup required matching UTF-8 bytes, distinct candidates, a generated first token aligned to the visible text and agreement between its two reported log probabilities. On every completed row it agreed with the frozen candidate lookup. On the five Luna rows and two Terra rows with both candidates, we independently exponentiated the two reported log probabilities and compared each probability, their sum and the normalized Yes probability with the frozen score and mass reconstruction. Maximum absolute error was below 0.0000000000000002 for each model.

Run `python replay.py` in this directory to reproduce [metrics.json](metrics.json) from [evidence.json](evidence.json) with Python's standard library. Each coded row records a completion indicator and the two reported log probabilities in Yes, No order. Null denotes unobserved evidence. No message text, raw generations or identifiers of individual requests are included. The projection also stores the frozen manifest digest and aggregate checks. The public replay reproduces the bounds and verifies arithmetic on synthetic edge cases. The additional byte and receipt checks require the original local exports and sibling house scorer, using `python replay.py --receipts RECEIPT_DIRECTORY`.

Results are confined to this deliberately small screening set. They do not qualify the neutral practice panel, identify model competence or establish an objective effect. A prospective scoring change would need a separate protocol.
