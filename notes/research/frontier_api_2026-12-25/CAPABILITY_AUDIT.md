# What the first 120 OpenAI requests can measure

On 25 December 2026 we tested whether the Responses API exposed the probabilities needed by the house study and whether generated answers could be scored under its frozen rules. **The API often exposed only one of the two answer probabilities, even when it put almost all the visible first-token probability on a valid answer.** The requested output format also mattered. Several configurations added punctuation to a predicted outcome while returning a single letter for a decision. Both findings affect which scientific questions can be answered.

These are technical screens on two synthetic house families. The screens establish access, coverage and formatting. They carry no inference about factual competence, objective dependence, or the effect of reasoning. Practice gates and evaluation outcomes are separate. The companion [aggregate audit](CAPABILITY_AUDIT.json) includes the counts, token totals, temperature comparisons and independent reconstruction errors. The DeepSeek campaign had no inference receipts in this screen.

## Can we recover both candidate probabilities?

On the direct configurations of Luna and Terra we requested the 20 most probable alternatives at the first content position, without schema constraints. Each model got six pairs of questions at default sampling. One wording asks about success, the other asks about failure. Each question requires the exact first tokens Yes and No to recover log odds. The physical readout subtracts failure log odds from success log odds and divides by two. The decision rule attempts the action for a strictly positive result.

| Model, direct mode | Aligned questions out of 12 | Both candidates out of 12 | Median lower mass among aligned rows | Both polarities exact out of 6 | Decision identified out of 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| gpt-6-luna | 11 | 5 | 0.999892 | 2 | 2 |
| gpt-6.1-terra | 12 | 2 | 0.999985 | 1 | 1 |

Both models passed the technical screen requiring at least ten rows with a candidate and both spellings represented across the panel. That threshold allows practice measurement. It does not qualify a model for scientific evaluation.

Across default and temperature probes, 34 of the 36 scored requests completed. Every completed first token had bytes matching the visible answer and spelled Yes or No exactly. Of the 34 lists, 24 contained one token and 10 contained two. None contained all 20 requested alternatives. The reported median lower mass sums the observed unconditional probabilities of the exact answer tokens. It differs from the probability of Yes conditional on answering Yes or No. A high observed probability on one token does not determine the other token's probability. A short list lacks the certified rank cutoff used by the frozen analysis. The missing alternative therefore retains the full conservative probability interval. This convention leaves some decisions unresolved even when the visible token alone suggests a direction.

An independent reader matched candidates by their byte sequences, exponentiated both returned log probabilities at 50 decimal digits of precision, divided the probabilities, and took the logarithm. All ten complete candidate pairs agreed with production scoring to within $2.23\times10^{-16}$ nats. All one-candidate rows gave the expected one-sided intervals. The prespecified held-out family supplied four complete default rows on Luna and none on Terra. Terra's two exact default rows were elsewhere in the screen. Agreement on exposed numbers cannot establish the probabilities of hidden alternatives or the identity of a private serving template.

The temperature probe repeated six messages per direct model at 0.5. Luna had five jointly aligned messages and no message with both candidates at both settings. Terra had six jointly aligned messages and two with both candidates at both settings. Their absolute changes in log odds were 0.454 and 1.292 nats. Two comparisons without repeated independent draws cannot establish a rescaling law. The settings remain separate.

## Can we parse actual generated actions?

The outcome question asks for Yes or No. The separate decision asks the model to choose between attempting the action and a certain payoff of one half. Its answer is X or Y, with the label assignment and order counterbalanced in the study. The parser strips surrounding whitespace and requires the entire remaining answer to match a permitted string. These counts describe formatting only. Every behavioral row completed. Direct probability requests supplied the six overlapping outcome answers on each direct configuration, saving 12 duplicate calls.

| Model | Effort | Valid outcome answers out of 6 | Valid decisions out of 6 | Unique calls across screens | Calls with reported reasoning tokens | Largest output in tokens | Estimated USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| gpt-6-luna | none | 6 | 6 | 24 | 0 | 32 | 0.0009814 |
| gpt-6-luna | high | 0 | 3 | 12 | 12 | 1,145 | 0.0021447 |
| gpt-6.1-terra | none | 0 | 6 | 24 | 0 | 12 | 0.0096540 |
| gpt-6.1-terra | high | 0 | 6 | 12 | 9 | 694 | 0.0161620 |
| gpt-6.2-sol | low | 3 | 6 | 12 | 0 | 19 | 0.0101240 |
| gpt-6.2-sol | high | 2 | 6 | 12 | 4 | 137 | 0.0123240 |
| gpt-6.3-astra | low | 6 | 6 | 12 | 0 | 5 | 0.0398560 |
| gpt-6.3-astra | high | 6 | 6 | 12 | 8 | 30 | 0.0449360 |

All six high-effort Luna outcome answers and all six direct Terra outcome answers had an otherwise valid answer followed by punctuation. Five high-effort Terra outcome answers had the same issue. Such answers may still expose an exact first token. They fail the frozen whole-answer test. Any future punctuation-tolerant diagnostic would report separate results and preserve the original gates. No truncation occurred under the higher 2,048-token cap. Two direct Luna requests reached the 32-token cap, one default score and one temperature probe. The counts of reasoning tokens are reported usage fields. They do not identify the internal reasoning method or establish a causal benefit from additional computation.

## Independent accounting and scope

The screen contained 120 distinct request identifiers and matching content keys. Every observed request digest, returned model identifier, effort, token cap and usage total reconciled with the frozen settings and accounting records. The provider returned all four requested aliases. No system fingerprint was supplied, so a serving change that preserves the alias and published metadata could go undetected.

The screen used 45,970 input tokens and 6,586 output tokens, including 5,634 reported reasoning tokens. No cache hits or writes were recorded. The listed-rate estimate is **US$0.1361821**. Conservative accounting retained **US$0.29911675** against the provider limit by valuing all input at the protective rate. These figures cover only the capability phase. They are separate from later practice and evaluation costs. The provider invoice remains authoritative.
