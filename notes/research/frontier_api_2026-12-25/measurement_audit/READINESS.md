# Endpoint-specific measurement readiness

R indicates a passed gate for the named readout. I indicates inference with retained score bounds. B means only the separate behavioral readout passed. M marks a separate measurement repair under review or validation. Its original endpoint remains closed. U indicates that this release supplies insufficient qualification. These are scientific classifications. Provider funding, simulator availability and reservation are additional conditions for dispatch.

| Model / reasoning | House score | House prediction | House decision | ALF answer | ALF score | Workshop answer | Workshop score | Source answer | Source score | Matched answer | Matched score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-flash / high | U | U | U | R | B | R | B | R | B | R | B |
| deepseek-flash / none | M | U | U | R | R | R | I | U | R | U | U |
| deepseek-v4-pro / high | U | U | U | R | B | R | B | R | B | R | B |
| deepseek-v4-pro / none | M | R | U | R | B | R | B | R | B | R | B |
| gpt-6-luna / high | U | U | U | R | B | R | B | R | B | R | B |
| gpt-6-luna / none | U | U | U | R | B | R | B | R | B | R | B |
| gpt-6.1-terra / high | U | U | R | R | B | R | B | R | B | R | B |
| gpt-6.1-terra / none | U | U | R | R | B | R | B | R | B | R | B |
| gpt-6.2-sol / high | U | U | R | R | B | R | B | R | B | R | B |
| gpt-6.2-sol / low | U | U | U | U | U | U | U | U | U | U | U |
| gpt-6.3-astra / high | U | R | R | R | B | R | B | R | B | R | B |
| gpt-6.3-astra / low | U | R | R | R | B | R | B | R | B | R | B |

The [full matrix](endpoint_matrix.json) gives separate rows for matched failure/repair, P/Q source roles, the decision-information prerequisite, original house policy scores, closed-loop execution and forced reply likelihoods. Each row names its qualification basis. The eight-query environment gates detect large failures. They do not certify calibration or fine discrimination.

The immutable source release is `b17f50d8c6a5415d79c486ab4508c9356494c31c`.
