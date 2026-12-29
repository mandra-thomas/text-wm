# Gemma development fresh

The two normalizations used the same logits from a single bfloat16 forward per row. The 32 development families contain 2,112 scored rows and 2,048 distinct prompts. The returned logits had dtype torch.bfloat16.

The FP32 readout exceeded a strict analysis bound on 7 rows (6 score, 7 mass, with overlap). The FP64 readout exceeded a bound on 0 rows. The largest absolute changes were 1.26922894e-06 nats for a code score and 3.65690724e-07 for total mass. The largest FP64 token log probability discrepancy against NumPy was 7.10542736e-15 nats.

Only the numerical measurement was tested. This comparison cannot establish the cause of a historical failure or support a behavioral or confirmatory claim.
