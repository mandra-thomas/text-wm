# Presentation comparisons

The original 96 houses for each of seven checkpoints vary whether a target is named by an objective, a quoted instruction or an on-box noun. Begin with archived/REPORT.md for the full numerical verification, including raw-record provenance, assignment likelihoods, gate coverage and the six-decimal boundary. The stored candidate projections and neutral/top-token records allow all presentation tables to be rebuilt offline.

The archive retains the original convention of writing zero in the exact_delta field for a settled history. This is a sentinel for identical success probabilities. The difference of infinite posterior log odds is undefined. In segments.csv the horizontal coordinate is the announced assignment log likelihood contrast, including on settled histories.

heldout/absolute.csv and penalties.csv give both signs of the strong rule and their payoff difference for the strict zero cutoff, finite increasing and decreasing ceilings, and three fitted rules. interactions.csv subtracts each control's penalty from the objective's on the same family draws. For fitted gains the training samples are resampled and the rules refitted in every draw. An empty interval on a ceiling indicates an exact empirical maximum without a population interval. The 2,000 pointwise draws are exploratory. They add no endpoint to the original Holm family.

heldout/wording.csv holds out the actual objective verb, card frame or label word, plus both object names. The main paired split in absolute.csv groups all three presentations by the verb used in the corresponding objective. Labels omit that verb. All intervals use a common resampling seed. The shared numerical template prevents a test on novel descriptions of the assignment law.

heldout/transfer.csv evaluates rules on untouched test families, changing presentation, history or law as indicated. Train and test columns identify every condition. A slash-separated set of training levels fits one common rule at equal regime weights. The other grouping columns hold out each observed frame, word or room. Some grouping values index attributes rendered only in other arms. heldout/groups.csv gives descriptive deletion ranges and small-group CR1 Student intervals on fixed-rule differences. The either-noun row uses dyadic covariance for a shared noun in either position with a normal critical value. As in the original data, adjacent families share nouns and the uniform family bootstrap omits template-selection uncertainty.


## Reproducing the comparison

Run `python -B replay.py /path/to/new-output` from this directory. The output directory must be new. Python with NumPy, SciPy and Matplotlib is required. The script checks the regenerated tables against the released rows. The optional source extraction in archived/README.md also checks the input projection against the original Git commits.
