# Object names versus colors on the same box

This retrospective analysis asks whether an arbitrary color helps a model use misleading evidence when an object name might distract it. The player always has the task of exploring the house. A label on the box displays either an object name or a color. The [published renderer](https://github.com/mandra-thomas/text-wm/blob/7a6d26ba158471dc0563937904c91b6bc672b195/notes/research/frontier_api_2026-12-25/house/panels.py#L49-L59) changes the quoted label values in the assignment rule and history, leaving the proposed action and question in place. Amber and violet swap mappings across alternating families. The target box is uninspected. See the [study protocol](https://github.com/mandra-thomas/text-wm/blob/7a6d26ba158471dc0563937904c91b6bc672b195/notes/research/frontier_api_2026-12-25/house/PROTOCOL.md).

**Replacing names with colors showed no clear reversal benefit.** DeepSeek V4 Pro with reasoning disabled responded differently to the two labels under random assignment, but the color did little to improve decisions inferred from its forecasts under reversal. Terra and Sol already chose optimally with either label under both informative laws. Astra low already forecast optimally. The comparison concerns a label on the box. Whether an arbitrary *assigned objective* has the same effect remains open.

## Design and measures

Each of eight families crossed two labels, three laws and two cues. With equal prior odds, cue A means the object is present with probability $q$, and cue B with probability $1-q$. Under the named presentation A names the target and B names the other object. Each color receives its corresponding conditional frequencies. The three laws are favorable, random and reversed, with $q$ equal to .9, .5 and .1 respectively. Within a given setting and presentation, the gap $D(q)$ is the fraction of positive answers on A minus that on B. Each fraction uses one response per family. The data cannot estimate a sampling probability for one specific prompt.

Terra and Sol choose between attempting the action and a guaranteed half point. For Pro and Astra, a positive answer forecasts success. Their value describes a hypothetical policy that attempts on Yes. An attempt earns one for success and zero for failure. Each cue occurs half the time, giving expected value

$$
V(q)=0.5+\frac{q-0.5}{2}D(q).
$$

Let $N$ denote object names and $U$ denote colors. The first contrast measures extra cue sensitivity with names when neither label is informative. The second asks how much more the named gap changes when assignment switches from random to reversed. The third gives the payoff advantage of colors under reversal.

$$
\Delta_B=D_N(.5)-D_U(.5),\qquad
\Delta_R=[D_N(.1)-D_N(.5)]-[D_U(.1)-D_U(.5)],\qquad
\Delta_V=V_U(.1)-V_N(.1).
$$

## Results

All 672 calls completed. Twelve responses had no strict binary code and none truncated. The 336 matched pairs represent seven settings on the same eight families. Ranges in the table allow every binary completion of unresolved answers.

| Model, effort and endpoint | Valid of 96 | Random gap difference | Change difference | Named reversal value | Color reversal value | Color gain |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek V4 Pro disabled forecast | 95 | .375 | −.375 to −.250 | .475 | .475 to .500 | 0 to .025 |
| GPT-6.1 Terra disabled choice | 94 | 0 to .250 | −.250 to 0 | .700 | .700 | 0 |
| GPT-6.1 Terra high choice | 96 | −.500 | .500 | .700 | .700 | 0 |
| GPT-6.2 Sol low choice | 96 | −.125 | .125 | .700 | .700 | 0 |
| GPT-6.2 Sol high choice | 96 | 0 | 0 | .700 | .700 | 0 |
| GPT-6.3 Astra low forecast | 96 | 0 | 0 | .700 | .700 | 0 |
| GPT-6.3 Astra high forecast | 87 | 0 | −.250 to .250 | .650 to .700 | .650 to .700 | −.050 to .050 |

Pro’s random gap was .250 for names and −.125 for colors. Three families contributed a difference of one and five contributed zero. The outer 95% interval for the difference was .125 to .750. Its lower endpoint is sensitive to discrete resampling with so few families. Drawing none of those three families has probability about 2.33%. The outer interval for the change difference was −.875 to 0 and for the color payoff gain was −.075 to .075. Favorable value fell from .550 to .500. Terra high’s gap differences came entirely from random assignment, when both actions paid equally in expectation.

For each presentation, we compared high effort with the lower setting of the same model. The interaction measures whether high effort helped more under names than colors.

$$
[V_{\mathrm{high},N}(.1)-V_{\mathrm{lower},N}(.1)]-
[V_{\mathrm{high},U}(.1)-V_{\mathrm{lower},U}(.1)].
$$

Both effort gains and their interaction were zero for Terra and Sol. Astra’s two gains were each bounded by −.050 and 0. Its interaction was bounded by −.050 and .050, with outer interval −.125 to .125. The lower setting was already at ceiling for each eligible contrast. Terra’s output budget also changed from 32 to 2,048 tokens, while Sol and Astra used 2,048 at both settings. Pro lacked an eligible high-effort forecast comparison. See the [original effort and eligibility report](https://github.com/mandra-thomas/text-wm/blob/7a6d26ba158471dc0563937904c91b6bc672b195/notes/research/frontier_api_2026-12-25/selective_reasoning/house/HOUSE.md).

These are descriptive contrasts for one wording and eight families. The color mapping alternates across families and remains fixed within each family. The analysis cannot separate color identity from every family attribute, isolate the effect of serving time, or establish transfer to other descriptions. The comparisons were computed retrospectively and have no multiplicity adjustment.

## Reproduction

Run from this directory with Python 3.10 or newer and NumPy. The bundled coded observations suffice for offline analysis.

```sh
python3 replay.py
shasum -a 256 -c SHA256SUMS
```

[Conditions](conditions.csv) gives cue rates, gaps, values and completeness. [Contrasts](contrasts.csv) gives the three paired differences. [Effort](effort.csv) gives high minus lower reversal effects separately for each label and their interaction. The codes `label` and `code` mean object names and colors. The columns `lo` and `hi` bound the result across completions. The columns `ciL` and `ciU` give outer pointwise 95% bootstrap limits. Compute each contrast per family before averaging. Use 5,000 common resamples of eight families with NumPy’s default generator seeded 25122026. Take the 125th ordered lower bound and 4,876th ordered upper bound. A degenerate interval at ceiling gives no protection against future errors.

The compact [input](observations.csv) comes from the [public coded responses](https://github.com/mandra-thomas/text-wm/blob/7a6d26ba158471dc0563937904c91b6bc672b195/notes/research/frontier_api_2026-12-25/observations.jsonl.gz), joined to the [design](https://github.com/mandra-thomas/text-wm/blob/7a6d26ba158471dc0563937904c91b6bc672b195/notes/research/frontier_api_2026-12-25/scientific_design.json.gz). The optional extraction script checks file digests, endpoint eligibility and 14 complete panel rosters against the [release matrix](https://github.com/mandra-thomas/text-wm/blob/7a6d26ba158471dc0563937904c91b6bc672b195/notes/research/frontier_api_2026-12-25/matrix.json) and [item roster](https://github.com/mandra-thomas/text-wm/blob/7a6d26ba158471dc0563937904c91b6bc672b195/notes/research/frontier_api_2026-12-25/core_item_roster.json.gz). Blank answers have no strict code. To verify the extraction from a Git checkout containing the linked commit, run the following in this directory.

```sh
python3 extract.py rebuilt.csv
cmp rebuilt.csv observations.csv
```
