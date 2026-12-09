"""SI_analysis.py feeds the sizing rule the larger of the H1 and twin dependence SDs. With the toy's pooled SDs
(si_toy_pilot_v2.json, three seeds, eight arms), what does the rule return for H1's SD, for the twins' SD, and for
what SI_analysis.py actually passes? Also: the H1 answer at a noise level typical of a set that HAS dependence."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from wf.research.si import metrics as M
res = json.load(open(ROOT / "notes" / "research" / "si_toy_pilot_v2.json"))
pooled = res["caps"]["interactive"]["pooled"]; delta = res["margin_delta_nats"]
h1, tw, g = pooled["id_H1"], pooled["id_twins"], pooled["gain"]
used = max(h1, tw, key=lambda p: p["paired_sd_upper"])
for lab, p in (("H1 SD", h1), ("twins SD", tw), ("what SI_analysis.py passes (max)", used)):
    r = M.sizing_rule(p, g, delta)
    print(f"{lab}: paired SD upper {p['paired_sd_upper']:.4f} -> n = {r['n']}  {r['probabilities']}")
