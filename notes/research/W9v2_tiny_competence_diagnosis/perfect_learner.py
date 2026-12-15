"""Gate score of a perfect learner of each family's round-0 data: the exact logged (observational) conditional of the
collector (exact start predictor), on the 120 fixed probes x 3 task lines, against the exact interventional."""
import json, pickle, sys
from pathlib import Path
import numpy as np
from wf.research.iterated import evaluate as EV, exact as X
from wf.research.iterated.planners import PlannerPolicy, PlantedPredictor
fx = pickle.loads((Path(sys.argv[1]) / "fixed_LR1.pkl").read_bytes())
fams = {"F1 soft same-info e0.2": ("soft", 0.2, 0.0, "informed"),
        "F2/F6 threshold same-info e0.05": ("threshold", 0.05, 0.0, "informed"),
        "F3 mixed informed 0.5": ("soft", 0.2, 0.5, "informed"),
        "F4/F7 mixed anti 0.5": ("soft", 0.2, 0.5, "anti"),
        "F5 privileged": ("soft", 0.2, 1.0, "informed")}
out = {}
for name, (pl, e, mix, kind) in fams.items():
    pol = PlannerPolicy(PlantedPredictor("LR1", 0.0), pl, e, mix, kind)
    def f(t, h, q):
        v = X.observational("LR1", t, list(h), q, pol)
        return 0.0 if v is None else v
    pm = EV.probe_metrics(f, fx.probes, "")
    out[name] = {"kl": round(pm["kl_interventional"], 4), "blind": round(pm["kl_history_blind"], 4),
                 "ratio": round(pm["kl_interventional"] / pm["kl_history_blind"], 3),
                 "auc": round(pm["auc_unsettled_vs_settled"], 3)}
    print(name, out[name], flush=True)
