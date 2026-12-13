import sys; sys.argv=["x","none"]
from learners import *
for m in (0.003,0.01,0.03,0.05):
    for sl in (1.0,1.5):
        run(f"mixture m={m}, level noise sd {sl}",exact_mix(m),sd_lev=sl,reps=300)
