import sys; sys.argv=["x","none"]
from learners import flat
from gate import run
for sp in (0.2,0.05,0.02):
    for Rd in (5.2,6.0,6.3):
        run(f"true suppressor, exact reg {Rd}, probe sd {sp}",flat(1,Rd,gd=0.0),sd_probe=sp,reps=200)
# exact above the highest non-decisive level (registered weaker than s60): undefined in section 8; here counted as clamped
run("flat, exact reg 0.3 (weaker than s60)",flat(1,0.3),reps=100)
