import numpy as np, math
from gate import *
from learners import flat, reg, datalim
kw=dict(reps=300)
print("== token-specific mixture: misreading m elsewhere, m_d at the exact token ==")
def tokmix(m,md):
    pa_fb=sg(lg(q0)+B); po_fb=q0; M=np.full(9,m); M[8]=md
    pa=np.where(Q>0,(1-M)*sg(lg(np.maximum(Q,1e-300))+B),0)+M*pa_fb; po=(1-M)*Q+M*po_fb
    return lg(pa),lg(po),lg(po)
for m,md in ((0.003,0.01),(0.003,0.03),(0.001,0.01),(0.0,0.01)):
    a,o,n=tokmix(m,md); print(f"   m={m} md={md}: G",np.round(a-o,3)," N s01..exact",np.round(n[5:],2), " exact prob shift",round(float(sg(a[8])-sg(o[8])),4))
    run(f"token mixture m={m}, m_exact={md}",tokmix(m,md),**kw)
print("== can I.1c be reached? hard floors high enough to tie several cells ==")
for Fl in (-8.0,-7.5,-7.0):
    run(f"flat, exact reg 9, hard floor {Fl}",flat(1,9.0),floor=Fl,**kw)
    run(f"flat, exact reg 9, hard floor {Fl}, sd_lev 0.1",flat(1,9.0),floor=Fl,sd_lev=0.1,**kw)
