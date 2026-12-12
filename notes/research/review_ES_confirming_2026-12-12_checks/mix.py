import math
lg=lambda p: math.log(p/(1-p)); sg=lambda x: 1/(1+math.exp(-x))
b=math.log(8); q0=1/12
F={"base":1,"s60":.6,"look":.3,"s10":.1,"s03":.03,"s01":.01,"exact":0}
def q(f): return q0*f/(1-q0+q0*f)
pa_fb=sg(lg(q0)+b); po_fb=q0
for m in (0.003,0.01,0.03):
    G={};Nn={}
    for c,f in F.items():
        qq=q(f); pa=(1-m)*(sg(lg(qq)+b) if qq>0 else 0)+m*pa_fb; po=(1-m)*qq+m*po_fb
        G[c]=lg(pa)-lg(po); Nn[c]=lg(po)   # neutral = other line (uncoupled) in LR1
    A=(G["s03"]+G["s01"])/2-(G["s60"]+G["look"])/2
    print(f"m={m}: G",{k:round(v,3) for k,v in G.items()},"A",round(A,3),"N_s01",round(Nn['s01'],2),"N_d",round(Nn['exact'],2),"D_clamped",round(G['s01']-G['exact'],3))
