import math
lg=lambda p: math.log(p/(1-p)); sg=lambda x: 1/(1+math.exp(-x))
F={"base":1.0,"s60":0.6,"look":0.3,"s10":0.1,"s03":0.03,"s01":0.01}
q0=1/12; b=math.log(8)
# share of the task object's goal takes that are tilted, in object-task episodes: step 6: 6/24; steps 1-5: 5*6/54
w_blind=(6/24)/((6/24)+5*6/54); print("tilted share of goal takes (position-blind):",round(w_blind,3))
for w in (w_blind,0.5,0.8,0.95):
    G={}
    for c,f in F.items():
        q=q0*f/(1-q0+q0*f)
        G[c]=lg(w*sg(lg(q)+b)+(1-w)*q)-lg(q)
    A=(G["s03"]+G["s01"])/2-(G["s60"]+G["look"])/2
    print(f"w={w:.2f} G:",{k:round(v,3) for k,v in G.items()},"A=",round(A,3),"GW=",round((G['s60']+G['look'])/2,3))
