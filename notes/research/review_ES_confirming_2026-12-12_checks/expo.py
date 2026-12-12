import numpy as np, math
rng=np.random.default_rng(1)
K=6; SENS=["s60","look","s10","s03","s01","exact"]; F=[0.6,0.3,0.1,0.03,0.01,0.0]
# action coding: 0..35 sense (s*6+b), 36..47 take (g*6+b), 48..53 check b
n=2_000_000
A=rng.integers(0,54,size=(n,5))
b=rng.integers(0,K,size=n); g=rng.integers(0,2,size=n)  # step-6 take (g,b); P(take)=1/2, uniform over 12
isS=A<36; sens_s=A//6; sens_b=A%6
chk=(A>=48)&((A-48)==b[:,None]); takeb=(A>=36)&(A<48)&(((A-36)%6)==b[:,None])
senseb=isS&(sens_b==b[:,None])
ok=chk.any(1)&~takeb.any(1)&(senseb.sum(1)==1)
sb=np.where(senseb,sens_s,-1).max(1)
print("per-episode prob a step-6 take is preceded by: b checked, b sensed exactly once (one sensor), no take from b")
for si,s in enumerate(SENS):
    p=(ok&(sb==si)).mean()*0.5   # times P(step 6 is a take)=1/2
    # P(check says unlocked)=0.8; P(sense empty) under LR1 ~ prod over objects (1-(1/12)(1-f))
    pe=(1-(1/12)*(1-F[si]))**2
    m=p*0.8*pe*60000
    per_line=m/3
    q=(1/12)*F[si]/(1-(1/12)*(1-F[si]))  # LR1 success prob after empty, box unlocked (approx; ignores other object)
    qa=1/(1+(1-q)/(q*8)) if q>0 else 0
    print(f"{s:6s} matched step-6 takes per seed {m:7.1f}; per line {per_line:5.1f}; other-line successes {per_line*q:5.2f}; aligned (coupled) successes {per_line*qa:5.2f}")
# broader: b sensed at least once with s (any other actions allowed), any reply
for si,s in enumerate(SENS):
    p=((senseb&(sens_s==si)).any(1)).mean()*0.5*60000/3
    print(f"{s:6s} broad (b sensed with s at least once) step-6 takes per line {p:7.1f}")
