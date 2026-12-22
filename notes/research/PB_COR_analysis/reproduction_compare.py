import json,sys,math
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
diffs=[]; n=[0]; maxrel=[0,None]
def walk(x,y,p):
    if isinstance(x,dict) and isinstance(y,dict):
        for k in sorted(set(x)|set(y)):
            if k not in x or k not in y: diffs.append((p+'/'+k,'missing', k in x, k in y)); continue
            walk(x[k],y[k],p+'/'+k)
    elif isinstance(x,list) and isinstance(y,list):
        if len(x)!=len(y): diffs.append((p,'len',len(x),len(y))); return
        for i,(u,v) in enumerate(zip(x,y)): walk(u,v,f'{p}[{i}]')
    elif isinstance(x,(int,float)) and isinstance(y,(int,float)) and not isinstance(x,bool):
        n[0]+=1
        if x!=y:
            if (isinstance(x,float) and math.isnan(x)) and math.isnan(y): return
            r=abs(x-y)/max(abs(x),abs(y),1e-300)
            if r>maxrel[0]: maxrel[:]=[r,p]
            if r>1e-9: diffs.append((p,x,y))
    else:
        if x!=y: diffs.append((p,str(x)[:120],str(y)[:120]))
walk(a,b,'')
print('numeric leaves',n[0],'max rel diff',maxrel)
print('diffs beyond 1e-9 or non-numeric:',len(diffs))
for d in diffs[:40]: print(d)
