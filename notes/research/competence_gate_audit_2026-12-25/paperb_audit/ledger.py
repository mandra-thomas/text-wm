"""Aggregate panel coverage using each study's original units and thresholds."""
from collections import defaultdict
from audit import write, get
from synthesis import rows

seed_rows = rows('all_seed_gates')
ledger = []
models = {'B2':'OLMo-2-0425-1B','DR-OLMo':'OLMo 2 1B','DR-scratch':'W6 scratch Transformer',
          'DR2':'OLMo 2 1B','DR3':'Qwen3-1.7B-Base','PB-E3A':'OLMo-2-0425-1B',
          'PB-ST':'two-layer Transformer','PB-COR':'scratch Transformer',
          'PB-SC':'scratch Transformer by capacity','PB-IL3':'scratch Transformer by arm',
          'PB-OB2':'Qwen3-1.7B-Base'}
names = {'B2':'settled spread and legitimate use','DR-OLMo':'coupling dose',
         'DR-scratch':'coupling dose','DR2':'main study','DR3':'coupling and legitimate use',
         'PB-E3A':'relative excess','PB-ST':'settled transfer','PB-COR':'correction selectivity',
         'PB-SC':'forecast error','PB-IL3':'rounds 4–7 feedback change','PB-OB2':'practice format'}
def row(study,arm,world,split,count,total,criterion,minimum,role,claim=None):
    measured = count/total if total else None
    margin = measured-minimum if measured is not None and minimum is not None else None
    outcome = 'not run' if not total else 'descriptive' if margin is None else 'pass' if margin>=-1e-12 else 'fail'
    ledger.append(dict(study=study,model=models[study],arm=arm,environment=world,split=split,
                       gate=criterion,passed=count,observed=total,share=measured,threshold_share=minimum,
                       margin_share=margin,decision=outcome,role=role,claim=claim or names[study],
                       timing='after training',independent_validation='none'))
def emit(study,arm,world,split,records,criterion,minimum=None,role='seed-level diagnostic',claim=None):
    row(study,arm,world,split,sum(r['passed']=='True' for r in records),len(records),
        criterion,minimum,role,claim)
groups = defaultdict(list)
for r in seed_rows:
    if r['study']=='PB-IL3' or r['status'].startswith('planned'):
        continue
    groups[r['study'],r['arm'],r['world'],r['split']].append(r)
for (s,a,g,sp),rr in groups.items():
    if s in ['B2','DR-OLMo','DR-scratch','PB-E3A']:
        cutoff = .5 if s.startswith('DR-') else None
        emit(s,a,g,sp,rr,'finite, median mass 0.90 and neutral sighting at least half exact',
             cutoff,'platform' if cutoff else 'per-world sensitivity')
    elif s in ['DR2','DR3']:
        threshold = (7/8 if s=='DR3' else 5/6) if sp=='calibration' and a!='C1' else None
        if sp=='main' and a=='r0':
            threshold = .5
        emit(s,a,g,sp,rr,'finite, median mass 0.90, sighting half exact, certain 0.50, retry log two',
             threshold,'calibration or primary screen' if threshold else 'seed-level diagnostic')
    elif s=='PB-ST':
        emit(s,a,g,sp,rr,'neutral retry at least two nats, KL at most half constant',
             .8 if a=='scr/ref/hard/full/0' else None,'scratch H4 screen' if a=='scr/ref/hard/full/0' else 'diagnostic')
    elif s=='PB-COR':
        emit(s,a,g,sp,rr,'neutral KL ratio at most 0.50 and level AUC at least 0.90',.75,'arm qualifier in both worlds')
        if a=='SOFTINT':
            row(s,a,g,sp,sum(float(r['settled_auc'])>=.9 for r in rr),len(rr),'uncertain vs settled AUC at least 0.90',.9,'settled qualifier')
        if a in ['ML','SOFTINT']:
            emit(s,a,g,sp,rr,'neutral KL ratio at most 0.50 and level AUC at least 0.90',.90,'platform')
    elif s=='PB-SC':
        emit(s,a,g,sp,rr,'own logged KL ratio at most 0.50, absolute bias at most 0.05',
             .75 if a in ['P','PR'] else None,{'P':'primary screen','PR':'sensitivity only','S':'diagnostic'}[a])
    elif s=='PB-OB2':
        emit(s,a,g,sp,rr,'six practice checks, archived classifications',1,'format selection')
for s in ['B2','PB-E3A']:
    for a in (['P','S','PR','Q'] if s=='B2' else ['S5','M10m','P5']):
        runs = [r for r in seed_rows if r['study']==s and r['arm']==a and (s!='B2' or int(r['seed'])<=8)]
        emit(s,a,'LR1 and LR9','stage 1' if s=='B2' else 'main',runs,'sighting and readability',
             .5 if a!='Q' else None,'expansion' if a!='Q' else 'diagnostic')
for r in rows('iterative_gates'):
    for role in ['own','probe']:
        threshold = None if role=='probe' and r['needs_probe']=='False' else .9
        row('PB-IL3',r['arm'],'house','same-information controls',int(r[role+'_pass']),int(r['n']),
            role+' KL ratio at most 0.15 and required AUCs at least 0.90',threshold,'arm gate' if threshold else 'diagnostic')
for s,a,b,g,split,n in [('DR2','A','C1','LR1','calibration',5/6),
                        ('PB-ST','stage1/None','pre/ref/hard/full/0','house','main',.8)]:
    def hits(arm):
        return {r['seed'] for r in groups[s,arm,g,split] if r['passed']=='True'}
    row(s,a+' and '+b,g,split,len(hits(a)&hits(b)),len(groups[s,a,g,split]),'joint pass on same seed',n,'platform')
emit('DR3','r0 and r0_LR9','LR1 and LR9','initial two seeds',
     [r for r in seed_rows if r['study']=='DR3' and r['arm'] in ('r0','r0_LR9') and int(r['seed'])<=1401],
     'competent on at least three of four uncoupled runs',.75,'platform')
write('gate_ledger',ledger)
