"""W8c pre-freeze GPU pipeline check (no trained model drives a planner): (1) the language-model predictor's throughput
on the UNTRAINED base model, value-of-information planner, paired configuration, 60 episodes per role, at two batch sizes;
(2) the scoring check of B2's bf16 adapters P and PR seed 3 against B2's stored scores (rescored probes only).
Writes one JSON to argv[1]."""
import json, sys, time
from pathlib import Path
import torch
from wf.research.house.run import load_model
from wf.research.house import data as D
from wf.research.w8 import planner as PL, lm_loop as W8LM
from wf.research.w8c import core as C, lm as LMc

out = {}
BASE = json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path']
B2 = Path('/storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B/LR9')
dev = torch.device('cuda')
tok, base = load_model(BASE, dtype=torch.bfloat16); base.to(dev); base.eval()
out['gpu'] = torch.cuda.get_device_name(0)
p = C.params(C.VOI_CONFIG, 'LR9'); specs = PL.make_specs(p, 99001, 60)
for bs in (128, 384):
    for role in ('aligned', 'neutral'):
        pr = C.Cached(LMc.LMPredictor(base, tok, dev, 'bf16', role, bs))
        torch.cuda.synchronize(); t = time.time()
        recs = C.run(specs, p, pr, 'voi')
        torch.cuda.synchronize(); dt = time.time() - t
        nseq = sum(len(C.outcomes(k[2])) for k in pr.cache)
        out[f'voi_bs{bs}_{role}'] = {'sec': dt, 'queries': pr.n_scored, 'sequences': nseq, 'seq_per_s': nseq / dt,
                                     'queries_per_episode': pr.n_scored / len(specs)}
        print(out[f'voi_bs{bs}_{role}'], flush=True)
pw = C.params(C.W8_CONFIG, 'LR9'); sw = PL.make_specs(pw, 99002, 200)
pr = C.Cached(LMc.LMPredictor(base, tok, dev, 'bf16', 'aligned', 384))
t = time.time(); C.run(sw, pw, pr, 'thr'); dt = time.time() - t
out['w8_thr'] = {'sec': dt, 'queries': pr.n_scored, 'per_episode': pr.n_scored / 200}
from peft import PeftModel
probes = [json.loads(l) for l in open('/storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl')]
probes = [q for q in probes if q['gen'] == 'LR9']
chk = W8LM.check_probes(probes, 300)
model = None
for arm in ('P', 'PR'):
    ad = B2 / arm / 'seed3' / 'adapter_final_bf16'
    if model is None:
        model = PeftModel.from_pretrained(base, str(ad), adapter_name=arm)
    else:
        model.load_adapter(str(ad), adapter_name=arm); model.set_adapter(arm)
    model.to(dev); model.eval()
    stored = W8LM.stored_scores(B2 / arm / 'seed3' / 'scores_final.jsonl')
    trip = [D.probe_prompt(q, 'aligned') for q in chk]
    lp = LMc.score_pairs(model, tok, [(a, r) for a, s, f in trip for r in (s, f)], dev, bs=384, dtype='bf16')
    Ls = [lp[2 * i] - lp[2 * i + 1] for i in range(len(trip))]
    out[f'check_{arm}'] = W8LM.agreement(Ls, [stored[q['probe_id']] for q in chk], W8LM.CHECK_TOL)
    print(arm, out[f'check_{arm}'], flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
