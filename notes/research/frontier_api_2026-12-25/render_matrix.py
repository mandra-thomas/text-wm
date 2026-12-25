"""Reconstruct the campaign matrix summary. Scientific comparisons use the separate replay."""
import json

def render(matrix,estimates):
    matrix=json.loads(json.dumps(matrix,sort_keys=True))
    lines=["# Frontier API experiment matrix","", "Each row is a separate model and reasoning setting. A provider authentication block leaves qualification unknown. Unique requests include attempted calls with an uncertain charge. The counts under a panel include observations reused from earlier panels. All intervals in the estimates file follow the linked study protocols.","","| Provider | Model | Reasoning | Provider state | Panels finalized | Qualification |","|---|---|---|---|---:|---|"]
    for pr,val in matrix.items():
        for m,row in val["models"].items():
            for e,v in row["efforts"].items():
                q=', '.join(k+' '+('pass' if b else 'fail') for k,b in v['qualified'].items()) or 'Awaiting measurement'
                completed=sum(s['finalized'] for s in v['panels'].values())
                lines.append(f"| {pr} | {m} | {e} | {val['state']} | {completed} | {q} |")
    lines.extend(["","Provider accounting uses reported token usage. The conservative liability includes unresolved requests and can exceed the estimated charge.",""])
    for p,v in matrix.items():
        provider_name={"openai":"OpenAI","deepseek":"DeepSeek"}[p]
        lines.append(f"- {provider_name} has {sum(r['unique_requests'] for r in v['models'].values())} unique requests, an estimated charge of ${v.get('charges_usd',0):.6f} and a reserved or charged liability of ${v.get('liability_usd',0):.6f}.")
    lines.extend(["","| Provider | Main-panel admission |","|---|---|"])
    for name,v in matrix.items():
        decision=v["main_admission"]
        label={"openai":"OpenAI","deepseek":"DeepSeek"}[name]
        text=(f"Admitted after verified practice, {decision['priced_jobs']} priced jobs" if decision["state"]=="admitted"
              else "Held pending verified live practice")
        lines.append(f"| {label} | {text} |")
    lines+=["",f"Completed main-panel analysis releases: {len(estimates)}.","","[Panel denominators, coverage and gates](matrix.json) · [Numerical estimates](estimates.json) · [Per-item score bounds and coded answers](observations.jsonl.gz) · [Study guide](README.md)",""]
    return "\n".join(lines)
