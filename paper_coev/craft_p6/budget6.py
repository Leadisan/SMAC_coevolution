"""Tally unique decisions separately from the per-arm cost with shared prefixes."""
from pathlib import Path
import json,sys,csv
def load(p):return json.loads(p.read_text())
def report(folder):
    craft='craft' in folder.name
    keys=['00','01','10','11']+(['foreign'] if craft else [])
    arms={k:{}for k in keys}
    prefix='f'if craft else'b'
    totals=load(folder/'requests.json')
    grouped={(r['team'],r['phase']):r for r in totals}
    seeds=sorted({k for k,_ in grouped})
    rows=[]
    for name in keys:
        steps=['init1']+([prefix+name[0]+'2',prefix+name+'3'] if name!='foreign'else ['foreign2','foreign3'])
        plans=[grouped[s,k]for s in seeds for k in steps]
        usage={k:sum(r['usage'][k] for r in plans)for k in ['input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens']}
        added=changed=dropped=0
        for s in seeds:
            for k in steps:
                p=load(folder/str(s)/'plans'/(k+'.json'))
                added+=len(p['invent']);changed+=len(p['revise'])
                dropped+=len(grouped[s,k]['discarded'])
        arms[name]=dict(teams=len(seeds),calls=len(plans),new=added,revise=changed,discarded=dropped,
            mean_input_per_team=round(usage['input_tokens']/len(seeds)),mean_output_per_team=round(usage['output_tokens']/len(seeds)),**usage)
        rows.append(dict(arm=name,**arms[name]))
    entries=list(folder.glob('27*/calls/*/try_*')) if not craft else list(folder.glob('26*/calls/*/try_*'))
    res=dict(per_arm=arms,unique=len(totals),attempts=len(entries),model_requested=sorted({m['model_requested']for m in totals}),
        reported=sorted({str(m['model_reported'])for m in totals}),effort=sorted({m['effort']for m in totals}),
        distinct_usage={k:sum(m['usage'][k]for m in totals)for k in ('input_tokens','output_tokens','reasoning_output_tokens')},
        discarded=sum(len(m['discarded'])for m in totals))
    (folder/'costs.json').write_text(json.dumps(res,indent=2))
    with (folder/'costs.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader();w.writerows(rows)
    print(folder,res['unique'],res['attempts'],res['discarded'])
if __name__=='__main__':
    for a in sys.argv[1:]:report(Path(a))
