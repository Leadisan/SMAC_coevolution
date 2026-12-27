"""Report actual P7 requests and matched decision costs per learning path."""
from pathlib import Path
import json,sys,csv
def read(p):return json.loads(p.read_text())
def report(folder):
    craft='craft' in folder.name
    totals=read(folder/'requests.json')
    by={(r['team'],r['phase']):r for r in totals}
    seeds=sorted({s for s,_ in by})
    assert len(by)==len(totals)==9*len(seeds) and len(seeds)==(32 if craft else 8)
    def usage(req):
        return {k:sum(r['usage'][k] for r in req)for k in ['input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens']}
    arms={}
    for arm in ['00','10','01','11','open','early']:
        tag=('f' if craft and arm.isdigit() else '')+arm
        steps=['init1','open2' if arm=='open' else 'joint2',tag+'3']
        rows=[by[s,k]for s in seeds for k in steps]
        new=t=steps_t=steps_d=0
        for s in seeds:
            for r,k in enumerate(steps,1):
                p=read(folder/str(s)/'plans'/(k+'.json'))
                if r==1 or not arm.isdigit() or arm[1]=='1':
                    new+=len(p['invent'])
                    steps_d+=bool(p['invent'])
                if r>1 and (not arm.isdigit() or arm[0]=='1'):
                    t+=len(p['route'])+len(p['priority'])
                    steps_t+=bool(p['route'] or p['priority'])
        u=usage(rows)
        arms[arm]=dict(teams=len(seeds),calls=len(rows),enabled_new=new,enabled_tactical=t,nonempty_t=steps_t,nonempty_d=steps_d,
            discarded=sum(len(r['discarded'])for r in rows),mean_input_per_team=round(u['input_tokens']/len(seeds)),mean_output_per_team=round(u['output_tokens']/len(seeds)),**u)
    entries=list(folder.glob('*/calls/*/try_*'))
    res=dict(per_arm=arms,unique=len(totals),attempts=len(entries),model_requested=sorted({m['model_requested']for m in totals}),
        reported=sorted({str(m['model_reported'])for m in totals}),effort=sorted({m['effort']for m in totals}),
        distinct_usage=usage(totals),discarded=sum(len(m['discarded'])for m in totals))
    (folder/'costs.json').write_text(json.dumps(res,indent=2))
    with (folder/'costs.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,['arm']+list(arms['11']));w.writeheader()
        for arm,values in arms.items():w.writerow(dict(arm=arm,**values))
    print(folder,res['unique'],res['attempts'],res['discarded'],res['distinct_usage'])
if __name__=='__main__':
    for a in sys.argv[1:]:report(Path(a))
