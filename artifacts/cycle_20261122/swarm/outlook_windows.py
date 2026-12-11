"""Evaluate lead time and calibration in incumbent-only held opening seeds, before and during attrition."""
from baseline_outlook import *
import json,gzip
def audit():
    models=json.loads((HERE/'outlook_frozen.json').read_bytes())['models']
    files={}
    for root,splits in [(HERE.parents[1]/'races_20261121/zerg/games',('refine','devB','devC','devD')),(HERE/'games',('D','V')),(HERE.parent/'zerg/games',('train','refine','blinddev','dev'))]:
        for s in splits:
            for p in sorted((root/s/'forecast').glob('*/result.json')):
                r=json.loads(p.read_bytes())
                if r['seed']%7==4:files[r['seed']]=p
    rec=[]
    for seed,p in files.items():
        x=Outlook();d=json.loads(p.read_bytes());seq=json.load(gzip.open(p.parent/'trace.gz','rt'));seen=set();sub={}
        for t,a,e,*_ in seq:
            f=x.observe(frame(a,e))
            if not e:continue
            vs=[sum(tree_prob(tr,f) for tr in m)/len(m) for m in models]
            for lim in (.32,.5):
                if max(vs)<lim and lim not in sub:sub[lim]=[t,len(a),len(seq)-t]
        rec.append(dict(seed=seed,win=d['outcome']=='win',trigger=sub))
    out={}
    for lim in (.32,.5):
        hits=[r for r in rec if lim in r['trigger']];out[lim]=dict(states=len(rec),ever_triggers=len(hits),original_win_among_triggered=sum(r['win'] for r in hits),original_win_among_untriggered=sum(r['win'] for r in rec if lim not in r['trigger']),median_first_step=float(np.median([r['trigger'][lim][0] for r in hits])),median_remaining_allies=float(np.median([r['trigger'][lim][1] for r in hits])),median_decisions_left=float(np.median([r['trigger'][lim][2] for r in hits])))
    (HERE/'outlook_held_lead_time.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':audit()
