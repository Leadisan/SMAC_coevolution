"""Development-only event mining. No held-out confirmation path is accessible to this analysis."""
from data import *
from math import dist
from statistics import mean
from collections import defaultdict
def hp(al):return sum(u[2] for u in al.values())
def linked(r):
 _,al,en,orders,_=r
 if not en:return ()
 radius={105:1.05,107:5.88,9:1.10}
 returning={e for e,u in en.items() if any(dist(u[1],v[1])<=radius[u[0]] for v in al.values())}
 sets=[[a for a,u in al.items() if dist(u[1],v[1])<=radius[u[0]]] for v in en.values()]
 if 0<len(returning)<=2 and max(map(len,sets))>len(returning):return tuple(sorted(returning))
 return ()
def victims(tr):
 out=[]
 for t,al,en,m,lg in tr:
    if t>=len(tr)-1 or not en:continue
    aa=tr[t+1][1]
    for a,u in al.items():
        if a in aa or u[0]==9:continue
        loss=sum(v[2] for b,v in al.items() if b!=a)-sum(v[2] for b,v in aa.items() if b!=a)
        enrange=sum(dist(v[1],u[1])<({107:5.88,105:1.05,9:1.10}[v[0]]+1) for v in en.values())
        close=sorted(dist(v[1],u[1]) for b,v in al.items() if b!=a)
        out.append(dict(step=t,actor=a,kind=u[0],teammates=len(aa),nearest_friendly=round(close[0],2) if close else None,enemy_range_proxy=enrange,team_hp_remaining=round(hp(aa)),peer_loss_this_tick=round(loss)))
 return out
def report():
 results=get('train','forecast');trials=[];seen=defaultdict(list);cases=[]
 for i,z in sorted(results.items()):
    tr=trace('train','forecast',i);al=tr[0][1];w=z['outcome']=='win';spread=max(dist(u[1],v[1]) for u in al.values() for v in al.values())>7.5
    first=victims(tr);f=next((o for o in first if o['teammates']>=3),None);events=[bool(linked(r)) for r in tr];rolling=any(all(events[j:j+3]) for j in range(max(0,len(tr)-2)))
    for key in [f'spread={spread}',f'bane={any(u[0]==9 for u in al.values())}',f'local_three_steps={rolling}']:seen[key].append(w)
    if f:
        seen[f"first_death_with_3_or_more_allies_and_distance_over7={f['nearest_friendly']>7}"].append(w)
    trials.append(dict(seed=z['seed'],win=w,spread=spread,local_three_steps=rolling,early_death=f))
 pairs=[]
 for p in sorted((D/'branches/train').glob('*/*.json')):
    rec=read(p)
    if rec.get('acquired')!='fresh_native':
        fixed=D/'repaired'/'branches'/'train'/p.parent.name/p.name
        if not fixed.exists():continue
        rec=read(fixed)
    assert rec['acquired']=='fresh_native'
    for op in rec['options']:
        u,v=rec['reference'],op['v'];flip=int(v['out']=='win')-int(u['out']=='win')
        if not flip:continue
        pairs.append(dict(seed=rec['seed'],t=rec['t'],alive=rec['n_alive'],method=rec['acquired'],option=op['option'],base=rec['original'],changed=op['a'],base_out=u['out'],new_out=v['out'],base_h8=round(u['h8'],2),new_h8=round(v['h8'],2)))
 return dict(source='development/train only',opening_statistics={k:{'n':len(v),'wins':sum(v)} for k,v in seen.items()},baseline_trials=trials,matched_single_tick_outcome_flips=pairs)
if __name__=='__main__':
 out=report();(D/'development_diagnosis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(out['opening_statistics'],len(out['matched_single_tick_outcome_flips']))
