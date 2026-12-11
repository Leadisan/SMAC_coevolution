from history import *
from public import total,gap,idx,legal,damage
import importlib.util
_v=importlib.util.spec_from_file_location("new_volley",HERE/"volley.py");_m=importlib.util.module_from_spec(_v);_v.loader.exec_module(_m);plan=_m.plan
from collections import Counter,defaultdict

def stratify(rows):
    result=defaultdict(Counter); examples=[]
    for s,i,(ep,tr) in rows:
        base=tr[0]['allies'];unit_types=[v[0] for v in base.values()];key=(unit_types.count(4),unit_types.count(74),max(math.dist(u[1],v[1]) for u in base.values() for v in base.values())<=6);k=result[key];k['n']+=1;k[ep['outcome']]+=1
        first=next((j for j,(x,y) in enumerate(zip(tr,tr[1:])) if len(y['allies'])<len(x['allies'])),None)
        for arm in ('finish_bound','finish_idle'):
            e=next(((j,q) for j,r in enumerate(tr) if (q:=plan(r,r['actions'],arm)[1]) is not None),None)
            k[arm]+=int(e is not None)
            if e and first is not None:k[arm+'_before_first_death']+=e[0]<=first
        if ep['outcome']!='win' and first is not None and len(examples)<100:
            loss=[a for a in tr[first]['allies'] if a not in tr[first+1]['allies']];a=loss[0];back=max(0,first-3);r=tr[back];u=r['allies'][a]; fo=r['visible_enemies'];options=[e for e,v in fo.items() if legal(r,a,e)];opp=[e for e,v in fo.items() if gap(v,u)<=.01];h=sum(total(x) for x in r['allies'].values());examples.append(dict(split=s,scene=i,seed=ep['sc2_seed'],outcome=ep['outcome'],step=back+1,first_ally_death=first+1,actor=a,type=u[0],hp=total(u),own_cd=u[4],visible_enemies=len(fo),in_threat=opp,legal_shots=options,choice=r['actions'][idx(a)],other_shooters={e:sum(legal(r,b,e) for b in r['allies'] if b!=a) for e in opp},team_hp=h))
    return {str(k):dict(v) for k,v in result.items()},examples
if __name__=='__main__':
 agg,cases=stratify(allrows(full=True));(HERE/'reports'/'development_opportunities.json').write_text(json.dumps(dict(strata=agg,baseline_losses_before_first_death=cases),ensure_ascii=False,indent=1));print(sorted(((k,v['n'],v.get('loss',0),v.get('draw',0)) for k,v in agg.items()),key=lambda z:-z[2])[:10])
