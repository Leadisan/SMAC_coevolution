"""R2 development data only. Reconstruct same-opening choices and toggles; never read blind outcomes."""
from collections import Counter, defaultdict
from second_round import W,Y,read,rows,paired
from functools import lru_cache
import json
@lru_cache(maxsize=8)
def read_dev(t):
    identity=rows(t)
    root=Y/'jobs'/t
    episodes=read(root/'result.json')['episodes']
    assert len(episodes)==len(identity)
    return [e['planner_telemetry'] for e in episodes]
def main():
    ledger={}
    summaries=defaultdict(Counter)
    roles=defaultdict(Counter)
    changes=Counter()
    contrasts=defaultdict(Counter)
    by_type=defaultdict(lambda:defaultdict(Counter))
    for d in sorted(Y.glob('seeds/s*/decisions')):
        s=d.parents[0].name
        first=read(d/'full_plan1.json')
        assert first==read(d/'precommit_plan1.json')
        old=first['history']['plan']
        ledger[s]={}
        vals={}
        for arm in ['full','precommit']:
            r2=read(d/(arm+'_plan2.json'))
            h=r2['history']; p=h['plan']; k=h['skill']
            assert h['previous']==old and k in ('R','F')
            g={key:rows(tag) for key,tag in r2['grid'].items()}
            for v in g.values():paired(v,g[''])
            assert len(g[''])==192 and set(g)=={'','M',k,'M'+k}
            assert g['']==rows(first['grid']['']) and g['M']==rows(first['grid']['M'])
            def apply(plan):
                return [g[plan[e[-2]]][i] for i,e in enumerate(g[''])]
            broad={c:v+k for c,v in old.items()}
            new_removed={c:v.replace(k,'') for c,v in p.items()}
            m_removed={c:v.replace('M','') for c,v in p.items()}
            vals[arm]=a=apply(p)
            vals['first']=b=apply(old)
            vals['broad_'+arm]=z=apply(broad)
            off=apply(new_removed)
            only=apply(m_removed)
            changes[arm+'_old_switched']+=sum(old[c]!=new_removed[c] for c in old)
            changes[arm+'_plan_changed']+=int(p!=old)
            changes[arm+'_domains_new']+=sum(k in v for v in p.values())
            assert sum(e[-1] for e in a)==h['from_prior']['wins']
            assert paired(a,b)['net']==h['from_prior']['net']
            rr=dict(chosen=paired(a,b),broad=paired(z,b),chosen_vs_broad=paired(a,z),change_old=paired(off,b),
                    contribution_new=paired(a,off),m_removed=paired(only,g['']))
            for name,n in rr.items():summaries[arm+'_'+name].update(n)
            raw=rows(r2['unit']['new']);prior=rows(r2['unit']['old'])
            unit=paired(raw,prior)
            assert all(unit[t]==h['unit'][t] for t in ['n','saved','lost','net','wins'])
            rawt=read_dev(r2['unit']['new'])
            priort=read_dev(r2['unit']['old'])
            role=roles[arm+'_'+k]
            role.update(unit)
            role.update(seeds=1,positive=int(unit['net']>0),negative=int(unit['net']<0))
            for t,c in zip(rawt,priort,strict=True):
                if k not in t['entries']:continue
                start=t['entries'][k]
                role.update(active=1,steps=t['skill_step_counts'][k],commands=t['attacks'][k],edge_stop=t['edge_stops'][k])
                for a0 in [8,16,24]:
                    j=str(a0)
                    if start>=a0:
                        role['not_yet_'+j]+=1
                        assert t['snapshots'][j]==c['snapshots'][j]
                    role['hp_delta_milli_'+j]+=round(1000*(t['snapshots'][j]['hp']-c['snapshots'][j]['hp']))
            cells=defaultdict(Counter)
            for i,e in enumerate(g['']):
                c=e[-2]
                u,v,w,n=[g[code][i][-1] for code in ('','M',k,'M'+k)]
                if c.startswith('tight'):
                    assert u==v and w==n
                for label in ('all',c,c.split('_')[0]):
                    cells[label].update(n=1,base=u,m=v,x=w,mx=n,chosen=a[i][-1],prior=b[i][-1],broad=z[i][-1],
                             gain=a[i][-1]-b[i][-1],toggled_new=a[i][-1]-off[i][-1],
                             new_without_old=only[i][-1]-u,interaction=n-v-w+u,masked_interaction=a[i][-1]-off[i][-1]-only[i][-1]+u)
                    by_type[arm+'_'+k][label].update(n=1,base=u,m=v,x=w,mx=n,chosen=a[i][-1],prior=b[i][-1],
                             gain=a[i][-1]-b[i][-1],interaction=n-v-w+u,only_both=int(n==1 and u+v+w==0),both_fail=int(n==0 and u+v+w==3))
            ledger[s][arm]=dict(skill=k,unit=unit,old=old,deployed=p,pairs=rr,cells=cells)
        q=paired(vals['full'],vals['precommit'])
        ledger[s]['vs_precommit']=q
        summaries['vs_precommit'].update(q)
        for typ,x,y in [('full_vs_precommit','full','precommit'),('full_vs_first','full','first'),('full_vs_broad','full','broad_full')]:
            contrasts[typ].update(positive=int(paired(vals[x],vals[y])['net']>0),negative=int(paired(vals[x],vals[y])['net']<0))
    assert len(ledger)==8
    out=dict(summaries=summaries,changes=changes,masked=contrasts,role_probe=roles,by_role=by_type,by_seed=ledger)
    (W/'R2_mechanism.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
    print(summaries)
    print('changes',changes,contrasts)
    for k in ['full_R','full_F']:
        print(k,roles[k])
        print({t:by_type[k][t] for t in ['all','wide','tight']})
    for s,r in ledger.items():
        print(s,r['full']['skill'],{q:[v[i] for i in ('base','m','x','mx','gain','interaction','masked_interaction')] for q,v in r['full']['cells'].items() if q in ['tight','wide','all']})
if __name__=='__main__':main()
