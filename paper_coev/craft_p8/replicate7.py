"""Re-count from paired material, check implementation, and tabulate ancillary mechanisms."""
from pathlib import Path
import csv,json
import numpy as np
from paired7 import summarize
P=Path(__file__).resolve().parents[1]/'runs'
Y=P/'craft_coop_p7'
Z=P/'smac_p7'
def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def verify(data,primary):
    x=data
    for k,ref in [('vs00','00'),('vs10','10'),('vs01','01'),('vsOpen','open'),('vsPPO','ppo'),('interaction',None)]:
        v=x['11']-x[ref] if ref else (x['11']-x['10'])-(x['01']-x['00'])
        q=primary[k]
        assert abs(q['pp']-v.mean()*100)<1e-6 and q['n']==v.size
        assert np.allclose(v.reshape(len(v),-1).mean(1)*100,q['unit_pp'],atol=.000001)
        if ref:assert (v==1).sum()==q['saved'] and (v==-1).sum()==q['lost']
def programs(folder):
    craft=folder==Y
    get=lambda x:int(x)
    rows0=rows(folder/'programs.csv')
    out={}
    for arm in ['00','10','01','11','open','early','ppo']+(['stats'] if craft else []):
        label=('f' if craft and arm.isdigit() else '')+arm
        for t in [1,2,3]:
            k=label+str(t)
            if craft:rr=[r for r in rows0 if r['arm']==label and get(r['period'])==t]
            else:
                source='init1' if t==1 and arm!='ppo' else '112' if t==2 and arm=='early' else k
                rr=[r for r in rows0 if r['k']==source]
            assert len(rr)==(32 if craft else 8)
            out[k]={h:sum(get(r[h])for r in rr) for h in rr[0] if h not in ('seed','team','k','arm','period','stage','round')}
            active=changed=exposed=0
            for r in rr:
                team=r['team']if craft else r['seed']
                x=read(folder/team/((r['stage'] if craft else r['k'])+'.json'))
                old=read(folder/team/(x['parent']+'.json'))
                a=len(old['bank']);n=sum(len(p['features']) for p in old['bank'])
                w=x['skill_change'] if craft else x['weight_update']
                if craft:exposed+=get(r['distinguishable_new'])
                else:exposed+=sum(v[1]>0 for v in x['usage'][a:])
                for v in x['bank'][a:]:
                    m=n+len(v['features'])
                    changed+=int(any(c>0 for c in w[n:m]))
                    n=m
                assert n==len(w)
                active+=int(bool(x['tactics']['route'] or x['tactics']['priority']))
            out[k].update(new_exposed=exposed,new_updated=changed,teams_with_T=active)
    return out
def craft():
    q=read(Y/'outcomes.json')
    x=dict(np.load(Y/'paired.npz'))
    for tag in ['id','ood']:
        pre='ood_' if tag=='ood' else ''
        for a,h in q[tag].items():
            y=x[pre+a]
            assert y.shape==(16,2,2048) and np.isin(y,[0,1]).all()
            assert np.sum(y)==h['wins'] and y.size==h['n']
        def terminal(a):return x[pre+('f' if a.isdigit() else '')+a+'3'].astype(int)
        verify({a:terminal(a)for a in ['00','01','10','11','open','ppo']},q['primary' if tag=='id' else 'ood_contrasts'])
    h={}
    for r in rows(Y/'events.csv'):
        if r['panel']!='id':continue
        b=h.setdefault(r['variant'],{})
        for k in list(r)[6:]:b[k]=b.get(k,0)+int(r[k])
    for arm,r in h.items():
        assert r['forged']==q['id'][arm]['wins']
    t,d,b,o=[x[k].astype(float) for k in ['f102','f012','f112','f002']]
    r2=summarize(dict(T_only=t-o,D_only=d-o,add_D=b-t,add_T=b-d,vs00=b-o,interaction=b-t-d+o))
    save(Y/'replication.json',dict(events=h,r2=r2,programs=programs(Y)))
def smac():
    q=read(Z/'outcomes.json')
    e=rows(Z/'episodes.csv')
    assert len(e)==9600
    out={}
    for tag in ['id','ood']:
        a={};p={};sub={}
        for r in e:
            if r['tag']!=tag:continue
            k=r['arm'];state=int(r['layout']);seed=int(r['seed'])
            assert p.setdefault(state,r['initial'])==r['initial']
            assert (seed,state) not in a.setdefault(k,{})
            a[k][seed,state]=int(r['win'])
            group=r['role']+('_far' if int(r['far']) else '_near')
            v=sub.setdefault(k,{}).setdefault(group,[0,0,0,0])
            for i,m in enumerate([1,int(r['win']),int(r['link'])>=0,int(r['joint'])>=0]):v[i]+=int(m)
        keys=sorted(a['11'])
        assert len(set(p.values()))==len(p)==(80 if tag=='id' else 40)
        z={}
        for k,v in a.items():
            assert sorted(v)==keys
            z[k]=np.array([v[g]for g in keys]).reshape(8,-1)
            assert z[k].sum(1).tolist()==q[tag]['totals'][k]['by_seed']
        verify(z,q[tag]['primary'])
        out[tag]=sub
    first=Z/'logs/first'
    done=set(Path(p).parts[-2:] for p in (first/'saved.lst').read_text().splitlines())
    skipped=0
    for f in first.glob('train.*.log'):
        for line in f.read_text().splitlines():
            s,k,b,*_=line.split()
            if b.isdigit() and (s,k+'.json')not in done:skipped+=1
    out.update(discarded_completed_batches=skipped,programs=programs(Z))
    save(Z/'replication.json',out)
if __name__=='__main__':
    import sys
    if 'craft'in sys.argv:craft()
    if 'smac'in sys.argv:smac()
