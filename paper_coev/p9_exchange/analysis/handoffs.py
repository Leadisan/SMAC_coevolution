"""Descriptive analysis only. Never conditions the primary tests or selection on behavior."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
P=Path(__file__).resolve().parents[2]
R=P/'runs/p9_exchange'
A=['FF','FO','OF','OO']
def read(p):return json.loads(p.read_text())
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def craft(folder,a):
    with np.load(folder/(a+'.npz')) as z:
        x=z['states'];act=z['actions']
        assert np.array_equal(x[-1,:,22],(act[:,:,0]==9).any(0))
        return dict(win=x[-1,:,22],iron=x[:,:,18].max(0)>0,extra_wood=x[:,:,56].max(0)>1,
                    warrior_gives=(act[:,:,0]==10).any(0),forager_gives=(act[:,:,1]==10).any(0))
def smac(folder,a):
    def event(e):
        t=np.asarray(e['trace'])
        assert t.shape[1]==20
        link=(t[:,0]==5)&(t[:,12]>=0)&(t[:,12]<=6)
        hit=t[:,19]>0
        same=(t[:,13]==1)&(t[:,0]==5)&np.maximum.accumulate(link)
        return dict(win=e['win'],lead_zealot=e['vanguard']=='zealot',far=e['far'],
                    link=link.any(),share=same.any(),
                    kill_intact=hit.any() and t[hit.argmax(),0]==5,
                    vanguard_dead_by12=(t[:13,14]==0).any())
    eps=[event(e)for e in read(folder/(a+'.json'))['episodes']]
    return {k:np.array([e[k]for e in eps])for k in eps[0]}
def tally(dom):
    base=R/dom
    assert (R/'logs'/f'{dom}.done').exists() or (base/'REPORT.md').exists()
    info=read(base/'outcomes.json')
    assert hashfile(base/'paired.npz')==info['paired_sha']
    rows=list(csv.DictReader((base/'seeds.csv').open(encoding='utf-8-sig')))
    matrices={}
    with np.load(base/'paired.npz') as z:
        for a in A:
            v=[(craft if dom=='craft' else smac)(base/'held'/r['seed'],a)for r in rows]
            matrices[a]={k:np.stack([j[k]for j in v]).astype(int)for k in v[0]}
            assert np.array_equal(z[a],matrices[a]['win'])
    secondary=dict()
    counts={a:{k:int(u.sum()) for k,u in mat.items()}for a,mat in matrices.items()}
    for a,b in [('FF','FO'),('FF','OF'),('OF','OO'),('FO','OO'),('FF','OO')]:
        x,y=matrices[a],matrices[b]
        delta=x['win']-y['win']
        assert int(delta.sum())==sum(int(t[a+'-'+b])for t in rows)
        v={}
        for k in x:
            if k=='win':continue
            index=x[k]*2+y[k]
            v[k]={format(j,'02b'):dict(n=int((index==j).sum()),saved=int((delta[index==j]>0).sum()),
                         lost=int((delta[index==j]<0).sum()),net=int(delta[index==j].sum()))for j in range(4)}
        if dom=='smac':
            assert np.array_equal(x['lead_zealot'],y['lead_zealot']) and np.array_equal(x['far'],y['far'])
            bins=2*x['far']+x['lead_zealot']
            v['start_strata']={k:dict(n=int((bins==j).sum()),net=int(delta[bins==j].sum()),
                      pp=round(float(delta[bins==j].mean()*100),3)) for j,k in enumerate(['S_near','Z_near','S_far','Z_far'])}
        drops=[np.delete(delta,i,0).mean()*100 for i in range(len(delta))]
        v['omit_one_team_range_pp']=[float(min(drops)),float(max(drops))]
        secondary[a+'-'+b]=v
    plans=[json.loads(line)for line in (P/'reviews/20261227_bicoskill/exchange_plans.jsonl').read_text().splitlines()]
    sizes={}
    for source in ['F','O']:
        l=[p for p in plans if p['domain']==dom and p['arm']==source*2]
        orig=[len(read(P/'runs/bicoskill_p9'/dom/str(p['seed'])/'init1.json')['bank'])for p in l]
        items=[q for p,n in zip(l,orig)for q in p['bank'][n:]]
        sizes[source]=dict(invent=len(items),columns=sum(len(q['features'])for q in items),
                           priority=sum(len(p['tactics']['priority'])for p in l))
    out=base/'diagnostic'
    out.mkdir(exist_ok=True)
    result=dict(note='post hoc only; 10 = event in left arm only, 01 = event in right arm only; not causal mediation',
                sizes=sizes,counts=counts,contrasts=secondary)
    (out/'handoffs.json').write_text(json.dumps(result,indent=1)+'\n')
    print(dom,sizes,counts)
    print('FF-FO',secondary['FF-FO']['omit_one_team_range_pp'],secondary['FF-FO']['iron' if dom=='craft' else 'start_strata'])
if __name__=='__main__':
    for domain in sys.argv[1:] or ['craft','smac']:tally(domain)
