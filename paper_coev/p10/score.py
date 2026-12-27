"""Held-out episode accounting and chronological predecessor tests."""
import collections
from audit import *
from infer import infer

def probe(q,h):
    if not h:return np.zeros_like(q['act'],bool)
    _,_,events,_=signals(h,q['o'],q['av'],q['prev'],q['t'],q['lead'],blank())
    return events[0][...,1]
def slice_states(q,h):
    m=probe(q,h)
    by=[]
    for j in range(TEST):
        ix=np.flatnonzero(q['ep']==j)
        assert np.array_equal(q['t'][ix],np.arange(len(ix)))
        f=np.flatnonzero(m[ix].any(-1))
        by.append(dict(o=q['o'][ix],a=q['act'][ix],legal=q['av'][ix],gate=m[ix],first=int(f[0])if len(f)else -1))
    return by
def split(x,y):
    n=min(len(x['a']),len(y['a']))
    diff=np.flatnonzero((x['a'][:n]!=y['a'][:n]).any(1))
    tick=int(diff[0])if len(diff)else -1
    end=tick+1 if tick>=0 else n
    same=all(np.array_equal(x[k][:end],y[k][:end])for k in ['o','legal'])
    agents=[] if tick<0 else np.flatnonzero(x['a'][tick]!=y['a'][tick]).tolist()
    return tick,int(same),agents

def run():
    assert (Z/'logs/blind.exit').read_text().strip()=='0'
    for i in range(9):assert (Z/'logs'/f'blind.{i}').read_text().splitlines()[-1].startswith('complete')
    seal=read(Z/'sealed.json');stamp=sha(Z/'sealed.json')
    for k,h in seal['manifests'].items():
        assert sha(Z/(k+'.sha256'))==h
        for line in (Z/(k+'.sha256')).read_text().splitlines():
            r,f=line.split(maxsplit=1);assert sha(f)==r
    init={};rows=[];allsteps=collections.Counter();story=[];hashes={}
    wins={k:[] for k in TESTS};g={k:[]for k in TESTS}
    for s in SEEDS:
        d=path(s);saved={};tracks={}
        for p in 'AB':assert sha(d/(p+'.plan.json'))==seal['plans'][f'{s}/{p}']
        plan=read(d/'B.plan.json')
        pred=plan['predecessor'];h=plan['invent']
        skill=h[0]['name']if h else ''
        for group in TESTS:
            key,bank,tac=config(s,group)
            cfg=digest([key,bank,tac])
            assert seal['stages'][f'{s}/{key}']==sha(d/(key+'.json'))
            assert sha(d/(key+'.pt'))==read(d/(key+'.json'))['ck']
            f=Z/'held'/str(s)/(group+'.json')
            x=read(f);hashes[str(f.relative_to(Z))]=sha(f)
            assert (x['s'],x['k'],x['name'],x['stamp'])==(s,key,group,stamp)
            assert x['cfg']==cfg==seal['deployment'][f'{s}/{group}']
            z=f.with_suffix('.npz');assert x['state']==sha(z)
            q=check_states(x['episodes'],z,IDFIRST,TEST,init)
            allsteps[group]+=len(q['ep'])
            by=slice_states(q,h)
            if group in ('BB','only_old','minusPD','minusP'):tracks[group]=by
            y=[e['win']for e in x['episodes']];wins[group].append(y)
            g[group].append([int(v['first']>=0)for v in by])
            saved[group]=y
            for j,(e,r) in enumerate(zip(x['episodes'],by)):
                u=coach.event(e)[0]
                rows.append(dict(s=s,arm=group,layout=e['seed'],hash=e['initial_state_hash'],vanguard=e['vanguard'],far=int(e['far']),win=e['win'],
                  ticks=len(e['trace']),G=r['first'],eligible=int(r['gate'].sum()),link=u[2],joint=u[3],intact=u[4],three=u[7]))
        for j in range(TEST):
            bb,old,pd,npred=[tracks[k][j]for k in ('BB','only_old','minusPD','minusP')]
            pt,px,pa=split(old,pd);dt,dx,da=split(bb,old);nt,nx,na=split(npred,pd)
            # All flags are observation-derived. A shared prefix is required for a chronological example.
            g0,g1=old['first'],pd['first']
            ordered=bool(px and dx and 0<=pt<g0<=dt and g1<0 and da and bb['gate'][dt,da].all())
            direct=int(dt>=0 and dx and bool(bb['gate'][dt,da].any()))
            story.append(dict(s=s,layout=IDFIRST+j,predecessor=pred,followup=skill,P_diff=pt,P_paired=px,P_agents=str(pa),
                  G_with=g0,G_without=g1,D_diff=dt,D_paired=dx,D_agents=str(da),D_direct=direct,
                  D_without_P_diff=nt,D_without_P_paired=nx,strict_chain=int(ordered),BB=saved['BB'][j],old=saved['only_old'][j],
                  minusP=saved['minusP'][j],minusPD=saved['minusPD'][j]))
        print('counted',s,time.time(),flush=True)
    assert len(rows)==18720 and len(story)==1440 and len(init)==len(set(init.values()))==80
    assert set(init.values()).isdisjoint(seal['train']+seal['dev']+seal['history'])
    v={k:np.array(a,dtype=np.int16)for k,a in wins.items()}
    gg={k:np.array(a,dtype=np.int16)for k,a in g.items()}
    effects=infer(v,gg)
    total=[]
    for k,a in v.items():
        total.append(dict(group=k,wins=int(a.sum()),n=a.size,pct=round(100*a.mean(),6),steps=allsteps[k],opportunities=int(gg[k].sum()),
                 strata=[int(a[:,i::4].sum())for i in range(4)]))
    summary=[]
    for i,s in enumerate(SEEDS):
        b=read(path(s)/'B.plan.json');a=read(path(s)/'A.plan.json');seq=story[i*TEST:(i+1)*TEST]
        summary.append(dict(seed=s,origin=[8100,8200,8300][i%3],predecessor=b['predecessor'],
          late_name=b['invent'][0]['name']if b['invent']else '',early_name=a['invent'][0]['name']if a['invent']else '',
          **{k:int(u[i].sum())for k,u in v.items()},G_A=int(gg['A'][i].sum()),G_B=int(gg['B'][i].sum()),
          G_old=int(gg['only_old'][i].sum()),G_minusPD=int(gg['minusPD'][i].sum()),
          strict_chain=sum(u['strict_chain']for u in seq),D_changes=sum(u['D_direct']for u in seq)))
    table('episodes.csv',rows);table('chronology.csv',story);table('summary.csv',total);table('seeds.csv',summary)
    table('contrasts.csv',[dict(family=x['family'],key=x['key'],point=x['point'],low=x['ci95'][0],high=x['ci95'][1],adj_low=x.get('adjusted',['',''])[0],
        adj_high=x.get('adjusted',['',''])[1],saved=x.get('saved',''),lost=x.get('lost',''),positive=x['positive'],tie=x['tie'],negative=x['negative'])for x in effects])
    np.savez_compressed(Z/'paired.npz',**v,**{'G_'+k:z for k,z in gg.items()})
    costs=seal['costs']
    costs.update(blind_games=len(rows),blind_steps=sum(allsteps.values()),total_steps=costs['dev_steps']+costs['training_steps']+sum(allsteps.values()))
    save(Z/'outcomes.json',dict(costs=costs,totals=total,effects=effects,seal=stamp))
    save(Z/'held.sha.json',hashes)
    print('complete',costs,flush=True)
if __name__=='__main__':
    run()
