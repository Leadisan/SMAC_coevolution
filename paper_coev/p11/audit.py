"""Rebuild evidence, training and execution contracts before blind evaluation."""
import csv
from blind import *
import train, coach
def table(file,rows):
    with (Z/file).open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)
def check_states(eps,f,begin,n,register):
    assert len(eps)==n
    for i,e in enumerate(eps):
        assert e['seed']==begin+i and e['far']==(i%4>=2) and e['vanguard']==('stalker' if i%2==0 else 'zealot')
        assert e['aligned']==(i%8>=4) and len(set(e['front']))==2
        assert e['win'] in [0,1] and 0<len(e['trace'])<=200
        h=e['initial_state_hash']
        assert h==register.setdefault(begin+i,h)
    with np.load(f)as z:q={k:z[k]for k in z.files}
    ep,t=q['ep'],q['t'];a=q['act'];av=q['av']
    assert ep.min()==0 and ep.max()==n-1 and np.all((a>=0)&(a<11)) and np.take_along_axis(av,a[...,None],2).all()
    order=np.lexsort((t,ep))
    sizes=np.array([len(e['trace'])for e in eps])
    assert np.array_equal(ep[order],np.repeat(np.arange(n),sizes))
    assert np.array_equal(t[order],np.concatenate([np.arange(v) for v in sizes]))
    assert (q['prev'][t==0]==-1).all()
    assert np.array_equal(q['prev'][order][t[order]>0],a[order][:-1][t[order][1:]>0])
    assert (q['lead'].sum(1)==1).all()
    assert (q['lead'].argmax(1)==np.asarray([e['slot']for e in eps])[ep]).all()
    assert np.array_equal(a[order],np.asarray([row[7:12] for e in eps for row in e['trace']]))
    return q

def check(partial=False):
    manifests={}
    for label in (['core','planner','train'] if partial else ['core','planner','train','score']):
        f=Z/(label+'.sha256')
        for line in f.read_text().splitlines():
            hash0,src=line.split(maxsplit=1)
            assert sha(src)==hash0,src
        manifests[label]=sha(f)
    dev={};tr={};stages={};deploy={};plans={};ds={};requests=[];records=[];devsteps=0
    for s in SEEDS:
        d=path(s)
        initial=verify_parent(s,'B')
        stages[f'{s}/B']=sha(d/'B.json')
        for p in 'BI':
            diag=d/(p+'.diag.json')
            if partial and not diag.exists(): continue
            files=read(diag);ds[f'{s}/{p}']=sha(diag)
            for name in [p+'full',p+'off']:
                f=d/(name+'.dev.json');a=read(f)
                assert sha(f)==files[f.name]
                row=read(d/(p+'.json'));tac=row['tactics']
                cut=0 if p=='B' else len(initial['bank'])
                if name.endswith('off'):tac=off(tac,[v['name']for v in row['bank'][cut:]])
                assert a['label']==name and a['phase']==p and a['cfg']==digest([row['bank'],tac]) and a['ck']==row['ck']
                z=d/(name+'.local.npz')
                assert sha(z)==a['local_sha']
                q=check_states(a['episodes'],z,DEVFIRST,32,dev)
                devsteps+=len(q['ep'])
        for p in 'ISF':
            file=d/(p+'.plan.json')
            if partial and not file.exists():continue
            x=read(file);plans[f'{s}/{p}']=sha(file)
            dr=d/'calls'/p/str(x['attempt']);m=read(dr/'result.json');ans=read(dr/'response.json')
            assert len([f for f in dr.parent.glob('*/result.json')if read(f)['status']=='complete'])==1
            assert m['status']=='complete' and m['model_requested']==coach.MODEL and m['effort']=='high' and m['provider']=='codex'
            assert m['model_reported'] in [None,coach.MODEL] and m['returncode']==0
            assert sha(dr/'result.json')==x['receipt'] and sha(dr/'events.jsonl')==m['events_sha256']
            assert m['started_unix']>=(d/('I.diag.json' if p=='F' else 'B.diag.json')).stat().st_mtime
            assert (dr/'prompt.txt').read_text()==coach.prompt(s,p)and sha(dr/'prompt.txt')==m['prompt_sha256']
            assert read(dr/'schema.json')==coach.schema_for(p) and m['response_sha256']==digest(ans)==x['raw']
            assert all(x[k]==v for k,v in coach.accept(s,p,ans).items())
            requests.append(dict(seed=s,plan=p,pick=x['pick'],new=','.join(h['name']for h in x['invent']),
               redeploy=(x['change'] or {}).get('name',''),change_error=x['change_error'],dropped=not x['invent'],
               reported=m['model_reported'],**m['usage']))
        for k in ['I']+ARMS:
            parent='B' if k=='I'else 'I'
            r=1 if k=='I'else 2
            pid=train.planid(k)
            file=d/(k+'.json')
            if partial and not file.exists():continue
            x=read(file);par=read(d/(parent+'.json'));pt=d/(k+'.pt')
            stages[f'{s}/{k}']=sha(file)
            assert x['ck']==sha(pt) and x['parent_model']==par['ck']and x['parent']==parent and x['rng']==5700000+s+10000*r
            assert (x['bank'],x['tactics'])==train.build(d,k)
            if pid:
                assert x['demand']==plans[f'{s}/{pid}']
                assert (d/(pid+'.plan.json')).stat().st_mtime<=pt.stat().st_mtime
            assert x['actor_change']>0 and len(x['ledger'])==BATCHES
            assert x['prior_width']==dim(par['bank']) and x['init_width']==dim(initial['bank'])
            for i,v in enumerate(x['ledger']):
                assert v['batch']==i and v['steps']==512 and len(v['updates'])==4 and v['updates'][0][2]<.002
                assert np.isfinite(v['updates']).all()and np.isfinite([v['mean_reward'],v['mean_abs_bonus']]).all()
            for j,r in enumerate(x['training_resets'],trainstart(s,r)):
                assert r['seed']==j and r['initial_state_hash']==tr.setdefault(j,r['initial_state_hash'])
            assert len(x['training_resets'])<10000
            w=torch.load(pt,map_location='cpu',weights_only=False)['w']
            orig=torch.load(d/(parent+'.pt'),map_location='cpu',weights_only=False)['w']
            delta=w.clone();delta[:,:orig.shape[1]]-=orig
            assert w.shape==(CTX_DIM,dim(x['bank'])) and torch.isfinite(w).all()
            assert np.allclose(x['weight_update'],delta.norm(dim=0).numpy(),atol=1e-5)
            usage=np.sum(x['impact'],axis=0);n=len(x['bank'])-len(par['bank'])
            assert n in (0,1) and (int(usage[0])==x['usage'][-1][1] if n else not usage.any())
            records.append(dict(seed=s,group=k,trained=sum(u['steps']for u in x['ledger']),new=n,eligible=usage[0],flips=usage[1],
             success=usage[2],lead_flips=usage[3],new_update=float(delta[:,x['prior_width']:].norm()),actor_update=x['actor_change'],
             games=sum(u['games']for u in x['ledger']),reset=len(x['training_resets'])))
        if not partial:
            for name in TESTS:
                k,lib,tac=config(s,name);validate(lib,tac)
                deploy[f'{s}/{name}']=digest([k,lib,tac])
    print('audited',len(ds),'diagnostic panels',len(requests),'requests',len(records),'training nodes',devsteps,'dev steps',time.time(),flush=True)
    if partial:return
    assert not (Z/'sealed.json').exists()
    for stage in ['dev','plan','train']:
        if stage!='dev':assert (Z/'logs'/(stage+'.exit')).read_text().strip()=='0'
        for i in range(9 if stage!='plan'else 1):
            file=Z/'logs'/(stage if stage=='plan'else f'{stage}.{i}')
            if stage=='dev'and i==8 and 'EOFError' in file.read_text():
                assert 'evaluated' not in file.read_text()
                file=Z/'logs/dev8retry'
            assert file.read_text().splitlines()[-1].startswith('complete')
    assert len(requests)==54 and len(records)==108 and sum(r['trained']for r in records)==663552
    attempts=list(Z.glob('3*/calls/*/*/request.json'))
    assert 54<=len(attempts)<=58
    assert len(dev)==32 and len(set(dev.values()))==32 and set(dev.values()).isdisjoint(tr.values())
    old=read(OLD/'sealed.json');history=set(old['dev']+old['train']+old['history'])
    history.update(v['initial_state_hash']for v in read(OLD/'held/31101/BB.json')['episodes'])
    assert set(dev.values()).isdisjoint(history) and set(tr.values()).isdisjoint(history)
    table('train.csv',records);table('requests.csv',requests)
    costs=dict(attempts=len(attempts),completed=len(requests),discarded=sum(v['dropped'] for v in requests),dev_games=2304,dev_steps=devsteps,
      training_steps=663552,**{k:sum(v.get(k,0)for v in requests) for k in ['input_tokens','cached_input_tokens','output_tokens','reasoning_output_tokens']})
    save(Z/'sealed.json',dict(stages=stages,deployment=deploy,plans=plans,diag=ds,manifests=manifests,dev=sorted(set(dev.values())),
        train=sorted(set(tr.values())),history=sorted(history),costs=costs,tests=digest([panel(k)for k in range(IDFIRST,IDFIRST+TEST)])))
if __name__=='__main__':check('partial'in sys.argv)
