"""Read-only replay of contracts before committing the held-out evaluation."""
import sys,csv
import contract as ct
from contract import W,V,read,sha,np,SEEDS9
from plan import build,prompt,schema,digest,MODEL
from checks import check_record
from legal import legal_at
import common4 as c
from smac import core as sm

def table(path,rows):
    with path.open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ledger(domain,s,a,r,k,x,d):
    rows=x['ledger']
    if domain=='smac':
        assert x['rng']==s*100+r and len(rows)==12 and x['actor_change']>0
        assert all(z['steps']==512 and len(z['updates'])==4 and np.isfinite(z['updates']).all() and z['updates'][0][2]<.002 for z in rows)
        assert len(x['preflight'])==len(x['bank'])
        return 6144
    assert len(rows)==3 and len(x['preflight'])==len(x['bank'])
    for j,z in enumerate(rows,32+(r-1)*3):
        assert z['steps']==1024*18 and len(z['loss'])==5 and min(z['actor_delta'])>0
        assert z['batch']==j and z['rng']==s*1000+j*20 and z['panel']==digest(c.array(s,j).tolist())
    with np.load(d/(k+'.npz'))as new,np.load(d/(x['parent']+'.npz'))as old:
        assert int(new['arr_6'])==int(old['arr_6'])+15
        change=new['arr_5'].copy()
        change[:,:,:old['arr_5'].shape[-1]]-=old['arr_5']
        n=sum(len(t['features'])for t in x['bank'])
        assert np.allclose(np.linalg.norm(change,axis=(0,1))[:n],x['weight_update'])and not new['arr_5'][:,:,n:].any()
    return 55296

def verify(domain,partial=False):
    base=W/domain;star=domain=='smac'
    for stage in ['base','planner',domain]+([] if partial else ['analysis']):
        for line in (W/(stage+'.sha256')).read_text().splitlines():
            h,f=line.split(maxsplit=1);assert sha(f)==h,f
    stages={};logs=[];programs=[];starts={};dev={};deploy={}
    if star:
        tests={'id':[sm.panel(j) for j in range(sm.IDFIRST,sm.IDFIRST+80)],'ood':[sm.panel(j) for j in range(sm.SHIFT,sm.SHIFT+40)]}
        panels={k:digest(v) for k,v in tests.items()}
    else:
        tests={tag:np.load(base/name)for tag,name in [('id','test.npy'),('ood','ood.npy')]}
        panels={tag:sha(base/name)for tag,name in [('id','test.npy'),('ood','ood.npy')]}
        held=np.load(base/'eval_ids.npy')
        assert len(np.unique(held))==3072 and not len(np.intersect1d(held,np.load(base/'train_ids.npy')))
        assert np.array_equal(tests['id'],c.layouts(held[1024:],1117))
        assert np.array_equal(tests['ood'],c.equip(tests['id'],np.random.default_rng(322888).permutation(np.tile([1,2,3,4],512))))
        devset=np.load(base/'dev.npy')
        assert np.array_equal(devset,c.layouts(held[:1024],1116))
    for s in SEEDS9[domain]:
        d=base/str(s)
        for a,r in ct.CALLS:
            k=ct.node(a,r);p=d/'plans'/(k+'.json')
            if partial and not p.exists():continue
            dr=d/'calls'/k;acc=read(dr/'accepted.json');q=dr/acc['attempt']
            data=build(domain,s,a,r)
            assert digest(data)==acc['payload'] and data['latest_measured_round']==(0 if a=='open'else r-1)
            assert (q/'prompt.txt').read_text()==prompt(domain,data) and schema==read(q/'schema.json')
            m=read(q/'result.json');ans=read(q/'response.json')
            assert digest(ans)==m['response_sha256'] and m==acc['receipt'] and m['model_requested']==MODEL and m['effort']=='high'
            assert m['status']=='complete' and m['provider']=='codex' and m['returncode']==0 and m['model_reported'] in (MODEL,None)
            assert m['events_sha256']==sha(q/'events.jsonl') and m['prompt_sha256']==sha(q/'prompt.txt')
            assert (d/(ct.key(a,r-1)+'.json')).stat().st_mtime<=m['started_unix']
            assert sum(read(f)['status']=='complete' for f in dr.glob('try_*/result.json'))==1
            plan,drops=ct.accept(domain,data,ans)
            assert plan==read(p) and drops==acc['dropped']
            logs.append(dict(team=s,node=k,drops=drops,**m))
        for a,r,k in [('base',0,'base')]+list(ct.tasks()):
            f=d/(k+'.json')
            if partial and not f.exists():continue
            x=read(f)
            stages[f'{s}/{k}']=sha(f)
            model='ck' if star else 'model'
            weight=sm.ck(s) if star and not r else d/(k+('.pt'if star else '.npz'))
            assert x[model]==sha(weight),weight
            if star:
                for eps in [x['dev'],x.get('probe_dev',[])]:
                    for j,e in enumerate(eps):
                        assert e['seed']==sm.DEVFIRST+j and dev.setdefault(e['seed'],e['initial_state_hash'])==e['initial_state_hash']
                if r:
                    for j,e in enumerate(x['training_resets'],sm.trainseed(s,r)):
                        assert e['seed']==j and starts.setdefault(j,e['initial_state_hash'])==e['initial_state_hash']
            elif r<3:
                cc=[]
                for mode in (['dev','alt'] if r else ['dev']):
                    pf=d/(k+'_'+mode+'.npz');assert sha(pf)==x[mode+'sha']
                    states,act=check_record(pf,1024,devset)
                    assert np.take_along_axis(legal_at(states[:-1]),act[...,None],-1).all()
                    cc.append(states)
                assert int(cc[0][-1,:,22].sum())==x['dev']['wins']
            if not r:
                if star:assert len(x['dev'])==32
                else:
                    warm=read(d/'common/training.json')
                    assert len(warm['ledger'])==32 and x['source']==warm['hashes']
                    for j,b in enumerate(warm['ledger']):
                        assert b['steps']==18432 and b['panel']==digest(c.array(s,j).tolist())
                    for j in (18,32):assert sha(d/f'common/weights{j}.npz')==x['source'][str(j)]
                    with np.load(d/'common/weights18.npz')as e,np.load(d/'common/weights32.npz')as l,np.load(d/'base.npz')as w:
                        for u,y in zip(w.files[:6],e.files):
                            assert np.array_equal(w[u][:2],e[y][:2])and np.array_equal(w[u][2],(e if s%2 else l)[y][2])
                        assert all(not w[n].any()for n in w.files[6:])
                continue
            par=ct.key(a,r-1);old=read(d/(par+'.json'))
            assert x['parent']==par and old[model]==x['parent_model' if star else 'origin']
            assert ct.policy(d,a,r,old)==(x['bank'],x['tactics'])
            if ct.needs(a,r):assert (d/'plans'/(ct.node(a,r)+'.json')).stat().st_mtime<=weight.stat().st_mtime
            steps=ledger(domain,s,a,r,k,x,d)
            diag=0;wins=den=0;probe={}
            if r<3:
                probe=x['probe'];assert probe['disabled']==ct.target(x['bank'],x['skill_profiles'])
                if star:
                    diag=8192//2
                    assert all(sum(len(j['trace']) for j in eps)==2048 for eps in [x['dev'],x['probe_dev']])
                    wins=sum(e.get('win',0)for e in x['dev']);den=sum('win'in e for e in x['dev'])
                    for far,key in enumerate(['near','far']):
                        dif=[z['win']-y['win'] for z,y in zip(x['dev'],x['probe_dev'])if z['far']==far and 'win'in z and 'win'in y]
                        assert probe[key]==dict(n=len(dif),saved=dif.count(1),lost=dif.count(-1))
                else:
                    diag=2*1024*18;den=1024;wins=x['dev']['wins']
                    diff=cc[0][-1,:,22]-cc[1][-1,:,22]
                    for mask,key in [(cc[0][0,:,11]<=4,'near'),(cc[0][0,:,11]>4,'far')]:
                        assert probe[key]==dict(n=int(mask.sum()),saved=int((diff[mask]>0).sum()),lost=int((diff[mask]<0).sum()))
            else:assert not x['dev'] and not x['probe']
            lib=x['bank'];i=len(old['bank']);j=sum(len(v['features'])for v in old['bank'])
            assert len(x['usage'])==len(lib) and len(lib)-i<=3
            changed=exposed=0
            for idx,h in enumerate(lib[i:],i):
                z=j+len(h['features'])
                changed+=int(any(w>0 for w in x['weight_update'][j:z]));j=z
                exposed+=int(x['usage'][idx][1]>0)
            assert j==len(x['weight_update'])
            programs.append(dict(seed=s,k=k,round=r,steps=steps,diagnostic=diag,wins=wins,complete=den,
                 bank=len(lib),added=len(lib)-i,updated=changed,exposed=exposed,features=j,
                 revised=len(x['tactics']['revise_gate']),route=len(x['tactics']['route']),priority=len(x['tactics']['priority']),
                 probe=probe.get('disabled'),near_saved=probe.get('near',{}).get('saved'),near_lost=probe.get('near',{}).get('lost'),
                 far_saved=probe.get('far',{}).get('saved'),far_lost=probe.get('far',{}).get('lost')))
        if not partial:
            for tag in ['id','ood']:
                for name,k in ct.config(tag).items():
                    lib,tac=ct.variant(d,k,name)
                    deploy[f'{s}/{tag}/{name}']=digest([lib,tac,k])
    print(domain,'stages',len(stages),'requests',len(logs),'train starts',len(starts),flush=True)
    if partial:return
    assert len(stages)==15*len(SEEDS9[domain]) and len(logs)==7*len(SEEDS9[domain])
    if star:assert set(dev.values()).isdisjoint(starts.values())
    for job in ['plan','train']:assert (base/'logs'/(job+'.exit')).read_text().strip()=='0'
    for i in range(9 if star else 4):assert (base/'logs'/f'train.{i}').read_text().splitlines()[-1].startswith('complete')
    ct.save(base/'requests.json',logs)
    table(base/'programs.csv',programs)
    attempts=list(base.glob('3*/calls/*/try_*'))
    costs=dict(attempts=len(attempts),completed=len(logs),discarded=sum(len(x['drops'])for x in logs),models=sorted({str(x['model_reported'])for x in logs}),
        **{k:sum(v['usage'].get(k,0)for v in logs)for k in ['input_tokens','output_tokens','reasoning_output_tokens','cached_input_tokens']})
    ct.save(base/'costs.json',costs)
    rec=dict(stages=stages,analysis=sha(W/'analysis.sha256'),requests=sha(base/'requests.json'),panels=panels,deploy=deploy,
        dev=sorted(set(dev.values())),train=sorted(set(starts.values())),manifest={k:sha(W/(k+'.sha256'))for k in ['base','planner',domain]})
    if (base/'sealed.json').exists():assert rec==read(base/'sealed.json')
    else:ct.save(base/'sealed.json',rec)
if __name__=='__main__':verify(sys.argv[1],'partial'in sys.argv)
