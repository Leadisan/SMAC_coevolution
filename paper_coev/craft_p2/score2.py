"""Locked, paired analysis. Training team and test layout are the two sampling units."""
from panels2 import *
from collections import Counter
import csv

def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def percent(x):return round(float(np.mean(x))*100,4)
def paired_ci(differences):
    # Independent bootstrap of rows and columns, same draws across contrasts.
    x=np.array(list(differences.values()),dtype=np.float64)
    k,m,n=x.shape
    g=np.random.default_rng(934011)
    z=[]
    for i in range(100):
        a=g.integers(m,size=(100,m))
        wt=np.eye(m)[a].mean(axis=1)
        b=g.integers(n,size=(100,n))
        hist=np.bincount((b+n*np.arange(100)[:,None]).ravel(),minlength=100*n).reshape(100,n)/n
        means=(x.reshape(k*m,n)@hist.T).reshape(k,m,100)
        z.append(np.einsum('im,kmi->ik',wt,means))
    return dict(zip(differences,np.round(100*np.percentile(np.concatenate(z),[2.5,97.5],axis=0).T,4).tolist()))
def effect(x,ci):
    net=x.sum(1)
    out=dict(delta=percent(x),ci=ci,positive=int((net>0).sum()),negative=int((net<0).sum()),ties=int((net==0).sum()))
    if np.isin(x,[-1,0,1]).all():
        out.update(saved=int((x==1).sum()),lost=int((x==-1).sum()),net=int(x.sum()))
    return out
def recover():
    lock=sha(OUT/'sealed.json')
    terms={}
    rows=[]
    count=0
    for s in SEEDS:
        d=OUT/'held'/str(s)
        r=load(d/'report.json')
        assert r['lock']==lock and r['seed']==s
        queries=schedule(s)
        assert r['traces'].keys()==queries.keys()
        bank={}
        row={'seed':s}
        for k,m in r['traces'].items():
            assert m['decision']==queries[k]
            path=d/m['file']
            if path not in bank:
                assert sha(path)==m['sha']
                with np.load(path)as z:
                    e=z['events']
                    a=z['actions']
                assert e.shape==(4096,12) and a.shape==(10,4096,3)
                assert np.array_equal(e[:,8]<=10,(a[:,:,0]==15).any(axis=0))
                assert np.all((e[:,8]>10)|(e[:,[0,6,7,10]].max(1)<e[:,8]))
                assert np.all((e[:,8]>10)|((e[:,5]<=10)&((e[:,3]<=10)|(e[:,4]<=10))))
                bank[path]=e
            assert int((bank[path][:,8]<=10).sum())==m['wins']
            terms.setdefault(k,[]).append(bank[path])
            row[k]=m['wins']
        count+=len(bank)*4096
        row['net']=row['full4']-row['open4']
        rows.append(row)
    write_csv(OUT/'teams.csv',rows)
    return {k:np.stack(z) for k,z in terms.items()},count
def decisions():
    rows=[]
    summary={}
    for step in [2,3,4]:
        c=Counter()
        for s in SEEDS:
            def get(arm,i):return load(root(s)/(compose(s,arm,i)+'.json'))
            def actions(spec):
                return sorted((t['skill'],t['where'],t['goal'],t['due'],t['extra'],t['weight'])for t in spec['demands'])
            a=get('full',step)
            b=get('open',step)
            fp,op=a['spec'],b['spec']
            prev=get('full',step-1)
            focus=SK[np.argmax(prev['card']['single_gap'])]
            switches=sum(u!=v for u,v in zip(fp['routes'],op['routes']))
            flip=sum((u[0] in 'lr')!=(v[0] in 'lr') for u,v in zip(fp['routes'],op['routes']))
            c['routes_changed']+=int(switches>0)
            c['n_cells_changed']+=switches
            c['changed_local_assignment']+=flip
            c['demand_changed']+=actions(fp)!=actions(op)
            def effective(q):
                return sorted((h,scope,goal,due,amp,100 if scope=='all' else weight)
                              for h,scope,goal,due,amp,weight in actions(q) if amp or (scope!='all' and weight!=100))
            c['effective_demand_changed']+=effective(fp)!=effective(op)
            c['training_changed']+=(effective(fp)!=effective(op) or fp['blend']!=op['blend'] or (fp['blend']>0 and switches>0))
            c['strength_or_due_only']+=int(effective(fp)!=effective(op) and {d[:3] for d in actions(fp)}=={d[:3] for d in actions(op)})
            c['acquire_goals']+=sum(t['goal']=='acquire' for t in fp['demands'])
            c['handoff_goals']+=sum(t['goal']=='handoff' for t in fp['demands'])
            c['skills_changed']+=set(d['skill'] for d in fp['demands'])!=set(d['skill'] for d in op['demands'])
            c['role_or_goal_or_scope_changed']+={d[:3] for d in actions(fp)}!={d[:3] for d in actions(op)}
            c['router_diff_previous']+=sum(u!=v for u,v in zip(a['best'],prev['best']))
            c['includes_naive_priority']+=focus in [z['skill']for z in fp['demands']]
            c['off_grid_cutoffs']+=sum(z not in BASE for z in fp['routes'])
            c['demands']+=len(fp['demands'])
            for i,d in enumerate(fp['demands']):
                c['actual_practice']+=int(any(bat['hits'][i]['steps']>0 for bat in a['ledger']))
                c['reward_opportunity']+=int(any(bat['hits'][i]['events']>0 for bat in a['ledger']))
            rows.append(dict(seed=s,step=step,greedy_gap=focus,local_changed=flip,routes_changed=switches,
                      open_routes=' '.join(op['routes']),full_routes=' '.join(fp['routes']),open_weight=op['blend'],full_weight=fp['blend'],
                      open_demands=json.dumps(actions(op)),full_demands=json.dumps(actions(fp)),hypothesis=fp['hypothesis'],prediction=fp['prediction']))
        summary[str(step)]=dict(c)
    write_csv(OUT/'decisions.csv',rows)
    return summary
def results():
    e,count=recover()
    y={k:(v[:,:,8]<=10).astype(np.int8) for k,v in e.items()}
    assert np.array_equal(y['full1'],y['open1']) and np.array_equal(y['full4_with_full4'],y['full4'])
    contrasts={}
    def cmp(a,b):contrasts[a+'-'+b]=y[a]-y[b]
    for i in range(2,5):
        j=str(i)
        for k in ['open','ppo','stats','router']:
            cmp('full'+j,k+j)
        cmp('proposal_full'+j,'proposal_open'+j)
        cmp('proposal_full'+j,'full'+str(i-1))
    for k in ['late4','need4','route4','full4_baseplan','full4_previous','full4_with_open1']:
        cmp('full4',k)
    for k in ['route4','need4','late4']:
        cmp(k,'open4')
    for k in ['full4','open4','ppo4','router4','stats4']:
        cmp(k,k+'_global')
        cmp(k,k+'_remote')
    for a,b in [('full4_own','open4_own'),('full4_own','full4_openplan'),('full4_own','full4'),
            ('open1_with_full4','open1_with_open1'),('open1_l10','open1_s10'),('full4_l10','full4_s10'),
            ('base_newplan','base'),('full4','base_newplan'),('full4','open1_with_open1')]:
        cmp(a,b)
    contrasts['mean234']=np.mean([contrasts['full%d-open%d'%(i,i)]for i in [2,3,4]],axis=0)
    contrasts['proposal_mean']=np.mean([contrasts['proposal_full%d-proposal_open%d'%(i,i)]for i in [2,3,4]],axis=0)
    contrasts['training_interaction']=y['full4']-y['route4']-y['need4']+y['open4']
    contrasts['skill_interaction']=contrasts['full4-full4_with_open1']-contrasts['open1_with_full4-open1_with_open1']
    contrasts['route_interaction']=contrasts['full4-full4_baseplan']-contrasts['base_newplan-base']
    contrasts['self_vs_remote_change']=contrasts['full4_l10-full4_s10']-contrasts['open1_l10-open1_s10']
    for k,idx in [('resources',6),('ready',10)]:
        def reached(name):
            z=e[name]
            return ((z[:,:,idx]<=9)&(z[:,:,7]<=9)).astype(np.int8)
        contrasts[k+'_extra']=reached('full4')-reached('base_newplan')
        contrasts[k+'_vs_open']=reached('full4')-reached('open4')
    ci=paired_ci(contrasts)
    eff={k:effect(v,ci[k]) for k,v in contrasts.items()}
    panels={k:dict(wins=int(y[k].sum()),rate=percent(y[k]),wood_stone=int(((z[:,:,6]<=9)&(z[:,:,7]<=9)).sum()),
              ready=int((z[:,:,10]<=9).sum()),local_hit=int((z[:,:,3]<=10).sum()),wood_given=int((z[:,:,4]<=10).sum()),
              active_local=int((z[:,:,9]<=10).sum()))for k,z in e.items()}
    oracle={}
    for k in ['base','full4','ppo4']:
        any_remote=np.max([y[k+'_'+p] for p in BASE[:4]],axis=0)
        any_self=np.max([y[k+'_'+p] for p in BASE[4:]],axis=0)
        best=np.maximum(any_self,any_remote)
        assert (y[k]<=best).all()
        oracle[k]=dict(any=percent(best),remote_only=percent(any_remote>any_self),self_only=percent(any_self>any_remote),
                     missed=percent(best-y[k]),neither=percent(best==0))
    ctx=contexts(np.load(OUT/'test.npy'))
    main=['base','open1']+[a+str(i) for i in [2,3,4]for a in ['open','full','ppo','stats','router']]+['late4','need4','route4','full4_own','open4_own']
    with (OUT/'paired.csv').open('w',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['seed','layout','cell']+main)
        for i,s in enumerate(SEEDS):
            w.writerows(zip([s]*4096,range(4096),ctx,*[y[k][i] for k in main]))
    cells=[]
    for c in range(8):
        out=dict(cell=c,n=16*int((ctx==c).sum()))
        out.update({k:percent(y[k][:,ctx==c]) for k in main+['full4_remote','full4_l10','full4_s10']})
        for j,k in enumerate(['open1','full2','full3','full4'],1):
            for label in ['s10','l10']:
                out[f'round{j}_{label}']=percent(y[k+'_'+label][:,ctx==c])
            out[f'round{j}_local_delta']=percent((y[k+'_l10']-y[k+'_s10'])[:,ctx==c])
        cells.append(out)
    write_csv(OUT/'cells.csv',cells)
    data=dict(panels=panels,contrasts=eff,oracle=oracle,decisions=decisions(),unique_test_games=count,lock=sha(OUT/'sealed.json'))
    save_json(OUT/'scores.json',data)
    for k in ['open4','full4','ppo4','stats4','router4','late4','need4','route4']:print(k,panels[k]['rate'])
    print('primary',eff['full4-open4'])
if __name__=='__main__':results()
