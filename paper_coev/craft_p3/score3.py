from verify3 import check_record
from panels3 import *
from collections import Counter
import csv
def write(p,rows):
    with (W/p).open('w',encoding='utf-8-sig')as stream:
        w=csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def pc(v):return round(float(np.mean(v))*100,5)
def bootstrap(diffs):
    # Same resamples for all paired contrasts; rows and columns are crossed.
    x=np.array(list(diffs.values()),dtype=np.float64)
    q,m,n=x.shape
    rng=np.random.default_rng(231131)
    v=[]
    for i in range(100):
        u=rng.integers(m,size=(100,m))
        wt=np.eye(m)[u].mean(1)
        cases=rng.integers(n,size=(100,n))
        counts=np.bincount((cases+n*np.arange(100)[:,None]).ravel(),minlength=100*n).reshape(100,n)/n
        row=(x.reshape(q*m,n)@counts.T).reshape(q,m,100)
        v.append(np.einsum('im,kmi->ik',wt,row))
    bounds=(np.percentile(np.concatenate(v),[2.5,97.5,2.5/3,100-2.5/3],axis=0).T*100).round(5)
    return dict(zip(diffs,bounds.tolist()))
def summarize(x,ci):
    totals=x.sum(1)
    r=dict(pp=pc(x),ci95=ci[:2],simultaneous=ci[2:],positive=int((totals>0).sum()),tied=int((totals==0).sum()),negative=int((totals<0).sum()))
    if np.isin(x,[-1,0,1]).all():
        r.update(saved=int((x==1).sum()),lost=int((x==-1).sum()),net=int(x.sum()))
    return r
def trace_stats(f,a):
    take=lambda v:int(v.sum())
    return dict(success=take(f[-1,:,22]),by8=take(f[8,:,22]),reached=take(f[:,:,16].max(0)),
        holding_by9=take((f[:10,:,17]&f[:10,:,18]).max(0)),local=take(f[-1,:,21]),
        remoteW=take((a[:,:,1]==8).any(0)),ore=take((a[:,:,2]==8).any(0)),
        overlap=take((((a[:,:,0]==7)&(a[:,:,1]==8))|((a[:,:,0]==6)&(a[:,:,2]==8))).any(0)),
        wasted_ready=take(((f[:10,:,16]&f[:10,:,17]&f[:10,:,18]).max(0)>0)&(f[-1,:,22]==0)))
def outcome(v):return v[0][-1,:,22]
def get_team(s,stamp):
    p=W/'held'/str(s)
    r=load(p/'index.json')
    assert r['seed']==s and r['stamp']==stamp
    expected=schedule(s)
    assert set(r['traces'])==set(expected)
    seen={}
    measures={}
    for name,x in r['traces'].items():
        assert expected[name]==x['decision']
        fp=p/x['file']
        if fp not in seen:
            assert sha(fp)==x['sha']
            seen[fp]=check_record(fp,4096)
        assert int(outcome(seen[fp]).sum())==x['wins']
        measures[name]=seen[fp]
    return measures,r['traces']['full4']['usage'],len(seen)*4096
def row_opts(s,m,usage):
    out=[]
    d=root(s)
    lib=load(d/'full4.json')['bank']
    i0=0
    for step in range(1,5):
        stage=load(d/(key('full',step)+'.json'))
        for v in stage['plan']['invent']:
            item=lib[len(out)]
            assert v['name']==item['name']
            width=len(v['features'])
            norm=np.linalg.norm(stage['skill_change'][i0:i0+width])
            i0+=width
            base=m['full4']
            omit=m['omit_'+str(len(out))]
            effect=outcome(base)-outcome(omit)
            u=usage[len(out)]
            out.append(dict(seed=s,round=step,name=item['name'],features=width,first_update=round(float(norm),6),purpose=item['purpose'],
                gate=item['gate'],reward=item['reward'],active=int(u[0]),differentiated=int(u[1]),predicate_hits=int(u[2]),
                actions_changed=int((base[1]!=omit[1]).any((0,2)).sum()),saved=int((effect>0).sum()),lost=int((effect<0).sum()),
                net=int(effect.sum()),pp=pc(effect)))
    assert i0==dim(lib)
    return out
def results():
    stamp=sha(W/'sealed.json')
    y={}
    counts={}
    teams=[]
    options=[]
    cases=[]
    n=0
    for s in SEEDS:
        m,usage,num=get_team(s,stamp)
        n+=num
        row=dict(seed=s)
        options+=row_opts(s,m,usage)
        for k,(f,a) in m.items():
            if k.startswith('omit_'):continue
            y.setdefault(k,[]).append(f[-1,:,22].copy())
            stats=trace_stats(f,a)
            counts.setdefault(k,Counter()).update(stats)
            row[k]=stats['success']
        row.update(net=row['full4']-row['open4'])
        teams.append(row)
    y={k:np.stack(v) for k,v in y.items()}
    assert np.array_equal(y['full1'],y['open1'])
    assert np.array_equal(y['full1'],y['previous_gate1'])
    write('teams.csv',teams)
    if options:write('skills.csv',options)
    labels=['base']+[a+str(i)for a in ARMS for i in range(1,5)]+[a+'_b32'for a in ARMS]+['full_off','open_off','block_new4']+[a+'4' for a in AUX]
    ctx=contexts(np.load(W/'test.npy'))
    with (W/'paired.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.writer(f)
        w.writerow(['team','layout','cell']+labels)
        for i,s in enumerate(SEEDS):w.writerows(zip([s]*4096,range(4096),ctx,*[y[k][i]for k in labels]))
    for i in range(8):
        cases.append(dict(cell=i,n=int((ctx==i).sum())*len(SEEDS),**{k:pc(y[k][:,ctx==i]) for k in labels}))
    write('cells.csv',cases)
    diff={}
    def sub(a,b):diff[a+'-'+b]=y[a]-y[b]
    for arm in ARMS:
        if arm!='full':
            sub('full4',arm+'4')
            sub('full_b32',arm+'_b32')
            for i in [2,3]:sub('full'+str(i),arm+str(i))
            diff['mean234_'+arm]=np.mean([y['full'+str(i)]-y[arm+str(i)] for i in [2,3,4]],axis=0)
        if arm!='ppo':sub(arm+'4',arm+'_off')
    for i in range(1,5):
        sub('full'+str(i),'block_new'+str(i))
        sub('full'+str(i),'previous_gate'+str(i))
    for arm in AUX:
        sub('full4',arm+'4')
        sub(arm+'4','ppo4')
    diff['program_reward_interaction']=y['full4']-y['features4']-y['pay4']+y['ppo4']
    sub('full_off','open_off')
    sub('full_off','ppo4')
    sub('open4','ppo4')
    sub('full4','base')
    diff['extra_direct']=(y['full4']-y['full_off'])-(y['open4']-y['open_off'])
    bounds=bootstrap(diff)
    contrasts={k:summarize(v,bounds[k])for k,v in diff.items()}
    rates={k:pc(v) for k,v in y.items()}
    main=[contrasts['full4-'+a+'4'] for a in ['open','ppo','stats']]
    out=dict(contrasts=contrasts,rates=rates,counts=counts,all_superior=all(x['simultaneous'][0]>0 for x in main),unique_games=n,stamp=stamp)
    save_json(W/'scores.json',out)
    print('main',main,'superior',out['all_superior'],flush=True)
    print('wins',{k+'4':rates[k+'4']for k in ARMS},flush=True)
if __name__=='__main__':results()
