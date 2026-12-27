"""Paired locked analysis. Strata are fixed by design. Replicates resample both rows and columns."""
from routes4 import audit as audit_routes
from verify4 import check_record
from evidence4 import progress
from panels4 import *
import csv
def write(p,rows):
    with (W/p).open('w',encoding='utf-8-sig')as stream:
        w=csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def pc(x):return round(float(np.mean(x))*100,5)
def resample(groups,size,rng):
    draws=np.concatenate([rng.choice(g,(size,len(g))) for g in groups],axis=1)
    n=draws.shape[1]
    return np.bincount((draws+n*np.arange(size)[:,None]).ravel(),minlength=size*n).reshape(size,n)/n
def strata(vals):
    return [np.flatnonzero(vals==k)for k in sorted(set(vals))]
def bootstrap(diffs,panel):
    x=np.array(list(diffs.values()),dtype=np.float64)
    q,m,n=x.shape
    rng=np.random.default_rng(241199)
    rows=strata(np.array([profile(s) for s in SEEDS]))
    cols=[np.arange(n)] if panel=='id' else strata(np.load(W/'ood.npy')[:,5,0])
    v=[]
    for i in range(100):
        wt=resample(rows,200,rng)
        counts=resample(cols,200,rng)
        row=(x.reshape(q*m,n)@counts.T).reshape(q,m,200)
        v.append(np.einsum('im,kmi->ik',wt,row))
    bounds=(np.percentile(np.concatenate(v),[2.5,97.5,2.5/8,100-2.5/8],axis=0).T*100).round(5)
    return dict(zip(diffs,bounds.tolist()))
def summarize(x,ci,primary):
    totals=x.sum(1)
    r=dict(pp=pc(x),ci95=ci[:2],positive=int((totals>0).sum()),tied=int((totals==0).sum()),negative=int((totals<0).sum()),
        min_leave_one=round(float(100*(totals.sum()-totals.max())/((len(totals)-1)*x.shape[1])),5),max_leave_one=round(float(100*(totals.sum()-totals.min())/((len(totals)-1)*x.shape[1])),5))
    if primary:r['adjusted']=ci[2:]
    if np.isin(x,[-1,0,1]).all():
        r.update(saved=int((x==1).sum()),lost=int((x==-1).sum()),net=int(x.sum()))
    return r
def metrics(f,a):
    stages=progress(f)
    assert np.all(np.diff(stages,axis=0)>=0)
    assert np.all(np.diff(stages,axis=2)<=0)
    assert (stages[1:,:,1:]<=stages[:-1,:,:-1]).all()
    take=lambda x:int(x.sum())
    outcomes=f[-1,:,22].astype(bool)
    out=dict(zip('wood_to_miner pickaxe mined delivered forged'.split(),map(int,stages[-1].sum(0))))
    out['pick_by6']=take(stages[6,:,1])
    out['ore_by12']=take(stages[12,:,2])
    out['delivery_no_win']=take((stages[-1,:,3]>0)&~outcomes)
    out['forge_by15']=take(stages[15,:,4])
    for name,g in dict(w_to_m=(a[:,:,0]==10).any(0),f_to_m=(a[:,:,1]==10).any(0),f_to_w=(a[:,:,1]==8).any(0),
           duplicate=(f[:,:,56]>1).any(0),chop_w=f[-1,:,21]>0,chop_f=f[-1,:,49]>0,
           switch=(((a[:,:,0]==10)&(a[:,:,1]==8)).any(0)),reach_forge=f[:,:,16].any(0)).items():
        out[name]=take(g)
        out[name+'_win']=take(g&outcomes)
    return out
def get_team(s,panel,stamp,routes):
    p=W/'held'/str(s)/panel
    layout=equip(np.load(W/'test.npy'),profile(s))if panel=='id' else np.load(W/'ood.npy')
    r=load(p/'index.json')
    assert r['seed']==s and r['stamp']==stamp and r['panel']==panel
    expected=schedule(s)[panel]
    assert set(r['traces'])==set(expected)
    seen={}
    results={}
    measures={}
    for name,x in r['traces'].items():
        assert expected[name]==x['decision']
        fp=p/x['file']
        if fp not in seen:
            assert sha(fp)==x['sha']
            f,a=check_record(fp,len(layout),layout)
            seen[fp]=(f[-1,:,22].copy(),metrics(f,a))
            routes.extend(audit_routes(panel,s,layout,name,f,a))
        results[name],measures[name]=seen[fp]
        assert results[name].sum()==x['wins']
    return results,measures,len(seen)
def score():
    stamp=sha(W/'sealed.json')
    scored={};routes=[]
    teams=[]; traces=[]; paired=[]; profiles=[]
    for panel in ['id','ood']:
        raw=[]
        total=0
        for s in SEEDS:
            res,meas,count=get_team(s,panel,stamp,routes)
            total+=count
            raw.append(res)
            info=dict(panel=panel,seed=s,profile=profile(s))
            teams.append(dict(**info,**{k:int(x.sum())for k,x in res.items()}))
            traces.extend(dict(**info,method=k,**v)for k,v in meas.items())
            for arm in ARMS:
                if arm=='full':continue
                x=res['full4']
                y=res[arm+'4']
                paired.append(dict(**info,control=arm,saved=int((x>y).sum()),lost=int((x<y).sum()),
                   both=int((x&y).sum()),neither=int((1-(x|y)).sum()),net=int((x-y).sum())))
        z={k:np.stack([v[k]for v in raw])for k in raw[0]}
        diffs={k:z['full4']-z[k+'4'] for k in ARMS if k!='full'}
        if panel=='id':
            for arm in ARMS:
                if arm!='full':diffs['r234_'+arm]=np.mean([z['full'+str(t)]-z[arm+str(t)]for t in [2,3,4]],axis=0)
            for k in ['new_off','all_off','previous_gate']:diffs[k]=z['full4']-z[k]
        ci=bootstrap(diffs,panel)
        codes=np.array([profile(s)for s in SEEDS])
        for c in sorted(set(codes)):
            colcodes=np.load(W/'ood.npy')[:,5,0] if panel=='ood' else np.full(2048,c)
            for dst in sorted(set(colcodes)):
                subset={a:z[a+'4'][codes==c][:,colcodes==dst] for a in ARMS}
                profiles.append(dict(panel=panel,source=int(c),target=int(dst),n=subset['full'].size,**{a:pc(x)for a,x in subset.items()}))
        scored[panel]=dict(n=z['full4'].size,unique_rollouts=total*2048,
             wins={k:int(v.sum())for k,v in z.items()},rate={k:pc(v)for k,v in z.items()},
             contrasts={k:summarize(x,ci[k],k in ['open','late','ppo','stats'])for k,x in diffs.items()})
        print(panel,scored[panel]['rate'],flush=True)
    save_json(W/'scores.json',scored)
    write('teams.csv',teams)
    write('stages.csv',traces)
    write('paired.csv',paired)
    write('profiles.csv',profiles)
    write("routes.csv",routes)
if __name__=='__main__':score()
