"""Primary endpoints and prespecified replication. Only consumes locked blind episodes."""
from records import *
from choices import *
from evidence4 import progress
import multiprocessing,csv
def write(name,rows):
    with (W/name).open('w',encoding='utf-8-sig')as f:
        table=csv.DictWriter(f,list(rows[0]))
        table.writeheader()
        table.writerows(rows)
def pc(x):return round(float(np.mean(x))*100,5)
def team(s):
    stamp=sha(W/'sealed.json')
    panels=schedule(s)
    outcomes={}
    rows=[]
    for name,listing in panels.items():
        d=W/'held'/str(s)/name
        q=load(d/'index.json')
        assert q['stamp']==stamp and q['seed']==s and set(q['traces'])==set(listing)
        seen={}
        results={}
        for k,v in q['traces'].items():
            if name!='extra':assert v['decision']==listing[k]
            file=d/v['file']
            if file not in seen:
                assert sha(file)==v['sha']
                tag='confirm' if name=='extra' and not listing[k] else ('test'if name in ['extra','id']else name)
                layout=np.load(W/(tag+'.npy'))
                f,a=check_record(file,len(layout),layout)
                stage=progress(f)
                assert (np.diff(stage,axis=0)>=0).all() and (stage[1:,:,1:]<=stage[:-1,:,:-1]).all()
                won=f[-1,:,22]
                assert int(won.sum())==v['wins']
                old=stage[-1]
                counts=dict(wood_to_miner=int(old[:,0].sum()),pick=int(old[:,1].sum()),mined=int(old[:,2].sum()),
                    delivery=int(old[:,3].sum()),forged=int(old[:,4].sum()),early_mine=int(stage[12,:,2].sum()),
                    early_supply=int(stage[5,:,0].sum()),double_supply=int((f[:,:,56]>1).any(0).sum()),
                    delivered_loss=int((old[:,3]-won).sum()),harvest_w=int(f[-1,:,21].sum()),
                    w_to_m=int((a[:,:,0]==10).any(0).sum()),f_to_m=int((a[:,:,1]==10).any(0).sum()),
                    f_to_w=int((a[:,:,1]==8).any(0).sum()),near_with_materials=int((f[:-1,:,16]&f[:-1,:,17]&f[:-1,:,18]).any(0).sum()))
                seen[file]=(won.copy(),old.sum(1).astype(np.int16),counts)
            wins,mined,counts=seen[file]
            rows.append(dict(seed=parent(s),team=s,miner=18 if s in PAIRS else 32,panel=name,variant=k,n=len(wins),**counts))
            results[k]=wins
            results["stage_"+k]=mined
        outcomes[name]=results
    return outcomes,rows
def resample(groups,size,rng):
    draws=np.concatenate([rng.choice(g,(size,len(g)))for g in groups],axis=1)
    n=draws.shape[1]
    return np.bincount((draws+n*np.arange(size)[:,None]).ravel(),minlength=size*n).reshape(size,n)/n
def bootstrap(diffs,ood=False):
    x=np.array([v.mean(axis=1)if v.ndim==3 else v for v in diffs.values()],dtype=np.float64)
    q,m,n=x.shape
    assert m==16 and n==2048
    rng=np.random.default_rng(261199)
    cols=[np.arange(n)]
    if ood:
        flags=np.load(W/'ood.npy')[:,5,0]
        cols=[np.flatnonzero(flags==k)for k in [1,2,3,4]]
    v=[]
    for i in range(100):
        wt=resample([np.arange(m)],200,rng)
        counts=resample(cols,200,rng)
        row=(x.reshape(q*m,n)@counts.T).reshape(q,m,200)
        v.append(np.einsum('im,kmi->ik',wt,row))
    bounds=(np.percentile(np.concatenate(v),[2.5,97.5,2.5/3,100-2.5/3],axis=0).T*100).round(5)
    return dict(zip(diffs,bounds.tolist()))
def summarize(d,adjust=False,ood=False):
    b=bootstrap(d,ood)
    out={}
    for k,v in d.items():
        totals=v.reshape(16,-1).sum(1)
        z=dict(pp=pc(v),ci95=b[k][:2],positive=int((totals>0).sum()),negative=int((totals<0).sum()),n=int(v.size))
        if adjust:z['adjusted']=b[k][2:]
        if np.isin(v,[-1,0,1]).all():
            z.update(saved=int((v>0).sum()),lost=int((v<0).sum()))
        out[k]=z
    return out
def analyse():
    assert sha(W/'analysis.sha256')==load(W/'sealed.json')['analysis']
    with multiprocessing.Pool(10)as proc:results=proc.map(team,SEEDS)
    rows=[row for _,v in results for row in v]
    write('events.csv',rows)
    print('verified',len(rows),'evaluations incl aliases',flush=True)
    plays={s:result[0]for s,result in zip(SEEDS,results)}
    def stack(f):
        return np.stack([[f(i)for i in (s,s+100)]for s in PAIRS])
    def panel(k):return {v:stack(lambda s:plays[s][k][v])for v in plays[SEEDS[0]][k]}
    x=panel('id');ood=panel('ood')
    def contrasts(x):
        y={a:x[a+'3'].astype(float)for a in ARMS}
        f,g,h,j=[y[a]for a in FACTOR]
        return dict(early=.5*((h-f)+(j-g)),late=.5*((g-f)+(j-h)),interaction=j-h-g+f,
            early_only=h-f,late_only=g-f,one_early_late=h-g,
            vs_ppo=j-y['ppo'],vs_stat=j-y['stats'],vs_m11=j-y['m11'],vs_foreign=j-y['foreign'],
            vs_twin=j-y['twin'],same_stage_advantage=y['m11']-y['otherstage'],
            transferred_feedback=y['m11']-y['m00'],transferred_early=y['m11']-y['m01'],transferred_late=y['m11']-y['m10'],
            matched_vs_ppo=y['m11']-y['ppo'],matched_vs_stat=y['m11']-y['stats'],
            specificity=(j-f)-(y['m11']-y['m00']),own_pre=f-y['m00'])
    prim={a:x['f113']-x[a+'3']for a in ['f01','f00','f10']}
    alt=contrasts(x)
    for v in ['all_off','new_off','old_off','previous_gate','m_all_off']:
        alt['vs_'+v]=x['m113'if v=='m_all_off'else'f113']-x[v]
    alt['residual_interaction']=x['f113']-x['old_off']-x['new_off']+x['all_off']
    alt['ppo_without_residual']=x['all_off']-x['ppo3']
    alt['matched_without_residual']=x['m_all_off']-x['ppo3']
    alt['first']=x['f111']-x['m111']
    alt['second']=x['f112']-x['f002']
    alt['second_matched']=x['m112']-x['m002']
    alt['second_foreign']=x['f112']-x['foreign2']
    primary=summarize(prim,True)
    print(primary,flush=True)
    secondary=summarize(alt)
    oodres=summarize({**{a:ood['f113']-ood[a+'3']for a in ['f01','f00','f10']},**contrasts(ood)},ood=True)
    def stats(p):
        return {a:dict(wins=int(x0.sum()),n=int(x0.size),pct=pc(x0),early=pc(x0[:,0]),late=pc(x0[:,1]))for a,x0 in p.items() if not a.startswith('stage_')}
    flags=np.load(W/'ood.npy')[:,5,0]
    def shift(p,k,j):
        a=p[k];b=p[j];d1=p['stage_'+k];d2=p['stage_'+j]
        return dict(saved=[int(((a>b)&(d2==l)).sum())for l in range(5)],lost=[int(((a<b)&(d1==l)).sum())for l in range(5)],
             both_lose_progress=int(((a==0)&(b==0)&(d1>d2)).sum()),both_lose_regress=int(((a==0)&(b==0)&(d1<d2)).sum()))
    flip={f'{a}-{b}':shift(x,a,b)for a,b in [('f113',a+'3')for a in ARMS if a!='f11']+[('m113','m003'),('m113','ppo3'),('m113','otherstage3'),('f113','all_off')]}
    desc=[]
    for s in SEEDS:
        for a in PLAN:
            for r in (1,2,3):
                k=key(a,r)
                v=load(root(s)/(k+'.json'))
                old=load(root(s)/(key(a,r-1)+'.json'))['bank']
                p=v['plan']
                u=np.array(v['dev']['usage']).reshape(-1,5)
                desc.append(dict(team=s,variant=a,period=r,stage=k,added=len(p['invent']),revised=len(p['revise']),
                    changed_gate=sum(o['gate']!=z['gate']for o,z in zip(old,v['bank'])),
                    changed_reward=sum(o['reward']!=z['reward']for o,z in zip(old,v['bank'])),
                    effective_new=int((u[len(old):,1]>0).sum()),distinct=int((u[:,1]>0).sum()),
                    updated=int((np.array(v['skill_change'])>0).sum()),features=len(v['skill_change'])))
    write('programs.csv',desc)
    table=[]
    for s in SEEDS:
        for a in ARMS:
            play=plays[s]['id']
            table.append(dict(seed=parent(s),team=s,variant=a,base=int(play['base'].sum()),
                r1=int(play[a+'1'].sum()),r2=int(play[a+'2'].sum()),r3=int(play[a+'3'].sum()),ood=int(plays[s]['ood'][a+'3'].sum())))
    write('teams.csv',table)
    np.savez_compressed(W/'paired.npz',**x,**{'ood_'+k:v for k,v in ood.items()})
    agg=dict(id=stats(x),ood=stats(ood),primary=primary,secondary=secondary,ood_contrasts=oodres,
          by_flag={str(i):stats({k:v[:,:,flags==i] for k,v in ood.items()})for i in (1,2,3,4)},flips=flip)
    save_json(W/'outcomes.json',agg)
    print('complete',flush=True)
if __name__=='__main__':analyse()
