"""Primary endpoints and prespecified replication. Only consumes locked blind episodes."""
from records import *
from choices import *
from evidence4 import progress
import units,multiprocessing,csv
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
    configs={f'{draw}_{name}':draw for draw,name,_ in units.schedule(s)}
    panels['extra']=configs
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
                seen[file]=(won.copy(),old[:,2].copy(),counts)
            wins,mined,counts=seen[file]
            rows.append(dict(seed=parent(s),team=s,miner=18 if s in PAIRS else 32,panel=name,variant=k,n=len(wins),**counts))
            results[k]=wins
            if k=='base':results['mined']=mined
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
    rng=np.random.default_rng(251199)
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
    bounds=(np.percentile(np.concatenate(v),[2.5,97.5,2.5/7,100-2.5/7],axis=0).T*100).round(5)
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
    main_rows=[];unit_rows=[];prediction_rows=[];switch_rows=[]
    extra={};single={}
    unames={}
    def pooled(data,ids):
        val=np.stack([[data[i][k].mean()for k in ids]for i in [0,1]])
        ind=val.argmax(1)
        return [ids[j0]for j0 in ind],ids[val.mean(0).argmax()]
    reverse=dict(dG='dX',dX='dG',dS='dY',dY='dS',dP='dP')
    def canon(i,v):return v if i==0 else reverse[v]
    for s in PAIRS:
        pred=load(root(s)/'plans/units.json')
        labels=list(pred['pool'])
        ppo=next(k for k in labels if not pred['pool'][k]['bank'])
        teams=[s,s+100]
        c=[];u=[]
        for i,t in enumerate(teams):
            z=plays[t]['extra']
            c.append({canon(i,k):plays[t]['confirm'][k] for k in DIAG})
            u.append({k:z['0_'+k]for k in labels})
            assert np.array_equal(u[i][ppo],c[i]['dP'])
        chosen,shared=pooled(c,DIAG)
        top,overall=pooled(u,labels)
        for i,t in enumerate(teams):
            row=plays[t]
            q=load(root(t)/'plans/rank.json')
            replicate={k:row['extra']['1_'+k]if k!='dP'else row['extra']['1_'+ppo] for k in DIAG}
            for k in DIAG:
                extra.setdefault(k,{})[t]=replicate[k]
                main_rows.append(dict(pair=s,team=t,package=k,common_label=canon(i,k),confirm=pc(row['confirm'][k]),test=pc(row['id'][k]),retrain=pc(replicate[k]),
                    GPT=q['gpt'].index(k)+1,statistics=q['stat'].index(k)+1))
            for k,op in [('rankGPT',q['gpt'][0]),('rankStat',q['stat'][0]),('per',canon(i,chosen[i])),('shared',canon(i,shared))]:
                x.setdefault(k,np.zeros_like(x['dP']))[PAIRS.index(s),i]=row['id'][op]
                extra.setdefault(k,{})[t]=replicate[op]
            test={k:row['extra']['1_'+k]for k in labels}
            uchoice={'GPT':pred['gpt'][str(t)],'statistics':pred['stat'][str(t)],'commonGPT':pred['shared'],'per':top[i],'shared':overall,'PPO':ppo}
            for k,v in uchoice.items():single.setdefault(k,{})[t]=test[v]
            for k in labels:
                info=pred['pool'][k]
                unit_rows.append(dict(pair=s,team=t,skill=k,names='|'.join(str(h)+':'+z for h,z in info['sources'])or'PPO',
                    confirm=pc(u[i][k]),retrain=pc(test[k]),selected_by=' '.join(h for h,v in uchoice.items() if v==k)))
            prediction_rows.append(dict(pair=s,team=t,rankGPT=canon(i,q['gpt'][0]),rankStat=canon(i,q['stat'][0]),best_confirm=chosen[i],
                shared_confirm=shared,gpt_single=uchoice['GPT'],stat_single=uchoice['statistics'],shared_gpt=pred['shared'],best_single=top[i],pooled_single=overall))
        delta=lambda i,k1,k2:pc(plays[teams[i]]['extra']['1_'+k1]-plays[teams[i]]['extra']['1_'+k2])
        rec=dict(pair=s,single_switch=top[0]!=top[1],single_e=delta(0,*top),single_l=delta(1,top[1],top[0]),
            GPT_switch=pred['gpt'][str(s)]!=pred['gpt'][str(s+100)],package_switch=chosen[0]!=chosen[1])
        for j0,t in enumerate(teams):
            for nm,panel0 in [('confirm',plays[t]['confirm']),('test',plays[t]['id']),('retrain',{k:extra[k][t] for k in DIAG})]:
                rec[nm+str(j0)]=pc(panel0['dG']-panel0['dX'])
                rec[nm+'_best'+str(j0)]=pc(panel0[canon(j0,chosen[j0])]-panel0[canon(j0,chosen[1-j0])])
        switch_rows.append(rec)
    write('bundles.csv',main_rows);write('single.csv',unit_rows);write('forecasts.csv',prediction_rows);write('switch.csv',switch_rows)
    y={k:stack(lambda s:v[s])for k,v in extra.items()}
    z={k:stack(lambda s:v[s])for k,v in single.items()}
    primary=dict(mining=x['mined'][:,1]-x['mined'][:,0],own_x=x['dG']-x['dX'],generation=x['dG']-x['dS'],
        selection=x['rankGPT']-x['rankStat'],pre=x['full3']-x['open3'],late=x['full3']-x['late3'],stats=x['full3']-x['stats3'])
    print('primary',[(k,pc(v))for k,v in primary.items()],flush=True)
    aux={k:x['full3']-x[k]for k in ['ppo3','matched3','cross3','new_off','previous_gate','all_off']}
    aux.update(early=x['dG'][:,0]-x['dX'][:,0],mature=x['dG'][:,1]-x['dX'][:,1],vs_ppo=x['dG']-x['dP'],
        rank_vs_own=x['rankGPT']-x['dG'],per_vs_shared=x['per']-x['shared'],base=x['base'][:,1]-x['base'][:,0],
        GPT_top_gap=x['per']-x['rankGPT'],stat_top_gap=x['per']-x['rankStat'])
    for k in ['open','late','stats','matched','cross','ppo']:
        aux['mean23_'+k]=sum(x['full'+str(i)]-x[k+str(i)]for i in [2,3])/2.
    aux.update(retrain_x=y['dG']-y['dX'],retrain_generation=y['dG']-y['dS'],retrain_selection=y['rankGPT']-y['rankStat'],
        retrain_per=y['per']-y['shared'],single_per=z['per']-z['shared'],single_select=z['GPT']-z['statistics'],
        single_common=z['GPT']-z['commonGPT'],single_gpt_vs_ppo=z['GPT']-z['PPO'])
    delta=z['commonGPT']-z['PPO']
    aux.update(same_skill_early=delta[:,0],same_skill_late=delta[:,1],same_skill_interaction=delta[:,1]-delta[:,0])
    oodd={k:ood['full3']-v for k,v in ood.items() if k!='full3'}
    def totals(ws):return {k:dict(wins=int(v.sum()),n=int(v.size),rate=pc(v),early=pc(v[:,0]),late=pc(v[:,1]))for k,v in ws.items()}
    out=dict(primary=summarize(primary,True),aux=summarize(aux),ood_diff=summarize(oodd,ood=True),id=totals(x),ood=totals(ood),rep=totals(y),single=totals(z))
    for k,v in out['primary'].items():print(k,v,flush=True)
    save_json(W/'scores.json',out)
    print('complete',flush=True)
if __name__=='__main__':analyse()
