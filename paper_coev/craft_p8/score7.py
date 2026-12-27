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
from paired7 import contrasts,summarize
def analyse():
    assert sha(W/'analysis.sha256')==load(W/'sealed.json')['analysis']
    with multiprocessing.Pool(8)as proc:results=proc.map(team,SEEDS)
    write('events.csv',[row for _,v in results for row in v])
    plays={s:result[0]for s,result in zip(SEEDS,results)}
    def panel(tag):
        return {v:np.stack([[plays[i][tag][v]for i in (s,s+100)]for s in PAIRS])for v in plays[SEEDS[0]][tag]}
    x=panel('id');ood=panel('ood')
    def final(p):return {(a[1:] if a in FACTOR else a):p[a+'3'] for a in ARMS}
    primary,other=contrasts(final(x))
    op,os=contrasts(final(ood))
    for k in ['withoutT','withoutD','withoutBoth','withoutAll','withoutRoute','withoutPriority','withoutLast','keepPreviousT']:
        other[k]=x['f113']-x[k]
    other['switch_interaction']=x['f113']-x['withoutT']-x['withoutD']+x['withoutBoth']
    other['preT2']=x['preT2']-x['f111']
    other['preT3']=x['preT3']-x['f112']
    other['feedback2']=x['f112']-x['open2']
    for a in ['f00','f10','f01']:other['R2vs'+a]=x['f112']-x[a+'2']
    flags=np.load(W/'ood.npy')[:,5,0]
    groups=[np.where(flags==i)[0]for i in range(1,5)]
    def totals(p):
        return {a:dict(wins=int(y.sum()),n=int(y.size),pct=pc(y),early=pc(y[:,0]),late=pc(y[:,1])) for a,y in p.items() if not a.startswith('stage_')}
    def flip(a,b):
        def hist(i,j):return np.bincount(x['stage_'+j][x[i]>x[j]],minlength=5).tolist()
        return dict(saved=hist(a,b),lost=hist(b,a))
    summary=dict(id=totals(x),ood=totals(ood),primary=summarize(primary,True),secondary=summarize(other),
        ood_contrasts=summarize({**op,**os},False,groups),flips={k:flip('f113',k) for k in ['f003','f013','f103','open3','early3','ppo3','stats3']},
        shifts={str(i+1):totals({a:y[:,:,ix]for a,y in ood.items()})for i,ix in enumerate(groups)})
    programs=[];teams=[]
    for s in SEEDS:
        for a in ARMS:
            data=plays[s]['id']
            teams.append(dict(team=s,seed=parent(s),arm=a,base=int(data['base'].sum()),**{'r'+str(t):int(data[a+str(t)].sum())for t in (1,2,3)},
                       ood=int(plays[s]['ood'][a+'3'].sum())))
            for r in (1,2,3):
                k=key(a,r)
                row=load(root(s)/(k+'.json'))
                old=load(root(s)/(key(a,r-1)+'.json'))
                n=len(old['bank']);u=np.array(row['dev']['usage']).reshape(-1,5)
                programs.append(dict(team=s,arm=a,period=r,stage=k,new=len(row['bank'])-n,all_skills=len(row['bank']),
                   distinguishable_new=int((u[n:,1]>0).sum()),distinguishable=int((u[:,1]>0).sum()),
                   columns=dim(row['bank']),updated=int((np.array(row['skill_change'])>0).sum()),
                   routes=len(row['tactics']['route']),priorities=len(row['tactics']['priority'])))
    write('teams.csv',teams);write('programs.csv',programs)
    np.savez_compressed(W/'paired.npz',**x,**{'ood_'+k:v for k,v in ood.items()})
    save_json(W/'outcomes.json',summary)
    print(summary['primary'],flush=True)
    print('complete',flush=True)
if __name__=='__main__':analyse()
