"""Separate paired failure decomposition and post-hoc interventions. Never select models."""
from post4 import *
def main():
    out={}
    drops=[]
    pairs=[]
    for s in SEEDS:
        row=load(W/'additional'/str(s)/'result.json')
        assert row['seal']==sha(W/'sealed.json')
        pairs.append(row['summary'])
        drops.extend(dict(seed=s,**m)for m in row['skills'])
    write('interaction.csv',pairs)
    write('omissions.csv',drops)
    out['aggregate']={k:sum(r[k]for r in pairs)for k in pairs[0] if k!='seed'}
    out['posthoc_teams']=pairs
    for panel in ['id','ood']:
        for k in ['late4','open4']:
            hist=np.zeros((6,6),int)
            for s in SEEDS:
                a,b=[progress(get(s,panel,method)[0])[-1].sum(1)for method in ['full4',k]]
                np.add.at(hist,(a,b),1)
            out[panel+'_'+k]=hist.tolist()
    rows=list(csv.DictReader((W/'routes.csv').open(encoding='utf-8-sig')))
    rr=[]
    for panel in ['id','ood']:
        for m in ['full4','open4','late4','matched4','yoked4','ppo4','stats4']:
            rows2=[r for r in rows if r['panel']==panel and r['method']==m and r['group']=='F_too_late']
            n,x,w=[sum(int(r[k]) for r in rows2)for k in ['n','wins','W_gave']]
            rr.append(dict(panel=panel,method=m,total=n,wins=x,gave=w))
    out['tight']=rr
    examples={}
    for i in [101,502,557]:
        examples[i]={}
        for k in ['open2','full2','open3','full3','open4','late4','full4']:
            with np.load(root(24102)/(k+'_dev.npz'))as z:
                f=z['states'][:,i]
                a=z['actions'][:,i]
                stop=int(min(np.flatnonzero(f[:,22]>0),default=T))
                examples[i][k]=dict(forged=int(f[-1,22]),trace=[' '.join(ACT[v]for v in step)for step in a[:stop]])
    out['dev24102']=examples
    saved={}
    for name in ['full3','full4','late4','new_off','previous_gate']:
        f,a=get(24106,'id',name)
        saved[name]=(progress(f)[-1].sum(1),f,a)
    mask=(saved['full4'][0]==2)&(saved['late4'][0]==5)
    out['stalls24106']={k:[int(mask.sum()),int((v[0][mask]>=3).sum()),int((v[0][mask]==5).sum())]for k,v in saved.items()}
    out['stalls24106']['sample_id']=int(mask.argmax())
    out['stalls24106']['sample']={k:dict(miner_actions=[ACT[i]for i in v[2][:,mask.argmax(),2]],ore_offset=v[1][:,mask.argmax(),6:8].tolist(),win=int(v[0][mask.argmax()]==5))for k,v in saved.items()}
    save_json(W/'diagnosis.json',out)
    print('interaction',out['aggregate'])
    print('drop',len(drops),[r for r in drops if r['seed']==24106])
    print('one case',out['stalls24106']['sample_id'],out['stalls24106']['sample']['full4'])
if __name__=='__main__':main()
