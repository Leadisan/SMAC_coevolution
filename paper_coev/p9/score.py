"""Paired held-out statistics and independent bootstrap from integer differences."""
import contract as ct
from contract import W,SEEDS9,sha,read,np
from seal import digest,check_record,legal_at,table,sm
from smac.summary9 import details
from paper_coev.craft_p7.paired7 import summarize
import sys

def paired(wins,tag,domain):
    x=wins['11']
    primary={name:x-wins[a]for a,name in zip(['00','10','01','open','ppo'],['vs00','addD','addT','feedback','vsPPO'])}
    primary['interaction']=x+wins['00']-wins['10']-wins['01']
    extra={'T_only':wins['10']-wins['00'],'D_only':wins['01']-wins['00'],'open_vs_ppo':wins['open']-wins['ppo']}
    if tag=='id':
        for k in ['noT','noD','neither']:extra[k]=x-wins[k]
        extra['switch_interaction']=x+wins['neither']-wins['noD']-wins['noT']
    star=domain=='smac';m,n=x.shape
    split=3 if star else 2
    groups=[np.arange(i,m,split)for i in range(split)]
    if star:cols=[np.arange(i,n,4)for i in range(4)]
    elif tag=='ood':
        flags=np.load(W/domain/'ood.npy')[:,5,0]
        cols=[np.flatnonzero(flags==i) for i in range(1,5)]
    else:cols=[np.arange(n)]
    rng_seed=(311090 if star else 321090)+int(tag=='ood')
    opts=dict(columns=cols,seeds=groups,seed=rng_seed)
    out=summarize(primary,tag=='id',**opts)
    aux=summarize(extra,False,**opts)
    # Independently resample integer indexes for all six primary rows, preserving the exact draw stream.
    rng=np.random.default_rng(rng_seed)
    def draws(h):return np.hstack([rng.choice(i,(200,len(i)))for i in h])
    z=np.stack(list(primary.values())).astype('int8')
    rep=[]
    for _ in range(100):
        a,b=draws(groups),draws(cols)
        # Apply integer column multiplicities first to avoid expanding all episodes.
        col=np.zeros((200,n),np.int32)
        np.add.at(col,(np.arange(200)[:,None],b),1)
        v=(z.astype(float)@col.T)
        rep.append(v[:,a,np.arange(200)[:,None]].sum(2)/(m*n))
    ci=np.percentile(np.concatenate(rep,axis=1),[2.5,97.5,2.5/6,100-2.5/6],axis=1).T*100
    for i,k in enumerate(primary):
        r=out[k]
        assert abs(r['pp']-100*primary[k].sum()/(m*n))<1e-6 and np.allclose(ci[i,:2],r['ci95'],atol=.000001)
        if tag=='id':assert np.allclose(ci[i,2:],r['adjusted'],atol=.000001)
    totals={}
    for k,v in wins.items():
        t=dict(n=v.size,wins=int(v.sum()),pct=100*float(v.mean()),by_seed=v.sum(1).tolist(),block_wins=[int(v[idx].sum())for idx in groups])
        if star:
            t.update(strata=[int(v[:,ix].sum())for ix in cols],near=int(v[:,np.arange(n)%4<2].sum()),far=int(v[:,np.arange(n)%4>=2].sum()))
        elif tag=='ood':t.update(shift=[int(v[:,ix].sum())for ix in cols])
        totals[k]=t
    return dict(totals=totals,primary=out,secondary=aux)

def run(domain):
    base=W/domain;star=domain=='smac'
    seal=read(base/'sealed.json');stamp=sha(base/'sealed.json')
    assert seal['analysis']==sha(W/'analysis.sha256') and seal['requests']==sha(base/'requests.json')
    assert (base/'logs/blind.exit').read_text().strip()=='0'
    result={};rowlist=[];numbers=[];summaries=[];packed={};seen=set(seal['train']+seal['dev'])
    manifest={}
    for tag in ['id','ood']:
        wins={};ref=None
        if not star:
            file=base/('test.npy'if tag=='id'else 'ood.npy')
            assert seal['panels'][tag]==sha(file)
            layouts=np.load(file)
        for name,k in ct.config(tag).items():
            episodes=[]
            for s in SEEDS9[domain]:
                d=base/str(s);p=base/'held'/str(s)/tag/(name+'.json')
                report=read(p);manifest[str(p.relative_to(base))]=sha(p)
                assert sha(d/(k+'.json'))==seal['stages'][f'{s}/{k}']
                lib,tac=ct.variant(d,k,name)
                assert report['cfg']==digest([lib,tac,k])==seal['deploy'][f'{s}/{tag}/{name}']
                assert (report['tag'],report['seed'],report['k'],report['stamp'],report['name'])==(tag,s,k,stamp,name)
                if star:
                    first,n=(sm.IDFIRST,80)if tag=='id'else(sm.SHIFT,40)
                    es=report['episodes']
                    assert len(es)==n
                    initial=[v['initial_state_hash']for v in es]
                    if ref is None:
                        assert len(set(initial))==n and seen.isdisjoint(initial)
                        ref=initial;seen.update(initial)
                    assert ref==initial
                    episodes.append([int(e['win'])for e in es])
                    for i,e in enumerate(es):
                        assert e['seed']==first+i and e['far']==(i%4>=2)and e['vanguard']==('stalker' if i%2==0 else 'zealot') and e['shift']==(tag=='ood')
                        z=details(e)
                        assert z['win'] in (0,1) and 0<z['ticks']<=200
                        rowlist.append(dict(tag=tag,arm=name,seed=s,model=sm.ck(s).parts[-4],layout=first+i,initial=initial[i],far=int(e['far']),role=e['vanguard'],**z))
                else:
                    file=p.with_suffix('.npz')
                    assert sha(file)==report['sha']
                    f,a=check_record(file,len(layouts),layouts)
                    assert np.take_along_axis(legal_at(f[:-1]),a[...,None],-1).all()
                    won=f[-1,:,22];episodes.append(won)
                    rowlist.append(dict(tag=tag,arm=name,seed=s,miner=18 if s%2 else 32,win=int(won.sum()),games=len(won),
                         ticks=len(won)*18,mine=int((f[:,:,20]>0).any(0).sum()),delivered=int((f[:,:,18]>0).any(0).sum()),
                         double=int((f[:,:,56]>1).any(0).sum()),warrior_donate=int((a[:,:,0]==10).any(0).sum()),forager_donate=int((a[:,:,1]==10).any(0).sum())))
            v=np.array(episodes,dtype='int16');assert np.isin(v,[0,1]).all()
            wins[name]=v;packed[tag+'_'+name]=v
        q=result[tag]=paired(wins,tag,domain)
        for k,t in q['totals'].items():
            summaries.append(dict(panel=tag,arm=k,n=t['n'],wins=t['wins'],pct=round(t['pct'],6),steps=sum(r['ticks']for r in rowlist if r['tag']==tag and r['arm']==k)))
        for mode in ['primary','secondary']:
            for k,r in q[mode].items():
                lo,hi=r['adjusted']if tag=='id'and mode=='primary' else ('','')
                numbers.append(dict(panel=tag,family=mode,contrast=k,pp=r['pp'],ci_low=r['ci95'][0],ci_high=r['ci95'][1],bonf_low=lo,bonf_high=hi,
                         saved=r.get('saved',''),lost=r.get('lost',''),positive=r['positive'],negative=r['negative']))
    assert len(rowlist)==(17280 if star else 180)
    table(base/('episodes.csv' if star else 'events.csv'),rowlist);table(base/'summary.csv',summaries);table(base/'contrasts.csv',numbers)
    np.savez_compressed(base/'paired.npz',**packed)
    ct.save(base/'outcomes.json',result)
    ct.save(base/'held_manifest.json',manifest)
    print('complete',domain,len(rowlist),len(manifest),flush=True)
if __name__=='__main__':run(sys.argv[1])
