from audit import *
from paper_coev.craft_p7.paired7 import contrasts,summarize,pc
import csv
def write(n,rows):
    with (Z/n).open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def run():
    seal=read(Z/'sealed.json');stamp=sha(Z/'sealed.json')
    assert seal['analysis']==sha(Z/'analysis.sha256') and seal['deploy']==digest(config())
    assert (Z/'logs/blind.exit').read_text().strip()=='0'
    rows=[];programs=[];result={}
    seen=set(seal['dev']+seal['training_hashes'])
    blocks=[np.asarray([i for i,s in enumerate(SEEDS)if ck(s)==p])for p in sorted({ck(s) for s in SEEDS})]
    assert [len(g)for g in blocks]==[3,3,2]
    for tag,plans in config().items():
        first,n=(IDFIRST,TEST)if tag=='id'else (SHIFT,OOD)
        reference=None;out={}
        for a,cfg in plans.items():
            out[a]=[]
            for s in SEEDS:
                d=read(Z/'held'/str(s)/tag/(a+'.json'))
                assert d['stamp']==stamp and d['variant']==a and d['tag']==tag and d['seed']==s and d['k']==cfg['stage']
                e=d['episodes']
                assert [v['seed'] for v in e]==list(range(first,first+n))
                hashes=[v['initial_state_hash']for v in e]
                if reference is None:
                    assert len(set(hashes))==n and not seen.intersection(hashes)
                    seen.update(hashes)
                    reference=hashes
                assert hashes==reference
                policy=read(path(s)/(d['k']+'.json'))
                lib=policy['bank']
                if a in ['neither','noD']:
                    for v in lib[len(read(path(s)/'init1.json')['bank']):]:v['gate']='0'
                assert digest(lib)==d['bank'] and digest(blank()if a in ['neither','noT']else policy['tactics'])==d['tactics']
                out[a].append([])
                for v in e:
                    x=details(v)
                    assert 0<x['ticks']<=200 and x['win'] in (0,1)
                    assert v['shift']==(tag=='ood') and v['far']==(v['seed']%4>=2)
                    row=dict(seed=s,model=ck(s).parts[-4],arm=a,tag=tag,layout=v['seed'],initial=v['initial_state_hash'],
                             gap=v['initial_gap'],far=int(v['far']),role=v['vanguard'],**x)
                    rows.append(row);out[a][-1].append(row)
        def attr(k):return {a:np.array([[r[k]for r in team]for team in episodes])for a,episodes in out.items()}
        wins=attr('win');joint=attr('joint');link=attr('link')
        for g in blocks:assert np.all(wins['base'][g]==wins['base'][g[0]])
        p,b=contrasts(wins)
        if tag=='id':
            for k in ('noT','noD','neither'):b[k]=wins['11']-wins[k]
            b['switch_interaction']=wins['11']-wins['noT']-wins['noD']+wins['neither']
        strata=[np.arange(i,n,4)for i in range(4)]
        opts=dict(columns=strata,seeds=blocks,seed=291107)
        def total(a,y):
            j=joint[a]>=0;l=link[a]>=0
            assert not (j&~l).any()
            return dict(wins=int(y.sum()),n=int(y.size),pct=pc(y),by_seed=y.sum(1).tolist(),per_checkpoint=[pc(y[ix])for ix in blocks],
                near=int(y[:,np.arange(n)%4<2].sum()),far=int(y[:,np.arange(n)%4>=2].sum()),
                stalker=int(y[:,::2].sum()),zealot=int(y[:,1::2].sum()),link=int(l.sum()),joint=int(j.sum()),
                win_after_joint=int(y[j].sum()),win_without_joint=int(y[~j].sum()),link_win=int(y[l].sum()))
        result[tag]=dict(totals={a:total(a,y)for a,y in wins.items()},primary=summarize(p,tag=='id',**opts),secondary=summarize(b,False,**opts))
    for s in SEEDS:
        for a,r,k in tasks():
            x=read(path(s)/(k+'.json'))
            old=read(path(s)/(key(a,r-1)+'.json'))
            programs.append(dict(seed=s,k=k,round=r,add=len(x['bank'])-len(old['bank']),library=len(x['bank']),
                distinguishable=sum(v[1]>0 for v in x['usage']),updated=sum(v>0 for v in x['weight_update']),
                features=len(x['weights']),routes=len(x['tactics']['route']),priority=len(x['tactics']['priority']),
                priority_steps=sum(g['cue']for g in x['ledger']),step=sum(g['steps']for g in x['ledger']),
                games=sum(g['games']for g in x['ledger']),dev_wins=sum(e['win']for e in x['dev'])))
    write('episodes.csv',rows);write('programs.csv',programs)
    save(Z/'outcomes.json',result)
    print(result['id']['primary'])
    print('complete',len(rows))
if __name__=='__main__':run()
