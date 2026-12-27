from transfer import *
def seal():
    doc={}
    main=read(Z/'sealed.json')
    assert (Z/'logs/transfer.exit').read_text().strip()=='0'
    for line in (Z/'replay.sha256').read_text().splitlines():
        h,p=line.split(maxsplit=1)
        assert sha(Path(p))==h
    for s in SEEDS:
        d=path(s)
        assert sha(ck(s))==read(d/'base.json')['ck']
        for a,r in tasks():
            k='r'+key(a,r)
            j=('r'if r>1 else '')+key(a,r-1)
            row=read(d/(k+'.json'))
            parent=read(d/(j+'.json'))
            assert row['parent_model']==parent['ck'] and row['parent']==j
            assert row['ck']==sha(d/(k+'.pt'))
            assert row['rng']==s*100+r and row['actor_change']>0
            origin=path(donor(s))/(key(a,r)+'.json')
            assert sha(origin)==main['stages'][f'{donor(s)}/{key(a,r)}']
            assert row['bank']==read(origin)['bank']==extend(parent['bank'],read(path(donor(s))/'plans'/(key(a,r)+'.json')))
            assert len(row['ledger'])==BATCHES
            for v in row['ledger']:assert v['steps']==H*N and len(v['updates'])==4 and np.isfinite(v['updates']).all() and v['updates'][0][2]<.002
            assert [e['initial_state_hash']for e in row['dev']]==main['dev']
            doc[f'{s}/{k}']=sha(d/(k+'.json'))
        doc[f'{s}/b113']=main['stages'][f'{s}/b113']
    save(Z/'replay_sealed.json',dict(stages=doc,source=sha(Z/'sealed.json'),script=sha(Z/'replay.sha256')))
def check(s):
    vec=SubprocSMACVecEnv(N,base_seed=s*100)
    try:
        for a,k in [('m11','rb113'),('m00','rb003'),('off','b113')]:
            p=path(s)/(k+'.json')
            assert read(Z/'replay_sealed.json')['stages'][f'{s}/{k}']==sha(p)
            assert sha(path(s)/(k+'.pt'))==read(p)['ck']
            out=Z/'held'/str(s)/(a+'.json')
            if out.exists():continue
            lib=read(p)['bank']
            if a=='off':lib=[dict(h,gate='0')for h in lib]
            eps=evaluate(vec,s,k,lib,3810000,TEST)
            save(out,dict(seed=s,variant=a,k=k,stamp=sha(Z/'replay_sealed.json'),episodes=eps))
    finally:vec.close()
def score():
    import csv
    h=read(Z/'held'/str(SEEDS[0])/'base.json')['episodes']
    rows=[];vals={}
    for a in ['m11','m00','off','11','00','ppo']:
        data=[]
        for s in SEEDS:
            doc=read(Z/'held'/str(s)/(a+'.json'))
            assert doc['stamp']==sha(Z/('replay_sealed.json'if a in ('m11','m00','off')else'sealed.json'))
            episodes=doc['episodes']
            assert len(episodes)==TEST and all((e['initial_state_hash'],e['seed'])==(v['initial_state_hash'],v['seed'])for e,v in zip(episodes,h))
            data.append([e['win']for e in episodes])
            for e in episodes:rows.append(dict(seed=s,variant=a,layout=e['seed'],wide=e['wide'],win=e['win'],initial=e['initial_state_hash']))
        vals[a]=np.array(data)
    with (Z/'transfer.csv').open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    totals={a:dict(wins=int(v.sum()),by_seed=v.sum(1).tolist())for a,v in vals.items()}
    diff={}
    for a,b in [('11','m11'),('00','m00'),('m11','m00'),('11','off'),('m11','ppo')]:
        v=vals[a]-vals[b]
        diff[a+'-'+b]=dict(net=int(v.sum()),saved=int((v>0).sum()),lost=int((v<0).sum()),pp=float(v.mean()*100))
    save(Z/'replay_scores.json',dict(totals=totals,diffs=diff))
    print(totals,diff)
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    elif sys.argv[1]=='score':score()
    else:check(SEEDS[int(sys.argv[1])])
