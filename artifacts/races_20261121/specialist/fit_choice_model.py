import json,gzip,math,sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from choice_model import features,select,HERE
ROOT=HERE.parents[2]
def load(p):return json.loads(p.read_bytes())
def collect(args):
    directories,idx=args;states=defaultdict(dict)
    for directory in directories:
        for file in directory.glob(f'*/{idx:03d}/completion.json'):
            h=file.parent/str(load(file)['attempt']);ep=load(h/'result.json')['episode']
            with gzip.open(h/'trace.jsonl.gz','rt') as fp:rows=[json.loads(x) for x in fp]
            for i,r in enumerate(rows[:-1]):
                horizon=rows[min(i+4,len(rows)-1)]
                al=r['allies'];fo=r['visible_enemies']
                if not fo:continue
                def health(x):return x[2]+x[3]
                sa=sum(health(u) for u in al.values())-sum(health(u) for u in horizon['allies'].values())
                se=sum(health(u)-health(horizon['visible_enemies'][e]) for e,u in fo.items() if e in horizon['visible_enemies'])
                val=(int(ep['outcome']=='win'),max(-1,min(1,(se-sa)/100)))
                key=(ep['sc2_seed'],r['step'],r['before'])
                actions=tuple(r['actions'])
                if actions not in states[key]:states[key][actions]=[r,set()]
                states[key][actions][1].add(val)
    bag=defaultdict(list)
    for (seed,step,_),v in states.items():
        if len(v)<2:continue
        for x,y in combinations(v,2):
            diff=[i for i,(a,b) in enumerate(zip(x,y)) if a!=b]
            if len(diff)!=1:continue
            i=diff[0];a='u'+str(i)
            if y[i]==1:x,y=y,x
            if x[i]!=1 or y[i]<2:continue
            r,l=v[x];_,h=v[y]
            l=[sum(a[j] for a in l)/len(l) for j in (0,1)]
            h=[sum(a[j] for a in h)/len(h) for j in (0,1)]
            if a not in r['allies'] or r['allies'][a][0] not in (4,74):continue
            f=features(r['allies'],r['visible_enemies'],a,y[i])
            bag[(str(f['kind'])+'_'+f['mode'],seed)].append((f,l[0]-h[0]+.28*(l[1]-h[1])))
    return dict(bag)
def fit(rows,depth):
    by=defaultdict(list)
    for seed,f,y in rows:by[seed].append(y)
    group=[sum(ys)/len(ys) for ys in by.values()]
    n=len(group);u=sum(group)/max(1,n);se=(sum((x-u)**2 for x in group)/max(1,n-1)/max(1,n))**.5
    gain=abs(u)*n;decision=('stop' if u>0 else 'order') if n>=12 and abs(u)>.04+1.6*se else 'keep'
    tree=dict(decision=decision,scenes=n,effect=round(u,4));best=gain
    if depth==0 or n<32:return tree,gain
    for k,grid in {'nearest':[4.0,6.2,7.5,9.0],'ready':[1.,8.,16.],'support':[1,2],'own_hp':[60,120,160],'seen':[2,3],'risk':[1,2],'target_hp':[50,100,160],'allies':[2,3,4],'enemy_kind':[4,73],'gap':[3,6.5,8.]}.items():
        for cut in grid:
            lo=[z for z in rows if z[1][k]<=cut];hi=[z for z in rows if z[1][k]>cut]
            if min(len({r[0] for r in group}) for group in (lo,hi))<12:continue
            left,lv=fit(lo,depth-1);right,rv=fit(hi,depth-1)
            if lv+rv-3.1>best:
                best=lv+rv-3.1;tree=dict(key=k,cut=cut,left=left,right=right)
    return tree,best
if __name__=='__main__':
    sets=[[ROOT/'artifacts/team_opt_20261119/eval/games'/s,ROOT/'artifacts/team_tactics_20261119/eval/games'/s] for s in ['D1','D2']]
    sets.append([HERE/'games/D',HERE.parent/'protoss/games/D'])
    jobs=[(dirs,i) for dirs in sets for i in range(1,73)]
    data=defaultdict(list)
    with ProcessPoolExecutor(2) as pool:
        for bag in pool.map(collect,jobs):
            for (k,seed),vals in bag.items():data[k].extend((seed,f,y) for f,y in vals)
    model={k:fit(ds,2)[0] for k,ds in data.items()}
    cv={}
    for k,rows in data.items():
        results=[]
        for fold in range(4):
            tr=[row for row in rows if row[0]%4!=fold];te=[row for row in rows if row[0]%4==fold]
            train=fit(tr,2)[0];by=defaultdict(list)
            for s,f,y in te:
                d=select(train,f)['decision']
                if d!='keep':by[s].append(y*(1 if d=='stop' else -1))
            results.extend(sum(a)/len(a) for a in by.values())
        cv[k]=dict(windows=len(rows),scenes=len({r[0] for r in rows}),active_folds_scenes=len(results),held_mean=sum(results)/max(1,len(results)))
        if not results or cv[k]['held_mean']<=0:model[k]={'decision':'keep'}
    (HERE/'choice_model.json').write_text(json.dumps(model,indent=2)+'\n')
    (HERE/'choice_cross_validation.json').write_text(json.dumps(cv,indent=2)+'\n')
    print(cv,model,flush=True)
