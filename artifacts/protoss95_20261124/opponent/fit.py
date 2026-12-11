"""Fit free-running target estimates. Hidden replay fields supply labels only after a game has ended."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import gzip,json,sys,hashlib
from pathlib import Path
from tracker import Decoder,d
HERE=Path(__file__).resolve().parent;H=HERE.parent;ROOT=H.parents[1]
def load():
    data=[]
    for p in sorted((HERE/'labels').glob('*.json.gz')):
        with gzip.open(p,'rt') as fd:episode=json.load(fd)
        q=ROOT/episode['trace'];assert hashlib.sha256(q.read_bytes()).hexdigest()==episode['sha']
        with gzip.open(q,'rt') as fd:trace=list(map(json.loads,fd))
        data.append((episode['seed'],trace,episode['labels']))
    return data
def unpack(data,beta):
    batches=[];labels=[];masks=[];stats=[0,0,0,0,0];counters=[]
    for seed,trace,truth in data:
        tracker=Decoder(beta)
        for f,t in zip(trace,truth):
            us=f['allies'];vs=f['visible_enemies'];feats,guesses=tracker.step(us,vs)
            if len(us)<2:continue
            for e,choice in feats.items():
                target=t[e][0]
                if target not in choice:continue
                ids=list(choice);nearest=min(ids,key=lambda a:d(us[a][1],vs[e][1]))
                vscores=list(choice.values());n=len(ids);vscores += [[0.]*16]*(5-n)
                batches.append(vscores);labels.append(ids.index(target));masks.append([1.]*n+[0.]*(5-n))
                stats[0]+=1;stats[1]+=int(guesses[e]==target);stats[2]+=int(nearest==target)
                stats[3]+=int(nearest!=target);stats[4]+=int(nearest!=target and guesses[e]==target)
                counters.append(seed)
    return np.array(batches,'f'),np.array(labels),np.array(masks,'f'),stats
def fit(data):
    x,y,mask,_=data;t=np.arange(len(y))
    def obj(v):
        score=x@v+(mask-1)*1e3;norm=logsumexp(score,axis=1);p=np.exp(score-norm[:,None]);p[t,y]-=1
        return (norm-score[t,y]).mean()+.00025*(v@v),np.einsum('ni,nij->j',p,x)/len(x)+.0005*v
    return minimize(obj,np.zeros(x.shape[-1]),method='L-BFGS-B',jac=True,options={'maxiter':80}).x
def main():
    raw=load();test=[r for r in raw if int(hashlib.sha256(str(r[0]).encode()).hexdigest()[:8],16)%5==0]
    ids={r[0] for r in test};train=[r for r in raw if r[0] not in ids]
    assert len(raw)>=100 and len(test)>=12
    b=None;history=[];hold=unpack(test,None)[3]
    for i in range(3):
        b=fit(unpack(train,b));stats=unpack(test,b)[3];history.append(stats)
    b=None
    for i in range(3):b=fit(unpack(raw,b))
    res={'episodes':len(raw),'held_episodes':len(test),'columns':['n','model_correct','nearest_correct','true_target_not_nearest','model_correct_on_non_nearest'],
         'fixed_first_then_keep':hold,'out_of_group_recurrent':history,'weights':b.tolist()}
    (HERE/'weights.json').write_text(json.dumps(res,indent=1));print({k:v for k,v in res.items() if k!='weights'},flush=True)
if __name__=='__main__':main()
