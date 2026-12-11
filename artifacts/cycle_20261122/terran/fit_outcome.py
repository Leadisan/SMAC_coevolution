"""Episode-weighted three-seed regularized logistic fits. Only first-round-policy developer games are allowed."""
from pathlib import Path
from collections import Counter
import json,sys,math
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from summary import rows,gettrace,features,P
from outcome_features import State,KEYS
SEEDS=[13921,24029,35051]
def examples():
    games=[]
    for st,limit in [('R1',96),('R2',64)]:
        bases=rows(st,'champ');actual=rows(st,'fire_trial' if st=='R1' else 'support_shot')
        for i in range(1,limit+1):
            if i not in bases:continue
            src='support_shot' if st=='R2' else ('fire_trial' if features(gettrace(st,'champ',i)[0])['med'] else 'champ')
            if src!='champ' and i not in actual:continue
            rr=bases[i] if src=='champ' else actual[i]
            tr=gettrace(st,src,i);h=State();xx=[]
            for j,r in enumerate(tr):
                v=h.update(r['allies'],r['enemies'])
                if j%3==0:xx.append(v)
            games.append((rr['seed'],int(rr['outcome']=='win'),np.array(xx)))
    return games
def fit(examples,train_seed=0):
    rng=np.random.default_rng(train_seed);weights=Counter(rng.choice([g[0] for g in examples],size=len(examples),replace=True).tolist())
    X=[];Y=[];W=[]
    for seed,y,xx in examples:
        if not weights[seed]:continue
        X.extend(xx);Y.extend([y]*len(xx));W.extend([weights[seed]/len(xx)]*len(xx))
    x=np.array(X);y=np.array(Y);w=np.array(W)/sum(W);xm=np.sum(x*w[:,None],axis=0);xs=np.maximum(.08,np.sqrt(np.sum(w[:,None]*(x-xm)**2,axis=0)));v=(x-xm)/xs
    def obj(p):
        z=v@p[:-1]+p[-1];diff=w*(expit(z)-y);return np.sum(w*(np.logaddexp(0,z)-y*z))+.018*np.sum(p[:-1]**2),np.r_[v.T@diff+.036*p[:-1],diff.sum()]
    opt=minimize(obj,np.zeros(v.shape[1]+1),method='L-BFGS-B',jac=True)
    return dict(center=xm.tolist(),scale=xs.tolist(),slope=opt.x[:-1].tolist(),bias=float(opt.x[-1]))
def predict(m,x):return expit((x-np.array(m['center']))/np.array(m['scale'])@np.array(m['slope'])+m['bias'])
def main():
    ex=examples();folds=[]
    for fold in range(4):
        tr=[g for g in ex if g[0]%4!=fold];va=[g for g in ex if g[0]%4==fold];ms=[fit(tr,seed) for seed in SEEDS];prior=sum(g[1] for g in tr)/len(tr);score=[]
        for _,y,x in va:
            p=np.mean([predict(m,x) for m in ms],axis=0);score.append((float(np.mean((p-y)**2)),float((prior-y)**2)))
        folds.append(dict(n=len(va),brier=float(np.mean([v[0] for v in score])),constant_brier=float(np.mean([v[1] for v in score]))))
    out=dict(features=KEYS,train_scenes=len(ex),loss_scenes=sum(not r[1] for r in ex),train_seeds=SEEDS,models={str(s):fit(ex,s) for s in SEEDS},grouped_folds=folds,scene_ids=[r[0] for r in ex],allowed=['R1','R2'])
    (P/'outcome_model.json').write_text(json.dumps(out,indent=2));print(out['train_scenes'],out['loss_scenes'],folds)
if __name__=='__main__':main()
