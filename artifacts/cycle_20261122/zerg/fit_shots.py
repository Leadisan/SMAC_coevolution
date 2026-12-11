from data import *
import sys
sys.path.insert(0,str(O));sys.path.insert(0,str(D.parents[2]/'SMAC_skills/skills'))
from shoot import shot_features
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
import numpy as np
paths=[]
for base,sets in ((O,['dev','refine','devB','devC','devD']),(D,['train'])):
 for s in sets:paths+=list((base/'games'/s).glob('*/*/result.json'))
seen=set();XX=[];YY=[];ss=[]
for p in sorted(paths):
 d=read(p);seed=d['seed'];tr=json.load(gzip.open(p.parent/'trace.gz','rt'))
 for t,al,en,moves,_ in tr[:-1]:
    if not en:continue
    prev=tr[max(t-1,0)];al2=tr[t+1][1]
    for a,u in al.items():
      if u[0]==9 or a not in al2:continue
      j=int(a[1:]);action=moves[j];y=int(al2[a][3]>max(0,u[3]-8)+.26)
      f=shot_features(t,al,en,a,action,prev[3][j] if t else -1,prev[1],prev[2]);key=(seed,t,a,tuple(round(float(z),2) for z in f),y)
      if key in seen:continue
      seen.add(key);XX.append(f);YY.append(y);ss.append(seed)
X=np.asarray(XX,np.float32);Y=np.asarray(YY);se=np.asarray(ss);hold=se%7==3
results=[]
with threadpool_limits(limits=3):
 for seed in (17,43,81):
    def fit(mask):
      x=X[mask];mu=x.mean(0);sd=np.maximum(x.std(0),.15);m=MLPClassifier(hidden_layer_sizes=(48,24),alpha=.035,batch_size=512,learning_rate_init=.002,max_iter=12,random_state=seed);m.fit(np.clip((x-mu)/sd,-5,5),Y[mask]);return mu,sd,m
    mu,sd,m=fit(~hold);pred=m.predict_proba(np.clip((X[hold]-mu)/sd,-5,5))[:,1];brier=float(np.mean((pred-Y[hold])**2));acc=float(np.mean((pred>=.5)==Y[hold]))
    mu,sd,m=fit(np.ones(len(Y),bool));d={'mean':mu,'std':sd}
    for i,(w,b) in enumerate(zip(m.coefs_,m.intercepts_)):d[f'w{i}']=w;d[f'b{i}']=b
    np.savez_compressed(D/f'shot_{seed}.npz',**d);results.append(dict(seed=seed,n=len(Y),holdout=len(pred),holdout_scenarios=len(set(se[hold])),brier=brier,accuracy=acc,global_rate=float(Y[~hold].mean()),baseline_brier=float(np.mean((Y[hold]-Y[~hold].mean())**2))))
    (D/'shot_training.json').write_text(json.dumps(results,indent=2));print(results[-1],flush=True)
