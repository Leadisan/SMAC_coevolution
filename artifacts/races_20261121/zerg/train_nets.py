from analyze import *
sys.path.insert(0,str(HERE.parents[2]/'SMAC_skills/skills'))
import numpy as np
from local_net import features
from sklearn.neural_network import MLPRegressor
from collections import defaultdict
import hashlib
from statistics import mean
from threadpoolctl import threadpool_limits
paths=sorted((HERE/'games/dev').glob('*/*/result.json'))+sorted((HERE/'games/refine').glob('*/*/result.json'));data=defaultdict(list);unique=set();offset=defaultdict(list)
for p in paths:
 d=read(p);tr=json.load(gzip.open(p.parent/'trace.gz','rt'));seed=d['seed'];seenN=set()
 for t,al,en,act,_ in tr:
  n=len(al)
  if not en or n not in (1,2,3):continue
  if n not in seenN:offset[seed,n].append(int(d['outcome']=='win'));seenN.add(n)
  q=tr[min(t+6,len(tr)-1)];old=sum(v[2] for v in al.values());now=sum(v[2] for v in q[1].values())
  trade=0
  if set(en)==set(q[2]):trade=sum(v[2]-q[2][e][2] for e,v in en.items())-old+now
  for a in al:
   i=int(a[1:]);x=features((t,al,en),a,act[i],act);k=(seed,n,tuple(round(v,2) for v in x),d['outcome'],round(trade/4))
   if k in unique:continue
   unique.add(k);data[n].append((x,d['outcome']=='win',trade,seed))
logs=[]
with threadpool_limits(limits=2):
 for n,values in data.items():
  X=np.asarray([r[0] for r in values],np.float32);Y=np.asarray([.8*(w-mean(offset[seed,n]))+.2*np.clip(tr/50,-1,1) for _,w,tr,seed in values],np.float32)
  S=np.asarray([r[-1] for r in values]);test=S%7==2
  def fit(mask):
   xx=X[mask];mu=xx.mean(0);sd=np.maximum(.12,xx.std(0));zz=np.clip((xx-mu)/sd,-5,5)
   m=MLPRegressor(hidden_layer_sizes=(64,32),activation='relu',learning_rate_init=.0015,batch_size=192,alpha=.015,max_iter=28,random_state=120+n,tol=.0004)
   m.fit(zz,Y[mask]);return m,mu,sd
  m,mu,sd=fit(~test);v=m.predict(np.clip((X[test]-mu)/sd,-5,5));mae=float(np.abs(Y[test]-v).mean());baseline=float(np.abs(Y[test]-Y[~test].mean()).mean())
  m,mu,sd=fit(np.ones(len(Y),dtype=bool));weights={'mu':mu,'sd':sd}
  for i,(w,b) in enumerate(zip(m.coefs_,m.intercepts_)):weights[f'w{i}']=w;weights[f'b{i}']=b
  dest=HERE/f'local_net_{n}.npz';assert not dest.exists();np.savez_compressed(dest,**weights)
  logs.append(dict(survivors=n,seed_groups=len(set(S)),rows=len(Y),held_out_groups=len(set(S[test])),holdout_action_value_mae=mae,mean_only_mae=baseline,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
p=HERE/'lower_neural_fit.json';p.write_text(json.dumps(logs,indent=2));print(logs)
