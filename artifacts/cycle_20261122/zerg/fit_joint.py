from data import *
from team_value import state_actions
from collections import defaultdict
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits
import numpy as np,hashlib
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
paths=[]
for base,sets in ((O,['dev','refine','devB','devC','devD']),(D,['train'])):
 for s in sets:paths+=list((base/'games'/s).glob('*/*/result.json'))
def collect(path):
 r=read(path);tr=json.load(gzip.open(path.parent/'trace.gz','rt'));seed=r['seed'];data=[]
 for t,al,en,act,_ in tr:
    if not en:continue
    j=min(t+7,len(tr)-1);_,an,ev,_,_=tr[j];ours=sum(u[2] for u in an.values())-sum(u[2] for u in al.values());their=sum(max(0,v[2]-ev[e][2]) for e,v in en.items() if e in ev)
    if len(ev)>=len(en) or len(al)==len(an) and j<len(tr)-1:visible=True
    else:visible=False
    sign=2*(r['outcome']=='win')-1;v=.74*sign+.26*np.clip((ours+their)/55,-1.,1.) if visible else sign
    key=hashlib.blake2b(repr((seed,t,al,en)).encode(),digest_size=12).digest()
    data.append((key,t,al,en,tuple(act),v,seed))
 return data
if __name__=='__main__':
 by=defaultdict(dict);row_seen=0
 with ProcessPoolExecutor(8) as pool:
    for rec in pool.map(collect,paths,chunksize=6):
      for key,t,al,en,ac,y,se in rec:
        if ac not in by[key]:by[key][ac]=[t,al,en,0,0,se]
        z=by[key][ac];z[3]+=y;z[4]+=1;row_seen+=1
 print('states',len(by),'ticks',row_seen,flush=True)
 def featurize(m):
    aa=list(m);t,al,en,_,_,seed=next(iter(m.values()));ys=np.array([m[k][3]/m[k][4] for k in aa]);fs=state_actions(t,al,en,aa);return fs,ys,seed
 X=[];Y=[];seeds=[];matched=0
 with ProcessPoolExecutor(8) as pool:
    for f,y,seed in pool.map(featurize,by.values(),chunksize=128):
        many=len(y)>1;matched+=int(many);mu=np.mean(y)
        # Center the estimates on the same starting state when logged continuations disagree.
        target=.6*y+.4*(y-mu) if many else y
        X.extend(list(f)*(3 if many else 1));Y.extend(list(target)*(3 if many else 1));seeds.extend([seed]*(len(y)*(3 if many else 1)))
 X=np.array(X,np.float32);Y=np.array(Y,np.float32);seeds=np.array(seeds);hold=seeds%7==2;logs=[]
 with threadpool_limits(limits=3):
    for seed in (17,43,81):
      def fit(mask):
        xx=X[mask];mu=xx.mean(0);sd=np.maximum(xx.std(0),.1);mdl=MLPRegressor(hidden_layer_sizes=(80,36),batch_size=384,max_iter=16,early_stopping=False,alpha=.08,random_state=seed,learning_rate_init=.0015);mdl.fit(np.clip((xx-mu)/sd,-6,6),Y[mask]);return mu,sd,mdl
      mu,sd,m=fit(~hold);est=m.predict(np.clip((X[hold]-mu)/sd,-6,6));logs.append(dict(seed=seed,openings=len(set(seeds)),opening_hold=len(set(seeds[hold])),mse=float(np.mean((est-Y[hold])**2)),const=float(np.mean((Y[~hold].mean()-Y[hold])**2)),distinct_states=len(by),multi_action_states=matched,raw_transitions=row_seen))
      mu,sd,m=fit(np.ones(len(Y),bool));d=dict(mu=mu,sd=sd)
      for i,(w,b) in enumerate(zip(m.coefs_,m.intercepts_)):d[f'w{i}']=w;d[f'b{i}']=b
      np.savez_compressed(D/f'joint_value_{seed}.npz',**d)
      (D/'joint_training.json').write_text(json.dumps(logs,indent=2));print(logs[-1],flush=True)
